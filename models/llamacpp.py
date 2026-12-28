"""llama.cpp producer: a GGUF model that is generating -> StateTrajectory.

`capture.py` needs the model as a torch module, which rules out exactly the
models a laptop can hold: a ternary 27B exists only as a GGUF. This drives
PrismML's llama.cpp build through its C interface and reads the residual
stream out of the same decode that produced each token, so the states are the
ones the reasoning came from, not a replay of it.

It needs a build exporting `llama_set_capture_layers` (PrismML-Eng/llama.cpp,
checked against tag prism-b12397-30256a2; upstream has no such call), and an
architecture whose graph honours it (qwen35, which is Qwen3.5/3.8 and Bonsai).
The parameter structs are declared for that tag. A different tag may lay them
out differently, which C cannot report, so `Engine` compares the defaults it
reads back against known values before loading anything.

The engine exposes no logit lens, and the (V, D) head does not fit in memory
as floats beside the model. `Readout` streams it from the file in slices.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from trajectory import StateTrajectory

P, I, U, F, B, Z = C.c_void_p, C.c_int32, C.c_uint32, C.c_float, C.c_bool, C.c_size_t
DIRECT_IO = 4       # LLAMA_LOAD_MODE_DIRECT_IO
HOLD = 256          # tokens whose states stay in memory (a 27B's are 1.3 MB each)
CHUNK = 4096        # vocabulary rows dequantised at a time
HEAD_TOL = 0.05     # nats: readout of the last block vs the model's own output


def _struct(name, *fields):
    out = []
    for ctype, names in fields:
        out += [(n, ctype) for n in names.split()]
    return type(name, (C.Structure,), {"_fields_": out})


ModelParams = _struct(
    "ModelParams", (P, "dspark_head_source devices tensor_buft_overrides"),
    (I, "n_gpu_layers split_mode load_mode lazy_mode main_gpu"),
    (P, "tensor_split progress_callback progress_callback_user_data kv_overrides"),
    (B, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp"))
ContextParams = _struct(
    "ContextParams",
    (U, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq"),
    (I, "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type "
        "attention_type flash_attn_type"),
    (F, "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor "
        "yarn_beta_fast yarn_beta_slow"),
    (U, "yarn_orig_ctx"), (F, "defrag_thold"), (P, "cb_eval cb_eval_user_data"),
    (I, "type_k type_v"), (P, "path_kv_mean_center"), (Z, "moe_cache_size"),
    (P, "abort_callback abort_callback_data"),
    (B, "embeddings offload_kqv no_perf op_offload swa_full kv_unified"),
    (P, "samplers"), (Z, "n_samplers"), (P, "ctx_other"), (U, "n_kv_vram_cells"))
Batch = _struct("Batch", (I, "n_tokens"), (P, "token embd pos n_seq_id seq_id logits"))
GGUFInit = _struct("GGUFInit", (B, "no_alloc"), (P, "ctx"))
TypeTraits = _struct("TypeTraits", (C.c_char_p, "type_name"),
                     (C.c_int64, "blck_size blck_size_interleave"), (Z, "type_size"),
                     (B, "is_quantized"), (P, "to_float from_float_ref"))

_SIGNATURES = {
    "llama_model_default_params": (ModelParams, []),
    "llama_context_default_params": (ContextParams, []),
    "llama_model_load_from_file": (P, [C.c_char_p, ModelParams]),
    "llama_init_from_model": (P, [P, ContextParams]),
    "llama_model_get_vocab": (P, [P]),
    "llama_model_n_layer": (I, [P]),
    "llama_model_n_embd": (I, [P]),
    "llama_vocab_n_tokens": (I, [P]),
    "llama_vocab_is_eog": (B, [P, I]),
    "llama_model_chat_template": (C.c_char_p, [P, C.c_char_p]),
    "llama_model_meta_val_str": (I, [P, C.c_char_p, C.c_char_p, Z]),
    "llama_tokenize": (I, [P, C.c_char_p, I, P, I, B, B]),
    "llama_token_to_piece": (I, [P, I, C.c_char_p, I, I, B]),
    "llama_decode": (I, [P, Batch]),
    "llama_get_logits_ith": (C.POINTER(F), [P, I]),
    "llama_set_capture_layers": (None, [P, P, Z]),
    "llama_get_embeddings_capture_ith": (C.POINTER(F), [P, I]),
    "llama_model_get_tok_embd_rows": (U, [P, P, U, P]),
    "llama_log_set": (None, [P, P]),
    "ggml_backend_load_all_from_path": (None, [C.c_char_p]),
    "ggml_get_type_traits": (C.POINTER(TypeTraits), [I]),
    "gguf_init_from_file": (P, [C.c_char_p, GGUFInit]),
    "gguf_get_data_offset": (Z, [P]),
    "gguf_find_key": (C.c_int64, [P, C.c_char_p]),
    "gguf_get_val_u32": (U, [P, C.c_int64]),
    "gguf_get_arr_n": (Z, [P, C.c_int64]),
    "gguf_get_arr_data": (P, [P, C.c_int64]),
    "gguf_get_arr_str": (C.c_char_p, [P, C.c_int64, Z]),
    "gguf_find_tensor": (C.c_int64, [P, C.c_char_p]),
    "gguf_get_tensor_offset": (Z, [P, C.c_int64]),
    "gguf_get_tensor_type": (I, [P, C.c_int64]),
}
# declared in llama-ext.h, which is C++: exported mangled, (MSVC, Itanium)
_MANGLED = {
    "llama_set_capture_layers": (
        "?llama_set_capture_layers@@YAXPEAUllama_context@@PEBH_K@Z",
        "_Z24llama_set_capture_layersP13llama_contextPKim"),
    "llama_get_embeddings_capture_ith": (
        "?llama_get_embeddings_capture_ith@@YAPEAMPEAUllama_context@@H@Z",
        "_Z32llama_get_embeddings_capture_ithP13llama_contexti"),
    "llama_model_get_tok_embd_rows": (
        "?llama_model_get_tok_embd_rows@@YAIPEBUllama_model@@PEBHIPEAM@Z",
        "_Z29llama_model_get_tok_embd_rowsPK11llama_modelPKijPf"),
}
_LOG = C.CFUNCTYPE(None, I, C.c_char_p, P)


class _Lib:
    """The build's exported functions, whichever of its libraries has each."""

    def __init__(self, directory):
        directory = Path(directory).resolve()
        if sys.platform == "win32":
            self._dir = os.add_dll_directory(str(directory))
            # the backends are loaded by ggml itself, whose search ignores that
            os.environ["PATH"] = f"{directory}{os.pathsep}{os.environ['PATH']}"
            names = ["ggml-base.dll", "ggml.dll", "llama.dll"]
        else:
            names = ["libggml-base.so", "libggml.so", "libllama.so"]
        libs = [C.CDLL(str(directory / n)) for n in names]
        for name, (restype, argtypes) in _SIGNATURES.items():
            symbol = _MANGLED.get(name, (name, name))[sys.platform != "win32"]
            fn = next((getattr(lib, symbol) for lib in reversed(libs)
                       if hasattr(lib, symbol)), None)
            if fn is None:
                raise RuntimeError(f"{directory} exports no {name}: this producer "
                                   "needs a PrismML llama.cpp build")
            fn.restype, fn.argtypes = restype, argtypes
            setattr(self, name, fn)
        self.ggml_backend_load_all_from_path(str(directory).encode())


class Readout:
    """Logit lens read straight from the GGUF: final norm, then the LM head.

    Bonsai's head is stored with a sign flip and a block Walsh-Hadamard
    rotation folded in (W_f = W·D·H), so the state gets the same transform
    before the product. Skipping it does not fail, it reads out noise.
    """

    def __init__(self, lib: _Lib, path, n_vocab: int, dim: int, eps: float):
        self.lib, self.V, self.D, self.eps = lib, n_vocab, dim, eps
        self.g = lib.gguf_init_from_file(str(path).encode(), GGUFInit(True, None))
        if not self.g:
            raise ValueError(f"cannot read {path}")
        self.map = np.memmap(path, np.uint8, "r")
        self.base = lib.gguf_get_data_offset(self.g)
        self.pool = ThreadPoolExecutor(4)
        self.norm = self._rows("output_norm.weight", 0, 1)[0]
        self.head = ("output.weight" if self._tensor("output.weight") >= 0
                     else "token_embd.weight")
        self.block, self.signs = 0, None
        if self._key("prism.hadamard.block_size") >= 0:
            self.block = lib.gguf_get_val_u32(self.g, self._key("prism.hadamard.block_size"))
            if self._key("prism.hadamard.sign_widths") >= 0:
                self.signs = self._signs()
        self.head_folded = (self.head in self._strings("prism.hadamard.weight_names")
                            or (self.head == "token_embd.weight" and self.block > 0))

    def _key(self, name):
        return self.lib.gguf_find_key(self.g, name.encode())

    def _tensor(self, name):
        return self.lib.gguf_find_tensor(self.g, name.encode())

    def _strings(self, name):
        k = self._key(name)
        return set() if k < 0 else {
            self.lib.gguf_get_arr_str(self.g, k, i).decode()
            for i in range(self.lib.gguf_get_arr_n(self.g, k))}

    def _ints(self, name):
        k = self._key(name)
        n = self.lib.gguf_get_arr_n(self.g, k)
        return np.ctypeslib.as_array(
            C.cast(self.lib.gguf_get_arr_data(self.g, k), C.POINTER(I)), (n,))

    def _signs(self):
        off = 0
        for width in self._ints("prism.hadamard.sign_widths"):
            if width == self.D:
                return (self._ints("prism.hadamard.sign_values")[off:off + width]
                        .astype(np.float32))
            off += width
        return None

    def _rows(self, name, start, n) -> np.ndarray:
        i = self._tensor(name)
        kind = self.lib.gguf_get_tensor_type(self.g, i)
        out = np.empty((n, self.D), np.float32)
        begin = self.base + self.lib.gguf_get_tensor_offset(self.g, i)
        if kind == 0:  # float32 has no to_float
            raw = self.map[begin + start * self.D * 4:][:n * self.D * 4]
            return np.frombuffer(raw.tobytes(), np.float32).reshape(n, self.D)
        t = self.lib.ggml_get_type_traits(kind).contents
        size = self.D // t.blck_size * t.type_size
        fn = C.CFUNCTYPE(None, P, P, C.c_int64)(t.to_float)
        at = self.map.ctypes.data + begin + start * size

        def part(a, b):
            fn(at + int(a) * size, out[a:].ctypes.data, int(b - a) * self.D)

        edges = np.linspace(0, n, 5).astype(int)
        list(self.pool.map(part, edges[:-1], edges[1:]))
        return out

    def _hadamard(self, x) -> np.ndarray:
        shape, x, step = x.shape, x.reshape(-1, self.block).copy(), 1
        while step < self.block:
            y = x.reshape(-1, self.block // (2 * step), 2, step)
            x = np.stack([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]],
                         axis=2).reshape(-1, self.block)
            step *= 2
        return (x / np.sqrt(self.block)).astype(np.float32).reshape(shape)

    def unrotate(self, rows) -> np.ndarray:
        """Token-embedding rows as the first block receives them. The library
        hands back the stored table, which Bonsai keeps in the rotated basis."""
        if "token_embd.weight" not in self._strings("prism.hadamard.inverse_weight_names"):
            return rows
        rows = self._hadamard(rows)
        return rows if self.signs is None else rows * self.signs

    def __call__(self, states, k: int = 5):
        """(ids (N, k), probabilities (N, k), entropy (N,)) for (N, D) states."""
        h = np.asarray(states, np.float32)
        h = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + self.eps) * self.norm
        if self.head_folded:
            h = self._hadamard(h if self.signs is None else h * self.signs)
        n = len(h)
        top, best = np.full((n, k), -np.inf), np.zeros((n, k), np.int64)
        peak, mass, weighted = np.full(n, -np.inf), np.zeros(n), np.zeros(n)
        for a in range(0, self.V, CHUNK):
            z = (h @ self._rows(self.head, a, min(CHUNK, self.V - a)).T).astype(np.float64)
            new = np.maximum(peak, z.max(1))
            shift = np.exp(peak - new)
            e = np.exp(z - new[:, None])
            mass = mass * shift + e.sum(1)
            weighted = weighted * shift + (z * e).sum(1)
            peak = new
            part = np.argpartition(-z, k - 1, axis=1)[:, :k]
            vals = np.concatenate([top, np.take_along_axis(z, part, 1)], 1)
            ids = np.concatenate([best, part + a], 1)
            order = np.argsort(-vals, axis=1, kind="stable")[:, :k]
            top = np.take_along_axis(vals, order, 1)
            best = np.take_along_axis(ids, order, 1)
        logz = peak + np.log(mass)
        return best, np.exp(top - logz[:, None]), logz - weighted / mass


class Engine:
    """One loaded GGUF, one context, and every generated token's states."""

    def __init__(self, lib_dir, path, n_ctx: int = 8192, n_gpu_layers: int = 99,
                 verbose: bool = False):
        self.path = Path(path)
        self.lib = lib = _Lib(lib_dir)
        self._log = _LOG(lambda level, text, _: verbose and sys.stderr.write(
            text.decode(errors="replace")) and None)
        lib.llama_log_set(self._log, None)
        mp, cp = lib.llama_model_default_params(), lib.llama_context_default_params()
        if (cp.n_ctx, cp.n_seq_max, cp.type_k, cp.offload_kqv) != (512, 1, 1, True):
            raise RuntimeError("this llama.cpp build lays out its parameters differently "
                               "from prism-b12397-30256a2; refusing to guess")
        mp.n_gpu_layers = n_gpu_layers
        # the default maps the file, which on a shared-memory GPU holds the model
        # in RAM twice while it loads
        mp.load_mode = DIRECT_IO
        self.model = lib.llama_model_load_from_file(str(path).encode(), mp)
        if not self.model:
            raise RuntimeError(f"llama.cpp could not load {path}")
        # the capture buffer is blocks x width x this many rows, so only the
        # one generated token per decode asks for output
        cp.n_ctx, cp.n_batch, cp.n_ubatch, cp.n_outputs_max = n_ctx, 512, 512, 1
        self.ctx = lib.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("llama.cpp could not create a context (out of memory?)")
        self.vocab = lib.llama_model_get_vocab(self.model)
        self.V = lib.llama_vocab_n_tokens(self.vocab)
        self.L = lib.llama_model_n_layer(self.model)
        self.D = lib.llama_model_n_embd(self.model)
        layers = (I * self.L)(*range(self.L))
        lib.llama_set_capture_layers(self.ctx, layers, self.L)
        arch = self.meta("general.architecture")
        eps = float(self.meta(f"{arch}.attention.layer_norm_rms_epsilon"))
        self.readout = Readout(lib, path, self.V, self.D, eps)
        self.n_ctx, self.used = n_ctx, 0
        self.ids: list[int] = []  # every generated token
        # (L, D) block outputs per token, None once older than HOLD
        self.states: list[np.ndarray | None] = []
        self.head_kl: float | None = None

    def meta(self, key: str) -> str:
        buf = C.create_string_buffer(256)
        if self.lib.llama_model_meta_val_str(self.model, key.encode(), buf, 256) < 0:
            raise KeyError(key)
        return buf.value.decode()

    def template(self) -> str:
        return self.lib.llama_model_chat_template(self.model, None).decode()

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode()
        buf = (I * (len(raw) + 8))()
        n = self.lib.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, True)
        if n < 0:
            raise ValueError("tokenization failed")
        return list(buf[:n])

    def piece(self, token: int) -> bytes:
        buf = C.create_string_buffer(256)
        n = self.lib.llama_token_to_piece(self.vocab, int(token), buf, 256, 0, True)
        return buf.raw[:max(n, 0)]

    def is_end(self, token: int) -> bool:
        return self.lib.llama_vocab_is_eog(self.vocab, int(token))

    def feed(self, ids, keep: bool = False) -> np.ndarray:
        """Decode `ids`; return the logits after the last one. With `keep`,
        hold that last token's states (the caller feeds generated tokens one
        at a time, so that is every generated token)."""
        if self.used + len(ids) > self.n_ctx:
            raise RuntimeError(f"context full ({self.n_ctx} tokens)")
        for a in range(0, len(ids), 512):
            part = ids[a:a + 512]
            token = (I * len(part))(*part)
            want = (C.c_int8 * len(part))()
            want[-1] = 1
            rc = self.lib.llama_decode(self.ctx, Batch(
                len(part), C.cast(token, P), None, None, None, None, C.cast(want, P)))
            if rc:
                raise RuntimeError(f"llama_decode failed ({rc})")
        self.used += len(ids)
        logits = np.ctypeslib.as_array(
            self.lib.llama_get_logits_ith(self.ctx, -1), (self.V,)).copy()
        if keep:
            row = np.ctypeslib.as_array(
                self.lib.llama_get_embeddings_capture_ith(self.ctx, -1), (self.L * self.D,))
            self.ids.append(int(ids[-1]))
            self.states.append(row.reshape(self.L, self.D).copy())
            if len(self.states) > HOLD:
                self.states[-HOLD - 1] = None
            if self.head_kl is None:
                self.head_kl = self._check_head(logits)
        return logits

    def _check_head(self, logits) -> float:
        """Readout of the last block against the logits the model itself gave.

        The lens is assembled here from raw tensors, so nothing else would
        notice a wrong norm, rotation or tensor: it would just be plausible.
        """
        ids, p, _ = self.readout(self.states[-1][-1:], k=20)
        x = logits.astype(np.float64)
        logq = x - x.max() - np.log(np.exp(x - x.max()).sum())
        kl = float((p[0] * (np.log(np.maximum(p[0], 1e-300)) - logq[ids[0]])).sum())
        if abs(kl) > HEAD_TOL:
            raise RuntimeError(f"readout disagrees with the model's own output "
                               f"({kl:.3g} nats over the top 20); refusing to report "
                               "layers through it")
        return kl

    def _embed(self, ids) -> np.ndarray:
        out = np.empty((len(ids), self.D), np.float32)
        if not self.lib.llama_model_get_tok_embd_rows(
                self.model, (I * len(ids))(*ids), len(ids), out.ctypes.data):
            raise RuntimeError("llama.cpp could not read the token embeddings")
        return self.readout.unrotate(out)

    def trajectory(self, start: int = 0, stop: int | None = None, layers=None,
                   top_k: int = 5, prompt: str = "") -> StateTrajectory:
        """Generated tokens [start:stop) as a trajectory. `layers` picks state
        indices (0 = embedding, k = block k-1's output); default all."""
        ids = self.ids[start:stop]
        if not ids or self.states[start:stop][0] is None:
            raise ValueError(f"no states held for tokens {start}:{stop}")
        layers = list(range(self.L + 1)) if layers is None else list(layers)
        blocks = np.stack(self.states[start:stop], axis=1)
        embedded = self._embed(ids) if 0 in layers else None
        hidden = np.stack([embedded if l == 0 else blocks[l - 1] for l in layers])
        shape = hidden.shape[:2]
        best, p, entropy = self.readout(hidden.reshape(-1, self.D), k=top_k)
        text = {int(i): self.text(i) for i in np.unique(best)}
        topk = [[[(text[int(i)], float(q)) for i, q in zip(best[n], p[n])]
                 for n in range(l * shape[1], (l + 1) * shape[1])]
                for l in range(shape[0])]
        traj = StateTrajectory(
            hidden=hidden, tokens=[self.text(i) for i in ids],
            entropy=entropy.reshape(shape).astype(np.float32), topk=topk,
            meta={"backend": "llama.cpp", "model": self.path.stem, "prompt": prompt,
                  "layers": layers, "head_check_nats": self.head_kl,
                  "states": "captured in the decode that produced the text"})
        traj.validate()
        return traj

    def text(self, token) -> str:
        return self.piece(token).decode(errors="replace").replace("\n", "\\n")
