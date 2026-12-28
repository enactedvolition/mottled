"""A model that can stop to have Mottled read what it just wrote, then go on.

The model writes; every generated token's residual stream is held
(`models/llamacpp.py`). When it calls `read_trajectory`, Mottled measures the
last stretch of its own tokens and the measurements come back as the tool
result, in the same context, so the reasoning that follows can use them.
It is an ordinary tool turn, not a reading during generation: the call is
read only once the model ends its turn after it, and the reply resumes in a
new one.

What this is and is not (docs/validity.md): the model receives *text about*
its states, through an instrument, the way a person reads their own EEG. It
is not introspection, and a better answer after a reading is not evidence of
any. `--sham` is the control for that: a coin decides per call whether the
numbers belong to the tokens they are printed beside or are shuffled among
them. Which one it was goes to the log only.

    python -m experiments.self_reading --lib BIN_DIR --model bonsai.gguf --out runs/a
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import metrics
import statefile
from models.llamacpp import HOLD, Engine

TOOL = {"type": "function", "function": {
    "name": "read_trajectory",
    "description": (
        "Measure your own hidden states over the most recent tokens you generated in this "
        "reply. For each listed token you get: the entropy of the next-token distribution "
        "after it (nats, high = many continuations open), the block from which the top "
        "readout stops changing (late = the choice formed late), and what the readout said "
        "halfway up. These are readouts of intermediate states by an instrument, not your "
        "beliefs, and they can mislead. Use it when you want to check a step."),
    "parameters": {"type": "object", "properties": {
        "tokens": {"type": "integer",
                   "description": "how many recent tokens to measure, 8 to 64"}},
        "required": []}}}
CALL = re.compile(rb"<tool_call>.*?</tool_call>", re.S)
LISTED = 8
ROOM = 1024     # context kept free, so a reading and what follows it still fit


def report(engine: Engine, n: int, end: int, first: int = 0, rng=None) -> tuple[str, dict]:
    """The tool result for the `n` tokens before `end`, none earlier than
    `first` (this reply's start), and what the log keeps. `rng` shuffles the
    readings among the tokens (the sham arm)."""
    n = min(max(n, 8), 64, end - max(first, len(engine.ids) - HOLD))
    if n < 1:
        return "Nothing to measure: you had written nothing before this call.", {"n": 0}
    # every fourth block and the last: the head product is the cost, and a
    # settling depth does not need better than four blocks
    layers = sorted({*range(4, engine.L + 1, 4), engine.L})
    traj = engine.trajectory(end - n, end, layers, top_k=1)
    top = np.array([[state[0][0] for state in layer] for layer in traj.topk], dtype=object)
    same = np.cumprod((top == top[-1])[::-1], axis=0).sum(0)
    settled = np.array(layers)[len(layers) - same]
    middle = top[len(layers) // 2]
    drift = metrics.layer_cosine_drift(traj.hidden).mean(0)
    order = np.arange(n) if rng is None else rng.permutation(n)
    entropy = traj.entropy[-1]
    listed = np.sort(np.argsort(-entropy[order], kind="stable")[:LISTED])
    lines = [f"The {n} tokens you generated before this call. Median entropy "
             f"{np.median(entropy):.2f} nats, median settling block {int(np.median(settled))} of {engine.L}.",
             f"The {len(listed)} highest-entropy points (text up to the token | entropy | "
             "settled at block | readout halfway | readout at the end):"]
    for t in listed:
        s = order[t]
        context = "".join(traj.tokens[max(0, t - 5):t + 1])
        lines.append(f"...{context} | {entropy[s]:.2f} | {settled[s]} | "
                     f"{middle[s]!r} | {top[-1][s]!r}")
    log = {"n": n, "sham": rng is not None, "entropy": entropy.tolist(),
           "settled": settled.tolist(), "drift": drift.tolist(), "tokens": traj.tokens}
    return "\n".join(lines), log


def before(pieces: list[bytes], offset: int) -> int:
    """How many pieces end at or before `offset` bytes into their text. The
    call is generated too, and a window ending at it measures its brackets."""
    ends = np.cumsum([len(p) for p in pieces])
    return int(np.searchsorted(ends, offset, side="right"))


def requested(call: bytes) -> int:
    """Token count from a call in either the XML or the JSON tool format."""
    found = re.search(rb"tokens\D{1,12}?(\d+)", call)
    return int(found.group(1)) if found else 32


def pick(logits, rng, temperature: float, top_p: float = 0.95, top_k: int = 20) -> int:
    if temperature <= 0:
        return int(np.argmax(logits))
    ids = np.argpartition(logits, -top_k)[-top_k:]  # sorting all 248k costs 20 ms a token
    ids = ids[np.argsort(-logits[ids])]
    p = metrics.softmax(logits[ids] / temperature)
    p = np.where(np.cumsum(p) - p < top_p, p, 0)
    return int(rng.choice(ids, p=p / p.sum()))


class Session:
    def __init__(self, engine: Engine, out: Path, sham: bool = False,
                 temperature: float = 0.7, seed: int = 0, write=sys.stdout.write):
        self.engine, self.out, self.sham, self.write = engine, out, sham, write
        self.temperature, self.rng = temperature, np.random.default_rng(seed)
        self.started = False
        out.mkdir(parents=True, exist_ok=True)

    def _log(self, **row) -> None:
        with open(self.out / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _open(self, question: str) -> str:
        """The turn as text. The template renders the first; later turns are
        appended, so the reasoning already in context stays in context."""
        if self.started:
            return (f"<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n")
        self.started = True
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
        return env.from_string(self.engine.template()).render(
            messages=[{"role": "user", "content": question}], tools=[TOOL],
            add_generation_prompt=True, enable_thinking=True)

    def ask(self, question: str, max_tokens: int = 2000, max_calls: int = 4) -> str:
        e = self.engine
        logits = e.feed(e.tokenize(self._open(question)))
        pieces, seen, calls, first = [], 0, 0, len(e.ids)
        began, spent = time.time(), 0.0
        for _ in range(max_tokens):
            if e.n_ctx - e.used < ROOM:
                self.write("\n[context full]")
                break
            token = pick(logits, self.rng, self.temperature)
            if e.is_end(token):
                text = b"".join(pieces)
                call = CALL.search(text, seen)
                if not call or calls >= max_calls:
                    break
                t0 = time.time()
                sham = self.sham and self.rng.random() < 0.5
                end = first + before(pieces, len(text[:call.start()].rstrip()))
                body, log = report(e, requested(call.group()), end, first,
                                   self.rng if sham else None)
                spent += time.time() - t0
                seen, calls = call.end(), calls + 1
                self._log(event="reading", at=end, shown=body, **log)
                self.write(f"\n\n[reading {calls}]\n{body}\n\n")
                logits = e.feed(e.tokenize(
                    f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{body}\n</tool_response>"
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n"))
                continue
            piece = e.piece(token)
            pieces.append(piece)
            self.write(piece.decode(errors="replace"))
            logits = e.feed([token], keep=True)
        made = len(e.ids) - first
        answer = b"".join(pieces).decode(errors="replace")
        self._log(event="answer", question=question, text=answer, tokens=made, readings=calls,
                  tokens_per_s=round(made / max(time.time() - began - spent, 1e-9), 2),
                  reading_s=round(spent, 1), head_check_nats=e.head_kl, model=e.path.name)
        return answer

    def save(self, last: int = 48) -> Path:
        """The end of the reply, every layer, as a trajectory `mottled project` takes."""
        path = self.out / "reasoning.mtj"
        statefile.save(self.engine.trajectory(max(0, len(self.engine.ids) - last)), str(path))
        return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", required=True, help="directory of the llama.cpp build")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ask", help="one question; without it, chat until an empty line")
    ap.add_argument("--sham", action="store_true", help="shuffle readings on a coin flip")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a Windows console is not UTF-8
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    def write(s):
        sys.stdout.write(s)
        sys.stdout.flush()

    session = Session(Engine(a.lib, a.model, a.ctx, a.gpu_layers, a.v), a.out, a.sham,
                      a.temperature, a.seed, write)
    question = a.ask or input("you> ")
    while question:
        session.ask(question, a.max_tokens)
        question = None if a.ask else input("\n\nyou> ")
    if session.engine.ids:
        print(f"\n\nsaved {session.save()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
