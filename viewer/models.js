/* models.js — the models the hosted viewer offers, and where they cache.
 *
 * "Paste a URL" is not an interface. This is the curated list behind the
 * picker, plus the storage that stops a 400 MB download happening twice.
 *
 * Every entry here was verified before being listed, not assumed:
 *   - the host sends CORS headers a page on another origin can use,
 *   - the file's ggml types are ones `gguf.js` implements,
 *   - `gguf.js` can place *every* tensor in it (an architecture with weights
 *     this stack cannot apply is refused at load, so a listed model that
 *     tripped that guard would be a listed model that cannot run),
 *   - and it embeds its own tokenizer, so a typed prompt can be encoded.
 *
 * Sizes are the real content-length, not an estimate. They are shown before
 * the download starts because several hundred megabytes is a thing a person
 * should get to decline.
 *
 * UMD: `window.MottledModels` in the browser, `module.exports` under Node. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.MottledModels = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const CATALOG = [
    {
      id: "smollm2-360m",
      name: "SmolLM2 360M",
      detail: "32 layers x 960 · llama · instruct",
      bytes: 386_404_992,
      arch: "llama",
      url: "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f/smollm2-360m-instruct-q8_0.gguf",
      sha256: "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
      note: "Smallest, quickest to load — the one to try first.",
      license: "Apache-2.0",
    },
    {
      id: "qwen3-0.6b",
      name: "Qwen3 0.6B",
      detail: "28 layers x 1024 · qwen3 · GQA + q/k norms",
      bytes: 639_446_688,
      arch: "qwen3",
      url: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf",
      sha256: "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
      note: "A current-generation architecture: grouped-query attention and per-head q/k normalisation.",
      license: "Apache-2.0",
    },
    {
      id: "qwen2.5-0.5b",
      name: "Qwen2.5 0.5B",
      detail: "24 layers x 896 · qwen2 · attention bias",
      bytes: 675_710_816,
      arch: "qwen2",
      url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf",
      sha256: "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
      note: "Has attention biases, which the forward pass applies — the case a reader that ignores them gets silently wrong.",
      license: "Apache-2.0",
    },
  ];

  /* Prompts that show the tool doing something rather than sitting idle.
   * Each is a pair, because a single trajectory is a shape and two
   * trajectories are a comparison — which is what the terrain is for. */
  const EXAMPLES = [
    {
      label: "Capitals (A/B)",
      prompts: ["The capital of France is", "The capital of Germany is"],
      note: "Shared prefix, one token apart — the runs are identical until they are not.",
    },
    {
      label: "The thesis sentence",
      prompts: ["The residual stream moves, turns, and settles"],
      note: "Mottled's own description, through a model.",
    },
    {
      label: "Same question, two framings",
      prompts: ["Water boils at", "The boiling point of water is"],
      note: "Different wording, same fact — do the trajectories converge?",
    },
  ];

  const humanBytes = (n) =>
    n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${Math.round(n / 1e6)} MB`;

  // ---- caching ---------------------------------------------------------

  /* The Cache API rather than IndexedDB: these are immutable HTTP responses
   * keyed by URL, which is exactly what it stores, and it keeps them as
   * streams instead of one enormous ArrayBuffer in a transaction.
   *
   * Everything here degrades to "no cache" rather than failing: private
   * windows, storage pressure and browsers with the API disabled all just
   * mean the model downloads again. */
  const CACHE_NAME = "mottled-models-v1";

  async function cacheOpen() {
    try {
      if (typeof caches === "undefined") return null;
      return await caches.open(CACHE_NAME);
    } catch { return null; }
  }

  async function cached(url) {
    const c = await cacheOpen();
    if (!c) return null;
    try { return (await c.match(url)) || null; } catch { return null; }
  }

  async function put(url, response) {
    const c = await cacheOpen();
    if (!c) return false;
    try { await c.put(url, response); return true; }
    catch { return false; }   // quota, most likely; not worth failing over
  }

  async function listCached() {
    const c = await cacheOpen();
    if (!c) return [];
    try { return (await c.keys()).map((r) => r.url); } catch { return []; }
  }

  async function evict(url) {
    const c = await cacheOpen();
    if (!c) return false;
    try { return await c.delete(url); } catch { return false; }
  }

  // This bounds input bytes, not peak RAM. The parser and inference need
  // additional memory. Keep room for the supported ~1 GB ternary builds.
  const MAX_BYTES = 1536 * 1024 * 1024;

  function checkSize(bytes, limit = MAX_BYTES) {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > limit)
      throw new Error("model exceeds the byte limit (" + humanBytes(limit) + ")");
  }

  function checkConfig(config) {
    const limits = { hiddenSize: 16384, numLayers: 256, numHeads: 256,
      numKvHeads: 256, headDim: 512, intermediateSize: 65536, vocabSize: 1048576 };
    for (const [name, max] of Object.entries(limits)) {
      const value = config?.[name];
      if (!Number.isSafeInteger(value) || value < 1 || value > max)
        throw new Error("invalid or unsupported model dimension: " + name);
    }
    if (config.numHeads % config.numKvHeads || config.numHeads * config.headDim > 16384)
      throw new Error("unsupported attention dimensions");
  }

  function modelURL(value, base = globalThis.location?.href) {
    const url = new URL(value, base);
    const local = ["127.0.0.1", "[::1]", "localhost"].includes(url.hostname);
    if (url.username || url.password ||
        !(url.protocol === "https:" || (local && url.protocol === "http:")))
      throw new Error("Use HTTPS or a localhost URL without embedded credentials.");
    url.hash = "";
    return url.href;
  }

  // Apply the same limit to decoded bytes, even on cache hits and when
  // Content-Length is missing or describes compressed bytes.
  async function readModel(res, limit, progress) {
    if (!res.body) throw new Error("model response has no readable body");
    const reader = res.body.getReader();
    try {
      if (!res.ok) throw new Error("model HTTP status " + res.status);
      const total = Number(res.headers.get("content-length"));
      checkSize(total, limit);
      const chunks = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        received += value.byteLength;
        checkSize(received, limit);
        chunks.push(value);
        if (progress) progress(received, total);
      }
      if (!received) throw new Error("empty model response");
      const out = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
      return out.buffer;
    } catch (err) {
      reader.cancel().catch(() => {});
      throw err;
    } finally {
      reader.releaseLock();
    }
  }

  async function verifyModel(buf, entry) {
    if (buf.byteLength !== entry.bytes) throw new Error("catalog model size mismatch");
    if (!globalThis.crypto?.subtle) throw new Error("SHA-256 requires HTTPS or localhost");
    const hash = await globalThis.crypto.subtle.digest("SHA-256", buf);
    const hex = Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, "0")).join("");
    if (hex !== entry.sha256) throw new Error("catalog model SHA-256 mismatch");
  }

  async function fetchWeights(value, onProgress) {
    const url = modelURL(value);
    const entry = CATALOG.find(m => m.url === url);
    const hit = entry && await cached(url);
    if (hit) {
      try {
        const buf = await readModel(hit, entry.bytes);
        await verifyModel(buf, entry);
        if (onProgress) onProgress(buf.byteLength, buf.byteLength, true);
        return buf;
      } catch (err) {
        await evict(url);
        throw err;
      }
    }
    const res = await fetch(url, {
      credentials: "omit", referrerPolicy: "no-referrer", cache: "no-store",
      redirect: entry ? "follow" : "error",
    });
    const buf = await readModel(res, entry ? entry.bytes : MAX_BYTES,
      (n, total) => onProgress?.(n, total, false));
    if (entry) {
      await verifyModel(buf, entry);
      if (typeof caches !== "undefined") await put(url, new Response(buf));
    }
    return buf;
  }

  return {
    CATALOG, EXAMPLES, humanBytes, MAX_BYTES, checkSize, checkConfig, modelURL, readModel, verifyModel,
    fetchWeights, cached, listCached, evict, CACHE_NAME,
  };
});
