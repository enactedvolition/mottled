"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const models = require("../models.js");
const weights = require("../weights.js");
const gguf = require("../gguf.js");

test("catalog entries have immutable revisions and SHA-256 pins", () => {
  for (const m of models.CATALOG) {
    assert.match(m.url, /\/resolve\/[0-9a-f]{40}\//);
    assert.match(m.sha256, /^[0-9a-f]{64}$/);
    models.checkSize(m.bytes);
  }
});

test("custom model URLs allow HTTPS and loopback development only", () => {
  assert.equal(models.modelURL("a.gguf", "http://localhost:8000/"), "http://localhost:8000/a.gguf");
  assert.equal(models.modelURL("https://example.org/m#x"), "https://example.org/m");
  for (const url of ["http://example.org/", "file:///model", "https://user@example.org/"])
    assert.throws(() => models.modelURL(url), /HTTPS/);
});

test("file and response limits include the boundary and count actual bytes", async () => {
  models.checkSize(models.MAX_BYTES);
  assert.throws(() => models.checkSize(models.MAX_BYTES + 1), /limit/);
  assert.equal((await models.readModel(new Response("abc"), 3)).byteLength, 3);
  await assert.rejects(models.readModel(new Response("abc"), 2), /limit/);
  await assert.rejects(models.readModel(new Response("a", {
    headers: { "content-length": "3" },
  }), 2), /limit/);
});

test("custom fetch sends no credentials, follows no redirects and bypasses caches", async t => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(options.credentials, "omit");
    assert.equal(options.cache, "no-store");
    assert.equal(options.referrerPolicy, "no-referrer");
    assert.equal(options.redirect, "error");
    return new Response("abc");
  });
  assert.equal((await weights.fetchBuffer("https://example.org/custom")).byteLength, 3);
});

test("cached models are verified again and mismatches evicted", async t => {
  const entry = { url: "https://example.org/pinned", bytes: 3,
    sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" };
  models.CATALOG.push(entry);
  const old = Object.getOwnPropertyDescriptor(globalThis, "caches");
  t.after(() => {
    models.CATALOG.pop();
    if (old) Object.defineProperty(globalThis, "caches", old);
    else delete globalThis.caches;
  });
  let stored, deleted = false;
  Object.defineProperty(globalThis, "caches", { configurable: true, value: {
    open: async () => ({
      match: async () => stored,
      put: async (_, response) => { stored = response; },
      delete: async () => { deleted = true; },
    }),
  } });
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response("abc"));
  await models.fetchWeights(entry.url);
  assert.ok(stored);
  await models.fetchWeights(entry.url);
  stored = new Response("abd");
  await assert.rejects(models.fetchWeights(entry.url), /SHA-256/);
  assert.equal(deleted, true);
  assert.equal(fetch.mock.callCount(), 1);
});

test("MWT validates payload and row-scale extents before use", () => {
  const tensor = { shape: [1, 4], dtype: "q8", offset: 0, bytes: 4, scaleOffset: 4, scaleBytes: 4 };
  const json = JSON.stringify({ format: "mwt", version: 1, tensors: { w: tensor } });
  const buf = new ArrayBuffer(8 + json.length + 8);
  const view = new DataView(buf);
  view.setUint32(0, 0x3154574d, true);
  view.setUint32(4, json.length, true);
  new Uint8Array(buf, 8).set(new TextEncoder().encode(json));
  assert.equal(weights.open(buf).get("w").length, 4);
  assert.throws(() => weights.open(buf.slice(0, -1)), /row scales/);
  assert.throws(() => weights.open(buf.slice(0, -5)), /tensor extent/);
});

test("GGUF checks block widths and payload extents before decoding", () => {
  const spec = { dims: [32], type: 8, offset: 0 };
  assert.equal(gguf.dequantize(new ArrayBuffer(34), 0, spec).length, 32);
  assert.throws(() => gguf.dequantize(new ArrayBuffer(33), 0, spec), /extent/);
  assert.throws(() => gguf.dequantize(new ArrayBuffer(34), 0, { ...spec, dims: [31] }), /extent/);
});

test("the picker checks model dimensions before installing a replacement", () => {
  const config = { hiddenSize: 960, numLayers: 32, numHeads: 15,
    numKvHeads: 5, headDim: 64, intermediateSize: 2560, vocabSize: 49152 };
  models.checkConfig(config);
  assert.throws(() => models.checkConfig({ ...config, numLayers: 0 }), /dimension/);
  assert.throws(() => models.checkConfig({ ...config, numKvHeads: 4 }), /attention/);
});
