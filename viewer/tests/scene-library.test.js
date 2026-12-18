"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync, readdirSync } = require("node:fs");
const { join } = require("node:path");
const MTJ = require("../mtj.js");
const viewer = join(__dirname, "..");

test("the MTJ library lists every bundled scene once and each one opens", () => {
  const html = readFileSync(join(viewer, "index.html"), "utf8");
  const picker = html.match(/<select id="sceneLibrary"[^>]*>([\s\S]*?)<\/select>/)[1];
  const values = [...picker.matchAll(/<option value="([^"]+)"/g)].map(m => m[1]);
  const bundled = readdirSync(join(viewer, "samples"), { recursive: true })
    .filter(path => path.endsWith(".mtj")).map(path => "samples/" + path.replaceAll("\\", "/"));
  assert.deepEqual(values.toSorted(), bundled.toSorted());
  for (const path of values) {
    const bytes = Uint8Array.from(readFileSync(join(viewer, path)));
    assert.ok(MTJ.loadScene(bytes.buffer).runs.length, path);
  }
});
