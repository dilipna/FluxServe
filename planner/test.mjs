import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { plan, presets, parseCSV, encode, decode } from "./site/capacity.mjs";

test("score and controls have unique IDs", () => {
  const html = readFileSync(
    new URL("./site/index.html", import.meta.url),
    "utf8",
  );
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map((m) => m[1]);
  ids.push("count", "input", "output", "slots", "cache");
  assert.equal(ids.length, new Set(ids).size);
  assert(ids.includes("total"));
});
test("presets and share links", () => {
  for (const [key, fit, min, reason] of [
    ["chat", 6, 96, "cache"],
    ["docs", 4, 240, "cache"],
    ["burst", 8, 48, "slots"],
  ]) {
    const p = plan(decode(encode(presets[key])));
    assert.deepEqual([p.fit, p.minCache, p.cause], [fit, min, reason]);
    assert.equal(
      plan({ ...presets[key], cache: p.targetCache, slots: p.targetSlots })
        .waiting,
      0,
    );
  }
});
test("queue order blocks a smaller request", () => {
  const rows = parseCSV(
    "input_tokens,max_new_tokens\r\n16,1\r\n2048,512\r\n1,1",
  );
  const p = plan({ cache: 30, slots: 3, rows });
  assert.deepEqual(
    p.requests.map((r) => r.admitted),
    [true, false, false],
  );
  assert.equal(p.used, 1);
});
test("reject malformed or out-of-bounds data", () => {
  for (const csv of [
    "",
    "hello,32",
    "2,3,4",
    "1.5,1",
    "1,0",
    "2049,2",
    "1,513",
    "1,1\n".repeat(17),
  ]) {
    assert.throws(() => parseCSV(csv));
  }
  for (const hash of [
    "",
    "v1-30-1-mix-2",
    "v1-29-1-mix-1-3",
    "v1-480-17-same-2-3-1",
    "v1-30-1-mix-1-3;echo",
  ]) {
    assert.throws(() => decode(hash));
  }
});
