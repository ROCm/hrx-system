// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";
import { pack, unpack } from "./codec.mjs";

test("reconstruct arbitrary bytes and overlapping matches from sliced input", () => {
  const alphabet = Uint8Array.from({ length: 1024 }, (_, i) => i & 255);
  const words = new TextEncoder().encode('const café = "🌲";\n'.repeat(173));
  for (const source of [new Uint8Array(), Uint8Array.of(255), alphabet, new Uint8Array(8192), words]) {
    const encoded = pack(source);
    const storage = new Uint8Array(encoded.length + 7);
    storage.set(encoded, 3);
    assert.deepEqual(unpack(storage.subarray(3, 3 + encoded.length), source.length), source);
    assert.deepEqual(pack(source), encoded);
  }
});

test("detect incomplete and trailing range bytes", () => {
  const source = new TextEncoder().encode("background-position: center;".repeat(25));
  const encoded = pack(source);
  assert.throws(() => unpack(encoded.subarray(0, -1), source.length));
  assert.throws(() => unpack(Uint8Array.of(...encoded, 0), source.length));
});
