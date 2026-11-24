// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";

async function worker(t, serve) {
  // Exercise the worker's real port and cancellation protocol with a
  // controlled endpoint. Each test gets a fresh negotiated session.
  globalThis.self = {};
  await import("../mcp-worker.js?" + encodeURIComponent(t.name));
  const dispatch = self.onmessage;
  t.after(() => delete globalThis.self);
  t.mock.method(globalThis, "fetch", async (_, { body, headers, signal }) => {
    const request = JSON.parse(body);
    if (request.method === "notifications/initialized") return new Response(null, { status: 202 });
    const result = await serve(request, headers, signal);
    return Response.json({ jsonrpc: "2.0", id: request.id, result }, {
      headers: { "Mcp-Session-Id": "shared" },
    });
  });
  return (name) => {
    const { port1, port2 } = new MessageChannel();
    const reply = new Promise((resolve) => { port1.onmessage = (event) => resolve(event.data); });
    t.after(() => port1.close());
    dispatch({ data: { url: "http://localhost/mcp", legacy: true, name, args: {} }, ports: [port2] });
    return { reply, cancel: () => port1.postMessage(null) };
  };
}
const info = { protocolVersion: "2025-11-25", capabilities: { tools: {} } };
const answer = (text) => ({ content: [{ type: "text", text }] });

test("independent tool posts share a handshake and return in completion order", async (t) => {
  const slow = Promise.withResolvers(), started = Promise.withResolvers();
  const names = [], ids = [];
  let opens = 0;
  const call = await worker(t, async ({ id, method, params }, headers) => {
    if (method === "initialize") {
      ++opens;
      return info;
    }
    assert.equal(method, "tools/call");
    assert.equal(headers["Mcp-Session-Id"], "shared");
    names.push(params.name);
    ids.push(id);
    if (params.name === "slow") {
      started.resolve();
      await slow.promise;
    }
    return answer(params.name);
  });
  const first = call("slow"), second = call("fast");
  await started.promise;
  assert.equal((await second.reply).value.text, "fast");
  assert.equal(opens, 1);
  assert.deepEqual(names, ["slow", "fast"]);
  assert.notEqual(ids[0], ids[1]);
  slow.resolve();
  assert.equal((await first.reply).value.text, "slow");
});

test("stopping the negotiating caller lets its sibling open a fresh session", async (t) => {
  const negotiating = Promise.withResolvers();
  let opens = 0;
  const call = await worker(t, async ({ method, params }, headers, signal) => {
    if (method === "initialize") {
      if (++opens === 1) {
        negotiating.resolve();
        await new Promise((_, reject) =>
          signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
      }
      return info;
    }
    assert.equal(method, "tools/call");
    assert.equal(params.name, "kept");
    assert.equal(headers["Mcp-Session-Id"], "shared");
    return answer("kept");
  });
  const cancelled = call("cancelled"), kept = call("kept");
  await negotiating.promise;
  cancelled.cancel();
  assert.ok((await cancelled.reply).error);
  assert.equal((await kept.reply).value.text, "kept");
  assert.equal(opens, 2);
});
