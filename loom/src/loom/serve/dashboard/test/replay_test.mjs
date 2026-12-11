// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { recordRequest } from "../wire.js";

const script = fileURLToPath(new URL("../replay.mjs", import.meta.url));
const exec = promisify(execFile);
async function fixture(t, entries) {
  const dir = await mkdtemp(join(tmpdir(), "loom-replay-"));
  t.after(() => rm(dir, { recursive: true }));
  const file = join(dir, "chat.json");
  await writeFile(file, JSON.stringify({ format: "loom.conversation.v1", session: {}, entries }));
  return (...args) => exec(process.execPath, [script, file, ...args]).then(({ stdout }) => stdout);
}
const user = (content) => ({ message: { role: "user", content } });
const model = "fixture-chat";
const reply = (content, extra = {}) => ({ model, message: { role: "assistant", content }, ...extra });

test("replay encodes the selected turn for native HTTP and the workload runner", async (t) => {
  const schema = { name: "spawn_agent", parameters: { properties: { preset: { enum: ["Scout"] } } } };
  const options = { model, stream: true, stream_options: { include_usage: true }, tools: [{ type: "function", function: schema }] };
  const call = { id: "task-1", type: "function", function: { name: "spawn_agent", arguments: "{}" } };
  const file = { type: "image/png", data: "data:image/png;base64,AQID" };
  const entries = [
    user("History before compaction"), user("Summarize"), reply("Handoff", { compaction: true }),
    reply("Discarded partial", { partial: true }),
    { ...user([{ type: "image", name: "[Image 1]", file }, { type: "document", name: "a.txt", text: "Å" }]),
      toolUpdate: "Tools changed" },
  ];
  const settings = { system: "Read the image." };
  const first = reply("", { settings, request: recordRequest(entries, { messages: [], ...options }) });
  first.message.tool_calls = [call];
  entries.push(first, { message: { role: "tool", tool_call_id: call.id, content: "loom:chat/child" } });
  const second = reply("", { settings, partial: true, request: recordRequest(entries, { ...options, messages: [] }) });
  assert.equal(second.request, entries.indexOf(first));
  entries.push(second, user("Later"));
  const run = await fixture(t, entries);
  const expected = {
    messages: [
      { role: "system", content: settings.system }, entries[1].message, entries[2].message,
      { role: "user", content: [
        { type: "text", text: "Tools changed" }, { type: "text", text: "[Image 1]" },
        { type: "image_url", image_url: { url: file.data } }, { type: "text", text: "[File: a.txt]\nÅ" },
      ] }, first.message, entries[6].message,
    ], ...options,
  };
  assert.equal((await run()).trimEnd(), JSON.stringify(expected));
  assert.deepEqual(JSON.parse(await run("--turn", "3")).messages, expected.messages.slice(0, -2));
  assert.deepEqual(JSON.parse(await run("--workload")),
    { id: "turn-4", at_ms: 0, path: "/v1/chat/completions", body: expected });
});

test("keeps uint64 seeds exact and requires recovered options for uncaptured turns", async (t) => {
  const options = '{"model":"fixture-chat","seed":18446744073709551615}';
  const entries = [user("First"), reply("Old"), user("Next"), reply("", { request: options })];
  const run = await fixture(t, entries);
  assert.match(await run(), /"seed":18446744073709551615\}/);
  await assert.rejects(run("--workload"), /needs streamed chat with usage/);
  await assert.rejects(run("--turn", "1"), /No captured request/);
  const dir = await mkdtemp(join(tmpdir(), "loom-options-"));
  t.after(() => rm(dir, { recursive: true }));
  const file = join(dir, "options.json");
  await writeFile(file, options);
  assert.equal(await run("--turn", "1", "--options", file),
    '{"messages":[{"role":"user","content":"First"}],"model":"fixture-chat","seed":18446744073709551615}\n');
  await writeFile(file, '{\n"model":"fixture-chat",\n"stream":true,\n"stream_options":{"include_usage":true}\n}');
  const record = await run("--turn", "1", "--options", file, "--workload");
  assert.equal(record.trimEnd().split("\n").length, 1);
  assert.equal(JSON.parse(record).body.stream, true);
  await assert.rejects(run("--turn", "3"), /Choose an assistant turn/);
  const forward = await fixture(t, [user("First"), reply("", { request: 3 }), ...entries]);
  await assert.rejects(forward("--turn", "1"), /No captured request/);
});
