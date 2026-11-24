// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";
import { acceptMail, address, agentPending, agentReply, agentSessions, readPage } from "../agents.js";
import { emptySession } from "../storage.js";

function workspace() {
  const rows = new Map(), wakes = [];
  const presets = [{
    name: "Reviewer", model: "review", settings: {
      system: "Check the evidence.", imageModel: "other", codeTool: true,
      mcp: [{ server: "search", name: "lookup", auto: true }],
    },
  }];
  function open() {
    return agentSessions({
      load: async (id) => structuredClone(rows.get(id)),
      save: async (session) => rows.set(session.id, structuredClone(session)),
      kick: (session) => wakes.push(session.id),
      model: (id) => id,
      presets: () => presets,
    });
  }
  const root = emptySession("local", {
    agents: true, autoTools: false, imageModel: "paint",
    mcp: [{ server: "search", name: "lookup", auto: false }],
  });
  root.model = "chat";
  rows.set(root.id, structuredClone(root));
  return { open, root, rows, wakes };
}

test("siblings share addresses, stay in their family, and inherit the caller's grants", async () => {
  const { open, root, rows } = workspace(), agents = open();
  const spawn = (task, key, extra) => agents.invoke(root, "spawn_agent", { task, ...extra }, key);
  const [plain, preset] = await Promise.all([
    spawn("Find sources", "1.0"), spawn("Review", "1.1", { preset: "Reviewer", instructions: "Check units." }),
  ]);
  assert.notEqual(plain, preset);
  const scout = await agents.get(plain.slice(10)), reviewer = await agents.get(preset.slice(10));
  assert.equal(scout.model, root.model);
  assert.equal(reviewer.model, "review");
  assert.equal(reviewer.settings.system, "Check the evidence.\n\nCheck units.");
  assert.equal(reviewer.settings.autoTools, false);
  assert.equal(reviewer.settings.mcp[0].auto, false);
  assert.equal(reviewer.settings.codeTool, undefined);
  assert.equal(reviewer.settings.imageModel, undefined);
  assert.equal(await agents.invoke(scout, "send_message", {session: reviewer.id, message: "Spruce"}, "2.0"), "Delivered");
  assert.equal(reviewer.inbox.at(-1).text, "From " + plain + "\nSpruce");
  const stranger = emptySession(root.project, { agents: true });
  rows.set(stranger.id, stranger);
  await assert.rejects(agents.invoke(scout, "read_session", {session: address(stranger)}), /outside/);
  await assert.rejects(agents.invoke(scout, "send_message", {session: preset + "#1", message: "Hi"}, "3.0"), /cursor/);
});

test("a reopened sender can finish an interrupted report exactly once", async () => {
  const { root, open, rows } = workspace(), agents = open();
  const args = { task: "Scout" };
  const uri = await agents.invoke(root, "spawn_agent", args, "1.0");
  const child = await agents.get(uri.slice(10));
  acceptMail(child);
  child.entries.push({ role: "assistant", problem: "Stopped" });
  rows.set(child.id, structuredClone(child));
  const beforeReceipt = structuredClone(child);
  await agents.finish(child, agentReply(child));
  assert.equal(!!agentPending(child), false);
  assert.match(root.inbox[0].text, /Stopped\nloom:chat\/.+#2$/);
  acceptMail(root);
  rows.set(root.id, structuredClone(root));
  rows.set(child.id, beforeReceipt);
  const reopened = open(), recovered = await reopened.get(child.id);
  await reopened.finish(recovered, agentReply(recovered));
  assert.equal(rows.get(root.id).inbox.length, 0);
  assert.equal(rows.get(root.id).entries.length, 1);
  assert.equal(await reopened.invoke(await reopened.get(root.id), "spawn_agent", args, "1.0"), uri);
  assert.equal(rows.get(child.id).inbox.length, 0);
});

test("a deleted parent leaves a completed child available to the user", async () => {
  const { root, open, rows } = workspace(), agents = open();
  const uri = await agents.invoke(root, "spawn_agent", { task: "Check" }, "1.0");
  rows.delete(root.id);
  const recovered = open(), child = await recovered.get(uri.slice(10));
  acceptMail(child);
  child.entries.push({message: {role: "assistant", content: "Ready"}});
  await recovered.finish(child, agentReply(child));
  assert.equal(child.entries.at(-2).message.content, "Ready");
  assert.equal(child.entries.at(-1).problem, "Parent chat deleted");
  assert.equal(!!agentPending(child), false);
});

test("transcript cursors preserve Unicode, tool text, and the following entry", () => {
  const chat = emptySession("local");
  const text = "x".repeat(2042) + "🫐" + "z".repeat(505);
  chat.entries.push({message: {role: "tool", content: text}}, {role: "assistant", problem: "Stopped"});
  const first = readPage(chat), cursor = address(chat) + "#1.2047";
  assert.equal(first, "tool\n" + "x".repeat(2042) + "\nNext " + cursor);
  assert.equal(readPage(chat, 1, 2047), "🫐" + "z".repeat(505) + "\nNext " + address(chat) + "#2");
  assert.equal(readPage(chat, 2), "assistant\nStopped");
  assert.throws(() => readPage(chat, 3), /No entry/);
  assert.throws(() => readPage(chat, 2, 90), /Offset/);
});
