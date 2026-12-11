// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";
import { acceptMail, address, agentControls, agentEventLabel, agentPending, agentReceipt, agentReply, agentSessions, readPage, receiveImages, resumeWait, settleInterruption, waitEnds } from "../agents.js";
import { mailEnvelope, referencedImage, restoreMail } from "../content.js";
import { emptySession } from "../storage.js";
import { messages } from "../wire.js";

function workspace() {
  const rows = new Map(), wakes = [];
  const presets = [{
    name: "Reviewer", model: "review", settings: {
      system: "Check the evidence.", imageModel: "other", codeTool: true,
      mcp: [{ server: "search", name: "lookup", auto: true }],
    },
  }];
  function open(interrupt) {
    return agentSessions({
      load: async (id) => structuredClone(rows.get(id)),
      save: async (session) => rows.set(session.id, structuredClone(session)),
      kick: (session) => wakes.push(session.id), interrupt,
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

test("a parked batch resumes once with a model-visible reason or its actual mail", async () => {
  const { root, wakes } = workspace();
  const controls = agentControls({ save: async () => {}, kick: (session) => wakes.push(session.id) });
  const calls = ["a", "b"].map((id) => ({ id, type: "function", function: { name: "wait_for_message", arguments: "{}" } }));
  root.entries.push({ message: { role: "assistant", tool_calls: calls } });
  root.working = false;
  for (const { id } of calls) {
    await controls.cancelWait(root, "Too early");
    root.entries.push({ waitedAt: 10, message: { role: "tool", tool_call_id: id, content: "Waiting for a message" } });
  }
  assert.deepEqual(wakes, []);
  root.inbox = [{ id: "peer/2", text: "From loom:chat/peer\n\nReady" }];
  await controls.cancelWait(root, "Lost race");
  assert.deepEqual(wakes, []);
  const parked = structuredClone(root);
  acceptMail(parked);
  assert.match((await messages(parked.entries)).at(-1).content, /Ready/);
  root.inbox = [];
  await Promise.all([1, 2].map(() => controls.cancelWait(root, "Interrupted by user")));
  assert.deepEqual(wakes, [root.id]);
  const history = await messages(root.entries);
  assert.deepEqual(history.map((row) => row.role), ["assistant", "tool", "tool", "user"]);
  assert.deepEqual(history.at(-1), { role: "user", content: "Interrupted by user" });
  assert([...waitEnds(root).values()].every((end) => end === root.entries.at(-1).wokeAt));
});

test("only the spawner interrupts a child, sealing its outstanding tools and reporting the stop", async () => {
  const { root, open, wakes } = workspace(), running = new AbortController();
  const controls = agentControls({ controller: () => running, save: async () => {}, kick: (chat) => wakes.push(chat.id) });
  const agents = open(controls.interrupt);
  await agents.invoke(root, "spawn_agent", { task: "Study", id: "scout", timeout_seconds: 90 }, "1.0");
  const scout = await agents.get(root.id + ".scout");
  assert(scout.deadline > Date.now());
  await agents.invoke(scout, "spawn_agent", { task: "Check", id: "leaf" }, "1.0");
  const leaf = await agents.get(root.id + ".leaf");
  const stop = (from, session) => agents.invoke(from, "interrupt_agent", { session }, "2.0");
  await assert.rejects(stop(root, "leaf"), /Only the spawner/);
  await assert.rejects(stop(leaf, "scout"), /Only the spawner/);
  await assert.rejects(stop(root, "scout#2"), /without a cursor/);
  const calls = ["done", "outstanding"].map((id) => ({ id, type: "function", function: { name: "run_javascript", arguments: "{}" } }));
  scout.entries.push({ message: { role: "assistant", tool_calls: calls } },
    { message: { role: "tool", tool_call_id: "done", content: "Kept" } });
  assert.equal(await stop(root, "scout"), "Interrupt requested");
  assert.equal(running.signal.reason, "Interrupted by " + address(root));
  const resumed = structuredClone(scout);
  settleInterruption(resumed);
  assert.deepEqual((await messages(resumed.entries)).slice(-2).map((m) => [m.tool_call_id, m.content]),
    [["done", "Kept"], ["outstanding", running.signal.reason]]);
  await agents.finish(resumed, agentReply(resumed));
  assert.equal(root.inbox.length, 1);
  assert(root.inbox[0].text.includes(running.signal.reason));
  assert.equal(resumed.deadline, undefined);
  const reopened = open(controls.interrupt);
  const restoredRoot = await reopened.get(root.id);
  await reopened.invoke(restoredRoot, "send_message", { session: "scout", message: "Another task" }, "3.0");
  const reused = await reopened.get(resumed.id);
  acceptMail(reused);
  await reopened.invoke(restoredRoot, "interrupt_agent", { session: "scout" }, "2.0");
  assert.equal(reused.interruptedTurn, 2);
  assert.equal(reused.interruption, undefined);
});

test("restored deadlines wake a wait or end its assignment, whichever expires first", async (t) => {
  t.mock.timers.enable({ apis: ["Date", "setTimeout"], now: 5000 });
  const { root } = workspace(), wakes = [];
  const controls = agentControls({ controller: () => undefined, save: async () => {}, kick: (s) => wakes.push(s.id), error: assert.fail });
  root.working = false;
  root.waitUntil = 6000;
  root.deadline = 8000;
  controls.watch(root);
  t.mock.timers.tick(1000);
  await Promise.resolve();
  assert.deepEqual(wakes, [root.id]);
  assert.equal(root.entries.at(-1).message.content, "Wait timed out");
  assert.equal(root.waitUntil, undefined);
  const reopened = structuredClone(root);
  reopened.working = false;
  reopened.waitUntil = 10000;
  controls.watch(reopened);
  t.mock.timers.tick(2000);
  await Promise.resolve();
  assert.equal(reopened.interruption, "Assignment timed out");
  settleInterruption(reopened);
  assert.equal(agentReply(reopened).problem, "Assignment timed out");
  controls.close();
});

test("siblings share addresses, stay in their family, and inherit the caller's grants", async () => {
  const { open, root, rows } = workspace(), agents = open();
  const spawn = (task, key, extra) => agents.invoke(root, "spawn_agent", { task, ...extra }, key);
  const [plain, preset] = await Promise.all([
    spawn("Find sources", "1.0"), spawn("Review", "1.1", { preset: "Reviewer", instructions: "Check units." }),
  ]);
  assert.notEqual(plain, preset);
  const scout = await agents.get(plain.slice(10)), reviewer = await agents.get(preset.slice(10));
  const [task] = await messages(scout.entries);
  assert.equal(task.content, `Assigned by ${address(root)} to ${plain}. Message existing peers by name. Each final answer returns here.\n\nFind sources`);
  assert.equal(agentEventLabel(scout.entries[0]), root.id + " · Find sources");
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

test("reusing a nested agent reports each final to its actual spawner exactly once", async () => {
  const { root, open, rows } = workspace(), agents = open();
  await agents.invoke(root, "spawn_agent", { id: "researcher", task: "Study" }, "1.0");
  const researcher = await agents.get(root.id + ".researcher");
  const helper = (await agents.invoke(researcher, "spawn_agent", { task: "Review" }, "2.0")).slice(10);
  const reply = async (agent, session, text) => {
    session.entries.push({ message: { role: "assistant", content: text } });
    await agent.finish(session, agentReply(session));
  };
  const child = await agents.get(helper);
  await reply(agents, child, "First result");
  researcher.working = false;
  acceptMail(researcher);
  await reply(agents, researcher, "First report");
  await agents.invoke(root, "send_message", { session: "researcher", message: "Study again" }, "3.0");
  acceptMail(researcher);
  rows.set(researcher.id, structuredClone(researcher));
  await agents.invoke(researcher, "send_message", { session: helper, message: "Review again" }, "4.0");
  const reopened = open(), stored = await reopened.get(helper);
  acceptMail(stored);
  await reply(reopened, stored, "Second result");
  const parent = await reopened.get(researcher.id);
  assert.deepEqual(parent.inbox.map((m) => m.text.split("\n")[1]), ["Second result"]);
  await reopened.finish(stored, stored.entries.at(-1));
  assert.equal(parent.inbox.length, 1);
  parent.working = false;
  acceptMail(parent);
  await reply(reopened, parent, "Second report");
  assert.deepEqual(rows.get(root.id).inbox.map((m) => m.text.split("\n")[1]), ["First report", "Second report"]);
});

test("a batch can address both named peers before their spawns return", async () => {
  const { root, rows, open } = workspace(), agents = open();
  const [scout, review, delivered, first] = await Promise.all([
    agents.invoke(root, "spawn_agent", { id: "scout", task: "Contact loom:chat/Review.v2" }, "1.0"),
    agents.invoke(root, "spawn_agent", { id: "Review.v2", task: "Read scout#1" }, "1.1"),
    agents.invoke(root, "send_message", { session: "Review.v2", message: "Check units" }, "1.2"),
    agents.invoke(root, "read_session", { session: "loom:chat/scout#1" }),
  ]);
  assert.equal(scout, "loom:chat/scout");
  assert.equal(review, "loom:chat/Review.v2");
  assert.equal(delivered, "Delivered");
  assert.equal(rows.get(root.id + ".scout").task, "Contact loom:chat/Review.v2");
  assert.equal(first, "user\nAssigned by " + address(root) + " to " + scout +
    ". Message existing peers by name. Each final answer returns here.\n\nContact loom:chat/Review.v2");
  const reviewer = await agents.get(root.id + ".Review.v2");
  assert.equal(reviewer.title, "Review.v2");
  assert.equal(reviewer.inbox[0].text, "From " + address(root) + "\nCheck units");
  assert.equal(await agents.invoke(reviewer, "read_session", { session: "scout" }), first);
  assert.equal(rows.size, 3);
  assert.equal(root.children, undefined);
});

test("a name belongs to one spawn call across peers, reloads, and concurrent claims", async () => {
  const { root, rows, open } = workspace(), agents = open();
  const spawn = (client, source, task, key) =>
    client.invoke(source, "spawn_agent", { id: "scout", task }, key);
  const [winner, loser] = await Promise.allSettled([
    spawn(agents, root, "First task", "1.0"), spawn(agents, root, "Second task", "1.1"),
  ]);
  assert.equal(winner.value, "loom:chat/scout");
  assert.match(loser.reason.message, /ID in use: scout/);
  const child = rows.get(root.id + ".scout");
  assert.match(readPage(child), /First task$/);
  const reopened = open();
  assert.equal(await spawn(reopened, await reopened.get(root.id), "First task", "1.0"), winner.value);
  await assert.rejects(spawn(reopened, child, "Nested claimant", "1.0"), /ID in use/);
  assert.deepEqual(rows.get(child.id).inbox, []);
  assert.equal(rows.get(child.id).entries.length, 1);
  const other = emptySession(root.project, root.settings);
  assert.equal(await spawn(agents, other, "Other family", "1.0"), winner.value);
  assert.match(await agents.invoke(other, "read_session", { session: "scout" }), /Other family$/);
  assert.equal(rows.get(child.id).family, root.id);
});

test("a bare peer address follows its latest entry while explicit cursors remain stable", async () => {
  const { root, open } = workspace(), agents = open();
  const uri = await agents.invoke(root, "spawn_agent", { id: "scout", task: "Find the owls" }, "1.0");
  const child = await agents.get(root.id + ".scout");
  const read = (address) => agents.invoke(root, "read_session", { session: address });
  assert.match(await read(uri), /Find the owls$/);
  const answer = { message: { role: "assistant", content: "Two owls" } };
  child.entries.push(answer);
  await agents.finish(child, answer);
  assert.equal(await read(uri), "assistant\nTwo owls");
  assert.match(await read(uri + "#1"), /Find the owls\nNext loom:chat\/scout#2$/);
  assert.equal(await read(uri + "#2"), await read("scout"));
});

test("compact events preserve mixed answers, external tools, and authored text", () => {
  const read = { function: { name: "read_session", arguments: '{"session":"loom:chat/scout#2"}' } };
  const wait = { function: { name: "wait_for_message", arguments: "{}" } };
  const entry = { settings: { agents: true }, message: { content: "", tool_calls: [read, wait] } };
  assert.equal(agentEventLabel(entry), "read scout#2 · wait");
  assert.equal(agentEventLabel({ ...entry, settings: {} }), undefined);
  assert.equal(agentEventLabel({ ...entry, problem: "Stopped" }), undefined);
  assert.equal(agentEventLabel(entry, [read, { function: { name: "lookup" } }]), undefined);
  entry.message.content = "Here is what I found.";
  assert.equal(agentEventLabel(entry), undefined);
  const receipt = (content, failed = false) => agentReceipt({ failed, message: { content } }, read);
  assert.deepEqual(receipt("No entry 2", true),
    { label: "Failed · read scout#2 · No entry 2", body: "No entry 2" });
  assert.deepEqual(receipt("tool\nWaiting for a message"),
    { label: "↳ read scout#2 · Waiting for a message", body: "" });
  assert.equal(receipt("assistant\nTwo owls\nDetails").body, "Two owls\nDetails");
  assert.equal(receipt("tool\nWaiting for a message\nNext loom:chat/scout#3").body,
    "Waiting for a message\nNext loom:chat/scout#3");
  const text = "From loom:chat/scout\nFound two owls.";
  assert.equal(agentEventLabel({ message: { content: text } }), undefined);
  assert.equal(agentEventLabel({ message: { content: [{ text, mail: true }] } }), "scout · Found two owls.");
});

test("a shared input keeps each sender and its complete authored text", async () => {
  const { root, open } = workspace(), agents = open();
  for (const id of ["Scout.v2", "reviewer"])
    await agents.invoke(root, "spawn_agent", { id, task: "Report" }, id);
  const bodies = ["First paragraph.\n\nFrom loom:chat/reviewer\nA quotation.", "Second report."];
  for (const [i, id] of ["Scout.v2", "reviewer"].entries()) {
    const sender = await agents.get(root.id + "." + id);
    await agents.invoke(sender, "send_message", { session: address(root), message: bodies[i] }, "2.0");
  }
  const envelopes = root.inbox.map((mail) => mail.text);
  acceptMail(root);
  const [input] = root.entries;
  assert.deepEqual(input.message.content.map((part) => {
    assert.equal(part.mail, true);
    return mailEnvelope.exec(part.text).slice(1);
  }), [["Scout.v2", bodies[0]], ["reviewer", bodies[1]]]);
  assert.deepEqual(await messages(root.entries), [{ role: "user", content: envelopes.join("\n\n") }]);
});

test("old local receipts distinguish agent mail from human text with the same header", async () => {
  const ids = ["a".repeat(32), "b".repeat(32)];
  const envelopes = ids.map((id) => "From loom:chat/" + id + "\nA report.");
  const input = (content) => ({ message: { role: "user", content } });
  const old = (parts, content) => ({ ...input(content), mail: parts.map((id) => id + "/report") });
  const original = envelopes.join("\n\n");
  const batch = restoreMail(old(ids, original));
  assert.deepEqual(batch.message.content.map((part) => part.text), envelopes);
  assert.deepEqual(await messages([batch]), [input(original).message]);
  assert.equal(restoreMail(input(original)).message.content, original);
  const quote = envelopes[0] + "\n\n" + envelopes[1];
  assert.equal(restoreMail(old([ids[0]], quote)).message.content[0].text, quote);
  const ambiguous = quote + "\n\n" + envelopes[1];
  assert.equal(restoreMail(old(ids, ambiguous)).message.content, ambiguous);
});

test("named IDs fit the native handle, and a failed spawn leaves the name available", async () => {
  const { open, root, rows } = workspace(), agents = open();
  const spawn = (id, extra) => agents.invoke(root, "spawn_agent", { id, task: "Inspect", ...extra }, "1.0");
  for (const id of ["", ".", "..", "-scout", "a/b", "a#1", "two words", "a%2Fb", "é", "a".repeat(32)])
    await assert.rejects(spawn(id), /Invalid agent ID/);
  const id = "A.1_-" + "z".repeat(26);
  const [invalid, valid] = await Promise.allSettled([spawn(id, { preset: "Missing" }), spawn(id)]);
  assert.match(invalid.reason.message, /Unknown preset/);
  assert.equal(valid.value, "loom:chat/" + id);
  assert.equal(rows.get(root.id + "." + id).id.length, 64);
  assert.equal(rows.size, 2);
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

test("parked waits end at one accepted input and retain both endpoints across history", () => {
  const { root } = workspace();
  const waits = [1, 2].map((waitedAt) => ({ waitedAt, message: { role: "tool" } }));
  root.entries.push(...waits);
  root.working = false;
  assert.deepEqual([...waitEnds(root).values()], [null, null]);
  assert.deepEqual([...waitEnds({ entries: waits }).values()], [undefined, undefined]);
  root.inbox = [{ id: "peer/1", text: "From loom:chat/peer\nReady" }];
  acceptMail(root);
  const end = root.entries.at(-1).wokeAt;
  assert(Number.isSafeInteger(end));
  assert.deepEqual([...waitEnds(structuredClone(root)).values()], [end, end]);
  const human = { message: { role: "user", content: "Resume" } };
  root.working = false;
  resumeWait(root, human);
  assert(Number.isSafeInteger(human.wokeAt));
  assert.equal(root.working, true);
});

test("concurrent mail, read, and forwarded images use each recipient's own ordinals", async () => {
  const { root, open } = workspace(), agents = open();
  const children = await Promise.all(["ink", "paint"].map(async (id) => {
    await agents.invoke(root, "spawn_agent", { id, task: "Illustrate" }, id);
    const child = await agents.get(root.id + "." + id);
    child.entries.push({ image: new Blob([id], { type: "image/png" }),
      message: { role: "tool", content: "loom:image/2" } });
    return child;
  }));
  const send = (sender, session, message) => agents.invoke(sender, "send_message", { session, message }, "handoff");
  await Promise.all(children.map((c) => send(c, address(root), "loom:image/2 twice: loom:image/2.")));
  root.entries.push({ image: new Blob(["parent"]) });
  acceptMail(root);
  const input = root.entries.at(-1), [request] = await messages([input]);
  assert.equal(input.images.length, 2);
  for (const [i, part] of input.message.content.entries()) {
    const sender = mailEnvelope.exec(part.text)[1], uri = "loom:image/2." + (i + 1);
    assert(part.text.endsWith(uri + " twice: " + uri + "."));
    assert.equal(await referencedImage(root.entries, uri).text(), sender);
  }
  assert(!request.content.includes("data:"));
  const read = await agents.invoke(children[0], "read_session", { session: address(root) + "#2" });
  const receipt = {};
  const readText = receiveImages(read, receipt, children[0].entries.push(receipt));
  assert.match(readText, /loom:image\/3\.2/);
  await send(root, address(children[1]), "loom:image/2.1, loom:image/999.");
  children[1].working = false;
  acceptMail(children[1]);
  const forwarded = children[1].entries.at(-1);
  assert.match(forwarded.message.content[0].text, /loom:image\/3\.1, \[Missing image at loom:chat\/.+#999\]/);
  assert.equal(await forwarded.images[0].text(), await input.images[0].text());
});

test("a transcript cursor cannot turn a clipped image URI into a shorter ordinal", () => {
  const chat = emptySession("local");
  chat.entries.push({ role: "assistant", text: "x".repeat(2029) + " loom:image/1234.78." });
  const first = readPage(chat);
  assert(!first.includes("loom:image"));
  const offset = Number(first.match(/#1\.(\d+)$/)[1]);
  assert.equal(readPage(chat, 1, offset), "loom:image/1234.78.");
});

test("reading a generated image recovers its URI from direct and older tool entries", async () => {
  const { root, open } = workspace(), agents = open();
  await agents.invoke(root, "spawn_agent", { id: "painter", task: "Paint" }, "start");
  const child = await agents.get(root.id + ".painter");
  const image = new Blob(["swatch"], { type: "image/png" });
  child.entries.push({ role: "assistant", imagePrompt: "red", image }, {
    message: { role: "tool", content: "Generated image with paint." }, model: "paint", image,
  });
  for (const position of [2, 3]) {
    const packet = await agents.invoke(root, "read_session", { session: "painter#" + position });
    const receipt = {};
    assert.match(receiveImages(packet, receipt, 1), /loom:image\/1\.1/);
    assert.equal(await receipt.images[0].text(), "swatch");
  }
});
