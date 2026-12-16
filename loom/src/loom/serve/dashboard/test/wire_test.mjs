// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";
import { transcribe } from "../audio.js";
import { attachment, editable, isUserTurn, namePastedImages } from "../content.js";
import { events } from "../events.js";
import { timingLabel, timingRows } from "../timings.js";
import { agentArguments, appendCalls, chatChunks, deploymentBody, generateImage, messages, modelErrorMessage, offeredTools, toolArgument, toolChange } from "../wire.js";

test("management shows independent component and model failures", () => {
  const component = { error: { code: 11, message: "short read" } };
  assert.equal(modelErrorMessage({}), "");
  assert.equal(modelErrorMessage({ parameters: { primary: {}, image: component } }),
    "image · short read (code 11)");
  assert.equal(modelErrorMessage({
    error: { code: 11, message: "model execution failed" },
    parameters: { primary: component },
  }), "model execution failed (code 11) · primary · short read (code 11)");
});

async function collect(stream) {
  const items = [];
  for await (const item of stream) items.push(item);
  return items;
}

test("registration preserves the authored deployment, package paths, and source bytes", async () => {
  const text = '{"limit":9007199254740993}\n';
  const path = "model/deploy.json";
  const request = (body) => new Request("http://localhost/v1/models/register", { method: "POST", body });
  const json = request(deploymentBody(text, path, []));
  assert.equal(json.headers.get("Content-Type"), "application/json");
  assert.equal(await json.text(), text);

  const bytes = Uint8Array.of(0, 128, 255);
  const files = [["model/run.loombc", new Blob([bytes])], ["shared/defs.loom", new Blob(["// shared"])]];
  const parts = deploymentBody(text, path, files);
  assert.match(request(parts).headers.get("Content-Type"), /^multipart\/form-data; boundary=/);
  assert.equal(parts.get("request").name, path);
  assert.equal(await parts.get("request").text(), text);
  const [program, source] = parts.getAll("file");
  assert.equal(program.name, files[0][0]);
  assert.deepEqual(new Uint8Array(await program.arrayBuffer()), bytes);
  assert.equal(source.name, files[1][0]);
  assert.equal(await source.text(), "// shared");
});

test("waiting for mail is an opt-in agent call with an empty arguments object", () => {
  const name = "wait_for_message";
  assert.equal(offeredTools({}).some((tool) => tool.function.name === name), false);
  const wait = offeredTools({ agents: true }).find((tool) => tool.function.name === name);
  const parse = (args) => agentArguments({ function: { name, arguments: JSON.stringify(args) } }, wait);
  assert.deepEqual(parse({}), {});
  assert.deepEqual(parse({ timeout_seconds: 42 }), { timeout_seconds: 42 });
  for (const invalid of [null, true, 1, "", [], { session: "scout" },
    ...[0, 1.5, "60", -1, 2147484, null].map((timeout_seconds) => ({ timeout_seconds }))])
    assert.throws(() => parse(invalid), /Invalid wait_for_message arguments/);
});

test("SSE preserves split Unicode, CRLF, and multiline fields", async () => {
  const bytes = new TextEncoder().encode(": idle\r\ndata: café\r\ndata: 水\r\n\r\ndata\n\ndata: incomplete");
  const stream = new ReadableStream({
    start(controller) {
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  });
  assert.deepEqual(await collect(events(stream)), ["café\n水", ""]);
});

test("bare CR, split CRLF, and adjacent events keep their line boundaries", async () => {
  const chunks = ["data: first\r", "\n\r", "data: second\n\ndata: third\r\r", "data: partial"];
  const body = ReadableStream.from(chunks.map((chunk) => new TextEncoder().encode(chunk)));
  assert.deepEqual(await collect(events(body)), ["first", "second", "third"]);
});

test("a terminal chat event cancels the still-open response body", async () => {
  const cancelled = Promise.withResolvers();
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode("data: [DONE]\n\n"));
    },
    cancel: cancelled.resolve,
  });
  const response = new Response(body, { headers: { "Content-Type": "text/event-stream" } });
  assert.deepEqual(await collect(chatChunks(response)), []);
  await cancelled.promise;
});

test("a chat stream requires its terminal event even after a valid delta", async () => {
  const response = (text) => new Response(text, { headers: { "Content-Type": "text/event-stream" } });
  const text = 'data: {"choices":[]}\n\n';
  assert.deepEqual(await collect(chatChunks(response(text + "data: [DONE]\n\n"))), [{ choices: [] }]);
  await assert.rejects(collect(chatChunks(response(text))), /final chat event/);
});

test("the usage-only event preserves measured decode and optional speculation", async () => {
  const timings = { queue_ms: 0, prompt_n: 4, prompt_ms: 2, prompt_per_second: 2000,
    predicted_n: 8, predicted_ms: 100, predicted_per_second: 50, draft_n: 6, draft_n_accepted: 0 };
  const receipt = { choices: [], usage: { completion_tokens: 8 }, timings };
  const response = new Response("data: " + JSON.stringify(receipt) + "\n\ndata: [DONE]\n\n",
    { headers: { "Content-Type": "text/event-stream" } });
  const [chunk] = await collect(chatChunks(response));
  assert.deepEqual(chunk, receipt);
  assert.equal(timingLabel(chunk.timings), "50.0 tok/s decode");
  assert.deepEqual(timingRows(chunk.timings), [
    ["Server queue", "0 ms"], ["Prefill", "2 ms · 2000.0 tok/s"], ["Decode", "100 ms · 50.0 tok/s"],
    ["Draft accepted", "0 / 6 · 0%"],
  ]);
  assert.equal(timingLabel({ predicted_ms: 0, predicted_per_second: 0 }), "No decode interval");
  assert.deepEqual(timingRows({ predicted_ms: 0, predicted_per_second: 0 }), [["Decode", "0 ms"]]);
});

test("fragmented tool arguments are complete before the call runs", () => {
  const calls = [];
  appendCalls(calls, [{ index: 0, id: "call-1", function: { name: "present_", arguments: '{"html":' } }]);
  appendCalls(calls, [{ index: 0, function: { name: "html", arguments: '"<p>hi</p>"}' } }]);
  assert.equal(calls[0].function.name, "present_html");
  assert.equal(toolArgument(calls[0], "html"), "<p>hi</p>");
  assert.throws(() => appendCalls(calls, [{ index: 2 }]), /tool call index/);
  calls[0].function.arguments = '{"html":"one","html":"two"}';
  assert.throws(() => toolArgument(calls[0], "html"), /one nonempty string/);
});

test("history sends completed messages and carries tool availability on the next input", async () => {
  const update = toolChange({ htmlTool: true }, offeredTools({ codeTool: true }));
  assert.match(update, /Enabled: run_javascript/);
  assert.match(update, /Disabled: present_html/);
  const text = { role: "user", content: [{ type: "document", name: "main.c", text: "int main();" }] };
  const history = await messages([
    { message: { role: "assistant", content: "incomplete" }, partial: true },
    { message: text, toolUpdate: update },
  ]);
  assert.deepEqual(history, [{ role: "user", content: update + "\n\n[File: main.c]\nint main();" }]);
});

test("a restored turn extends tool results in their original completion order", async () => {
  const calls = [];
  appendCalls(calls, ["slow", "fast"].map((id, index) => ({
    index, id, function: { name: "generate_image", arguments: JSON.stringify({ prompt: id }) },
  })));
  const reply = { role: "assistant", content: "", tool_calls: calls };
  const results = ["fast", "slow"].map((id) => ({ role: "tool", tool_call_id: id, content: id }));
  const next = { role: "user", content: "Continue" };
  const history = [reply, ...results, next];
  assert.deepEqual(await messages(structuredClone(history.map((message) => ({ message })))), history);
});

test("a compacted history starts with the latest summary and its prompt", async () => {
  const entry = (role, content) => ({ message: { role, content } });
  const first = entry("user", "Look up the specification");
  const original = entry("tool", "Full search output");
  original.message.tool_call_id = "search";
  const call = entry("assistant", "");
  call.message.tool_calls = [
    { type: "function", id: "search", function: { name: "search", arguments: "{}" } },
  ];
  const prompt = entry("user", "Summarize");
  const summary = { ...entry("assistant", "First handoff"), compaction: true };
  const latest = { ...entry("assistant", "Second handoff"), compaction: true };
  const follow = entry("user", "Continue");
  const entries = [first, call, original, prompt, summary, follow, prompt, latest, follow];
  assert.deepEqual(
    await messages(entries.slice(0, 4)),
    [first, call, original, prompt].map((e) => e.message),
  );
  assert.deepEqual(
    await messages(entries.slice(0, 6)),
    [prompt, summary, follow].map((e) => e.message),
  );
  assert.deepEqual(
    await messages(entries),
    [prompt, latest, follow].map((e) => e.message),
  );
  assert.equal(original.message.content, "Full search output");
});

test("undo finds an authored input across tool results, summary prompts, and continuations", async () => {
  const user = (content) => ({ message: { role: "user", content } });
  const summary = { compaction: true, message: { role: "assistant", content: "Handoff" } };
  const handoff = user("Summarize the conversation");
  const automatic = { ...user("Continue."), automatic: true };
  const call = { id: "lookup", type: "function", function: { name: "search", arguments: "{}" } };
  const entries = [
    user("Search for this"),
    { message: { role: "assistant", content: "", tool_calls: [call] } },
    { message: { role: "tool", tool_call_id: "lookup", content: "Search result" } },
    { ...user(""), toolUpdate: "Tool availability changed" },
    handoff,
    summary,
    automatic,
  ];
  assert.equal(entries.findLastIndex(isUserTurn), 0);
  assert.deepEqual(await messages(entries), [handoff.message, summary.message, automatic.message]);
  const typed = user("Continue.");
  entries.push(typed, { message: { role: "assistant", content: "Partial" }, partial: true });
  assert.equal(entries.findLast(isUserTurn), typed);
  assert.equal([handoff, summary, automatic].findLastIndex(isUserTurn), -1);
});

test("editing restores the composer text and attachments for chat and media inputs", () => {
  const document = { type: "document", name: "input.txt", text: "Contents" };
  const entry = { message: { role: "user", content: [{ type: "text", text: "<task>" }, document] } };
  const settings = { template: "<{{input}}>" };
  assert.deepEqual(editable(entry, settings), { text: "task", files: [document] });
  assert.deepEqual(editable({ ...entry, draft: "  task\n" }, settings), {
    text: "  task\n", files: [document],
  });
  const fileOnly = { message: { role: "user", content: [document] } };
  assert.equal([fileOnly].findLastIndex(isUserTurn), 0);
  assert.deepEqual(editable(fileOnly, {}), { text: "", files: [document] });
  const media = { role: "user", text: "<task>" };
  assert.equal([media].findLastIndex(isUserTurn), 0);
  assert.deepEqual(editable(media, settings), { text: "<task>", files: [] });
});

test("the opt-in compaction tool carries the requested summary focus", () => {
  assert.deepEqual(offeredTools({}), []);
  const tools = offeredTools({ compactTool: true, compactFocus: "Keep source IDs" });
  assert.equal(tools.length, 1);
  assert.equal(tools[0].function.name, "compact_chat");
  assert.match(tools[0].function.description, /Keep source IDs/);
  assert.match(toolChange({}, tools), /Enabled: compact_chat/);
  const call = { function: { name: "compact_chat", arguments: '{"summary":"Keep source S-23"}' } };
  assert.equal(toolArgument(call, "summary"), "Keep source S-23");
});

test("pasted images keep distinct prompt references across removal and edit", async () => {
  const png = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNQj5sGAAHLARxqpKn0AAAAAElFTkSuQmCC",
    "base64",
  );
  const file = new File([png], "image.png", { type: "image/png" });
  await assert.rejects(attachment(file, false), /image input/);
  const batch = () => Promise.all([attachment(file, true), attachment(file, true)]);
  const first = await batch();
  assert.equal(namePastedImages(first, []), "[Image 1] [Image 2]");
  const more = await batch();
  assert.equal(namePastedImages(more, [first[1]]), "[Image 1] [Image 3]");
  const files = [first[1], ...more];
  const text = "Compare [Image 3] and [Image 2]";
  const message = { role: "user", content: [{ type: "text", text }, ...files] };
  assert.deepEqual(editable({ message }, {}), { text, files });
  assert.ok(files.every((part) => part.file === file));
});

test("generated image receipts address the same saved entry across compaction", async () => {
  const image = {
    model: "paint", image: new Blob(), message: {
      role: "tool", tool_call_id: "sun", content: "Generated image with paint.",
    },
  };
  const user = { message: { role: "user", content: "gallery" } };
  const entries = [user, image, user, { message: { role: "assistant", content: "summary" }, compaction: true }, image];
  assert.equal((await messages(entries.slice(0, 2)))[1].content, "loom:image/2");
  assert.equal((await messages(entries)).at(-1).content, "loom:image/5");
  assert.equal(image.message.content, "Generated image with paint.");
});

test("image requests preserve adapter strength and use only the image caller's seed", async (t) => {
  const requests = [];
  globalThis.document = { baseURI: "http://localhost/dashboard/" };
  t.after(() => delete globalThis.document);
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url.pathname, "/v1/images/generations");
    requests.push(JSON.parse(options.body));
    return Response.json({ data: [{ b64_json: "AAAA" }],
      timings: requests.length === 1 ? { image_ready_ms: 17, service_ms: 19 } : undefined });
  });
  const settings = { imageLora: "style", imageScale: "0", size: "384x384", seed: "9007199254740993" };
  const { image, timings } = await generateImage("paint", "snow", undefined, settings, settings.seed);
  assert.deepEqual(new Uint8Array(await image.arrayBuffer()), new Uint8Array(3));
  assert.equal(timingLabel(timings), "17 ms to image");
  await generateImage("paint", "snow", undefined, { ...settings, imageScale: "0.7" });
  assert.equal((await generateImage("paint", "snow")).timings, undefined);
  const base = { model: "paint", prompt: "snow", response_format: "b64_json" };
  assert.deepEqual(requests, [
    { ...base, size: settings.size, loras: [{ id: "style", scale: 0 }], seed: settings.seed },
    { ...base, size: settings.size, loras: [{ id: "style", scale: 0.7 }] },
    base,
  ]);
});

test("dictation keeps recognition measurements separate from the transcript", async (t) => {
  globalThis.document = { baseURI: "http://localhost/dashboard/" };
  t.after(() => delete globalThis.document);
  const timings = { first_transcript_ms: 4, service_ms: 50, service_realtime_factor: 0.05 };
  t.mock.method(globalThis, "fetch", async (url, { body }) => {
    assert.equal(url.pathname, "/v1/audio/transcriptions");
    assert.equal(body.get("model"), "ears");
    return Response.json({ text: "hello", timings });
  });
  const { text, stats } = await transcribe("ears", new Blob(["pcm"]));
  assert.equal(text, "hello");
  assert.deepEqual(stats.timings, timings);
  assert.equal(timingLabel(stats.timings), "0.05 RTF");
});
