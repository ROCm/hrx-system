// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { fileURL, offeredTools } from "./wire.js";
import { requestTimings } from "./timings.js";
import { imageBytes, imageTypes, mailEnvelope, mailPart } from "./content.js";
import { downloadLink } from "./view.js";
import { emptySession } from "./storage.js";
import { importSettings } from "./settings.js";

function requireField(condition, name) {
  if (!condition) throw new Error("Invalid conversation export · " + name);
}
const string = (value) => typeof value === "string";
const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const integer = Number.isSafeInteger;
function copyFields(target, source, keys, valid, nullable = false) {
  for (const key of keys.split(" ")) {
    if (source[key] === undefined || (nullable && source[key] === null)) continue;
    requireField(valid(source[key]), key);
    target[key] = source[key];
  }
}
function importedSizes(sizes, entries) {
  requireField(object(sizes), "preview sizes");
  for (const [key, size] of Object.entries(sizes)) {
    const address = /^(0|[1-9]\d*)\/(original\/)?(0|[1-9]\d*)$/.exec(key);
    requireField(
      address &&
        integer(+address[3]) &&
        +address[1] < entries.length &&
        (!address[2] || entries[address[1]].against),
      "preview position",
    );
    requireField(
      object(size) &&
        Object.keys(size).length &&
        Object.entries(size).every(
          ([axis, value]) =>
            (axis === "width" || axis === "height") && integer(value) && value > 0,
        ),
      "preview dimensions",
    );
  }
  return sizes;
}
function importedFile(record) {
  const { name, type, data } = record ?? {};
  requireField(imageTypes.includes(type) && string(data), "image");
  const prefix = "data:" + type + ";base64,";
  requireField(data.startsWith(prefix), "embedded image data");
  const bytes = imageBytes(data.slice(prefix.length));
  return name === undefined ? new Blob([bytes], { type }) : new File([bytes], name, { type });
}
function importedMessage(message) {
  requireField(
    ["user", "assistant", "tool"].includes(message?.role),
    "message role",
  );
  const { role, content, tool_calls } = message;
  const result = { role, content };
  if (Array.isArray(content) && role === "user") {
    const mail = content.some((part) => part?.mail !== undefined);
    result.content = content.map((part) => {
      if (!mail && part?.type === "image") {
        const { name } = part;
        requireField(
          name === undefined || (string(name) && /^\[Image [1-9]\d*\]$/.test(name)),
          "image reference",
        );
        return { type: "image", name, file: importedFile(part.file) };
      }
      requireField(object(part) && string(part.text), "message part");
      if (!mail && part.type === "document" && string(part.name))
        return { type: "document", name: part.name, text: part.text };
      requireField(
        part.type === "text" && (!mail || (part.mail === true && mailEnvelope.test(part.text))),
        "message part type",
      );
      return mail ? mailPart(part.text) : { type: "text", text: part.text };
    });
  } else requireField(string(content), "message content");
  if (role === "tool") {
    requireField(string(message.tool_call_id) && message.tool_call_id, "tool result ID");
    result.tool_call_id = message.tool_call_id;
  }
  copyFields(result, message, "reasoning_content", string);
  if (tool_calls !== undefined) {
    requireField(role === "assistant" && Array.isArray(tool_calls), "tool calls");
    result.tool_calls = tool_calls.map((call) => {
      const { id, type, function: fn } = call ?? {};
      requireField(
        type === "function" && string(id) && id && string(fn?.name) && fn.name && string(fn.arguments),
        "tool call",
      );
      return { id, type, function: { name: fn.name, arguments: fn.arguments } };
    });
  }
  return result;
}
function importedStats(stats) {
  requireField(
    object(stats) && Array.isArray(stats.arrivals) && stats.arrivals.every(Number.isFinite),
    "stream timings",
  );
  copyFields(stats, stats, "firstText firstDelta elapsed frames", Number.isFinite);
  requestTimings(stats.timings);
  if (stats.samples !== undefined) {
    const points = stats.samples;
    requireField(
      Array.isArray(points) &&
        points.length > 0 &&
        points.length <= 65 &&
        points.every(
          (p, i) =>
            Array.isArray(p) &&
            (p.length === 2 || p.length === 3) &&
            p.every((v) => integer(v) && v >= 0) &&
            (!i ||
              (p.length === points.at(-1)?.length &&
                p[0] > points[i - 1][0] &&
                p[1] >= points[i - 1][1] &&
                (p[2] ?? 0) >= (points[i - 1][2] ?? 0))),
        ),
      "token samples",
    );
  }
  if (stats.usage != null) {
    const usage = stats.usage,
      cached = usage.prompt_tokens_details?.cached_tokens;
    requireField(
      integer(usage.prompt_tokens) &&
        integer(usage.completion_tokens) &&
        (cached == null || integer(cached)),
      "token usage",
    );
  }
  copyFields(stats, stats, "model finish", string);
  return stats;
}
export async function conversationImport(file, project) {
  const data = JSON.parse(await file.text());
  requireField(
    data?.format === "loom.conversation.v1" && object(data.session) && Array.isArray(data.entries),
    "format",
  );
  const { title, model, settings } = data.session;
  requireField(string(title) && (model === undefined || string(model)), "session header");
  // The imported transcript is complete. Native session IDs, checkpoints,
  // parent references and revision counters belong to the source browser.
  const session = emptySession(project, importSettings(settings));
  Object.assign(session, { title, named: true, model, importedCount: data.entries.length });
  const pending = new Set();
  for (const input of data.entries) {
    requireField(object(input), "entry");
    const entry = {};
    if (input.message) entry.message = importedMessage(input.message);
    else {
      requireField(["user", "assistant"].includes(input.role), "entry role");
      entry.role = input.role;
    }
    if (input.compaction !== undefined) {
      const prompt = session.entries.at(-1);
      requireField(
        input.compaction === true &&
          entry.message?.role === "assistant" &&
          entry.message.content.trim() &&
          !entry.message.tool_calls &&
          !input.partial &&
          !pending.size &&
          prompt?.message?.role === "user" &&
          !prompt.partial,
        "compaction boundary",
      );
      entry.compaction = true;
    }
    copyFields(entry, input, "model imagePrompt imageModel html text problem draft", string, true);
    copyFields(entry, input, "request", (value) => entry.message?.role === "assistant" &&
      (string(value) || (integer(value) && string(session.entries[value]?.request))));
    if (input.toolUpdate !== undefined) {
      requireField(
        entry.message?.role === "user" && string(input.toolUpdate) && input.toolUpdate,
        "tool update",
      );
      entry.toolUpdate = input.toolUpdate;
    }
    copyFields(entry, input, "partial offeredHTML failed verbatim automatic", (v) => typeof v === "boolean");
    if (input.settings !== undefined) {
      entry.settings = importSettings(input.settings);
      if (entry.message?.role === "assistant") offeredTools(entry.settings);
    }
    for (const [key, role] of [["waitedAt", "tool"], ["wokeAt", "user"]])
      copyFields(entry, input, key, (value) => integer(value) && value >= 0 && entry.message?.role === role);
    if (input.image !== undefined) entry.image = importedFile(input.image);
    if (input.images !== undefined) {
      requireField(Array.isArray(input.images), "received images");
      entry.images = input.images.map(importedFile);
    }
    if (input.stats !== undefined) entry.stats = importedStats(input.stats);
    if (input.against !== undefined) {
      const source = input.against;
      requireField(
        source?.message?.role === "assistant" &&
          string(source.model) &&
          entry.message?.role === "assistant",
        "comparison",
      );
      entry.against = { message: importedMessage(source.message), model: source.model };
      if (source.stats !== undefined) entry.against.stats = importedStats(source.stats);
      if (string(source.problem)) entry.against.problem = source.problem;
    }
    if (!entry.partial && entry.message) {
      for (const call of entry.message.tool_calls || []) {
        requireField(!pending.has(call.id), "duplicate pending tool ID");
        pending.add(call.id);
      }
      if (entry.message.role === "tool")
        requireField(pending.delete(entry.message.tool_call_id), "unmatched tool result");
    }
    session.entries.push(entry);
  }
  if (data.session.previewSizes !== undefined)
    session.previewSizes = importedSizes(data.session.previewSizes, session.entries);
  return session;
}

async function embeddedFile(file, signal) {
  return { name: file.name, type: file.type, data: await fileURL(file, signal) };
}

function portableSettings(values, history) {
  if (!values?.mcp) return values;
  const { mcp, ...settings } = values;
  if (history) settings.functions = JSON.stringify(offeredTools({ mcp, functions: settings.functions }));
  return settings;
}

async function exportedEntry(entry, signal) {
  const { mail, ...result } = entry;
  if (entry.settings) result.settings = portableSettings(entry.settings, true);
  if (entry.image) result.image = await embeddedFile(entry.image, signal);
  if (entry.images) result.images = await Promise.all(entry.images.map((image) => embeddedFile(image, signal)));
  if (Array.isArray(entry.message?.content)) {
    const content = await Promise.all(entry.message.content.map(async part =>
      part.type === "image" ? { ...part, file: await embeddedFile(part.file, signal) } : part));
    result.message = { ...entry.message, content };
  }
  return result;
}

export async function conversationDownload(session, signal) {
  const { id, title, model, settings, parent, previewSizes } = session;
  const parts = [
    '{"format":"loom.conversation.v1","session":',
    JSON.stringify(
      {
        id,
        title,
        model,
        settings: portableSettings(settings, false),
        parent,
        previewSizes,
      },
      null,
      2,
    ),
    ',"entries":[',
  ];
  // Keep base64 strings for only one entry at a time. The final Blob can
  // reference already encoded parts without stringifying the whole transcript.
  for (const [index, entry] of session.entries.entries()) {
    signal.throwIfAborted();
    const record = await exportedEntry(entry, signal);
    parts.push(new Blob([index ? ",\n" : "\n", JSON.stringify(record)]));
  }
  signal.throwIfAborted();
  parts.push("\n]}\n");
  return downloadLink(
    "Download JSON",
    "loom-conversation-" + id + ".json",
    new Blob(parts, { type: "application/json" }),
  );
}
