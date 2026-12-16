// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { events } from "./events.js";
import { requestTimings } from "./timings.js";
import { documentText, imageBytes, imageReference } from "./content.js";

// Endpoint paths are resolved against the server prefix, including Unix relays.
export function endpoint(path) {
  return new URL(".." + path, document.baseURI);
}

export async function checked(response) {
  if (response.ok) return response;
  const body = await response.text();
  let detail = body;
  if (response.headers.get("Content-Type")?.includes("json")) {
    detail = JSON.parse(body).error?.message || body;
  }
  throw Object.assign(new Error(response.status + " " + (detail || response.statusText)), {
    status: response.status,
  });
}

export function post(path, payload, signal, headers = {}) {
  return fetch(endpoint(path), {
    method: "POST",
    cache: "no-store",
    signal,
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(payload),
  }).then(checked);
}

export async function postJSON(path, payload, signal) {
  return (await post(path, payload, signal)).json();
}

// A component can fail independently or explain a terminal model failure.
export function modelErrorMessage({ error, parameters }) {
  const describe = (failure) => failure.message + " (code " + failure.code + ")";
  const messages = error ? [describe(error)] : [];
  for (const [name, component] of Object.entries(parameters ?? {})) {
    if (component.error) messages.push(name + " · " + describe(component.error));
  }
  return messages.join(" · ");
}

// Preserve the deployment's numeric literals and each source's package path.
// Fetch supplies the JSON content type or the multipart boundary from its body.
export function deploymentBody(text, path, files) {
  const document = new Blob([text], { type: "application/json" });
  if (!files.length) return document;
  const body = new FormData();
  body.append("request", document, path);
  for (const [name, file] of files) body.append("file", file, name);
  return body;
}

export async function checkpoint(method, model, name, source) {
  const headers = { "X-Loom-Model": model };
  if (source) headers["X-Loom-Session"] = source;
  const response = await fetch(endpoint("/v1/checkpoints/" + encodeURIComponent(name)), {
    method,
    headers,
  });
  if (method === "DELETE" && response.status === 404) return;
  return (await checked(response)).json();
}

export async function* chatChunks(response) {
  if (!response.headers.get("Content-Type")?.startsWith("text/event-stream")) {
    throw Error("Expected a chat event stream");
  }
  for await (const data of events(response.body)) {
    if (data === "[DONE]") return;
    const chunk = JSON.parse(data);
    if (chunk.error) throw Error(chunk.error.message);
    if (chunk.timings != null) requestTimings(chunk.timings);
    yield chunk;
  }
  throw Error("Missing final chat event");
}

export function appendCalls(calls, updates) {
  for (const update of updates) {
    const index = update.index;
    if (!Number.isSafeInteger(index) || index < 0 || index > calls.length) {
      throw Error("Invalid tool call index");
    }
    const call = (calls[index] ??= {
      id: "",
      type: "function",
      function: { name: "", arguments: "" },
    });
    if (update.id) call.id = update.id;
    if (update.type && update.type !== "function") throw Error("Unsupported tool type");
    call.function.name += update.function?.name || "";
    call.function.arguments += update.function?.arguments || "";
  }
}

export function unfinished(session, receipts) {
  const pending = new Map();
  for (const entry of session.entries) {
    const { message, partial } = entry;
    if (!message || partial) continue;
    if (message.role === "assistant") {
      for (const call of message.tool_calls || []) {
        pending.set(call.id, call);
        // A custom function may have the same name when agent tools are off.
        if (receipts) receipts.set(call.id, entry.settings?.agents && call);
      }
    } else if (message.role === "tool") {
      receipts?.set(entry, receipts.get(message.tool_call_id));
      pending.delete(message.tool_call_id);
    }
  }
  return pending;
}

function textTool(name, description, argument, ...optional) {
  const required = [argument].flat();
  return {
    type: "function",
    function: {
      name,
      description,
      parameters: {
        type: "object",
        properties: Object.fromEntries([...required, ...optional].map((key) => [key, { type: "string" }])),
        required,
        additionalProperties: false,
      },
    },
  };
}
export const agentId = /^[A-Za-z0-9][\w.-]{0,30}$/;
export const waitTool = textTool("wait_for_message", "Wait for any mail or timeout.", []);
export const agentTools = [
  textTool(
    "spawn_agent", "Start a child. Include peer loom:chat/<id> URIs in task. timeout_seconds limits each assignment.",
    "task", "id", "preset", "model", "instructions",
  ),
  textTool("send_message", "Send to a peer and wake it.", ["session", "message"]),
  textTool("read_session", "Read latest, #1 for the start, or Next.", "session"),
  waitTool,
  textTool("interrupt_agent", "Stop your direct child's current assignment.", "session"),
];
for (const tool of [agentTools[0], waitTool])
  tool.function.parameters.properties.timeout_seconds = { type: "integer", minimum: 1, maximum: 2147483 };
agentTools[0].function.parameters.properties.id.pattern = agentId.source;
export const htmlTool = textTool(
  "present_html",
  "Show offline HTML/CSS/JS. Use returned loom:image/… URIs.",
  "html",
);
export const imageTool = textTool(
  "generate_image",
  "Generate an image. Batch independent calls.",
  "prompt",
);
export const codeTool = textTool(
  "run_javascript",
  "Run offline async JS. Use return or console.log. No DOM, network or files.",
  "code",
);
export function summaryPrompt(values) {
  const instructions =
    "Summarize goals, decisions, IDs, source URLs and open work.";
  return values.compactFocus ? instructions + "\nFocus: " + values.compactFocus : instructions;
}
export function compactionTool(values) {
  return textTool(
    "compact_chat",
    "Compact this chat. Call alone. " + summaryPrompt(values),
    "summary",
  );
}

export function offeredTools(values) {
  const tools = [
    ...(values.agents ? agentTools : []),
    values.htmlTool && htmlTool,
    values.codeTool && codeTool,
    values.compactTool && compactionTool(values),
    values.imageModel && imageTool,
  ].filter(Boolean);
  const schemas = values.functions?.trim();
  if (values.mcp?.length || schemas) {
    const extra = schemas ? JSON.parse(schemas) : [];
    if (!Array.isArray(extra)) throw Error("Expected function array");
    const names = new Set(tools.map((tool) => tool.function.name));
    for (const tool of [
      ...(values.mcp || []).map((b) => ({ type: "function", function: b.fn })),
      ...extra,
    ]) {
      const name = tool?.function?.name;
      if (tool?.type !== "function" || typeof name !== "string" || !name.trim())
        throw Error("Expected a named function");
      if (names.has(name)) throw Error("Duplicate function · " + name);
      names.add(name);
      tools.push(tool);
    }
  }
  return tools;
}

export function toolChange(previous, tools) {
  if (!previous) return "";
  const names = (list) => list.map((tool) => tool.function.name);
  const before = names(offeredTools(previous)),
    after = names(tools);
  const added = after.filter((name) => !before.includes(name));
  const removed = before.filter((name) => !after.includes(name));
  if (!added.length && !removed.length) return "";
  return [
    "Tool availability changed.",
    added.length && "Enabled: " + added.join(", ") + ".",
    removed.length && "Disabled: " + removed.join(", ") + ".",
  ]
    .filter(Boolean)
    .join(" ");
}

export function agentArguments(call, tool) {
  const args = JSON.parse(call.function.arguments);
  const { properties, required } = tool.function.parameters;
  if (!args || typeof args !== "object" || Array.isArray(args) ||
      !required.every((key) => typeof args[key] === "string" && args[key].trim()) ||
      !Object.entries(args).every(([key, value]) => Object.hasOwn(properties, key) &&
        (properties[key].type === "integer"
          ? Number.isInteger(value) && value >= properties[key].minimum && value <= properties[key].maximum
          : typeof value === "string")))
    throw Error("Invalid " + call.function.name + " arguments");
  return args;
}

export function toolArgument(call, key) {
  const source = call.function.arguments;
  const args = JSON.parse(source);
  // These tools accept one string. Checking the member count on the wire also
  // catches duplicate keys which JSON.parse collapses into one property.
  const oneStringMember = /^\s*\{\s*"(?:[^"\\]|\\.)*"\s*:\s*"(?:[^"\\]|\\.)*"\s*\}\s*$/s;
  if (!oneStringMember.test(source) || !Object.hasOwn(args, key) || !args[key].trim()) {
    throw Error(call.function.name + " needs one nonempty string: " + key);
  }
  return args[key];
}

export const legacyImageReceipt = (entry) =>
  entry.image && entry.message?.content === "Generated image with " + entry.model + ".";

export const imageEndpoint = "/v1/images/generations";
export async function generateImage(model, prompt, signal, { size, imageLora, imageScale } = {}, seed) {
  const request = { model, prompt, size, seed, response_format: "b64_json" };
  if (imageLora) request.loras = [{ id: imageLora, scale: Number(imageScale ?? 1) }];
  const result = await postJSON(imageEndpoint, request, signal);
  const encoded = result.data?.[0]?.b64_json;
  if (typeof encoded !== "string" || !encoded) throw Error("Missing PNG");
  return { image: new Blob([imageBytes(encoded)], { type: "image/png" }),
    timings: requestTimings(result.timings) };
}

export function fileURL(file, signal) {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const reader = new FileReader();
    const abort = () => reader.abort();
    signal?.addEventListener("abort", abort);
    reader.onloadend = () => {
      signal?.removeEventListener("abort", abort);
      if (reader.result === null) reject(reader.error ?? signal.reason);
      else resolve(reader.result);
    };
    reader.readAsDataURL(file);
  });
}

// Turns inherit immutable transcript prefixes. Equal wire options can point
// straight at their first entry, including across forks and tool continuations.
// Keeping the JSON preserves the exact spelling of a uint64 seed in storage.
export function recordRequest(entries, { messages, ...options }) {
  const encoded = JSON.stringify(options);
  const index = entries.findIndex((entry) => entry.request === encoded);
  return index < 0 ? encoded : index;
}

export async function messages(entries, signal, imageURL = fileURL) {
  // A compacted fork owns the full transcript. Only the newest handoff and
  // its suffix participate in inference, token counts, and request previews.
  const start = Math.max(0, entries.findLastIndex((entry) => entry.compaction) - 1);
  return Promise.all(
    entries.slice(start).map(async (entry, i) => {
      if (!entry.message || entry.partial) return;
      const { message, toolUpdate } = entry;
      if (legacyImageReceipt(entry))
        return { ...message, content: imageReference(start + i + 1) };
      if (!Array.isArray(message.content))
        return toolUpdate
          ? {
              ...message,
              content: message.content ? toolUpdate + "\n\n" + message.content : toolUpdate,
            }
          : message;
      const parts = [];
      const text = (value) => parts.push({ type: "text", text: value });
      if (toolUpdate) text(toolUpdate);
      for (const part of message.content) {
        if (part.type === "image") {
          if (part.name) text(part.name);
          parts.push({ type: "image_url", image_url: { url: await imageURL(part.file, signal) } });
        } else if (part.type === "document") text(documentText(part));
        else text(part.text);
      }
      const content = parts.every((part) => part.type === "text")
        ? parts.map((part) => part.text).join("\n\n")
        : parts;
      return { ...message, content };
    }),
  ).then((items) => items.filter(Boolean));
}
