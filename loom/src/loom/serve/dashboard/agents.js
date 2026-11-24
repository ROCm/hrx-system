// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { entryText } from "./content.js";
import { emptySession } from "./storage.js";

export const address = (session) => "loom:chat/" + session.id;
const family = (session) => session.family || session.id;

// Transcript cursors use a one-based entry and a UTF-16 offset. Image
// attachments are represented by name, so a read never expands their bytes.
export function readPage(session, entry = 1, offset = 0) {
  const row = session.entries[entry - 1];
  if (!row) throw Error("No entry " + entry);
  const message = row.message;
  const text = [message?.role || row.role, row.problem, entryText(row) || row.html, message?.reasoning_content,
    message?.tool_calls && JSON.stringify(message.tool_calls)].filter(Boolean).join("\n");
  if (offset >= text.length) throw Error("Offset outside entry");
  let end = Math.min(offset + 2048, text.length);
  if (text.codePointAt(end - 1) > 0xffff) --end;
  const part = text.slice(offset, end);
  const next = offset + part.length < text.length
    ? entry + "." + (offset + part.length)
    : entry < session.entries.length ? entry + 1 : 0;
  return part + (next ? "\nNext " + address(session) + "#" + next : "");
}

export const agentPending = (session) => session.working || session.inbox?.length;
export function agentReply(session) {
  const last = session.entries.at(-1);
  return session.working && (last?.problem ||
    (last?.message?.role === "assistant" && !last.message.tool_calls)) && last;
}

// Accept the batch into one input. saveSession commits its IDs and the drained
// inbox in the same revision before the model can execute a tool.
export function acceptMail(session) {
  if (session.working) return;
  const mail = session.inbox.splice(0);
  session.entries.push({
    message: { role: "user", content: mail.map((m) => m.text).join("\n\n") },
    mail: mail.map((m) => m.id),
  });
  session.working = true;
}

// A delivery remains in the header until the receiving session commits the
// corresponding input. The running tab owns its peers; another tab retains
// the workspace's ordinary revision check before it can submit any tools.
export function agentSessions({ load, save, kick, presets, model }) {
  const live = new Map();
  function remember(session) {
    live.set(session.id, session);
    return session;
  }
  async function get(id) {
    const stored = live.has(id) ? undefined : await load(id);
    return live.get(id) || stored;
  }
  async function deliver(target, sender, text, key) {
    // The recipient can finish a delivery before the sender saves its receipt.
    // The same key follows that envelope from its inbox into the accepted input.
    target = live.get(target.id) || remember(target);
    const id = sender.id + "/" + key;
    const inbox = target.inbox ??= [];
    if (target.entries.some((row) => row.mail?.includes(id))) return;
    if (!inbox.some((mail) => mail.id === id)) inbox.push({ id, text: "From " + address(sender) + "\n" + text });
    await save(target);
    kick(target);
  }
  async function invoke(source, name, args, key) {
    remember(source);
    if (name === "spawn_agent") {
      // Journal the child address before it can act. Retrying this tool call
      // recovers the same child even if its first turn has already finished.
      const children = source.children ??= {};
      if (children[key]) {
        const child = await get(children[key]);
        if (child) {
          await deliver(child, source, args.task, key);
          return address(child);
        }
      }
      const choices = await presets(source);
      const preset = args.preset && choices.find((p) => p.name === args.preset);
      if (args.preset && !preset) throw Error("Unknown preset: " + args.preset);
      const settings = { ...(preset?.settings || source.settings), agents: true };
      if (args.instructions) settings.system = [settings.system, args.instructions].filter(Boolean).join("\n\n");
      // A task or preset cannot grant additional executable tools to a child.
      for (const key of ["codeTool", "htmlTool", "imageModel"])
        if (!source.settings[key] || (key === "imageModel" && settings[key] !== source.settings[key]))
          delete settings[key];
      if (source.settings.autoTools === false) settings.autoTools = false;
      settings.mcp = settings.mcp?.flatMap((binding) => {
        const grant = source.settings.mcp?.find((b) => b.server === binding.server && b.name === binding.name);
        return grant ? [{ ...grant, auto: binding.auto && grant.auto }] : [];
      });
      delete settings.compactTool;
      delete settings.compactAt;
      const child = emptySession(source.project, settings);
      child.model = model(args.model || preset?.model || source.model);
      child.id = children[key] ??= child.id;
      await save(source);
      child.family = family(source);
      child.reportTo = source.id;
      child.named = true;
      child.title = args.task.slice(0, 64);
      remember(child);
      await deliver(child, source, args.task, key);
      return address(child);
    }
    const match = /^(?:loom:chat\/)?([0-9a-f]{32})(?:#([1-9]\d*)(?:\.(\d+))?)?$/.exec(args.session);
    if (!match) throw Error("Invalid session address");
    const target = await get(match[1]);
    if (!target || target.project !== source.project || family(target) !== family(source))
      throw Error("Session outside this family");
    if (name === "read_session") return readPage(target, +match[2] || 1, +match[3] || 0);
    if (match[2]) throw Error("Send without a cursor");
    if (target.id === source.id) throw Error("Cannot message self");
    if (!target.settings.agents) throw Error("Agent messages disabled");
    await deliver(target, source, args.message, key);
    return "Delivered";
  }

  async function finish(session, reply) {
    if (session.reportTo) {
      const summary = (reply.problem || entryText(reply)).slice(0, 480);
      const parent = await get(session.reportTo);
      if (parent) await deliver(parent, session, summary + "\n" + address(session) + "#" + session.entries.length, "report");
      else session.entries.push({ role: "assistant", problem: "Parent chat deleted" });
      delete session.reportTo;
    }
    delete session.working;
    await save(session);
  }
  return { live, get, invoke, finish };
}
