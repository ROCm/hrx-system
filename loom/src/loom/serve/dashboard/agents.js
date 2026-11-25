// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { entryText, mailEnvelope, mailPart } from "./content.js";
import { emptySession, identity } from "./storage.js";
import { agentId, agentTools } from "./wire.js";

// A family owns a 32-hex prefix. Its native session and checkpoint names
// allow 64 bytes, leaving 31 for a named peer after the separator.
export const address = (session) => "loom:chat/" + (session.id.slice(33) || session.id);
const family = (session) => session.family || session.id;
function namedId(source, name) {
  if (!agentId.test(name)) throw Error("Invalid agent ID: " + name);
  return family(source) + "." + name;
}
function envelope(sender, key, text, to) {
  const from = address(sender);
  const header = to
    ? "Assigned by " + from + " to loom:chat/" + to + ". Your first final answer will be returned automatically.\n"
    : "From " + from;
  return { id: sender.id + "/" + key, text: header + "\n" + text };
}

function agentCall(call) {
  const { name, arguments: source } = call.function;
  if (!agentTools.some((tool) => tool.function.name === name)) return "";
  const verb = name.split("_")[0];
  try {
    const args = JSON.parse(source), target = args?.session || args?.id;
    if (typeof target === "string" && target) return verb + " " + target.replace(/^loom:chat\//, "");
  } catch {
    // A streaming or malformed call still has a name and an inspectable payload.
  }
  return verb;
}
export const waitingMessage = "Waiting for a message";

const acknowledgements = {
  wait_for_message: waitingMessage,
  read_session: "tool\n" + waitingMessage,
  send_message: "Delivered",
};

export function agentReceipt(entry, call) {
  const action = agentCall(call);
  if (!action) return;
  const raw = entry.message.content;
  const name = call.function.name;
  const body = name === "read_session" ? raw.replace(/^(?:user|assistant|tool)\n/, "") : raw;
  const brief = !entry.failed && (name === "spawn_agent"
    ? /^loom:chat\/[\w.-]+$/.test(raw) : raw === acknowledgements[name]);
  const label = (entry.failed ? "Failed · " : "↳ ") + action;
  const excerpt = body.split("\n", 1)[0].slice(0, 96);
  return { label: label + (excerpt ? " · " + excerpt : ""), body: brief ? "" : body };
}

export function agentEventLabel(entry, calls = entry.message?.tool_calls) {
  const content = entry.message?.content;
  if (!content && calls?.length && entry.settings?.agents && !entry.problem) {
    const labels = calls.map(agentCall);
    if (labels.every(Boolean)) return labels.join(" · ");
  } else if (content?.[0]?.mail) {
    return content.map(({ text }) => {
      const [, sender, body] = mailEnvelope.exec(text);
      return sender + " · " + body.slice(0, 96);
    }).join(" · ");
  }
}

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
// A parked turn has acknowledged its tools but still owes its first report.
// Incoming mail takes it through the same acceptance path as any idle chat.
export const agentWaiting = (session) => session.working === false;
export function resumeWait(session, input) {
  if (agentWaiting(session)) {
    input.wokeAt = Date.now();
    session.working = true;
  }
}

// Waits in one tool batch share the next accepted input. Both endpoints live
// on appended records so reloads and forks never have to rewrite their prefix.
export function waitEnds(session) {
  const ends = new Map();
  let end = agentWaiting(session) ? null : undefined;
  for (let i = session.entries.length - 1; i >= 0; --i) {
    const entry = session.entries[i];
    if (entry.waitedAt !== undefined) ends.set(entry, end);
    if (entry.message?.role === "user") end = entry.wokeAt;
  }
  return ends;
}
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
  const input = {
    message: { role: "user", content: mail.map((m) => mailPart(m.text)) },
    mail: mail.map((m) => m.id),
  };
  resumeWait(session, input);
  session.entries.push(input);
  session.working = true;
}

// A delivery remains in the header until the receiving session commits the
// corresponding input. The running tab owns its peers; another tab retains
// the workspace's ordinary revision check before it can submit any tools.
export function agentSessions({ load, save, kick, presets, model }) {
  const live = new Map(), starting = new Map();
  function remember(session) {
    live.set(session.id, session);
    return session;
  }
  const resident = (id) => live.get(id) || starting.get(id);
  async function get(id) {
    const stored = resident(id) || await load(id);
    return resident(id) || stored;
  }
  async function deliver(target, sender, text, key) {
    // The recipient can finish a delivery before the sender saves its receipt.
    // The same key follows that envelope from its inbox into the accepted input.
    target = live.get(target.id) || remember(target);
    const mail = envelope(sender, key, text);
    const inbox = target.inbox ??= [];
    if (target.entries.some((row) => row.mail?.includes(mail.id))) return;
    if (!inbox.some((item) => item.id === mail.id)) inbox.push(mail);
    await save(target);
    kick(target);
  }
  async function openChild(source, args, id, mail) {
    const existing = live.get(id) || await load(id);
    if (existing) return existing;
    const preset = args.preset && (await presets(source)).find((p) => p.name === args.preset);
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
    const child = emptySession(source.project, settings, id);
    child.model = model(args.model || preset?.model || source.model);
    child.family = family(source);
    child.reportTo = source.id;
    child.named = true;
    child.title = args.id ?? args.task.slice(0, 64);
    child.inbox = [mail];
    acceptMail(child);
    // A generated ID needs a journal before the child can run. Named IDs
    // come from the call. Its address and readable task commit together.
    if (!args.id) await save(source);
    try {
      await save(child);
    } catch (error) {
      // Another tab can win the first revision after our lookup.
      const winner = await load(id);
      if (winner) return winner;
      throw error;
    }
    return child;
  }
  async function invoke(source, name, args, key) {
    remember(source);
    if (name === "spawn_agent") {
      const id = args.id === undefined
        ? ((source.children ??= {})[key] ??= identity())
        : namedId(source, args.id);
      const mail = envelope(source, key, args.task, args.id ?? id);
      const open = () => openChild(source, args, id, mail);
      const pending = starting.get(id);
      const ready = pending ? pending.catch(open) : open();
      starting.set(id, ready);
      try {
        const stored = await ready;
        const child = live.get(id) || stored;
        // The first envelope identifies the original call even after a reload.
        // Older children can still have their unaccepted task in the inbox.
        if ((child.entries[0]?.mail?.[0] ?? child.inbox?.[0]?.id) !== mail.id)
          throw Error("Agent ID in use: " + (args.id ?? id));
        kick(remember(child));
        return address(child);
      } finally {
        if (starting.get(id) === ready) starting.delete(id);
      }
    }
    const match = /^(?:loom:chat\/)?([^/#]+)(?:#([1-9]\d*)(?:\.(\d+))?)?$/.exec(args.session);
    if (!match) throw Error("Invalid session address");
    const target = await get(/^[0-9a-f]{32}$/.test(match[1]) ? match[1] : namedId(source, match[1]));
    if (!target || target.project !== source.project || family(target) !== family(source))
      throw Error("Session outside this family");
    if (name === "read_session") return readPage(target, +match[2] || target.entries.length || 1, +match[3] || 0);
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
