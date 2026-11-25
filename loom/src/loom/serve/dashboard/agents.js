// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { entryText, imagePattern, imageReference, mailEnvelope, mailPart, referencedImage } from "./content.js";
import { emptySession, identity } from "./storage.js";
import { agentId, agentTools, unfinished } from "./wire.js";

// A family owns a 32-hex prefix. Its native session and checkpoint names
// allow 64 bytes, leaving 31 for a named peer after the separator.
export const address = (session) => "loom:chat/" + (session.id.slice(33) || session.id);
const family = (session) => session.family || session.id;
// The accepted assignment keeps its sender even after a child finishes or
// reloads. Forks and imports start separate families.
const spawner = (session) => session.family && (session.entries[0]?.mail?.[0] || session.inbox?.[0]?.id)?.split("/")[0];
function namedId(source, name) {
  if (!agentId.test(name)) throw Error("Invalid agent ID: " + name);
  return family(source) + "." + name;
}
// Capture at the sender, then assign destination ordinals only when the
// recipient appends. Concurrent tool results can change that ordinal in flight.
function imagePacket(session, text) {
  const packet = {};
  packet.text = text.replace(imagePattern, (uri) => {
    const image = referencedImage(session.entries, uri);
    if (!image) return "[Missing image at " + address(session) + "#" + uri.slice(imageReference("").length) + "]";
    (packet.refs ??= {})[uri] = image;
    return uri;
  });
  return packet;
}
export function receiveImages(packet, entry, position) {
  if (!packet.refs) return packet.text;
  const images = entry.images ??= [];
  return packet.text.replace(imagePattern, (uri) => {
    const image = packet.refs[uri];
    const slot = images.indexOf(image);
    return imageReference(position) + "." + (slot < 0 ? images.push(image) : slot + 1);
  });
}
function envelope(sender, key, text, to) {
  const from = address(sender);
  const header = to
    ? "Assigned by " + from + " to loom:chat/" + to + ". Message existing peers by name. Each final answer returns here.\n"
    : "From " + from;
  return { id: sender.id + "/" + key, ...imagePacket(sender, header + "\n" + text) };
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

// Clip excerpts on code point and image URI boundaries. A truncated ordinal
// can name a different image. Looking one URI prefix past the cut also finds
// a reference whose scheme starts immediately before that cut.
function excerpt(text, offset, length) {
  let end = Math.min(offset + length, text.length);
  if (end < text.length) {
    if (text.codePointAt(end - 1) > 0xffff) --end;
    const edge = text.slice(offset, end + imageReference(1).length + 2);
    for (const match of edge.matchAll(imagePattern)) {
      const start = offset + match.index;
      if (start > offset && start < end && start + match[0].length > end) end = start;
    }
  }
  return text.slice(offset, end);
}

// Transcript cursors use a one-based entry and a UTF-16 offset. Image
// attachments are represented by name, so a read never expands their bytes.
export function readPage(session, entry = 1, offset = 0) {
  const row = session.entries[entry - 1];
  if (!row) throw Error("No entry " + entry);
  const message = row.message;
  const body = entryText(row) || row.html, image = row.image && imageReference(entry);
  const text = [message?.role || row.role, row.problem, image !== body && image, body, message?.reasoning_content,
    message?.tool_calls && JSON.stringify(message.tool_calls)].filter(Boolean).join("\n");
  if (offset >= text.length) throw Error("Offset outside entry");
  const part = excerpt(text, offset, 2048);
  const next = offset + part.length < text.length
    ? entry + "." + (offset + part.length)
    : entry < session.entries.length ? entry + 1 : 0;
  return part + (next ? "\nNext " + address(session) + "#" + next : "");
}

export const agentPending = (session) => session.interruption || session.working || session.inbox?.length;
// A parked turn has acknowledged its tools and awaits its next input.
// Incoming mail takes it through the same acceptance path as any idle chat.
export const agentWaiting = (session) => session.working === false;
export function resumeWait(session, input) {
  if (agentWaiting(session)) {
    delete session.waitUntil;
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

function waitInput(session, reason) {
  const input = { automatic: true, message: { role: "user", content: reason } };
  resumeWait(session, input);
  session.entries.push(input);
}

// The worker seals interrupted calls only after their dispatchers have
// relinquished the session. Completed sibling receipts keep their positions.
export function settleInterruption(session) {
  const reason = session.interruption;
  for (const call of unfinished(session).values())
    session.entries.push({ failed: true, message: { role: "tool", tool_call_id: call.id, content: reason } });
  if (agentWaiting(session)) waitInput(session, reason);
  if (session.entries.at(-1)?.problem !== reason) session.entries.push({ role: "assistant", problem: reason });
  session.working = true;
  delete session.interruption;
}

// Each deadline belongs to a particular session. Browser timers are hints;
// absolute times survive suspension and are checked again on restoration.
export function agentControls({ save, kick, controller, restore, error }) {
  const alarms = new Map();
  function clear(id) {
    clearTimeout(alarms.get(id));
    alarms.delete(id);
  }
  async function cancelWait(session, reason) {
    if (!agentWaiting(session) || session.inbox?.length || unfinished(session).size) return;
    waitInput(session, reason);
    await save(session);
    kick(session);
  }
  async function interrupt(session, reason, turn) {
    // A replayed call from the spawner cannot cancel a later assignment.
    if (turn !== undefined) {
      if (session.interruptedTurn >= turn) return "Interrupt requested";
      session.interruptedTurn = turn;
    }
    const active = controller(session);
    if ((!active && !agentPending(session) && !agentWaiting(session) && !unfinished(session).size) || agentReply(session)) {
      if (turn !== undefined) await save(session);
      return "Already finished";
    }
    session.interruption ??= reason;
    delete session.deadline;
    delete session.waitUntil;
    active?.abort?.(reason);
    await save(session);
    kick(session);
    return "Interrupt requested";
  }
  function watch(session) {
    clear(session.id);
    const wait = session.waitUntil && !session.inbox?.length && (!session.entries || !unfinished(session).size)
      ? session.waitUntil : Infinity;
    const at = Math.min(session.deadline ?? Infinity, wait);
    if (at === Infinity) return;
    alarms.set(session.id, setTimeout(async () => {
      alarms.delete(session.id);
      try {
        if (!session.entries) await restore(session.id);
        else if (session.deadline <= Date.now()) await interrupt(session, "Assignment timed out");
        else if (wait <= Date.now() && session.waitUntil === wait) await cancelWait(session, "Wait timed out");
        else watch(session);
      } catch (failure) {
        error(failure);
      }
    }, Math.min(at - Date.now(), 2147483647)));
  }
  return { cancelWait, interrupt, watch, clear, close: () => alarms.forEach((_, id) => clear(id)) };
}

// Accept the batch into one input. saveSession commits its IDs and the drained
// inbox in the same revision before the model can execute a tool.
export function acceptMail(session) {
  if (session.working) return;
  if (session.timeoutSeconds) session.deadline ??= Date.now() + 1000 * session.timeoutSeconds;
  const mail = session.inbox.splice(0);
  const input = { mail: mail.map((m) => m.id) };
  const content = mail.map((m) => mailPart(receiveImages(m, input, session.entries.length + 1)));
  input.message = { role: "user", content };
  resumeWait(session, input);
  session.entries.push(input);
  session.working = true;
}

// A delivery remains in the header until the receiving session commits the
// corresponding input. The running tab owns its peers; another tab retains
// the workspace's ordinary revision check before it can submit any tools.
export function agentSessions({ load, save, kick, interrupt, presets, model }) {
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
    if (args.timeout_seconds) child.timeoutSeconds = args.timeout_seconds;
    child.named = true;
    const task = args.task.trim().replace(/\s+/g, " ").slice(0, 96);
    child.title = args.id ?? task.slice(0, 64);
    if (args.id && task !== child.title) child.task = task;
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
    if (name === "read_session") {
      const packet = imagePacket(target, readPage(target, +match[2] || target.entries.length || 1, +match[3] || 0));
      return packet.refs ? packet : packet.text;
    }
    if (match[2]) throw Error("Use a session address without a cursor");
    if (name === "interrupt_agent") {
      if (spawner(target) !== source.id) throw Error("Only the spawner can interrupt this agent");
      return interrupt(remember(target), "Interrupted by " + address(source), parseInt(key, 10));
    }
    if (target.id === source.id) throw Error("Cannot message self");
    if (!target.settings.agents) throw Error("Agent messages disabled");
    await deliver(target, source, args.message, key);
    return "Delivered";
  }

  async function finish(session, reply) {
    delete session.deadline;
    const owner = spawner(session);
    if (owner) {
      const position = session.entries.length;
      const summary = excerpt(reply.problem || entryText(reply), 0, 480);
      const parent = await get(owner);
      // An earlier client may have delivered its one-shot report just before
      // closing. Replay that receipt under its original key.
      if (parent) await deliver(parent, session, summary + "\n" + address(session) + "#" + position,
        session.reportTo ? "report" : "report/" + position);
      else session.entries.push({ role: "assistant", problem: "Parent chat deleted" });
      delete session.reportTo;
    }
    delete session.working;
    await save(session);
  }
  return { live, get, invoke, finish };
}
