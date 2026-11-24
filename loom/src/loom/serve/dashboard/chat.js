// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import {
  agentTools,
  agentArguments,
  appendCalls,
  chatChunks,
  checked,
  checkpoint,
  codeTool,
  compactionTool,
  endpoint,
  generateImage,
  htmlTool,
  imageEndpoint as images,
  imageTool,
  imageReference,
  legacyImageReceipt,
  messages,
  offeredTools,
  post,
  recordRequest,
  summaryPrompt,
  toolArgument,
  toolChange,
} from "./wire.js";
import { acceptMail, agentPending, agentReply, agentSessions } from "./agents.js";
import { runJavaScript } from "./code.js";
import { conversationDownload, conversationImport } from "./export.js";
import { callMcp, loadMcp, manageMcp, mcpSettings, offeredMcp, restoreMcp } from "./mcp.js";
import { drawTurns, metrics, savedReplyStats, watchReplyStats } from "./reply-stats.js";
import {
  appendImage,
  byId,
  button,
  copyButton,
  disclosure,
  element,
  formatted,
  preview,
  releaseURLs,
  toolOutput,
} from "./view.js";
import { microphone, speak, record, transcribe } from "./audio.js";
import { incognito, setConversationLocation } from "./topbar.js";
import {
  attachment, editable, entryContent, entryText, isUserTurn, namePastedImages, partName,
} from "./content.js";
import { ask, askName, field, findChats, selectChoices } from "./dialog.js";
import {
  createProject,
  deleteFromWorkspace,
  emptySession,
  finishRelease,
  forkSession,
  openWorkspace,
  pendingReleases,
  previewPrefix,
  projects,
  readSession,
  recordOrphanPin,
  savePreviewSize,
  updateProject,
  saveSession,
  searchSessions,
  sessions,
} from "./storage.js";
import { chatSettings, restoreSettings, samplingKeys, settings, userText } from "./settings.js";

const transcript = byId("transcript"),
  prompt = byId("prompt"),
  models = byId("model");
const inspectorToggle = byId("inspector-toggle");
const chat = "/v1/chat/completions";
const isChatModel = (model) => model?.loom?.endpoint === chat;
const compactTool = compactionTool({});
const speech = "/v1/audio/speech",
  recognition = "/v1/audio/transcriptions";
const modes = new Map([
  [chat, "Chat"],
  [images, "Image"],
  [speech, "Speech"],
]);
let catalog = new Map(),
  active,
  endRecording,
  attachments = [],
  database,
  thread,
  project;
const privateChats = new Map();
const drafts = new Map();
const alternatives = new Map();
let chatLabels = new Map();
const workspaceBusy = Symbol();
const incompatibleFiles = "Remove incompatible files or switch model";
let waitingForTools = false;
const selectedModel = () => catalog.get(models.value);

function notice(content = "", failure = false) {
  const status = byId("notice");
  releaseURLs(status);
  status.replaceChildren(content);
  status.dataset.error = String(failure);
}
function guarded(work) {
  return (...args) =>
    Promise.resolve()
      .then(() => work(...args))
      .catch((error) => notice(error.message, true));
}
function newThread() {
  return emptySession(project?.id, project?.settings);
}
async function remember(selected = thread) {
  if (incognito) {
    selected.updated = Date.now();
    privateChats.set(selected.id, selected);
    return;
  }
  await saveSession(database, selected);
  if (thread === selected) setConversationLocation("#session/" + selected.id);
}
const load = (id) => incognito ? privateChats.get(id) : readSession(database, id);
async function projectPresets(session) {
  const owner = project.id === session.project ? project : await projects(database, session.project);
  return owner?.presets || [];
}
const agents = agentSessions({
  load, save: remember, kick: wake, presets: projectPresets,
  model(id) {
    if (!isChatModel(catalog.get(id))) throw Error("Unknown chat model: " + id);
    return id;
  },
});
const workers = new Map(), liveRows = new WeakMap();
const getChat = agents.get;
const operation = () => active || workers.get(thread);
function releaseIdle(session) {
  if (session && !workers.has(session) && !agentPending(session)) agents.live.delete(session.id);
}
function update(session) {
  if (session === thread) redraw();
}

function chatTitle(row) {
  const tag = chatLabels.get(row.id);
  return tag ? row.title + " · #" + tag.suffix : row.title;
}
function indexChatTitles(rows) {
  const previous = chatLabels;
  chatLabels = new Map();
  for (const group of Map.groupBy(rows, (row) => row.title).values()) {
    const ids = group.map((row) => row.id);
    // A surviving choice keeps its visible ID when its namesake is removed.
    if (ids.length === 1 && !previous.has(ids[0])) continue;
    const unique = new Set(ids.map((id) => id.slice(0, 6))).size === ids.length;
    for (const id of ids)
      chatLabels.set(id, {
        suffix: unique ? (previous.get(id)?.suffix ?? id.slice(0, 6)) : id,
        shared: ids.length > 1,
      });
  }
}
async function historyMenu() {
  const selected = thread;
  const rows = incognito
    ? [...privateChats.values()].reverse()
    : await sessions(database, project.id);
  if (thread !== selected) return;
  rows.sort(chatOrder);
  indexChatTitles(rows);
  alternatives.clear();
  const groups = ["recent-chats", "pinned-chats", "agent-chats"].map(byId);
  for (const group of groups) group.replaceChildren();
  const draft = byId("draft-chat");
  draft.hidden = rows.some((row) => row.id === thread.id);
  draft.value = draft.hidden ? "" : thread.id;
  for (const row of rows) {
    if (row.parent?.id === thread.id && row.parent.action) {
      const turn = row.parent.count;
      if (!alternatives.has(turn)) alternatives.set(turn, []);
      alternatives.get(turn).push(row);
    }
    const suffix = row.checkpoint && !row.checkpoint.error ? " · KV checkpoint" : "";
    groups[row.family ? 2 : row.pinned ? 1 : 0].append(
      new Option((row.pinned ? "★ " : "") + chatTitle(row) + suffix, row.id),
    );
  }
  for (const group of groups) group.hidden = !group.childElementCount;
  byId("pin-chat").textContent = thread.pinned ? "Unpin chat" : "Pin chat";
  byId("delete-chat").textContent = draft.hidden ? "Delete chat…" : "Discard draft…";
  updateDeleteAction();
  byId("threads").value = thread.id;
  drawBranch();
}
function chatOrder(a, b) {
  return !!b.pinned - !!a.pinned || b.updated - a.updated;
}
async function projectMenu(selected) {
  const options = await projects(database);
  project =
    options.find((item) => item.id === selected) ||
    options.find((item) => item.id === "local") ||
    options[0];
  options.sort((a, b) => a.name.localeCompare(b.name));
  byId("project-list").replaceChildren(...options.map((item) => new Option(item.name, item.id)));
  byId("projects").value = project.id;
}
function unfinished(session = thread) {
  const pending = new Map();
  for (const { message, partial } of session.entries) {
    if (!message || partial) continue;
    if (message.role === "assistant") {
      for (const call of message.tool_calls || []) pending.set(call.id, call);
    } else if (message.role === "tool") pending.delete(message.tool_call_id);
  }
  return pending;
}
const lastUserTurn = () => thread.entries.findLastIndex(isUserTurn);
function controls() {
  const model = selectedModel(),
    route = model?.loom.endpoint;
  const busy = Boolean(operation()),
    isChat = route === chat;
  waitingForTools = unfinished().size !== 0;
  for (const field of document.querySelectorAll(
    "aside :is(input,textarea,select,button), #branch button, " +
      "#transcript :is(button:not(.save-html,.copy),select.turn-picker), #files button, #model, .chat-actions button, #threads, #projects, #upload",
  ))
    field.disabled = busy;
  byId("threads").disabled = !!active;
  models.disabled ||= waitingForTools || Boolean(thread.checkpoint && !thread.checkpoint.release);
  byId("undo").disabled = busy || lastUserTurn() < 0;
  const canSpeak = byId("reader").length > 0,
    canHear = byId("recognizer").length > 0;
  function show(visible, ...ids) {
    for (const id of ids) byId(id).hidden = !visible;
  }
  show(busy && active !== workspaceBusy, "stop");
  show(isChat, "attach", "token-setting", "tools-setting", "compact-settings", "sampling");
  show(isChat && model.supported_reasoning_levels?.length, "effort-setting");
  show(byId("image-tool").length > 1, "image-tool-setting");
  show(route === images, "size-setting");
  show(canSpeak || canHear, "audio-settings");
  show(isChat && canSpeak, "reader-setting");
  show(route === speech || (isChat && canSpeak), "speed-setting", "voice-setting");
  show(canHear, "recognizer-setting", "transcribe-file", "mic");
  show(isChat && canSpeak && canHear, "voice-chat");
  byId("compact").disabled = busy || !canCompact(model);
  byId("compact-at").disabled = busy || !model?.loom.input_tokens || !model.context_length;
  draftChanged();
  byId("voice-chat").disabled = busy || waitingForTools || !!thread.checkpoint?.error;
  byId("mic").disabled = busy && !endRecording;
  byId("mic").textContent = endRecording ? "Finish dictation" : "Dictate";
  byId("remove-preset").disabled = busy || !byId("presets").value;
}
function selectModel() {
  const model = selectedModel();
  const capacity = model?.context_length?.toLocaleString() || "";
  byId("context-window").textContent = capacity ? " / " + capacity : "";
  document.documentElement.style.setProperty("--count-width", Math.max(5, capacity.length) + "ch");
  const effort = byId("effort");
  effort.replaceChildren(new Option("Model default", ""));
  for (const level of model?.supported_reasoning_levels || []) effort.add(new Option(level, level));
  const limit = byId("limit"),
    preset = model?.limits?.default_output_tokens;
  limit.max = model?.limits?.max_output_tokens || 2147483647;
  limit.placeholder = preset ? "Auto · " + preset.toLocaleString() : "Model default";
  controls();
}
async function discover() {
  const response = await checked(await fetch(endpoint("/v1/models")));
  const { data } = await response.json();
  catalog = new Map(data.map((model) => [model.id, model]));
  const previous = models.value;
  models.replaceChildren(
    ...data
      .filter((model) => modes.has(model.loom?.endpoint))
      .map((model) => new Option(model.id + " · " + modes.get(model.loom.endpoint), model.id)),
  );
  const preferred = [previous, thread.model, data.find(isChatModel)?.id];
  for (const id of preferred)
    if (modes.has(catalog.get(id)?.loom?.endpoint)) {
      models.value = id;
      break;
    }
  for (const [id, route] of [
    ["recognizer", recognition],
    ["reader", speech],
    ["image-tool", images],
  ]) {
    const picker = byId(id),
      selected = picker.value;
    const options = data
      .filter((model) => model.loom?.endpoint === route)
      .map((model) => new Option(model.id, model.id));
    if (route === images) options.unshift(new Option("Off", ""));
    picker.replaceChildren(...options);
    if (catalog.get(selected)?.loom?.endpoint === route) picker.value = selected;
  }
  if (!models.length && !byId("recognizer").length)
    notice("Register a model and refresh");
  selectModel();
  if (unfinished().size) redraw();
}
function card(role) {
  const row = element("article");
  row.dataset.role = role;
  row.append(element("span", role.toUpperCase(), "stamp"));
  return row;
}
function drawEntry(entry, pending, position) {
  const session = thread;
  let slot = 0;
  // Assign the slot as each preview is parsed, independent of which fence opens first.
  const nextPreview = () => {
    const key = position + "/" + slot++;
    return {
      images: session.entries,
      size: session.previewSizes?.[key],
      save: (size) =>
        savePreviewSize(database, session, key, size).catch((error) => notice(error.message, true)),
    };
  };
  const message = entry.message;
  const row = card(
    entry.compaction
      ? "summary"
      : entry.toolUpdate && !message.content
        ? "tools"
        : message?.role || entry.role,
  );
  if (entry.model) row.firstChild.textContent += "  /  " + entry.model;
  if (entry.toolUpdate) row.append(element("div", entry.toolUpdate, "caption"));
  if (message?.reasoning_content)
    row.append(disclosure("Reasoning", element("div", message.reasoning_content, "prose")));
  const content = entryContent(entry);
  if (
    typeof content === "string" &&
    !(entry.html !== undefined && content === "Displayed HTML preview.") &&
    !(entry.image && (legacyImageReceipt(entry) || content === imageReference(position + 1)))
  )
    row.append(entry.verbatim ? toolOutput(content) : formatted(content, entry, nextPreview));
  if (Array.isArray(content))
    for (const part of content) {
      if (part.type === "text") row.append(formatted(part.text, part, nextPreview));
      if (part.type === "image") appendImage(row, part.file, undefined, part.name);
      if (part.type === "document") row.append(disclosure(part.name, element("pre", part.text)));
    }
  if (entry.image) appendImage(row, entry.image, entry.imagePrompt);
  if (entry.html !== undefined) row.append(preview(entry.html, nextPreview()));
  if (entry.problem) row.append(element("p", entry.problem, "failed"));
  else if (entry.stats?.finish === "length")
    row.append(element("p", "Output limit reached", "caption"));
  if (entry.failed) row.classList.add("failed");
  drawToolCalls(row, entry, pending);
  if (entry.stats && (message?.role || entry.role) === "assistant")
    row.append(savedReplyStats(entry.stats));
  return row;
}
function executableTool(entry, call, session = thread) {
  const name = call.function.name;
  if (entry.settings?.agents && (session === thread ? byId("agents").checked : session.settings.agents)) {
    const tool = agentTools.find((tool) => tool.function.name === name);
    if (tool) return tool;
  }
  if (
    name === compactTool.function.name &&
    entry.settings?.compactTool &&
    byId("compact-tool").checked
  )
    return compactTool;
  if (name === codeTool.function.name && entry.settings?.codeTool === true) return codeTool;
  if (name === htmlTool.function.name && entry.offeredHTML) return htmlTool;
  if (name === imageTool.function.name && catalog.get(entry.imageModel)?.loom.endpoint === images)
    return imageTool;
  return offeredMcp(entry.settings, name, session === thread ? undefined : session.settings.mcp || []);
}
// A redraw can replace the controls while a tool is still running.
const toolTimers = new WeakMap();
function drawToolCalls(row, entry, pending) {
  for (const call of entry.message?.tool_calls || []) {
    const box = element("div", undefined, "tool");
    const tool = executableTool(entry, call);
    let source = call.function.arguments;
    if (tool === codeTool) {
      try {
        source = toolArgument(call, "code");
      } catch (error) {
        box.append(element("div", error.message, "failed"));
      }
    }
    const details = disclosure(call.function.name + " · " + call.id, element("pre", source));
    box.append(details);
    if (pending.get(call.id) === call) {
      if (tool) {
        const clock = toolTimers.get(call) || element("span", undefined, "reply-phase");
        toolTimers.set(call, clock);
        clock.role = "timer";
        details.firstChild.append(" ", clock);
        details.open = tool === codeTool;
        const label = tool.server
          ? "Run MCP · " + tool.name
          : tool === codeTool
            ? "Run JavaScript"
            : tool === htmlTool
              ? "Show preview"
              : tool === compactTool
                ? "Compact chat"
                : tool === imageTool ? "Generate image · " + entry.imageModel : call.function.name;
        box.append(
          button(
            label,
            toolAction(call, (signal) => runTool(entry, call, tool, signal)),
          ),
        );
      }
      const manual = element("textarea");
      manual.rows = 2;
      manual.ariaLabel = "Tool result";
      const submit = button(
        "Return result",
        toolAction(call, () => {
          if (!manual.value.trim()) throw Error("Enter a result");
          return toolResult(call, manual.value);
        }),
      );
      const manualBox = element("div");
      manualBox.append(manual, submit);
      box.append(disclosure("Supply result", manualBox));
    }
    row.insertBefore(box, row.querySelector(":scope > .reply-stats"));
  }
}
function followingLatest() {
  return transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop < 36;
}
function comparisonRow(answer, stats, original, index) {
  if (!original) return answer;
  const pair = element("div", undefined, "comparison");
  for (const [name, row] of [
    ["Original", drawEntry(original, new Map(), index + "/original")],
    ["Comparison", answer],
  ]) {
    const section = element("section");
    const data = name === "Original" ? original.stats : stats, usage = data?.usage;
    const cached = usage?.prompt_tokens_details?.cached_tokens;
    section.append(element("header", name), element("small",
      (data?.firstText == null ? "—" : Math.round(data.firstText) + " ms") + " first text · " +
      (cached == null ? "—" : usage.prompt_tokens - cached) + " fresh", "caption"), row);
    pair.append(section);
  }
  return pair;
}
function turnActions(entry, index) {
  const actions = element("div", undefined, "turn-actions");
  const text = entry.html ?? entryText(entry, false);
  if (text && !entry.image) actions.append(copyButton("Copy text", text));
  if (isUserTurn(entry, index, thread.entries))
    actions.append(
      button(
        "Edit in fork",
        workspaceAction(() => editTurn(index)),
      ),
    );
  if (entry.message?.role === "assistant") {
    if (isChatModel(catalog.get(entry.model)))
      actions.append(button("Retry", replayAction(index, entry.model, entry.settings, "retry")));
    if ([...catalog.values()].some(isChatModel))
      actions.append(button("Compare…", () => compareTurn(index)));
    if (text && byId("reader").length)
      actions.append(
        button(
          "Read aloud",
          guarded(() => readAloud(text)),
        ),
      );
  }
  const versions = alternatives.get(index);
  if (versions?.length) {
    const select = selectChoices([
      ["Alternatives (" + versions.length + ")", ""],
      ...versions.map((row) => [chatTitle(row), row.id]),
    ]);
    select.className = "turn-picker";
    select.ariaLabel = "Open an alternative";
    select.disabled = !!active;
    select.onchange = workspaceAction(() => openChat(select.value));
    actions.append(select);
  }
  return actions;
}
function showLatest() {
  transcript.scrollTop = transcript.scrollHeight;
}
function appendReply(row, follow = followingLatest()) {
  transcript.append(row);
  if (follow) showLatest();
}
function peerReceipt(peer) {
  // One immutable text answer survives parent deletion and export. A nested
  // comparison retains its direct peer, never a recursive chain of answers.
  return (
    peer && { message: peer.message, model: peer.model, stats: peer.stats, problem: peer.problem }
  );
}
// Completed message bodies own live preview documents. Update their chat
// actions in place so later turns cannot restart the user's running UI.
const renderedTurns = new WeakMap();
function redraw(follow = followingLatest()) {
  const pending = unfinished();
  const heads = new Map();
  for (let i = thread.parent?.count || thread.importedCount || 0; i < thread.entries.length; ++i) {
    const entry = thread.entries[i];
    if (entry.message?.role === "assistant" && !entry.compaction) heads.set(entry.model, i);
  }
  transcript.querySelector(".continue-tools")?.remove();
  thread.entries.forEach((entry, i) => {
    const current = transcript.children[i],
      saved = renderedTurns.get(current);
    let row;
    if (saved?.entry === entry && saved.session === thread) {
      row = saved.row;
      if (entry.message?.tool_calls?.length) {
        for (const tool of row.querySelectorAll(":scope > .tool")) tool.remove();
        drawToolCalls(row, entry, pending);
      }
    } else {
      row = drawEntry(entry, pending, i);
      const heading = element("div", undefined, "turn-heading"),
        stamp = row.firstChild;
      stamp.replaceWith(heading);
      heading.append(stamp);
      const next = comparisonRow(row, entry.stats, entry.against, i);
      if (current) {
        releaseURLs(current);
        current.replaceWith(next);
      } else transcript.append(next);
      if (!entry.partial) renderedTurns.set(next, { entry, row, session: thread });
    }
    const actions = turnActions(entry, i);
    if ((entry.message?.role || entry.role) === "assistant" && !entry.partial && !entry.problem) {
      let count = i + 1;
      while (thread.entries[count]?.message?.role === "tool") ++count;
      const live =
        !incognito &&
        heads.get(entry.model) === i &&
        isChatModel(catalog.get(entry.model));
      const fork = button(
        live ? "Fork here" : "Fork from history",
        workspaceAction(() => startFork(count, entry, live)),
      );
      fork.className = "fork-turn";
      if (live) fork.title = "Fork with retained KV cache";
      actions.append(fork);
    }
    const heading = row.firstElementChild;
    heading.children[1]?.remove();
    heading.append(actions);
  });
  while (transcript.children.length > thread.entries.length) {
    const stale = transcript.lastElementChild;
    releaseURLs(stale);
    stale.remove();
  }
  if (liveRows.has(thread)) transcript.append(liveRows.get(thread));
  drawBranch();
  if (thread.entries.at(-1)?.message?.role === "tool" && !pending.size) {
    const resume = button(
      "Continue with results",
      guarded(() => submitTurn("continue")),
    );
    resume.className = "continue-tools";
    transcript.lastChild.append(resume);
  }
  const stats = thread.entries.findLast((entry) => entry.stats)?.stats;
  metrics(stats);
  drawTurns(thread.entries);
  controls();
  if (follow) showLatest();
}
function workspaceAction(work, after) {
  return guarded(async (...args) => {
    if (active) return;
    active = workspaceBusy;
    controls();
    try {
      await work(...args);
    } finally {
      active = undefined;
      redraw();
    }
    if (after) await after();
  });
}
async function openChat(id) {
  const selected = await getChat(id);
  if (!selected) {
    await historyMenu();
    throw Error("Chat deleted");
  }
  selectThread(selected);
  await restoreChat();
}
async function restoreChat() {
  if (thread.checkpoint?.release) {
    try {
      await releaseCheckpoint();
    } catch (error) {
      notice("Checkpoint release pending · " + error.message, true);
    }
    drawBranch();
  }
  await historyMenu();
  redraw();
}
async function startFork(count, entry, live, action) {
  const parent = thread;
  if (incognito || !parent.revision || parent.saved < count) await remember();
  const child = forkSession(
    parent,
    count,
    entry.model || parent.model || models.value,
    entry.settings || parent.settings,
  );
  if (action) {
    child.parent.action = action;
    child.title =
      (action === "compare" ? "Compare · " + child.model : action === "edit" ? "Edit" : "Retry") +
      " · " +
      parent.title;
    if (action === "compare") child.pendingPeer = peerReceipt(parent.entries[count]);
  }
  if (live) {
    child.checkpoint = { model: entry.model };
    return checkpointWork(child.id, () => openFork(parent, child));
  }
  return openFork(parent, child);
}
function editTurn(index) {
  return startFork(index, thread.entries[index + 1] || thread, false, "edit");
}
function replayAction(index, model, values, action) {
  return workspaceAction(
    () => startFork(index, { model, settings: values }, false, action),
    () => submitTurn("replay"),
  );
}
function compareTurn(index) {
  const original = thread.entries[index],
    values = original.settings || thread.settings;
  const imagesInHistory = thread.entries
    .slice(0, index)
    .some(
      (entry) =>
        Array.isArray(entry.message?.content) &&
        entry.message.content.some((part) => part.type === "image"),
    );
  const peers = [...catalog.values()].filter(
    (model) =>
      isChatModel(model) &&
      (!imagesInHistory || model.input_modalities.includes("image")),
  );
  if (!peers.length) {
    notice("No compatible chat model", true);
    return;
  }
  const model = selectChoices(peers.map((peer) => [peer.id, peer.id]));
  model.value = (peers.find((peer) => peer.id !== original.model) || peers[0]).id;
  const presets = project.presets || [];
  const selection = selectChoices([
    ["Original answer", "original"],
    ["Current controls", "current"],
    ...presets.map((preset, i) => [preset.name, String(i)]),
  ]);
  ask(
    "Compare this answer",
    [field("Model", model), field("Sampling settings", selection)],
    "Run comparison",
    guarded(() => {
      const source =
        selection.value === "original"
          ? values
          : selection.value === "current"
            ? settings()
            : presets[Number(selection.value)].settings;
      // Preserve the original system message and tool offers. Only sampling
      // fields from the other configuration apply to the identical messages.
      const candidate = { ...values };
      for (const key of samplingKeys) {
        if (source[key] === undefined) delete candidate[key];
        else candidate[key] = source[key];
      }
      return replayAction(index, model.value, candidate, "compare")();
    }),
  );
}
function checkpointWork(id, work) {
  return navigator.locks
    ? navigator.locks.request(database.name + "/checkpoint/" + id, work)
    : work();
}
async function openFork(parent, child) {
  const pin = child.checkpoint;
  // Journal the unique pin name (the child ID) before sending the control
  // request. A reload can still consume or release it if the reply was lost.
  await remember(child);
  const { action, count } = child.parent;
  const draft =
    action === "edit"
      ? editable(parent.entries[count], child.settings)
      : action
        ? undefined
        : composerDraft();
  selectThread(child, draft);
  await historyMenu();
  if (pin) {
    try {
      const receipt = await checkpoint("POST", pin.model, child.id, parent.id);
      pin.position = receipt.position;
    } catch (error) {
      if (error.status) {
        pin.error = error.message;
        pin.absent = [400, 404, 503].includes(error.status);
      } else notice("Checkpoint unconfirmed · " + error.message, true);
    }
    try {
      await remember();
    } catch (error) {
      // Deletion can commit in another tab during the native pin request.
      if (await recordOrphanPin(database, child.id, pin.model)) {
        await checkpoint("DELETE", pin.model, child.id);
        await finishRelease(database, child.id);
      }
      throw error;
    }
    await historyMenu();
  }
  prompt.focus();
}
async function releaseCheckpoint() {
  const pin = thread.checkpoint;
  pin.release = true;
  await remember();
  if (!pin.absent) await checkpoint("DELETE", pin.model, thread.id);
  delete thread.checkpoint;
  try {
    await remember();
  } catch (error) {
    thread.checkpoint = pin;
    throw error;
  }
}
function drawBranch() {
  const box = byId("branch"),
    parent = thread.parent,
    pin = thread.checkpoint;
  box.replaceChildren();
  box.hidden = !parent;
  if (agentPending(thread) && !workers.has(thread) && !unfinished().size && thread.settings.agents) {
    box.hidden = false;
    box.append(button("Resume agent", () => wake(thread)));
  }
  if (!parent) return;
  if ([...byId("threads").options].some((option) => option.value === parent.id)) {
    const origin = button(
      parent.title,
      workspaceAction(() => openChat(parent.id)),
    );
    origin.title = "Open parent chat";
    box.append("Forked from ", origin);
  } else box.append("Forked from a deleted chat");
  const first = thread.entries.find(
    (e, i) =>
      i >= parent.count &&
      !e.compaction &&
      e.message?.role === "assistant" &&
      (!e.partial || e.stats?.usage),
  );
  if (first) {
    const usage = first.stats?.usage,
      cached = usage?.prompt_tokens_details?.cached_tokens;
    box.append(
      cached == null
        ? "Cache reuse unreported"
        : cached.toLocaleString() +
            " of " +
            usage.prompt_tokens.toLocaleString() +
            " input tokens reused",
    );
  } else if (!pin) box.append("From history");
  if (thread.entries.length === parent.count && ["retry", "compare"].includes(parent.action)) {
    box.append(
      button(
        parent.action === "compare" ? "Run comparison" : "Retry original prompt",
        guarded(() => submitTurn("replay")),
      ),
    );
  }
  if (!pin) return;
  if (pin.error && !pin.release) box.append("KV unavailable · " + pin.error);
  else if (!pin.release)
    box.append(
      pin.position == null
        ? "KV checkpoint unconfirmed"
        : "KV checkpoint · " +
            pin.position.toLocaleString() +
            (pin.position === 1 ? " token" : " tokens"),
    );
  const release = button(
    pin.release ? "Release checkpoint" : "Fork from history",
    workspaceAction(async () => {
      await releaseCheckpoint();
      await historyMenu();
      notice();
    }),
  );
  release.title = "Release KV cache";
  box.append(release);
}
function toolAction(call, work) {
  return guarded(async () => {
    if (unfinished().get(call.id) !== call) return;
    if (!(await withStop("Running " + call.function.name, "Stopped waiting", work))) return;
    notice();
    if (byId("auto-tools").checked && !unfinished().size) await submitTurn("continue");
  });
}
async function toolResult(call, content, display = {}, session = thread) {
  const message = { role: "tool", tool_call_id: call.id, content };
  toolTimers.delete(call);
  session.entries.push({ message, ...display });
  update(session);
  await remember(session);
}
async function runTool(entry, call, tool, signal, session = thread) {
  signal.throwIfAborted();
  const clock = toolTimers.get(call) || element("span"),
    start = performance.now();
  toolTimers.set(call, clock);
  const tick = () => {
    clock.textContent = "Running · " + Math.floor((performance.now() - start) / 1000) + " s";
  };
  tick();
  const timer = setInterval(tick, 1000);
  const display =
    tool.server || tool === codeTool
      ? { verbatim: true }
      : tool === imageTool
        ? { model: entry.imageModel }
        : {};
  let content, summary;
  try {
    const agent = agentTools.includes(tool);
    const argument = tool.server || agent
      ? call.function.arguments
      : toolArgument(call, tool.function.parameters.required[0]);
    if (agent) {
      const key = session.entries.indexOf(entry) + "." + entry.message.tool_calls.indexOf(call);
      content = await agents.invoke(session, call.function.name, agentArguments(call, tool), key);
      if (tool === agentTools[0]) await historyMenu();
    } else if (display.verbatim) {
      const result = tool.server
        ? await callMcp(tool, argument, signal)
        : await runJavaScript(argument, signal);
      content = result.text;
      display.failed = result.failed;
    } else if (tool === htmlTool) {
      display.html = argument;
      content = "";
    } else if (tool === compactTool) {
      if (entry.message.tool_calls.length !== 1) throw Error("Call compact_chat alone");
      summary = argument;
      content = "Summary received.";
    } else {
      display.image = await generateImage(display.model, argument, signal);
      signal.throwIfAborted();
      display.imagePrompt = argument;
      content = imageReference(session.entries.length + 1);
    }
  } catch (error) {
    if (!tool.server) signal.throwIfAborted();
    content = signal.aborted ? "Stopped waiting for MCP · " + tool.name : String(error);
    display.failed = true;
  } finally {
    clearInterval(timer);
    clock.textContent = "";
  }
  await toolResult(call, content, display, session);
  if (summary) await compactConversation(selectedModel(), settings(), signal, summary);
}
function showFiles() {
  byId("files").replaceChildren(
    ...attachments.map((file) => {
      const remove = button(partName(file) + " ×", () => {
        attachments = attachments.filter((other) => other !== file);
        if (file.type === "image" && file.name)
          prompt.value = prompt.value.replaceAll(file.name, "");
        showFiles();
      });
      remove.disabled = Boolean(active);
      return remove;
    }),
  );
  if (!acceptsFiles(selectedModel())) byId("files").append(incompatibleFiles);
  draftChanged();
}
function acceptsFiles(model) {
  return (
    !attachments.length ||
    (isChatModel(model) &&
      (model.input_modalities.includes("image") ||
        attachments.every((part) => part.type !== "image")))
  );
}
function composerDraft() {
  return { text: prompt.value, files: attachments, project: thread.project };
}
function selectThread(value, draft = drafts.get(value.id)) {
  inspectorToggle.ariaExpanded = "false";
  if (thread && thread !== value && (prompt.value || attachments.length))
    drafts.set(thread.id, composerDraft());
  else if (thread) drafts.delete(thread.id);
  if (thread !== value) releaseIdle(thread);
  thread = value;
  agents.live.set(value.id, value);
  if (!incognito) {
    setConversationLocation(value.revision ? "#session/" + value.id : "#project/" + project.id);
  }
  if (catalog.has(value.model)) models.value = value.model;
  else if (
    value.importedCount &&
    value.entries.at(-1)?.message &&
    !isChatModel(selectedModel())
  ) {
    const replacement = [...catalog.values()].find(isChatModel);
    if (replacement) models.value = replacement.id;
  }
  prompt.value = draft?.text || "";
  attachments = draft?.files || [];
  showFiles();
  selectModel();
  restoreSettings(value.settings);
  presetMenu();
  notice();
  redraw(true);
}
function userEntry(content) {
  return { message: { role: "user", content } };
}
function continuationInput() {
  return { ...userEntry("Continue."), automatic: true };
}
async function chatBody(model, entries, user, values, signal, replay = false, session = thread) {
  const tools = offeredTools(values);
  if (values.agents) {
    const spawn = tools[0] = structuredClone(agentTools[0]);
    const fields = spawn.function.parameters.properties;
    fields.model.enum = [...catalog.values()].filter(isChatModel).map((m) => m.id);
    const choices = await projectPresets(session);
    if (choices.length) fields.preset.enum = choices.map((p) => p.name);
    else delete fields.preset;
  }
  // Replays already contain the original input. A fresh tool-result continuation
  // can carry its own input note without changing any tool's returned value.
  const previous = entries.findLast((entry) => entry.message?.role === "assistant")?.settings;
  const update = !replay && toolChange(previous, tools);
  const input = update ? { ...(user || userEntry("")), toolUpdate: update } : user;
  const history = await messages(input ? [...entries, input] : entries, signal);
  if (values.system) history.unshift({ role: "system", content: values.system });
  const body = {
    messages: history,
    model: model.id,
    stream: true,
    stream_options: { include_usage: true },
    ...chatSettings(values),
  };
  if (tools.length) body.tools = tools;
  return { body, input };
}
function insertAtCursor(text) {
  prompt.setRangeText(text, prompt.selectionStart, prompt.selectionEnd, "end");
}
function composerMessage(text) {
  if (!attachments.length) return userEntry(text);
  const parts = text ? [{ type: "text", text }] : [];
  return userEntry(parts.concat(attachments));
}
function tokenReadout(id, measure) {
  const output = byId(id);
  let owner, previous, timer, controller;
  return (model, input) => {
    if (model === owner && input === previous) return;
    if (model !== owner) output.parentElement.hidden = !model;
    owner = model;
    previous = input;
    clearTimeout(timer);
    controller?.abort();
    const placeholder = input == null ? "—" : "…";
    if (output.value !== placeholder) output.value = placeholder;
    if (input == null) return;
    controller = new AbortController();
    const { signal } = controller;
    timer = setTimeout(async () => {
      try {
        const count = await measure(model, input, signal);
        if (!signal.aborted) output.value = count.toLocaleString();
      } catch (error) {
        if (!signal.aborted) {
          const title = "Token count unavailable";
          const detail = button("n/a", () => ask(title, [element("p", error.message)]));
          detail.title = detail.ariaLabel = title + " · " + error.message;
          output.replaceChildren(detail);
        }
      }
    }, 350);
  };
}
async function countText(model, content, signal) {
  const result = await (await post("/tokenize", { model: model.id, content }, signal)).json();
  return result.tokens.length;
}
const systemTokens = tokenReadout("system-tokens", countText);
const templateTokens = tokenReadout("template-tokens", countText);
const promptTokens = tokenReadout("prompt-tokens", async (model, draft, signal) => {
  const values = settings();
  const entry = composerMessage(userText(draft.text, values));
  const { body } = await chatBody(model, thread.entries, entry, values, signal);
  signal.throwIfAborted();
  return inputTokens(body, signal);
});
async function inputTokens(body, signal) {
  return (await (await post(chat + "/input_tokens", body, signal)).json()).input_tokens;
}
function canCompact(model) {
  return (
    isChatModel(model) &&
    !waitingForTools &&
    thread.entries.some((e) => e.message && !e.partial)
  );
}
async function compactConversation(model, values, signal, summary, automatic = false) {
  const source = thread;
  const handoff = userEntry(summaryPrompt(values));
  const { body } = await chatBody(model, source.entries, handoff, values, signal, true);
  notice("Compacting…");
  let capture;
  if (summary === undefined) {
    const { stream_options, max_tokens, stop, ...request } = body;
    request.stream = false;
    if (request.tools) request.tool_choice = "none";
    capture = recordRequest(source.entries, request);
    // A separate request leaves the original chat's named KV endpoint intact.
    const result = await (await post(chat, request, signal)).json();
    const choice = result.choices?.[0];
    summary = choice?.message?.content;
    if (choice?.finish_reason !== "stop" || choice.message.tool_calls?.length || !summary?.trim())
      throw Error("Incomplete compaction summary");
  }
  const child = forkSession(source, source.entries.length, model.id, values);
  child.title = "Compact · " + source.title;
  child.named = true;
  const reply = {
    compaction: true,
    request: capture,
    message: { role: "assistant", content: summary },
    model: model.id,
    settings: values,
  };
  child.entries.push(handoff, reply);
  let receipt = "Compacted";
  if (model.loom.input_tokens) {
    const next = await chatBody(model, [handoff, reply], handoff, values, signal, true);
    const [before, after] = await Promise.all([
      inputTokens(body, signal),
      inputTokens(next.body, signal),
    ]);
    if (after >= before) {
      if (automatic) return false;
      throw Error("Summary would not shorten this chat");
    }
    receipt += " · " + before.toLocaleString() + " → " + after.toLocaleString() + " input tokens";
  }
  signal.throwIfAborted();
  await openFork(source, child);
  notice(receipt);
  return true;
}
async function autoCompact(model, values, body, signal) {
  if (
    !values.compactAt ||
    !model.loom.input_tokens ||
    !model.context_length ||
    !canCompact(model) ||
    thread.entries.at(-1)?.compaction
  )
    return false;
  if ((await inputTokens(body, signal)) < (model.context_length * Number(values.compactAt)) / 100)
    return false;
  return compactConversation(model, values, signal, undefined, true);
}
function updateDeleteAction() {
  byId("delete-chat").disabled = !byId("draft-chat").hidden && !prompt.value && !attachments.length;
}
function draftChanged() {
  const text = prompt.value.trim(),
    command = commands.get(text);
  updateDeleteAction();
  const model = selectedModel(),
    route = model?.loom.endpoint;
  const ready =
    !waitingForTools &&
    !thread?.checkpoint?.error &&
    acceptsFiles(model) &&
    route &&
    (text || attachments.length);
  byId("send").disabled = Boolean(operation()) || (command ? command.disabled : !ready);
  byId("send").textContent = command
    ? command.firstChild.textContent
    : route === images
      ? "Generate"
      : route === speech
        ? "Speak"
        : "Send";
  // A local command and its prefixes never enter a tokenizer request.
  const chatModel = route === chat ? model : null;
  const counting = !active && !(text && [...commands.keys()].some((key) => key.startsWith(text)));
  // Any edit may change history, attachments, tools, or framing. The raw
  // fields reuse a completed or pending count when their model and text match.
  const prepared = chatModel?.loom.input_tokens ? model : null;
  promptTokens(prepared, prepared && counting && ready ? { text } : null);
  const raw = chatModel?.loom.tokenize ? model : null;
  const fields = raw && counting && byId("prompt-options").open;
  systemTokens(raw, (fields && byId("system").value) || null);
  templateTokens(raw, (fields && userText(text, { template: byId("template").value })) || null);
}
function beginReply(model, session = thread) {
  const start = performance.now(),
    stats = { model: model.id, arrivals: [] };
  const kind =
    model.loom.endpoint === chat ? "text" : model.loom.endpoint === images ? "image" : "audio";
  const activity = watchReplyStats(stats, start, kind, (...args) => {
    if (session === thread) metrics(...args);
  });
  const row = card("assistant");
  row.firstChild.textContent += "  /  " + model.id;
  row.append(activity.node);
  if (session === thread) appendReply(row);
  return { stats, start, activity, row };
}
async function generateText(session, body, signal, values, response, turn) {
  const { stats, start, activity, row } = turn;
  const follow = followingLatest();
  const message = { role: "assistant", content: "" };
  const entry = {
    message,
    model: body.model,
    request: recordRequest(session.entries, body),
    settings: values,
    stats,
    offeredHTML: values.htmlTool,
    imageModel: values.imageModel,
    partial: true,
  };
  if (session.pendingPeer) {
    entry.against = session.pendingPeer;
    delete session.pendingPeer;
  }
  const content = document.createTextNode(""), reasoning = document.createTextNode("");
  const reason = disclosure("Reasoning", reasoning);
  row.append(reason, element("div", content, "prose"), activity.node);
  reason.hidden = true;
  const visible = comparisonRow(row, stats, entry.against, session.entries.length);
  liveRows.set(session, visible);
  if (session === thread) appendReply(visible, follow);
  let paint, finish;
  const calls = [];
  function flush() {
    paint = 0;
    const pinned = session === thread && followingLatest();
    content.appendData(message.content.slice(content.length));
    if (message.reasoning_content) {
      reason.hidden = false;
      reasoning.appendData(message.reasoning_content.slice(reasoning.length));
    }
    if (pinned) showLatest();
  }
  try {
    for await (const chunk of chatChunks(response)) {
      const elapsed = performance.now() - start;
      stats.elapsed = elapsed;
      if (stats.arrivals.length === 128) stats.arrivals.shift();
      stats.arrivals.push(elapsed);
      if (chunk.usage) stats.usage = chunk.usage;
      const choice = chunk.choices[0];
      const delta = choice?.delta;
      if (delta?.content || delta?.reasoning_content || delta?.tool_calls?.length)
        stats.firstDelta ??= elapsed;
      if (delta?.content) {
        stats.firstText ??= elapsed;
        message.content += delta.content;
      }
      if (delta?.reasoning_content) {
        message.reasoning_content = (message.reasoning_content || "") + delta.reasoning_content;
      }
      if (delta?.tool_calls) appendCalls(calls, delta.tool_calls);
      activity.stream(chunk.id, delta, calls.at(-1)?.function.name);
      if (choice?.finish_reason) finish = choice.finish_reason;
      if (!paint) paint = requestAnimationFrame(flush);
    }
    if (!finish) throw Error("Missing finish reason");
    if (calls.length) {
      if (
        calls.some((call) => !call.id || !call.function.name) ||
        new Set(calls.map((call) => call.id)).size !== calls.length
      )
        throw Error("Incomplete tool call ID");
      message.tool_calls = calls;
    }
    stats.finish = finish;
    entry.partial = calls.length > 0 && finish !== "tool_calls";
    if (entry.partial) entry.problem = "Skipped incomplete tool calls · " + finish;
  } catch (error) {
    entry.problem = signal.aborted ? "Stopped · partial answer" : error.message;
    throw error;
  } finally {
    cancelAnimationFrame(paint);
    liveRows.delete(session);
    if (signal.reason !== "pagehide") session.entries.push(entry);
    activity.end();
  }
  return entry;
}
// A foreground chat and a delegated session publish the same assistant turn,
// execute its granted siblings, then continue with their committed result order.
async function textStep(session, values, response, turn, signal, automatic, body, pin) {
  const entry = await generateText(session, body, signal, values, response, turn);
  if (pin) pin.release = true;
  const calls = entry.message.tool_calls;
  if (!automatic || entry.partial || !calls?.length) return false;
  if (session.checkpoint?.release) await releaseCheckpoint();
  else await remember(session);
  update(session);
  const first = session.entries.length;
  const jobs = calls.map(async (call) => {
    const tool = executableTool(entry, call, session);
    if (tool && (!tool.server || tool.auto)) await runTool(entry, call, tool, signal, session);
  });
  for (const job of await Promise.allSettled(jobs))
    if (job.status === "rejected") throw job.reason;
  signal.throwIfAborted();
  if (unfinished(session).size) return false;
  body.messages.push(entry.message, ...session.entries.slice(first).map((entry) => entry.message));
  return true;
}

function wake(session) {
  if (!session.settings.agents || !agentPending(session) || workers.has(session) ||
      (session === thread && active) || unfinished(session).size) return;
  const controller = new AbortController();
  workers.set(session, controller);
  guarded(async () => {
    const signal = controller.signal;
    try {
      while (agentPending(session)) {
        // A saved answer only needs its receipt delivered. An accepted input
        // needs inference. Unanswered tool calls always wait for a user.
        const reply = agentReply(session);
        if (reply) {
          await agents.finish(session, reply);
          if (signal.aborted) break;
          continue;
        }
        const model = catalog.get(session.model), values = { ...session.settings, compactTool: false };
        acceptMail(session);
        // Claim the revision before running inference or any model tools.
        await remember(session);
        update(session);
        try {
          if (!isChatModel(model)) throw Error("Chat model unavailable: " + session.model);
          const { body, input } = await chatBody(model, session.entries, null, values, signal, false, session);
          if (input) session.entries.push(input);
          const headers = incognito ? {} : { "X-Loom-Session": session.id };
          let more;
          do {
            const response = await post(chat, body, signal, headers);
            more = await textStep(session, values, response, beginReply(model, session),
              signal, values.autoTools !== false, body);
          } while (more);
        } catch (error) {
          if (signal.reason === "pagehide") return;
          if (!session.entries.at(-1)?.problem)
            session.entries.push({ role: "assistant", problem: signal.aborted ? "Stopped" : error.message });
        }
        await remember(session);
        update(session);
        if (unfinished(session).size && !agentReply(session)) break;
      }
    } finally {
      workers.delete(session);
      if (session !== thread) releaseIdle(session);
      update(session);
      await historyMenu();
    }
  })();
}
async function submitTurn(mode = "send", spoken) {
  const voiceTurn = mode === "voice";
  if ((operation() && !voiceTurn) || unfinished().size) return;
  const continuation = mode === "continue" || mode === "replay";
  const pin = thread.checkpoint?.release ? undefined : thread.checkpoint;
  if (pin?.error) throw Error("Choose Fork from history");
  if (mode === "continue") {
    const index = thread.entries.findLastIndex(
      (entry) => !entry.partial && entry.message?.tool_calls?.length,
    );
    const owner = index < (thread.importedCount || 0) ? models.value : thread.entries[index]?.model;
    if (!isChatModel(catalog.get(owner)))
      throw Error("Select a chat model");
    if (models.value !== owner) {
      models.value = owner;
      selectModel();
    }
  }
  const model = selectedModel(),
    route = model?.loom.endpoint;
  if (!modes.has(route)) throw Error("Select a model");
  if (pin && pin.model !== model.id)
    throw Error("Release checkpoint to switch models");
  const draft = voiceTurn ? spoken : prompt.value,
    input = draft.trim(),
    files = voiceTurn ? [] : attachments;
  if (!continuation && !input && !files.length) return;
  if (mode === "send" && !acceptsFiles(model)) throw Error(incompatibleFiles);
  const values = mode === "replay" ? { ...thread.settings, mcp: mcpSettings().mcp } : settings();
  const text = route === chat ? userText(input, values) : input;
  thread.settings = values;
  if (route === speech) requireVoice();
  const controller = voiceTurn ? active : new AbortController();
  inspectorToggle.ariaExpanded = "false";
  active = controller;
  controls();
  showFiles();
  notice("Working…");
  showLatest();
  let turn = beginReply(model),
    admitted = false;
  const before = thread.entries.length;
  try {
    let inputEntry = continuation
      ? mode === "continue" && thread.entries.at(-1)?.compaction
        ? continuationInput()
        : null
      : voiceTurn
        ? userEntry(text)
        : route === chat
          ? composerMessage(text)
          : { role: "user", text };
    let body, headers, response;
    if (route === chat) {
      let request = await chatBody(
        model,
        thread.entries,
        inputEntry,
        values,
        controller.signal,
        mode === "replay",
      );
      if (
        !pin &&
        mode !== "replay" &&
        (await autoCompact(model, values, request.body, controller.signal))
      ) {
        inputEntry ??= continuationInput();
        request = await chatBody(model, thread.entries, inputEntry, values, controller.signal);
      }
      body = request.body;
      headers = incognito ? {} : { "X-Loom-Session": thread.id };
      response = await post(
        chat,
        body,
        controller.signal,
        pin ? { ...headers, "X-Loom-Checkpoint": thread.id } : headers,
      );
      inputEntry = request.input;
      admitted = true;
    }
    if (inputEntry) {
      controller.signal.throwIfAborted();
      thread.entries.push(inputEntry);
      if (!continuation) {
        if (draft !== text) inputEntry.draft = draft;
        delete thread.pendingPeer;
        const title = (input || (files.length ? partName(files[0]) : "")).slice(0, 64);
        if (!thread.named && (!before || thread.parent?.count === before))
          thread.title = (thread.parent ? "Fork · " : "") + title;
        thread.model = model.id;
        if (!voiceTurn) {
          if (prompt.value === draft) prompt.value = "";
          attachments = [];
          showFiles();
        }
      }
      redraw();
      if (route !== chat) appendReply(turn.row);
    }
    if (route === chat) {
      const automatic =
        byId("auto-tools").checked && !(mode === "replay" && thread.parent?.action === "compare");
      for (;;) {
        const source = thread;
        if (!(await textStep(source, values, response, turn, controller.signal, automatic, body, pin))) break;
        if (thread !== source || (await autoCompact(model, values, body, controller.signal))) {
          const request = await chatBody(
            model,
            thread.entries,
            continuationInput(),
            values,
            controller.signal,
          );
          body = request.body;
          headers = incognito ? {} : { "X-Loom-Session": thread.id };
          thread.entries.push(request.input);
          await remember();
          redraw();
        }
        turn = beginReply(model);
        notice("Continuing with tool results…");
        response = await post(chat, body, controller.signal, headers);
      }
    } else if (route === images) {
      const image = await generateImage(model.id, text, controller.signal, values);
      thread.entries.push({
        role: "assistant",
        model: model.id,
        settings: values,
        image,
        imagePrompt: text,
        stats: turn.stats,
      });
      turn.stats.finish = "image";
    } else {
      await speak(model.id, text, values, controller.signal, (frames) => {
        turn.stats.frames = frames;
      });
      turn.stats.finish = "played";
      thread.entries.push({
        role: "assistant",
        model: model.id,
        settings: values,
        text: "Played " + turn.stats.frames + " PCM frames",
        stats: turn.stats,
      });
    }
    notice();
  } catch (error) {
    let problem = controller.signal.aborted ? "Stopped waiting" : error.message;
    if (pin && !pin.release) {
      if (!admitted && error.message.includes("does not extend the named checkpoint"))
        problem =
          "Prefix changed · restore settings or fork from history";
      if (!admitted && error.status === 404) pin.error = problem;
      if (admitted) {
        thread.entries.length = before;
        thread.previewSizes = previewPrefix(thread, before);
        if (!prompt.value) prompt.value = draft;
        if (!voiceTurn) attachments = files;
      }
    }
    if (route !== chat)
      thread.entries.push({
        role: "assistant",
        model: model.id,
        settings: values,
        problem,
        stats: turn.stats,
      });
    if (mode === "replay" && thread.entries.length === before) {
      thread.entries.push({
        message: { role: "assistant", content: "" },
        model: model.id,
        settings: values,
        partial: true,
        problem,
        stats: turn.stats,
        against: thread.pendingPeer,
      });
      delete thread.pendingPeer;
    }
    notice(problem, !controller.signal.aborted);
    if (voiceTurn) {
      if (!admitted && !prompt.value) prompt.value = draft;
      throw error;
    }
  } finally {
    turn.activity.end();
    try {
      if (thread.checkpoint?.release) await releaseCheckpoint();
      else await remember();
      const reply = agentReply(thread);
      if (reply && !unfinished().size) await agents.finish(thread, reply);
      await historyMenu();
    } finally {
      if (!voiceTurn) active = undefined;
      if (!controller.signal.aborted) wake(thread);
      redraw();
      showFiles();
    }
  }
}
// The Stop button owns one foreground operation. A voice turn borrows this
// controller while the call owns its microphone and audio context.
async function withStop(starting, stopped, work) {
  if (active) return;
  const controller = new AbortController();
  active = controller;
  controls();
  notice(starting);
  try {
    await work(controller.signal);
    controller.signal.throwIfAborted();
    return true;
  } catch (error) {
    if (!controller.signal.aborted) throw error;
    notice(stopped);
  } finally {
    active = undefined;
    controls();
  }
}
async function voiceChat() {
  if (active) return;
  const values = settings();
  requireVoice();
  return withStop("Opening microphone…", "Voice chat ended", async (signal) => {
    inspectorToggle.ariaExpanded = "false";
    const context = new AudioContext();
    let stream;
    try {
      await context.resume();
      stream = await microphone(signal);
      const [track] = stream.getAudioTracks();
      for (;;) {
        signal.throwIfAborted();
        track.enabled = true;
        notice("Voice chat · listening");
        const recording = await record(null, signal, () => {}, { stream, context });
        track.enabled = false;
        notice("Voice chat · transcribing");
        const text = await transcribe(values.recognizer, recording, signal);
        if (!text.trim()) continue;
        await submitTurn("voice", text);
        const reply = thread.entries.findLast((entry) => entry.message?.role === "assistant");
        if (reply?.message.tool_calls?.length || !reply?.message.content) {
          notice("Voice paused · continue in chat");
          break;
        }
        notice("Voice chat · speaking");
        await speak(values.reader, reply.message.content, values, signal, () => {}, context);
      }
    } finally {
      stream?.getTracks().forEach((track) => track.stop());
      await context.close();
    }
  });
}
function requireVoice() {
  const voice = byId("voice");
  if (voice.value.trim()) return;
  byId("audio-settings").open = true;
  if (inspectorToggle.offsetWidth) inspectorToggle.ariaExpanded = "true";
  voice.focus();
  throw Error("Enter a voice ID");
}
async function readAloud(text) {
  if (active) return;
  requireVoice();
  const values = settings();
  return withStop("Reading aloud…", "Playback stopped", async (signal) => {
    const frames = await speak(values.reader, text, values, signal, () => {});
    notice("Read aloud · " + frames.toLocaleString() + " frames played");
  });
}
async function dictate(file) {
  if (endRecording) {
    if (!file) endRecording();
    return;
  }
  if (active) return;
  const finish = file
    ? null
    : new Promise((resolve) => {
        endRecording = resolve;
      });
  const model = byId("recognizer").value;
  return withStop(
    file ? "Transcribing…" : "Opening microphone…",
    "Dictation cancelled",
    async (signal) => {
      try {
        const audio =
          file ||
          (await record(finish, signal, (frames) => notice("Recording · " + frames + " samples")));
        endRecording = undefined;
        controls();
        notice("Transcribing…");
        const text = await transcribe(model, audio, signal);
        insertAtCursor(text);
        prompt.focus();
        notice("Dictation inserted · " + model);
      } finally {
        endRecording = undefined;
      }
    },
  );
}
function exportChat() {
  return withStop("Preparing download…", "Export cancelled", async (signal) => {
    const link = await conversationDownload(thread, signal);
    notice(link);
    link.click();
  });
}
function compactChat() {
  const model = selectedModel();
  return withStop("Compacting…", "Compaction stopped", (signal) =>
    compactConversation(model, settings(), signal),
  );
}
const commands = new Map();

async function startChat() {
  selectThread(newThread());
  await historyMenu();
  prompt.focus();
}

const switchChat = workspaceAction((id) => (id === "+" ? startChat() : openChat(id)));
const rename = workspaceAction(async (name) => {
  thread.title = name;
  thread.named = true;
  await remember();
  await historyMenu();
});
function findHistory() {
  if (active) return;
  findChats(
    async (needle) =>
      (incognito
        ? [...privateChats.values()].filter(
            (row) =>
              row.title.toLowerCase().includes(needle) ||
              row.entries.some((entry) => entryText(entry).toLowerCase().includes(needle)),
          )
        : await searchSessions(database, project.id, needle)
      ).sort(chatOrder),
    switchChat,
    chatTitle,
  );
}

function chooseFiles(id, accept) {
  const picker = byId(id);
  picker.onchange = () => {
    const files = [...picker.files];
    picker.value = "";
    if (files.length) accept(files);
  };
}

async function selectProject(id) {
  await projectMenu(id);
  selectThread(newThread());
  await historyMenu();
}
const switchProject = workspaceAction(selectProject);

const newProject = workspaceAction(async (name) => {
  await selectProject((await createProject(database, name)).id);
  prompt.focus();
});
async function releaseDeletedPins() {
  const pending = await pendingReleases(database);
  const failures = [];
  for (const pin of pending) {
    try {
      await checkpointWork(pin.id, async () => {
        await checkpoint("DELETE", pin.model, pin.id);
        await finishRelease(database, pin.id);
      });
    } catch (error) {
      failures.push(error.message);
    }
  }
  if (failures.length) {
    notice("KV checkpoint release pending · " + failures[0] + " ", true);
    byId("notice").append(
      button(
        "Retry release",
        workspaceAction(async () => {
          notice();
          await releaseDeletedPins();
        }),
      ),
    );
  }
}
const deleteSelected = workspaceAction(async (projectId, chatId, message) => {
  const listed = [
    ...byId("threads").querySelectorAll("optgroup[id] option"),
  ].map((option) => option.value);
  const index = listed.indexOf(chatId);
  const adjacent = chatId && (listed[index + 1] || listed[index - 1]);
  for (const [id, session] of agents.live)
    if (chatId ? id === chatId : session.project === projectId) {
      workers.get(session)?.abort();
      agents.live.delete(id);
    }
  if (incognito) privateChats.delete(chatId);
  else {
    await deleteFromWorkspace(database, projectId, chatId);
    await projectMenu(projectId);
  }
  const next = adjacent && await getChat(adjacent);
  if (next && next.title === thread.title && chatLabels.has(next.id))
    message += " · Now showing " + chatTitle(next);
  selectThread(next || newThread());
  for (const [id, draft] of drafts)
    if (chatId ? id === chatId : draft.project === projectId) drafts.delete(id);
  notice(message);
  await restoreChat();
  prompt.focus();
  if (!incognito) await releaseDeletedPins();
});
function askDelete(wholeProject) {
  const projectId = project?.id,
    chatId = wholeProject ? undefined : thread.id;
  const draft = !wholeProject && !byId("draft-chat").hidden;
  const name = wholeProject ? project.name : chatTitle(thread);
  const action = wholeProject ? "Delete project" : draft ? "Discard draft" : "Delete chat";
  const title = draft ? "Discard this draft?" : "Delete “" + name + "”?";
  let detail = wholeProject
    ? "Removes all chats in this project."
    : draft
      ? "Clears text and attachments."
      : "Forks keep their inherited messages.";
  if (chatLabels.get(chatId)?.shared)
    detail = "Shared chat title. " + detail;
  const message = draft
    ? "Draft discarded"
    : (wholeProject ? "Project deleted · " : "Chat deleted · ") + name;
  ask(title, [element("p", detail)], action, () => deleteSelected(projectId, chatId, message), true);
}

async function changeProject(change) {
  if (incognito) change(project);
  else project = await updateProject(database, project.id, change);
}

function presetMenu(selected = "") {
  const select = byId("presets");
  select.replaceChildren(
    new Option("Choose a preset…", ""),
    ...(project.presets || []).map((preset) => new Option(preset.name, preset.name)),
  );
  select.value = selected;
}

const attachFiles = workspaceAction(async (files, paste) => {
  const model = selectedModel();
  if (!isChatModel(model)) throw Error("Select a chat model");
  const parts = await Promise.all(
    files.map((file) => attachment(file, model.input_modalities.includes("image"))),
  );
  if (paste) insertAtCursor(namePastedImages(parts, attachments));
  attachments = attachments.concat(parts);
  showFiles();
  notice();
});

export function openConversation() {
  for (const [name, id, run] of [
    ["/export", "export-chat", exportChat],
    ["/compact", "compact", compactChat],
  ]) {
    const control = byId(id);
    commands.set(name, control);
    control.onclick = guarded(async () => {
      const source = thread.id;
      await run();
      const saved = drafts.get(source);
      if (saved?.text.trim() === name) saved.text = "";
      if (prompt.value.trim() === name) {
        prompt.value = "";
        draftChanged();
      }
    });
  }
  byId("compose").onsubmit = (event) => {
    event.preventDefault();
    const command = commands.get(prompt.value.trim());
    if (command) command.click();
    else guarded(submitTurn)();
  };
  byId("agents").onchange = byId("compact-tool").onchange = () => redraw();
  byId("mcp").onclick = workspaceAction(async () => {
    const draft = await manageMcp();
    if (!draft) return;
    restoreMcp({ mcp: draft });
    thread.settings = { ...thread.settings, mcp: mcpSettings().mcp };
    await remember();
    await historyMenu();
    notice("MCP tools saved to chat");
  });
  byId("import-chat").onclick = () => byId("import-file").click();
  inspectorToggle.onclick = () => {
    const open = inspectorToggle.ariaExpanded !== "true";
    inspectorToggle.ariaExpanded = String(open);
    if (open) byId("inspector").focus({ preventScroll: true });
  };
  prompt.oninput = draftChanged;
  document.querySelector("aside").addEventListener("input", draftChanged);
  byId("prompt-options").ontoggle = draftChanged;
  byId("new").onclick = workspaceAction(startChat);
  byId("undo").onclick = workspaceAction(() => editTurn(lastUserTurn()));
  byId("threads").onchange = (event) => {
    const choice = event.target.value;
    event.target.value = thread.id;
    if (choice === "-") askDelete(false);
    else if (choice === "find") findHistory();
    else if (choice === "rename") askName("Rename chat", thread.title, "Rename", rename);
    else if (choice === "pin")
      workspaceAction(async () => {
        thread.pinned = !thread.pinned;
        await remember();
        await historyMenu();
      })();
    else if (choice === "import") byId("import-chat").click();
    else switchChat(choice);
  };
  chooseFiles(
    "import-file",
    workspaceAction(async ([file]) => {
      notice("Reading " + file.name + "…");
      const session = await conversationImport(file, project.id);
      await remember(session);
      selectThread(session);
      await historyMenu();
      notice("Imported · " + session.title);
    }),
  );
  byId("projects").onchange = (event) => {
    const id = event.target.value;
    event.target.value = project.id;
    if (id === "-") askDelete(true);
    else if (id === "+") askName("New project", "", "Create", newProject, 90);
    else switchProject(id);
  };
  byId("save-settings").onclick = guarded(async () => {
    const selected = thread;
    thread.settings = settings();
    thread.model = models.value;
    await remember();
    if (thread === selected) {
      await historyMenu();
      notice(incognito ? "Settings applied" : "Chat settings saved");
    }
  });
  byId("defaults").onclick = workspaceAction(async () => {
    const values = settings();
    await changeProject((row) => {
      row.settings = values;
    });
    notice("Defaults saved");
  });
  byId("presets").onchange = () => {
    const preset = project.presets?.find((item) => item.name === byId("presets").value);
    if (preset) {
      if (catalog.has(preset.model) && !models.disabled) {
        models.value = preset.model;
        selectModel();
      }
      restoreSettings(preset.settings);
      notice("Applied · " + preset.name);
    }
    controls();
  };
  byId("new-preset").onclick = guarded(() => {
    const values = settings();
    askName(
      "Save named preset",
      "",
      "Save",
      workspaceAction(async (name) => {
        await changeProject((row) => {
          const presets = (row.presets ??= []);
          if (presets.some((item) => item.name === name))
            throw Error("Preset name in use");
          presets.push({ name, model: models.value, settings: values });
        });
        presetMenu(name);
        notice("Preset saved · " + name);
      }),
    );
  });
  byId("remove-preset").onclick = () => {
    const name = byId("presets").value;
    ask(
      "Remove preset “" + name + "”?",
      [],
      "Remove",
      workspaceAction(async () => {
        await changeProject((row) => {
          row.presets = (row.presets || []).filter((preset) => preset.name !== name);
        });
        presetMenu();
        notice("Preset removed");
      }),
    );
  };
  chooseFiles("upload", attachFiles);
  prompt.onpaste = (event) => {
    const files = [...event.clipboardData.files].filter((file) => file.type.startsWith("image/"));
    if (!files.length) return;
    event.preventDefault();
    if (active) notice("Attach after this turn", true);
    else attachFiles(files, true);
  };
  for (const type of ["dragover", "drop"])
    byId("compose").addEventListener(type, (event) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      if (type === "drop") attachFiles([...event.dataTransfer.files]);
    });
  byId("mic").onclick = guarded(() => dictate());
  chooseFiles(
    "recording",
    guarded(([file]) => dictate(file)),
  );
  byId("voice-chat").onclick = guarded(voiceChat);
  byId("refresh").onclick = guarded(discover);
  byId("stop").onclick = () => operation()?.abort?.();
  models.onchange = () => {
    selectModel();
    showFiles();
  };
  document.addEventListener("keydown", (event) => {
    if (document.querySelector("dialog[open]")) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      findHistory();
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !byId("send").disabled) {
      event.preventDefault();
      byId("compose").requestSubmit();
    } else if (event.key === "Escape") {
      if (operation()) operation().abort?.();
      else if (inspectorToggle.ariaExpanded === "true" && inspectorToggle.offsetWidth) {
        inspectorToggle.ariaExpanded = "false";
        inspectorToggle.focus();
      }
    }
  });
  guarded(async () => {
    let missing;
    if (incognito) {
      project = { id: "private", name: "Incognito", settings: {} };
      document.querySelector("main").spellcheck = false;
      for (const field of document.querySelectorAll("input, textarea")) field.autocomplete = "off";
      for (const key of ["project-picker", "defaults"]) byId(key).hidden = true;
      thread = newThread();
    } else {
      database = await openWorkspace();
      const [kind, id] = location.hash.slice(1).split("/");
      if (kind === "session" && id) {
        thread = await readSession(database, id);
        if (!thread) missing = "chat";
      }
      await projectMenu(thread?.project ?? (kind === "project" ? id : "local"));
      if (kind === "project" && id && id !== project.id) missing = "project";
      thread ??= newThread();
    }
    await loadMcp(database);
    await discover();
    selectThread(thread);
    await restoreChat();
    if (incognito) notice("Incognito · this tab only");
    if (missing) notice("Deleted " + missing);
    const main = document.querySelector("main");
    main.inert = false;
    main.ariaBusy = "false";
    if (!incognito) await releaseDeletedPins();
  })();
  window.addEventListener("pagehide", () => {
    active?.abort?.();
    for (const controller of workers.values()) controller.abort("pagehide");
    for (const cancel of [promptTokens, systemTokens, templateTokens]) cancel(null, null);
  });
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    if (incognito) location.reload();
    else draftChanged();
  });
}
