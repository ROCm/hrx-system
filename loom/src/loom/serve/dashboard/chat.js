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
  legacyImageReceipt,
  messages,
  offeredTools,
  post,
  postJSON,
  recordRequest,
  summaryPrompt,
  toolArgument,
  toolChange,
  unfinished,
  waitTool,
} from "./wire.js";
import { acceptMail, address, agentControls, agentPending, agentReply, agentSessions, agentWaiting, receiveImages, resumeWait, settleInterruption, waitEnds, waitingMessage } from "./agents.js";
import { familyActivity, foldEvent, receiptRow, showWaitClocks } from "./agent-view.js";
import { runJavaScript } from "./code.js";
import { chatHistory } from "./history.js";
import { conversationDownload, conversationImport } from "./export.js";
import { callMcp, loadMcp, manageMcp, mcpSettings, offeredMcp, restoreMcp } from "./mcp.js";
import { drawTurns, metrics, savedReplyStats, timingButton, watchReplyStats } from "./reply-stats.js";
import {
  appendImage,
  byId,
  button,
  copyButton,
  debounce,
  disclosure,
  element,
  formatted,
  preview,
  releaseURLs,
  resizeGrip,
  toolOutput,
} from "./view.js";
import { microphone, speak, record, transcribe } from "./audio.js";
import { conversationLocation, incognito, setConversationLocation } from "./topbar.js";
import {
  attachment, editable, entryContent, entryText, imageReference, isUserTurn, mailEnvelope, namePastedImages, partName,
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

const viewport = byId("conversation-log"), transcript = byId("transcript"),
  prompt = byId("prompt"),
  models = byId("model"),
  threads = byId("threads"),
  draftChat = byId("draft-chat");
const presetPicker = byId("presets");
const recognizer = byId("recognizer");
const mic = byId("mic");
const sendButton = byId("send"), stopButton = byId("stop");
const composer = byId("compose");
const workspace = document.querySelector("main");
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
let chats = chatHistory([]);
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
function newThread(id) {
  return emptySession(project.id, project.settings, id);
}
async function remember(selected = thread) {
  const first = incognito ? !privateChats.has(selected.id) : !selected.revision;
  if (incognito) {
    selected.updated = Date.now();
    privateChats.set(selected.id, selected);
  } else await saveSession(database, selected);
  waitControl.watch(selected);
  if (first && thread === selected && conversationLocation().id === selected.id)
    setConversationLocation(selected.id, undefined, true);
}
const load = (id) => incognito ? privateChats.get(id) : readSession(database, id);
async function projectPresets(session) {
  const owner = project.id === session.project ? project : await projects(database, session.project);
  return owner?.presets || [];
}
const agents = agentSessions({
  load, save: remember, kick: wake, presets: projectPresets,
  interrupt: (...args) => waitControl.interrupt(...args),
  model(id) {
    if (!isChatModel(catalog.get(id))) throw Error("Unknown chat model: " + id);
    return id;
  },
});
const workers = new Map(), liveRows = new WeakMap();
const waitControl = agentControls({
  save: remember, kick: wake,
  controller: (session) => workers.get(session) || (session === thread && active?.abort && active),
  async restore(id) {
    const session = await getChat(id);
    if (session) {
      agents.live.set(id, session);
      waitControl.watch(session);
    }
  },
  error: (error) => notice(error.message, true),
});
const cancelWait = guarded(() => waitControl.cancelWait(thread, "Interrupted by user"));
const cancelWaitButton = button("Cancel wait", cancelWait);
let requestedPeer, deferredWake, traversing = false;
const activity = familyActivity(agents.live, (session) => workers.has(session) || (session === thread && !!active), (id) => {
  if (!active) return switchChat(id);
  requestedPeer = id;
  notice("Opening agent when this operation finishes");
});
const getChat = agents.get;
const operation = () => active || workers.get(thread);
function releaseIdle(session) {
  if (session && !workers.has(session) && !agentPending(session) && !session.deadline && !session.waitUntil) agents.live.delete(session.id);
}
function update(session) {
  if (session === thread) redraw();
  else drawActivity();
}

function chatTitle(row) {
  const suffix = chats.labels.get(row.id)?.suffix;
  return suffix ? row.title + " · #" + suffix : row.title;
}
const choiceTitle = (row) => (row.pinned ? "★ " : "") + chatTitle(row);
async function historyMenu(restore = false) {
  const selected = thread;
  const rows = incognito
    ? [...privateChats.values()].reverse()
    : await sessions(database, project.id);
  if (thread !== selected) return;
  if (restore) {
    const family = thread.family || thread.id;
    for (const row of rows) {
      if ((row.family || row.id) !== family) continue;
      if (row.waitUntil || row.deadline) waitControl.watch(agents.live.get(row.id) || row);
      if (row.interruption) wake(await getChat(row.id));
    }
  }
  rows.sort(chatOrder);
  chats = chatHistory(rows, thread, chats.labels);
  drawActivity();
  const peers = byId("agent-chats");
  peers.hidden = !chats.peers.length;
  peers.textContent = "Agents (" + chats.peers.length + ")…";
  draftChat.hidden = chats.labels.has(thread.id);
  draftChat.value = draftChat.hidden ? "" : thread.id;
  for (const group of threads.querySelectorAll("optgroup")) {
    const rows = chats.choices.filter((row) => !!row.pinned === (group.id === "pinned-chats"));
    selectChoices(
      rows.map((row) => [
        (row.family ? "Agent · " : "") + choiceTitle(row) + (row.checkpoint ? " · KV checkpoint" : ""),
        row.id,
      ]),
      group,
    );
    group.hidden = !rows.length;
  }
  byId("pin-chat").textContent = thread.pinned ? "Unpin" : "Pin";
  byId("delete-chat").textContent = draftChat.hidden ? "Delete chat…" : "Discard draft…";
  updateDeleteAction();
  threads.value = thread.id;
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
  selectChoices(options.map((item) => [item.name, item.id]), byId("project-list"));
  byId("projects").value = project.id;
}
function sizeActivity() {
  const box = byId("family-activity");
  const key = "loom-activity-height@" + endpoint("/").pathname;
  function preference(work) {
    if (incognito) return;
    try {
      return work(localStorage);
    } catch (error) {
      notice("Agent list size · " + error.message, true);
    }
  }
  const height = Number(preference((store) => store.getItem(key)));
  box.append(resizeGrip(box, {
    size: { height: Number.isSafeInteger(height) && height > 0 ? height : undefined },
    save: (size) => preference((store) => size ? store.setItem(key, size.height) : store.removeItem(key)),
  }, "--activity-height"));
}
const lastUserTurn = () => thread.entries.findLastIndex(isUserTurn);
function controls() {
  if (!active && deferredWake) {
    const session = deferredWake;
    deferredWake = undefined;
    wake(session);
  }
  // A manual tool can hand the workspace directly to its automatic reply.
  // Let that promise continuation claim its turn before consuming navigation.
  if (!active && !workspace.inert && (traversing || requestedPeer)) setTimeout(() => {
    if (active) return;
    if (traversing) return workspaceAction(restoreLocation)();
    if (!requestedPeer) return;
    const id = requestedPeer;
    requestedPeer = undefined;
    switchChat(id);
  });
  const model = selectedModel(),
    route = model?.loom.endpoint;
  const busy = Boolean(operation()),
    isChat = route === chat;
  waitingForTools = unfinished(thread).size !== 0;
  for (const field of document.querySelectorAll(
    "aside :is(input,textarea,select,button), " +
      "#transcript :is(button:not(.save-html,.copy,.agent-event),select.turn-picker), #files button, #model, .threadbar button:not(#inspector-toggle), #threads, #projects, #upload",
  ))
    field.disabled = busy;
  threads.disabled = sourceChat.disabled = !!active;
  models.disabled ||= waitingForTools || Boolean(thread.checkpoint && !thread.checkpoint.release);
  byId("undo").disabled = busy || lastUserTurn() < 0;
  const canSpeak = byId("reader").length > 0,
    canHear = recognizer.length > 0;
  function show(visible, ...ids) {
    for (const id of ids) byId(id).hidden = !visible;
  }
  const parked = agentWaiting(thread) && !waitingForTools && !thread.inbox?.length;
  cancelWaitButton.disabled = busy || !parked;
  stopButton.textContent = !busy && parked ? "Cancel wait" : "Stop";
  show(busy ? active !== workspaceBusy : parked, "stop");
  show(isChat, "attach", "token-setting", "tools-setting", "compact-settings", "sampling");
  show(isChat && model.supported_reasoning_levels?.length, "effort-setting");
  show(byId("image-tool").length > 1, "image-tool-setting");
  show(route === images || (isChat && byId("image-tool").value), "size-setting", "image-options");
  show(canSpeak || canHear, "audio-settings");
  show(isChat && canSpeak, "reader-setting");
  show(route === speech || (isChat && canSpeak), "speed-setting", "voice-setting");
  show(canHear, "recognizer-setting", "transcribe-file", "mic");
  show(isChat && canSpeak && canHear, "voice-chat");
  byId("compact").disabled = busy || !canCompact(model);
  byId("compact-at").disabled = busy || !model?.loom.input_tokens || !model.context_length;
  draftChanged();
  byId("voice-chat").disabled = busy || waitingForTools || !!thread.checkpoint?.error;
  mic.disabled = busy && !endRecording;
  mic.textContent = endRecording ? "Finish dictation" : "Dictate";
  byId("remove-preset").disabled = busy || !presetPicker.value;
}
function selectModel() {
  const model = selectedModel();
  const capacity = model?.context_length?.toLocaleString() || "";
  byId("context-window").hidden = !capacity;
  byId("context-limit").textContent = capacity;
  byId("count-label").textContent = capacity ? "Context" : "Input tokens";
  document.documentElement.style.setProperty("--count-width", Math.max(5, capacity.length) + "ch");
  selectChoices(
    [["Model default", ""], ...(model?.supported_reasoning_levels || []).map((level) => [level])],
    byId("effort"),
  );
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
  selectChoices(
    data
      .filter((model) => modes.has(model.loom?.endpoint))
      .map((model) => [model.id + " · " + modes.get(model.loom.endpoint), model.id]),
    models,
  );
  const preferred = [previous, thread.model, data.find(isChatModel)?.id];
  models.value = preferred.find((id) => modes.has(catalog.get(id)?.loom?.endpoint)) || models.value;
  for (const [id, route] of [
    ["recognizer", recognition],
    ["reader", speech],
    ["image-tool", images],
  ]) {
    const picker = byId(id),
      selected = picker.value;
    const options = data
      .filter((model) => model.loom?.endpoint === route)
      .map((model) => [model.id]);
    if (route === images) options.unshift(["Off", ""]);
    selectChoices(
      options, picker, catalog.get(selected)?.loom?.endpoint === route ? selected : undefined,
    );
  }
  if (!models.length && !recognizer.length)
    notice("Register a model and refresh");
  selectModel();
  if (unfinished(thread).size) redraw();
}
const stamp = (label) => element("span", label, "stamp");
function card(role, model) {
  const row = element("article");
  row.dataset.role = role;
  const label = role.toUpperCase() + (model ? "  /  " + model : "");
  row.append(element("div", stamp(label), "turn-heading"));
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
    entry.model,
  );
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
      if (part.type === "image") appendImage(row, part.file, undefined, part.name);
      else if (part.type === "document") row.append(disclosure(part.name, element("pre", part.text)));
      else {
        let text = part.text;
        if (part.mail) {
          const [, sender, body] = mailEnvelope.exec(text);
          if (part === content[0]) row.firstChild.firstChild.textContent = sender;
          else row.append(stamp(sender));
          text = body;
        }
        row.append(formatted(text, part, nextPreview));
      }
    }
  if (entry.image) appendImage(row, entry.image, entry.imagePrompt);
  if (entry.html !== undefined) row.append(preview(entry.html, nextPreview()));
  if (entry.problem) row.append(element("p", entry.problem, "failed"));
  else if (entry.stats?.finish === "length")
    row.append(element("p", "Output limit reached", "caption"));
  if (entry.failed) row.classList.add("failed");
  drawToolCalls(row, entry, pending);
  if (entry.stats && ((message?.role || entry.role) === "assistant" || entry.stats.timings))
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
function toolClock(call) {
  let clock = toolTimers.get(call);
  if (!clock) {
    clock = element("span", undefined, "reply-phase");
    clock.role = "timer";
    toolTimers.set(call, clock);
  }
  return clock;
}
function drawToolCalls(row, entry, pending) {
  for (const call of entry.message?.tool_calls || []) {
    const box = element("div", undefined, "tool");
    const tool = executableTool(entry, call);
    const { name } = call.function;
    let source = call.function.arguments;
    if (tool === codeTool) {
      try {
        source = toolArgument(call, "code");
      } catch (error) {
        box.append(element("div", error.message, "failed"));
      }
    }
    const details = disclosure(name + " · " + call.id, element("pre", source));
    box.append(details);
    if (pending.get(call.id) === call) {
      if (tool) {
        details.firstChild.append(" ", toolClock(call));
        details.open = tool === codeTool;
        const label = tool === imageTool
          ? "Generate · " + entry.imageModel
          : "Run · " + (tool.name || name);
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
      box.append(disclosure("Supply result", manual, submit));
    }
    row.insertBefore(box, row.querySelector(":scope > .reply-stats"));
  }
}
// Keep following across layout changes until the reader moves. Parked and
// idle rows remain reachable below the last active row.
let followedTop;
function latestPosition() {
  return Math.max(0, viewport.scrollTop + activity.bottom(transcript) - viewport.getBoundingClientRect().bottom);
}
function followingLatest() {
  if (activity.list.scrollTop) return false;
  if (viewport.scrollTop === followedTop) return true;
  const distance = latestPosition() - viewport.scrollTop;
  return distance >= -1 && distance < 36;
}
function drawActivity() {
  const follow = followingLatest();
  activity.draw(chats.peers, thread);
  if (follow) showLatest();
}
function comparisonRow(answer, stats, original, index) {
  if (!original) return answer;
  const pair = element("div", undefined, "comparison");
  for (const [name, row, data] of [
    ["Original", drawEntry(original, new Map(), index + "/original"), original.stats],
    ["Comparison", answer, stats],
  ]) {
    const section = element("section");
    const usage = data?.usage, cached = usage?.prompt_tokens_details?.cached_tokens;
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
  const versions = chats.alternatives.get(index);
  if (versions?.length) {
    const select = selectChoices([
      ["Alternatives (" + versions.length + ")", ""],
      ...versions.map((row) => [chatTitle(row), row.id]),
    ]);
    select.className = "turn-picker";
    select.ariaLabel = "Open an alternative";
    select.disabled = !!active;
    select.onchange = () => switchChat(select.value);
    actions.append(select);
  }
  return actions;
}
function showLatest() {
  activity.list.scrollTop = 0;
  viewport.scrollTop = latestPosition();
  followedTop = viewport.scrollTop;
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
  const receipts = new Map(), pending = unfinished(thread, receipts);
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
      // Settled tools keep their open disclosures as other agents report.
      if (entry.message?.tool_calls && row.querySelector(".tool textarea")) {
        for (const tool of row.querySelectorAll(":scope > .tool")) tool.remove();
        drawToolCalls(row, entry, pending);
      }
    } else {
      row = (receipts.get(entry) && receiptRow(entry, receipts.get(entry))) || drawEntry(entry, pending, i);
      if (!receipts.get(entry)) foldEvent(row, entry);
      const next = comparisonRow(row, entry.stats, entry.against, i);
      if (current) {
        releaseURLs(current);
        current.replaceWith(next);
      } else transcript.append(next);
      if (!entry.partial) renderedTurns.set(next, { entry, row, session: thread });
    }
    if (row.classList.contains("agent-receipt")) return;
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
        "fork-turn",
      );
      if (live) fork.title = "Reuse KV cache";
      actions.append(fork);
    }
    const heading = row.querySelector(".turn-heading");
    heading.children[1]?.remove();
    heading.append(actions);
  });
  while (transcript.children.length > thread.entries.length) {
    const stale = transcript.lastElementChild;
    releaseURLs(stale);
    stale.remove();
  }
  showWaitClocks(transcript, waitEnds(thread), cancelWaitButton);
  activity.draw(chats.peers, thread);
  if (liveRows.has(thread)) transcript.append(liveRows.get(thread));
  drawBranch();
  if (thread.entries.at(-1)?.message?.role === "tool" && !pending.size && !agentWaiting(thread)) {
    transcript.lastChild.append(button(
      "Continue with results",
      guarded(() => submitTurn("continue")),
      "continue-tools",
    ));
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
  }
  await historyMenu(true);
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
  const model = selectChoices(peers.map((peer) => [peer.id]));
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
const sourceChat = button("", () => switchChat(sourceChat.value));
function drawBranch() {
  const box = byId("branch"),
    parent = thread.parent,
    origin = parent?.id || thread.family,
    pin = thread.checkpoint;
  box.replaceChildren();
  if (agentPending(thread) && !workers.has(thread) && !unfinished(thread).size && thread.settings.agents) {
    box.append(button("Resume agent", () => wake(thread)));
  }
  if (!origin) return;
  const source = chats.labels.get(origin);
  if (source) {
    sourceChat.textContent = chatTitle(source);
    sourceChat.value = origin;
    box.append(parent ? "Forked from " : "Agent of ", sourceChat);
  } else box.append(parent ? "Fork source deleted" : "Parent chat deleted");
  if (!parent) return;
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
            " tok",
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
    if (unfinished(thread).get(call.id) !== call) return;
    if (!(await withStop("Running " + call.function.name, "Stopped waiting", work))) return;
    notice();
    if (agentWaiting(thread)) wake(thread);
    else if (byId("auto-tools").checked && !unfinished(thread).size) await submitTurn("continue");
  });
}
async function toolResult(call, content, display = {}, session = thread) {
  if (typeof content !== "string") content = receiveImages(content, display, session.entries.length + 1);
  const message = { role: "tool", tool_call_id: call.id, content };
  toolTimers.delete(call);
  session.entries.push({ message, ...display });
  update(session);
  await remember(session);
}
async function runTool(entry, call, tool, signal, session = thread) {
  signal.throwIfAborted();
  activity.tool(session, call, true);
  const clock = toolClock(call), start = performance.now();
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
      const args = agentArguments(call, tool);
      if (tool === waitTool) {
        session.working = false;
        display.waitedAt = Date.now();
        if (args.timeout_seconds) session.waitUntil = Math.min(session.waitUntil ?? Infinity, display.waitedAt + 1000 * args.timeout_seconds);
        content = waitingMessage;
      } else content = await agents.invoke(session, call.function.name, args, key);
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
      content = "Received.";
    } else {
      const { image, timings } = await generateImage(display.model, argument, signal, entry.settings);
      signal.throwIfAborted();
      display.image = image;
      if (timings) display.stats = {
        model: display.model, timings, elapsed: performance.now() - start, arrivals: [], finish: "image",
      };
      display.imagePrompt = argument;
      content = imageReference(session.entries.length + 1);
    }
  } catch (error) {
    if (!tool.server) signal.throwIfAborted();
    content = signal.aborted ? "Stopped waiting for MCP · " + tool.name : String(error);
    display.failed = true;
  } finally {
    clearInterval(timer);
    activity.tool(session, call, false);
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
function selectThread(value, draft = drafts.get(value.id), replace = false) {
  inspectorToggle.ariaExpanded = "false";
  if (thread && thread !== value && (prompt.value || attachments.length))
    drafts.set(thread.id, composerDraft());
  else if (thread) drafts.delete(thread.id);
  if (thread !== value) releaseIdle(thread);
  thread = value;
  agents.live.set(value.id, value);
  const saved = incognito ? privateChats.has(value.id) : value.revision;
  if (!traversing) setConversationLocation(value.id, saved ? undefined : project.id, replace);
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
function tokenReadout(id, measure, changed) {
  const output = byId(id);
  let owner, previous;
  function show(value) {
    const text = typeof value === "number" ? value.toLocaleString() : value;
    if (output.value !== text) output.value = text;
    changed?.(owner, value);
  }
  const refresh = debounce(async (signal, model, input) => {
    try {
      const count = await measure(model, input, signal);
      if (!signal.aborted) show(count);
    } catch (error) {
      if (signal.aborted) return;
      const title = "Token count unavailable";
      const detail = button("n/a", () => ask(title, [element("p", error.message)]));
      detail.title = detail.ariaLabel = title + " · " + error.message;
      output.replaceChildren(detail);
      changed?.(owner, "—");
    }
  });
  return (model, input) => {
    if (model === owner && input === previous) return;
    if (model !== owner) output.parentElement.hidden = !model;
    owner = model;
    previous = input;
    if (input == null || typeof input === "number") {
      refresh();
      show(input ?? "—");
    } else {
      show("…");
      refresh(350, model, input);
    }
  };
}
async function countText(model, content, signal) {
  const result = await postJSON("/tokenize", { model: model.id, content }, signal);
  return result.tokens.length;
}
const systemTokens = tokenReadout("system-tokens", countText);
const templateTokens = tokenReadout("template-tokens", countText);
const promptTokens = tokenReadout("prompt-tokens", async (model, draft, signal) => {
  const values = settings();
  const entry = draft.text || attachments.length ? composerMessage(userText(draft.text, values)) : null;
  const { body } = await chatBody(model, thread.entries, entry, values, signal);
  signal.throwIfAborted();
  return body.messages.length ? inputTokens(body, signal) : 0;
}, (model, count) => {
  if (!model?.context_length) return;
  let label = count;
  if (typeof count === "number") {
    const percent = 100 * count / model.context_length;
    label = percent > 0 && percent < 0.1 ? "<0.1" : (Math.round(percent * 10) / 10).toLocaleString();
  }
  byId("context-percent").textContent = label;
});
async function inputTokens(body, signal) {
  return (await postJSON(chat + "/input_tokens", body, signal)).input_tokens;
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
    const result = await postJSON(chat, request, signal);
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
      throw Error("Summary is no shorter");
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
  byId("delete-chat").disabled = !draftChat.hidden && !prompt.value && !attachments.length;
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
  sendButton.disabled = Boolean(operation()) || (command ? command.disabled : !ready);
  sendButton.textContent = command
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
  const prepared = chatModel?.loom.input_tokens;
  if (!active) {
    const last = thread?.entries.at(-1);
    const usage = chatModel?.context_length && last?.model === chatModel.id && !last.partial
      ? last.stats?.usage : null;
    let count = usage ? usage.prompt_tokens + usage.completion_tokens : null;
    if (prepared && counting && (ready ||
        (count == null && !text && !attachments.length && !waitingForTools && !thread?.checkpoint?.error))) {
      count = { text };
    }
    promptTokens(prepared || chatModel?.context_length ? model : null, count);
  }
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
  const observer = watchReplyStats(stats, start, kind, (stats, live) => {
    if (session === thread) {
      const output = live?.latest?.[1];
      metrics(stats, output, live?.prompt);
      if (kind === "text" && model.context_length && model.id === selectedModel()?.id) {
        const used = stats.usage ? stats.usage.prompt_tokens + stats.usage.completion_tokens
          : live?.prompt ? live.prompt.total_tokens + (output ?? 0) : null;
        promptTokens(model, used);
      }
    }
    activity.sample(session, stats, live);
  });
  const row = card("assistant", model.id);
  row.append(observer.node);
  if (session === thread) appendReply(row);
  return { stats, start, activity: observer, row };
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
      if (chunk.timings) stats.timings = chunk.timings;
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
      if (delta?.tool_calls?.some((part) => part.function?.name) ||
          (calls.length && delta?.content && message.content === delta.content))
        foldEvent(row, entry, calls);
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
    entry.problem = signal.aborted ? session.interruption || "Stopped · partial answer" : error.message;
    throw error;
  } finally {
    cancelAnimationFrame(paint);
    liveRows.delete(session);
    if (signal.reason !== "pagehide") session.entries.push(entry);
    activity.end();
  }
  return entry;
}
function postChat(session, body, signal, pin) {
  const headers = {};
  if (!incognito) {
    headers["X-Loom-Session"] = session.id;
    if (pin) headers["X-Loom-Checkpoint"] = session.id;
  }
  return post(chat, body, signal, headers);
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
  if (unfinished(session).size || agentWaiting(session)) return false;
  body.messages.push(entry.message, ...session.entries.slice(first).map((entry) => entry.message));
  return true;
}

function wake(session) {
  if (!session || !agentPending(session) || workers.has(session) ||
      (!session.interruption && ((!session.settings.agents && !session.working) || unfinished(session).size))) return;
  if (session === thread && active) {
    deferredWake = session;
    return;
  }
  const controller = new AbortController();
  agents.live.set(session.id, session);
  workers.set(session, controller);
  guarded(async () => {
    const { signal } = controller;
    try {
      while (agentPending(session)) {
        // A saved answer only needs its receipt delivered. An accepted input
        // needs inference. Unanswered tool calls always wait for a user.
        if (session.interruption) {
          settleInterruption(session);
          await remember(session);
        }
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
          if (!isChatModel(model)) throw Error("Unknown chat model: " + session.model);
          const { body, input } = await chatBody(model, session.entries, null, values, signal, false, session);
          if (input) session.entries.push(input);
          let more;
          do {
            const response = await postChat(session, body, signal);
            more = await textStep(session, values, response, beginReply(model, session),
              signal, values.autoTools !== false, body);
          } while (more);
        } catch (error) {
          if (signal.reason === "pagehide") return;
          if (!session.interruption && !session.entries.at(-1)?.problem)
            session.entries.push({ role: "assistant", problem: signal.aborted ? "Stopped" : error.message });
        }
        await remember(session);
        update(session);
        if (!session.interruption && unfinished(session).size && !agentReply(session)) break;
      }
    } finally {
      workers.delete(session);
      if (session !== thread) releaseIdle(session);
      update(session);
      await historyMenu();
    }
    if (signal.aborted && session.inbox?.length) wake(session);
  })();
}
async function submitTurn(mode = "send", spoken) {
  const voiceTurn = mode === "voice";
  if ((operation() && !voiceTurn) || unfinished(thread).size) return;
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
  const draft = voiceTurn ? spoken.text : prompt.value,
    input = draft.trim(),
    files = voiceTurn ? [] : attachments;
  if (!continuation && !input && !files.length) return;
  if (mode === "send" && !acceptsFiles(model)) throw Error(incompatibleFiles);
  const values = mode === "replay" ? { ...thread.settings, mcp: mcpSettings().mcp } : settings();
  const text = route === chat ? userText(input, values) : input;
  thread.settings = values;
  if (route === speech) requireVoice();
  const controller = voiceTurn ? active : new AbortController();
  const { signal } = controller;
  inspectorToggle.ariaExpanded = "false";
  active = controller;
  controls();
  showFiles();
  notice("Working…");
  showLatest();
  let turn = beginReply(model), detached, admitted = false;
  const before = thread.entries.length;
  try {
    let inputEntry = continuation
      ? mode === "continue" && thread.entries.at(-1)?.compaction
        ? continuationInput()
        : null
      : voiceTurn
        ? { ...userEntry(text), stats: spoken.stats }
        : route === chat
          ? composerMessage(text)
          : { role: "user", text };
    let body, response;
    if (route === chat) {
      let request = await chatBody(model, thread.entries, inputEntry, values, signal, mode === "replay");
      if (
        !pin &&
        mode !== "replay" &&
        (await autoCompact(model, values, request.body, signal))
      ) {
        inputEntry ??= continuationInput();
        request = await chatBody(model, thread.entries, inputEntry, values, signal);
      }
      body = request.body;
      response = await postChat(thread, body, signal, pin);
      inputEntry = request.input;
      admitted = true;
    }
    if (inputEntry) {
      signal.throwIfAborted();
      resumeWait(thread, inputEntry);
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
      // Ordinary agent turns can finish under their own controller while the
      // user visits a peer. Voice, checkpoints, and compaction own the composer
      // or may select a new branch during the operation.
      if (values.agents && !voiceTurn && !pin && !values.compactAt && !values.compactTool) {
        detached = thread;
        workers.set(detached, controller);
        active = undefined;
        controls();
      }
      for (;;) {
        const source = detached || thread;
        if (!(await textStep(source, values, response, turn, signal, automatic, body, pin))) break;
        if (!detached && (thread !== source || (await autoCompact(model, values, body, signal)))) {
          const request = await chatBody(model, thread.entries, continuationInput(), values, signal);
          body = request.body;
          thread.entries.push(request.input);
          await remember();
          redraw();
        }
        turn = beginReply(model, detached || thread);
        if (!detached || detached === thread) notice("Continuing…");
        response = await postChat(detached || thread, body, signal);
      }
    } else {
      const reply = { role: "assistant", model: model.id, settings: values, stats: turn.stats };
      if (route === images) {
        const { image, timings } = await generateImage(model.id, text, signal, values, values.seed);
        reply.image = image;
        if (timings) turn.stats.timings = timings;
        reply.imagePrompt = text;
        turn.stats.finish = "image";
      } else {
        await speak(model.id, text, values, signal, (frames) => {
          turn.stats.frames = frames;
        });
        reply.text = "Played " + turn.stats.frames + " PCM frames";
        turn.stats.finish = "played";
      }
      thread.entries.push(reply);
    }
    if (!detached || detached === thread) notice();
  } catch (error) {
    const owner = detached || thread;
    let problem = signal.aborted ? "Stopped waiting" : error.message;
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
    if (mode === "replay" && owner.entries.length === before) {
      owner.entries.push({
        message: { role: "assistant", content: "" },
        model: model.id,
        settings: values,
        partial: true,
        problem,
        stats: turn.stats,
        against: owner.pendingPeer,
      });
      delete owner.pendingPeer;
    }
    if (owner === thread) notice(problem, !signal.aborted);
    if (voiceTurn) {
      if (!admitted && !prompt.value) prompt.value = draft;
      throw error;
    }
  } finally {
    turn.activity.end();
    const owner = detached || thread;
    try {
      if (owner.checkpoint?.release) await releaseCheckpoint();
      else await remember(owner);
      const reply = agentReply(owner);
      if (!owner.interruption && reply && !unfinished(owner).size) await agents.finish(owner, reply);
      await historyMenu();
    } finally {
      if (detached) {
        workers.delete(owner);
        if (owner !== thread) releaseIdle(owner);
      } else if (!voiceTurn) active = undefined;
      if (!signal.aborted || owner.interruption) wake(owner);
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
  return withStop("Opening microphone…", "Call ended", async (signal) => {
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
        notice("Listening…");
        const recording = await record(null, signal, () => {}, { stream, context });
        track.enabled = false;
        notice("Transcribing…");
        const transcript = await transcribe(values.recognizer, recording, signal);
        if (!transcript.text.trim()) continue;
        await submitTurn("voice", transcript);
        const reply = thread.entries.findLast((entry) => entry.message?.role === "assistant");
        if (reply?.message.tool_calls?.length || !reply?.message.content) {
          notice("Voice paused · continue in chat");
          break;
        }
        notice("Speaking…");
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
  return withStop("Speaking…", "Stopped", async (signal) => {
    const frames = await speak(values.reader, text, values, signal, () => {});
    notice(frames.toLocaleString() + " frames played");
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
  const model = recognizer.value;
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
        const { text, stats } = await transcribe(model, audio, signal);
        insertAtCursor(text);
        prompt.focus();
        notice("Transcribed · " + model);
        if (stats) byId("notice").append(" · ", timingButton(stats));
      } finally {
        endRecording = undefined;
      }
    },
  );
}
function exportChat() {
  return withStop("Exporting…", "Cancelled", async (signal) => {
    const link = await conversationDownload(thread, signal);
    notice(link);
    link.click();
  });
}
function compactChat() {
  const model = selectedModel();
  return withStop("Compacting…", "Stopped", (signal) =>
    compactConversation(model, settings(), signal),
  );
}
const commands = new Map();

async function startChat() {
  selectThread(newThread());
  await historyMenu();
  prompt.focus();
}

const switchChat = workspaceAction(openChat);
async function editChat(fields, message) {
  Object.assign(thread, fields);
  await remember();
  await historyMenu();
  if (message) notice(message);
}
const changeChat = workspaceAction(editChat);
function findHistory(peers) {
  if (active) return;
  async function search(needle, signal) {
    if (!needle) return peers ? chats.peers : chats.choices;
    if (!peers && !incognito)
      return (await searchSessions(database, project.id, needle, signal)).sort(chatOrder);
    const matches = (text) => text.toLowerCase().includes(needle);
    const rows = peers ? chats.peers : [...privateChats.values()].sort(chatOrder);
    return rows.filter(
      (row) => matches(row.title) ||
        (peers ? matches(address(row)) : row.entries.some((entry) => matches(entryText(entry)))),
    );
  }
  findChats(
    peers ? "Agents" : "Find chat", peers ? "Name or ID" : "Title or message",
    search, switchChat, choiceTitle,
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
  await startChat();
}
const switchProject = workspaceAction(selectProject);

const newProject = workspaceAction(async (name) =>
  selectProject((await createProject(database, name)).id),
);
async function releaseDeletedPins() {
  const pending = await pendingReleases(database);
  let failure;
  for (const pin of pending) {
    try {
      await checkpointWork(pin.id, async () => {
        await checkpoint("DELETE", pin.model, pin.id);
        await finishRelease(database, pin.id);
      });
    } catch (error) {
      failure ??= error.message;
    }
  }
  if (failure !== undefined) {
    notice("Checkpoint release pending · " + failure + " ", true);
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
  const index = chats.choices.findIndex((row) => row.id === chatId);
  const adjacent = chats.labels.has(thread.family)
    ? thread.family
    : (chats.choices[index + 1] || chats.choices[index - 1])?.id;
  for (const [id, session] of agents.live)
    if (chatId ? id === chatId : session.project === projectId) {
      workers.get(session)?.abort();
      waitControl.clear(id);
      agents.live.delete(id);
    }
  if (incognito) privateChats.delete(chatId);
  else {
    await deleteFromWorkspace(database, projectId, chatId);
    await projectMenu(projectId);
  }
  const next = chatId && adjacent && await getChat(adjacent);
  if (next?.title === thread.title)
    message += " · Now showing " + chatTitle(next);
  selectThread(next || newThread(), undefined, true);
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
  const draft = !wholeProject && !draftChat.hidden;
  const name = wholeProject ? project.name : chatTitle(thread);
  const action = wholeProject ? "Delete project" : draft ? "Discard draft" : "Delete chat";
  const title = draft ? "Discard this draft?" : "Delete “" + name + "”?";
  let detail = wholeProject
    ? "Removes every chat."
    : draft
      ? "Clears text and attachments."
      : "Forks keep their history.";
  if (chats.labels.get(chatId)?.shared)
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
  selectChoices(
    [["Choose a preset…", ""], ...(project.presets || []).map((preset) => [preset.name])],
    presetPicker, selected,
  );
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

async function restoreLocation(initialize = false) {
  traversing = false;
  const { id, project: owner } = conversationLocation();
  let selected = id && await getChat(id);
  const projectId = selected?.project || owner || "local";
  if (!incognito && project?.id !== projectId) await projectMenu(projectId);
  const missing = owner ? owner !== project.id && "project" : id && !selected && "chat";
  selected ||= newThread(owner === project.id ? id : undefined);
  if (initialize) {
    thread = selected;
    await loadMcp(database);
    await discover();
  }
  // Back can be pressed again while IndexedDB reads the previous visit.
  if (traversing) return;
  selectThread(selected, undefined, true);
  await restoreChat();
  if (missing) notice("Deleted " + missing);
}

export function openConversation() {
  viewport.onscroll = () => {
    if (viewport.scrollTop !== followedTop) followedTop = undefined;
  };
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
  composer.onsubmit = (event) => {
    event.preventDefault();
    const command = commands.get(prompt.value.trim());
    if (command) command.click();
    else guarded(submitTurn)();
  };
  byId("agents").onchange = byId("compact-tool").onchange = () => redraw();
  byId("image-tool").onchange = controls;
  byId("mcp").onclick = workspaceAction(async () => {
    const draft = await manageMcp();
    if (!draft) return;
    restoreMcp({ mcp: draft });
    await editChat({ settings: { ...thread.settings, mcp: mcpSettings().mcp } }, "Tools saved");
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
  byId("rename-chat").onclick = () => askName(
    "Rename chat", thread.title, "Rename", (title) => changeChat({ title, named: true }),
  );
  byId("pin-chat").onclick = () => changeChat({ pinned: !thread.pinned });
  byId("undo").onclick = workspaceAction(() => editTurn(lastUserTurn()));
  threads.onchange = () => {
    const choice = threads.value;
    threads.value = thread.id;
    if (choice === "-") askDelete(false);
    else if (choice === "find" || choice === "agents") findHistory(choice === "agents");
    else switchChat(choice);
  };
  chooseFiles(
    "import-file",
    workspaceAction(async ([file]) => {
      notice("Importing…");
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
  byId("save-settings").onclick = guarded(() =>
    changeChat(
      { settings: settings(), model: models.value }, incognito ? "Applied" : "Settings saved",
    ),
  );
  byId("defaults").onclick = workspaceAction(async () => {
    const values = settings();
    await changeProject((row) => {
      row.settings = values;
    });
    notice("Defaults saved");
  });
  presetPicker.onchange = () => {
    const preset = project.presets?.find((item) => item.name === presetPicker.value);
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
      "Save preset",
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
        notice("Saved · " + name);
      }),
    );
  });
  byId("remove-preset").onclick = () => {
    const name = presetPicker.value;
    ask(
      "Remove preset “" + name + "”?",
      [],
      "Remove",
      workspaceAction(async () => {
        await changeProject((row) => {
          row.presets = (row.presets || []).filter((preset) => preset.name !== name);
        });
        presetMenu();
        notice("Removed");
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
    composer.addEventListener(type, (event) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      if (type === "drop") attachFiles([...event.dataTransfer.files]);
    });
  mic.onclick = guarded(() => dictate());
  chooseFiles(
    "recording",
    guarded(([file]) => dictate(file)),
  );
  byId("voice-chat").onclick = guarded(voiceChat);
  byId("refresh").onclick = guarded(discover);
  stopButton.onclick = () => operation() ? operation().abort?.() : cancelWait();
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
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !sendButton.disabled) {
      event.preventDefault();
      composer.requestSubmit();
    } else if (event.key === "Escape") {
      if (!stopButton.hidden) stopButton.click();
      else if (inspectorToggle.ariaExpanded === "true" && inspectorToggle.offsetWidth) {
        inspectorToggle.ariaExpanded = "false";
        inspectorToggle.focus();
      }
    }
  });
  addEventListener("popstate", () => {
    traversing = true;
    requestedPeer = undefined;
    if (!workspace.inert) controls();
  });
  guarded(async () => {
    if (incognito) {
      project = { id: "private", name: "Incognito", settings: {} };
      workspace.spellcheck = false;
      for (const field of document.querySelectorAll("input, textarea")) field.autocomplete = "off";
      for (const key of ["project-picker", "defaults"]) byId(key).hidden = true;
    } else database = await openWorkspace();
    await restoreLocation(true);
    sizeActivity();
    showLatest();
    if (incognito) notice("Incognito · this tab only");
    workspace.inert = false;
    workspace.ariaBusy = "false";
    if (traversing) controls();
    if (!incognito) await releaseDeletedPins();
  })();
  window.addEventListener("pagehide", () => {
    waitControl.close();
    active?.abort?.();
    for (const controller of workers.values()) controller.abort("pagehide");
    for (const cancel of [promptTokens, systemTokens, templateTokens]) cancel(null, null);
  });
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    if (incognito) location.reload();
    else {
      agents.live.forEach(waitControl.watch);
      guarded(() => historyMenu(true))();
      draftChanged();
    }
  });
}
