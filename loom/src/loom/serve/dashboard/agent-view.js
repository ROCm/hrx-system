// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { address, agentEventLabel, agentReceipt } from "./agents.js";
import { activityRows, idlePeerLimit } from "./history.js";
import { meter } from "./reply-stats.js";
import { byId, button, copyButton, disclosure, element } from "./view.js";

const expandedEvents = new WeakMap();
export function foldEvent(row, entry, calls) {
  const label = agentEventLabel(entry, calls);
  let toggle = row.querySelector(".agent-event");
  if (!label) return toggle?.remove();
  if (!toggle) {
    toggle = button("", () => {
      const expanded = toggle.ariaExpanded !== "true";
      expandedEvents.set(entry, expanded);
      toggle.ariaExpanded = expanded;
    }, "agent-event");
    toggle.ariaExpanded = !!expandedEvents.get(entry);
    row.prepend(toggle);
  }
  toggle.textContent = label;
}

const clocks = new WeakMap();
export function receiptRow(entry, call) {
  const receipt = agentReceipt(entry, call);
  if (!receipt) return;
  const { label, body } = receipt;
  const line = body
    ? disclosure(label, copyButton("Copy text", body), element("pre", body))
    : element("span", label);
  const row = element("article", line, "agent-receipt");
  row.dataset.role = "tool";
  if (entry.failed) row.classList.add("failed");
  if (entry.waitedAt !== undefined) {
    const clock = element("span");
    clock.role = "timer";
    line.append(clock);
    clocks.set(entry, clock);
  }
  return row;
}

// Only visible open waits need a clock. Time spent in a background tab is
// included on the next paint without saving ticks or polling the server.
let timer;
export function showWaitClocks(transcript, ends, cancel) {
  cancel.remove();
  clearInterval(timer);
  const live = [];
  const paint = (clock, duration, suffix = " s") => {
    clock.textContent = " · " + Math.max(0, Math.floor(duration / 1000)) + suffix;
  };
  for (const [entry, end] of ends) {
    const clock = clocks.get(entry);
    if (!clock || !transcript.contains(clock)) continue;
    if (end === undefined) clock.textContent = "";
    else if (end === null) live.push([clock, entry.waitedAt]);
    else paint(clock, end - entry.waitedAt, " s total");
  }
  if (live.length) {
    live[0][0].after(cancel);
    const tick = () => live.forEach(([clock, start]) => paint(clock, Date.now() - start));
    tick();
    timer = setInterval(tick, 1000);
  }
}

// Request sampling belongs to the turn. A visible family row paints the same
// samples; leaving a family drops its views without retaining its transcripts.
export function familyActivity(resident, running, open) {
  const box = byId("family-activity"), list = box?.lastElementChild;
  const visible = new Map(), sampling = new WeakMap();
  const calls = new WeakMap(), recent = new Map();
  let firstInactive;
  function rank(peer) {
    const session = resident.get(peer.id);
    if (session && (running(session) || calls.get(session)?.size)) return 0;
    if (session ? session.working || session.inbox?.length : peer.working || peer.queued) return 1;
    return (session || peer).working === false ? 2 : 3;
  }
  function paint(row, session, state) {
    const current = sampling.get(session);
    const stats = current?.stats || recent.get(row.id);
    const changed = stats && row.stats !== stats;
    if (changed) {
      row.stats = stats;
      row.view = meter(row.stats, "span");
      row.node.replaceChildren(row.label, row.view.node);
    }
    const live = state === 0 ? current?.live : undefined;
    if (changed || live || row.live) row.view.paint(live);
    row.live = !!live;
    const tools = calls.get(session);
    row.phase.textContent = tools?.size
      ? [...new Set([...tools].map((call) => call.function.name.replaceAll("_", " ")))].join(" · ")
      : live?.phase || ["Working", "Pending", "Waiting for mail", "Idle"][state];
    row.node.classList.toggle("idle", state === 3);
  }
  return {
    list,
    bottom(transcript) {
      const end = (box.hidden ? transcript : list).getBoundingClientRect().bottom;
      return firstInactive ? Math.min(end, firstInactive.getBoundingClientRect().top) : end;
    },
    draw(peers, selected) {
      const rows = activityRows(peers, selected, rank);
      const retained = new Set();
      firstInactive = undefined;
      let active = 0;
      box.hidden = !rows.length;
      for (const [i, [peer, state]] of rows.entries()) {
        retained.add(peer.id);
        let row = visible.get(peer.id);
        if (!row) {
          const node = button("", () => open(peer.id), "agent-peer");
          const label = element("span", undefined, "agent-label");
          const name = element("b"), phase = element("span"), task = element("span");
          label.append(name, " · ", phase, task);
          node.append(label);
          row = { id: peer.id, node, label, name, phase, task };
          visible.set(peer.id, row);
        }
        row.name.textContent = peer.title;
        row.task.textContent = peer.task && peer.task !== peer.title ? " · " + peer.task : "";
        row.node.title = [peer.title, peer.task, address(peer)].filter(Boolean).join("\n");
        if (state < 2) ++active;
        else firstInactive ??= row.node;
        paint(row, resident.get(peer.id), state);
        if (list.children[i] !== row.node) list.insertBefore(row.node, list.children[i] || null);
      }
      box.firstElementChild.textContent = "Subagents · " + active + " active";
      for (const [id, row] of visible) if (!retained.has(id)) {
        row.node.remove();
        visible.delete(id);
      }
    },
    sample(session, stats, live) {
      if (!session.family) return;
      sampling.set(session, { stats, live });
      if (!live) {
        recent.delete(session.id);
        recent.set(session.id, stats);
        if (recent.size > idlePeerLimit) recent.delete(recent.keys().next().value);
      }
      const row = visible.get(session.id);
      if (row) paint(row, session, rank(session));
    },
    tool(session, call, start) {
      if (!session.family) return;
      if (!calls.has(session)) calls.set(session, new Set());
      const set = calls.get(session);
      if (start) set.add(call);
      else set.delete(call);
      const row = visible.get(session.id);
      if (row) paint(row, session, rank(session));
    },
  };
}
