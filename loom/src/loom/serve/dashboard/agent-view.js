// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { agentEventLabel, agentReceipt } from "./agents.js";
import { button, copyButton, disclosure, element } from "./view.js";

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
export function showWaitClocks(transcript, ends) {
  clearInterval(timer);
  const live = [];
  const paint = (clock, duration) => {
    clock.textContent = " · " + Math.max(0, Math.floor(duration / 1000)) + " s";
  };
  for (const [entry, end] of ends) {
    const clock = clocks.get(entry);
    if (!clock || !transcript.contains(clock)) continue;
    if (end === undefined) clock.textContent = "";
    else if (end === null) live.push([clock, entry.waitedAt]);
    else paint(clock, end - entry.waitedAt);
  }
  if (live.length) {
    const tick = () => live.forEach(([clock, start]) => paint(clock, Date.now() - start));
    tick();
    timer = setInterval(tick, 1000);
  }
}
