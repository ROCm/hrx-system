// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { identity } from "./storage.js";

// Mount one trusted page before its modules bind their controls.
export const conversation = location.pathname.endsWith("/chat.html");
const page = conversation ? "chat" : "telemetry";
document.documentElement.className = page;
document.body.append(document.getElementById(page).content);
const current = document.querySelectorAll(".topbar nav a")[conversation ? 0 : 1];
current.removeAttribute("href");
current.ariaCurrent = "page";
document.title = current.textContent + " · Loom Serve";
const telemetryLinks = document.querySelectorAll('.topbar a[href="./"]');
const returnLink = document.querySelector('.topbar nav a[href="chat.html"]');
const privacy = document.getElementById("privacy");
export const incognito = new URLSearchParams(location.search).has("private");

// Canvas plots need literal colors. Resolve the shared CSS palette once.
const style = getComputedStyle(document.documentElement);
export const chartColors = Object.fromEntries(
  ["input", "output", "memory", "active", "errors", "rule", "dim"].map((name) => [
    name,
    style.getPropertyValue("--" + name).trim(),
  ]),
);

document.getElementById("endpoint").textContent = location.host;
if (incognito) {
  for (const link of document.querySelectorAll(".topbar a[href]")) link.search = "?private";
  privacy.textContent = "Exit incognito";
  privacy.href = "chat.html";
} else if (returnLink) {
  // The chat fragment stays in the browser. Keep its return address across
  // telemetry's own device and memory-pool anchors, including a reload.
  const fragment = /^#(?:session|project)\//.test(location.hash)
    ? location.hash
    : history.state?.conversation;
  if (fragment) {
    returnLink.hash = fragment;
    for (const link of telemetryLinks) link.hash = fragment;
    const remember = () => history.replaceState({ conversation: fragment }, "");
    remember();
    addEventListener("hashchange", remember);
  }
}

// A private visit leaves only an opaque key in browser history. Reloading
// drops the lookup along with the transcripts and unsent composer drafts.
const privateVisits = new Map();
export function conversationLocation() {
  if (incognito) return privateVisits.get(history.state) || {};
  const [kind, id] = location.hash.slice(1).split("/");
  if (kind === "project") return { project: id, id: history.state?.draft };
  return kind === "session" ? { id } : {};
}

export function setConversationLocation(id, project, replace) {
  const current = conversationLocation();
  const method = replace ? "replaceState" : "pushState";
  const fragment = project ? "#project/" + project : "#session/" + id;
  if (id !== current.id || project !== current.project) {
    if (incognito) {
      const key = replace && privateVisits.has(history.state) ? history.state : identity();
      privateVisits.set(key, { id, project });
      history[method](key, "", location.pathname + location.search);
    } else history[method](project ? { draft: id } : null, "", fragment);
  }
  if (incognito) return;
  for (const link of telemetryLinks) link.hash = fragment;
}
