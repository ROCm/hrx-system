// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { identity } from "./storage.js";

// Mount one trusted page before its modules bind their controls.
const links = [...document.querySelectorAll(".topbar nav a")];
const current = links.find((link) => location.pathname.endsWith("/" + link.getAttribute("href")))
  || links.at(-1);
export const page = current.textContent.toLowerCase();
document.documentElement.className = page === "conversation" ? "chat" : page;
document.body.append(document.getElementById(document.documentElement.className).content);
current.hidden = false;
current.removeAttribute("href");
current.ariaCurrent = "page";
document.title = current.textContent + " · Loom Serve";
const otherPages = document.querySelectorAll('.topbar a[href="./"], .topbar a[href="management.html"]');
const returnLink = document.querySelector('.topbar nav a[href="chat.html"]');
const privacy = document.getElementById("privacy");
export const incognito = new URLSearchParams(location.search).has("private");

// Page grants come from the API listener, including behind a shared asset relay.
export async function showPages() {
  const response = await fetch(new URL("../v1/dashboard", document.baseURI), { cache: "no-store" });
  if (!response.ok) throw Error("Dashboard access: HTTP " + response.status);
  const pages = await response.json();
  for (const link of links) link.hidden = !pages[link.textContent.toLowerCase()];
  privacy.hidden = !pages.conversation;
  return pages[page];
}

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
    for (const link of otherPages) link.hash = fragment;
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
  for (const link of otherPages) link.hash = fragment;
}
