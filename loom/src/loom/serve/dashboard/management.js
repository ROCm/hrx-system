// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { byId, button, element } from "./view.js";
import { checked, endpoint, post } from "./wire.js";

export function openManagement() {
  const rows = byId("model-rows"), notice = byId("management-status");
  const refresh = byId("refresh");
  let busy = false, timer;
  async function update(action) {
    if (busy) return;
    clearTimeout(timer);
    busy = true;
    refresh.disabled = rows.inert = true;
    let error;
    try {
      if (action) await action();
    } catch (cause) {
      error = cause.message;
    }
    try {
      const response = await checked(await fetch(endpoint("/v1/status"), { cache: "no-store" }));
      const { data } = await response.json();
      rows.replaceChildren(...data.map(({ id, loom }) => {
        const { admission, active_requests, queued_requests } = loom.status;
        const weights = loom.parameters?.primary;
        const row = element("tr");
        for (const value of [id, admission, weights ? (weights.active ? "Active" : "Cold") : "—",
          active_requests + " / " + queued_requests]) row.append(element("td", value));
        const actions = element("td");
        if (loom.admission_revision && !loom.error) {
          const closed = admission !== "open";
          actions.append(button(closed ? "Reopen" : "Drain", () => update(() =>
            post("/v1/models/" + (closed ? "undrain" : "drain"), { model: id }, undefined,
              { "X-Loom-If-Admission": loom.admission_revision }))));
        }
        row.append(actions);
        return row;
      }));
      notice.textContent = error || (data.length ? "" : "No registered models.");
      if (!document.hidden && data.some(({ loom }) => loom.status.admission === "draining" ||
          loom.registration === "preparing" || loom.status.admission === "removing")) {
        timer = setTimeout(() => update(), 1000);
      }
    } catch (cause) {
      rows.replaceChildren();
      notice.textContent = [error, cause.message].filter(Boolean).join(" · ");
    } finally {
      busy = false;
      refresh.disabled = rows.inert = false;
    }
  }
  refresh.onclick = () => update();
  document.addEventListener("visibilitychange", () => { if (!document.hidden) update(); });
  update();
}
