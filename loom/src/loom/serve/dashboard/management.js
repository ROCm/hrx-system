// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { byId, button, element } from "./view.js";
import { checked, endpoint, post } from "./wire.js";

export function openManagement() {
  const rows = byId("model-rows"), notice = byId("management-status");
  const refresh = byId("refresh"), register = byId("new-model"), editor = byId("deployment-editor");
  const source = editor.elements.deployment, submit = editor.querySelector("button");
  const feedback = editor.querySelector("output");
  const removal = byId("remove-model"), [confirm, cancel] = removal.querySelectorAll("button");
  let busy = false, timer;
  function showEditor(open) {
    editor.hidden = !open;
    register.setAttribute("aria-expanded", String(open));
    (open ? source : register).focus();
  }
  register.onclick = () => {
    if (!source.value) source.value = JSON.stringify({
      name: "", admission: "drained", model: { path: "/srv/models/model.json" }, definition: { kind: "text" },
    }, null, 2);
    showEditor(editor.hidden);
  };
  editor.elements.cancel.onclick = () => showEditor(false);
  editor.onsubmit = (event) => {
    event.preventDefault();
    update(async () => {
      source.readOnly = true;
      feedback.textContent = "";
      try {
        // The native deployment reader owns validation and the original numeric precision.
        await checked(await fetch(endpoint("/v1/models/register"), {
          method: "POST", headers: { "Content-Type": "application/json" }, body: source.value,
        }));
        source.value = "";
        showEditor(false);
      } catch (error) {
        feedback.textContent = error.message;
      } finally {
        source.readOnly = false;
      }
    });
  };
  cancel.onclick = () => {
    removal.hidden = true;
    refresh.focus();
  };
  async function update(action) {
    if (busy) return;
    clearTimeout(timer);
    busy = true;
    refresh.disabled = submit.disabled = confirm.disabled = rows.inert = true;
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
        if (loom.error || loom.registration === "preparing")
          row.firstChild.append(element("small", loom.error?.message || loom.registration));
        const actions = element("td");
        if (loom.admission_revision) {
          const change = (action) => update(() => post("/v1/models/" + action, { model: id },
            undefined, { "X-Loom-If-Admission": loom.admission_revision }));
          const closed = admission !== "open";
          if (!loom.error) actions.append(button(closed ? "Reopen" : "Drain", () =>
            change(closed ? "undrain" : "drain")));
          actions.append(button("Remove", () => {
            byId("remove-prompt").textContent = "Remove " + id + " after active requests finish? Its sessions and checkpoints will be released.";
            removal.hidden = false;
            cancel.focus();
            confirm.onclick = () => {
              removal.hidden = true;
              change("unregister");
              register.focus();
            };
          }));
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
      refresh.disabled = submit.disabled = confirm.disabled = rows.inert = false;
    }
  }
  refresh.onclick = () => update();
  document.addEventListener("visibilitychange", () => { if (!document.hidden) update(); });
  update();
}
