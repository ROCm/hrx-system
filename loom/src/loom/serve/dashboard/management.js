// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { bindRegistration } from "./registration.js";
import { byId, debounce, downloadLink, element } from "./view.js";
import { checked, endpoint, post } from "./wire.js";

function setText(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

function lines(cell, ...values) {
  values.forEach((value, index) => setText(cell.children[index], value));
}

const fact = (label, value) => value == null ? "" : label + " " + value.toLocaleString();

// Keep the disclosure, focus, and selected text attached to the routing name
// as status changes. Each destructive action captures a specific revision.
function modelRow(id, change, remove) {
  const group = element("tbody");
  group.append(byId("model-row").content.cloneNode(true));
  const [row, detail] = group.rows;
  const [name, state, placement, limits, requests, actions] = row.cells;
  const [toggle, service, endpoint, error] = name.children, [gate, discard] = actions.children;
  const raw = detail.querySelector("pre");
  let model;
  toggle.textContent = id;
  raw.id = "status-" + encodeURIComponent(id);
  raw.ariaLabel = "Full status for " + id;
  toggle.setAttribute("aria-controls", raw.id);
  function showStatus() {
    if (!detail.hidden) setText(raw, JSON.stringify(model, null, 2));
  }
  toggle.onclick = () => {
    detail.hidden = !detail.hidden;
    toggle.ariaExpanded = String(!detail.hidden);
    showStatus();
  };
  gate.onclick = () => change(model.loom.status.admission === "open" ? "drain" : "undrain", model);
  discard.onclick = () => remove(model, discard);
  function update(next) {
    model = next;
    const { loom } = model, status = loom.status, primary = loom.parameters?.primary;
    const modalities = [model.input_modalities, model.output_modalities].map(list => list?.join(", "));
    setText(service, modalities.some(Boolean) ? loom.kind + " · " + modalities.map(x => x || "—").join(" → ") : loom.kind);
    setText(endpoint, loom.endpoint || "");
    setText(error, loom.error?.message || "");
    lines(state, status.admission, [loom.registration, status.phase].filter(Boolean).join(" · "),
      primary ? (primary.active ? "Weights active" : "Weights cold") : "");
    lines(placement, fact("Device", loom.device) || "—", fact("Pool", loom.pool), fact("Variant", loom.variants?.selected));
    const output = [fact("Default", model.limits?.default_output_tokens), fact("Max", model.limits?.max_output_tokens)]
      .filter(Boolean).join(" · ");
    const reasoning = model.supported_reasoning_levels?.join(", ") || (model.reasoning ? "supported" : null);
    lines(limits, fact("Context", model.context_length) || (output || reasoning ? "" : "—"),
      output && "Output · " + output, fact("Reasoning", reasoning));
    lines(requests, status.active_requests + " active", status.queued_requests + " queued · " + status.held_requests + " held");
    setText(gate, status.admission === "open" ? "Drain" : "Reopen");
    gate.hidden = !loom.admission_revision || !!loom.error;
    discard.hidden = !loom.admission_revision;
    showStatus();
  }
  return { group, update };
}

export function openManagement() {
  const rows = byId("model-rows"), notice = byId("management-status"), state = byId("inventory-state");
  const register = byId("new-model"), editor = byId("deployment-editor");
  const download = byId("download-config");
  const removal = byId("remove-model"), [confirm, cancel] = removal.querySelectorAll("button");
  const models = new Map();
  let busy = false, failure = "", downloadURL;
  bindRegistration(register, editor, mutate);
  download.onclick = async (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    await mutate(async () => {
      const response = await checked(await fetch(download.href, { cache: "no-store" }));
      const link = downloadLink("", "loom-models.json", await response.blob());
      if (downloadURL) URL.revokeObjectURL(downloadURL);
      downloadURL = link.href;
      link.click();
    });
  };
  function change(action, model) {
    return mutate(() => post("/v1/models/" + action, { model: model.id }, undefined,
      { "X-Loom-If-Admission": model.loom.admission_revision }));
  }
  function remove(model, opener) {
    byId("remove-prompt").textContent = "Remove " + model.id + " after active requests finish? Its sessions and checkpoints will be released.";
    removal.hidden = false;
    cancel.focus();
    cancel.onclick = () => {
      removal.hidden = true;
      (opener.isConnected ? opener : register).focus();
    };
    confirm.onclick = () => {
      removal.hidden = true;
      register.focus();
      change("unregister", model);
    };
  }
  const poll = debounce(async (signal) => {
    try {
      const response = await checked(await fetch(endpoint("/v1/status"), { signal, cache: "no-store" }));
      const { data } = await response.json();
      if (signal.aborted) return;
      const missing = new Set(models.keys());
      for (const model of data) {
        let view = models.get(model.id);
        if (!view) {
          view = modelRow(model.id, change, remove);
          models.set(model.id, view);
          rows.append(view.group);
        }
        view.update(model);
        missing.delete(model.id);
      }
      for (const id of missing) {
        const { group } = models.get(id);
        if (group.contains(document.activeElement)) register.focus();
        group.remove();
        models.delete(id);
      }
      setText(state, "Live");
      setText(notice, failure || (data.length ? "" : "No registered models."));
    } catch (error) {
      if (signal.aborted) return;
      setText(state, "Reconnecting…");
      setText(notice, [failure, error.message].filter(Boolean).join(" · "));
    } finally {
      if (!signal.aborted && !document.hidden) poll(2000);
    }
  });
  function sync() { poll(busy || document.hidden ? undefined : 0); }
  async function mutate(action) {
    if (busy) return;
    busy = rows.inert = editor.inert = confirm.disabled = true;
    poll();
    failure = "";
    try {
      await action();
    } catch (error) {
      failure = error.message;
      setText(notice, failure);
    } finally {
      busy = rows.inert = editor.inert = confirm.disabled = false;
      sync();
    }
  }
  document.addEventListener("visibilitychange", sync);
  window.addEventListener("pagehide", () => poll());
  window.addEventListener("pageshow", (event) => { if (event.persisted) sync(); });
  sync();
}
