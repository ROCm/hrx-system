// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { byId, debounce, element } from "./view.js";
import { checked, endpoint, post } from "./wire.js";

function setText(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

// Keep the disclosure, focus, and selected text attached to the routing name
// as status changes. Each destructive action captures a specific revision.
function modelRow(id, change, remove) {
  const group = element("tbody");
  group.append(byId("model-row").content.cloneNode(true));
  const [row, detail] = group.rows;
  const [name, admission, weights, work, actions] = row.cells;
  const toggle = name.firstElementChild, [gate, discard] = actions.children;
  const facts = detail.querySelector("dl"), raw = detail.querySelector("details");
  let model;
  toggle.textContent = id;
  toggle.onclick = () => {
    detail.hidden = !detail.hidden;
    toggle.ariaExpanded = String(!detail.hidden);
    if (!detail.hidden) describe();
  };
  function describe() {
    const { loom, limits, context_length, supported_reasoning_levels } = model;
    const fields = [
      ["Service", loom.kind], ["Modalities", toggle.title], ["Endpoint", loom.endpoint],
      ["Registration", loom.registration], ["Scheduler", loom.status.phase],
      ["Device", loom.device], ["Pool", loom.pool], ["Held requests", loom.status.held_requests],
      ["Context", context_length?.toLocaleString()], ["Default output", limits?.default_output_tokens?.toLocaleString()],
      ["Maximum output", limits?.max_output_tokens?.toLocaleString()], ["Reasoning", supported_reasoning_levels?.join(", ")],
      ["Selected variant", loom.variants?.selected],
    ];
    for (const [index, [label, value]] of fields.entries()) {
      let field = facts.children[index];
      if (!field) {
        field = element("div");
        field.append(element("dt", label), element("dd"));
        facts.append(field);
      }
      field.hidden = value == null;
      if (!field.hidden) setText(field.lastChild, String(value));
    }
    if (raw.open) setText(raw.lastElementChild, JSON.stringify(model, null, 2));
  }
  raw.ontoggle = () => { if (raw.open) describe(); };
  gate.onclick = () => change(model.loom.status.admission === "open" ? "drain" : "undrain", model);
  discard.onclick = () => remove(model, discard);
  function update(next) {
    model = next;
    const { loom } = model, status = loom.status, primary = loom.parameters?.primary;
    const modalities = [model.input_modalities, model.output_modalities].map((list) => list?.join(", "));
    const title = modalities.every(Boolean) ? modalities.join(" → ") : loom.kind;
    if (toggle.title !== title) toggle.title = title;
    setText(name.lastElementChild, loom.error?.message || (loom.registration === "preparing" ? loom.registration : ""));
    setText(admission, status.admission);
    setText(weights, primary ? (primary.active ? "Active" : "Cold") : "—");
    setText(work, status.active_requests + " / " + status.queued_requests);
    setText(gate, status.admission === "open" ? "Drain" : "Reopen");
    gate.hidden = !loom.admission_revision || !!loom.error;
    discard.hidden = !loom.admission_revision;
    if (!detail.hidden) describe();
  }
  return { group, update };
}

export function openManagement() {
  const rows = byId("model-rows"), notice = byId("management-status"), state = byId("inventory-state");
  const register = byId("new-model"), editor = byId("deployment-editor");
  const source = editor.elements.deployment, submit = editor.querySelector("button");
  const feedback = editor.querySelector("output");
  const removal = byId("remove-model"), [confirm, cancel] = removal.querySelectorAll("button");
  const models = new Map();
  let busy = false, failure = "";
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
    mutate(async () => {
      feedback.textContent = "";
      try {
        // The native reader owns validation and the original numeric precision.
        await checked(await fetch(endpoint("/v1/models/register"), {
          method: "POST", headers: { "Content-Type": "application/json" }, body: source.value,
        }));
        source.value = "";
        showEditor(false);
      } catch (error) {
        feedback.textContent = error.message;
      }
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
    busy = rows.inert = editor.inert = submit.disabled = confirm.disabled = true;
    poll();
    failure = "";
    try {
      await action();
    } catch (error) {
      failure = error.message;
      setText(notice, failure);
    } finally {
      busy = rows.inert = editor.inert = submit.disabled = confirm.disabled = false;
      sync();
    }
  }
  document.addEventListener("visibilitychange", sync);
  window.addEventListener("pagehide", () => poll());
  window.addEventListener("pageshow", (event) => { if (event.persisted) sync(); });
  sync();
}
