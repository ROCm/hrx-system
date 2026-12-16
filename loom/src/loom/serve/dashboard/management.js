// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import { bytes, CounterRate, drawChart, formatRate, integer, RATE_WINDOW_NS, Ring } from "./charts.js";
import { bindRegistration } from "./registration.js";
import { chartColors } from "./topbar.js";
import { byId, debounce, downloadLink, element } from "./view.js";
import { checked, endpoint, modelErrorMessage, post } from "./wire.js";

function setText(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

function lines(cell, ...values) {
  values.forEach((value, index) => setText(cell.children[index], value));
}

const fact = (label, value) => value == null ? "" : label + " " + value.toLocaleString();

const inputTokens = ["input_tokens", "in tok/s", "input"];
const tokenRates = new Map([
  ["text", [inputTokens, ["output_tokens", "out tok/s", "output"]]],
  ["embedding", [inputTokens]],
]);
const requestRates = [["completed", "req/s", "active"], ["batches", "batch/s", "memory"]];

function modelThroughput(cell, model) {
  const [canvas, legend] = cell.children;
  const measures = tokenRates.get(model.loom.kind) ?? requestRates;
  canvas.ariaLabel = model.id + " throughput over the last minute";
  legend.replaceChildren();
  const fields = measures.map(([key, unit, color]) => {
    const label = element("span");
    label.style.color = chartColors[color];
    legend.append(label);
    return { key, unit, label, rate: new CounterRate(), ring: new Ring(chartColors[color], 64) };
  });
  const series = fields.map(field => field.ring);
  let time = 0;
  function sample(counters, timeNs) {
    if (timeNs != null) time = Number(timeNs / 1000000n);
    for (const { key, unit, label, rate, ring } of fields) {
      const value = rate.push(timeNs, timeNs == null ? null : counters?.[key]);
      if (timeNs != null) ring.push(time, value);
      setText(label, formatRate(value) + " " + unit);
    }
  }
  return {
    sample,
    pause: () => sample(null, null),
    draw() { drawChart(canvas, series, time, 60000, { maxGapMs: Number(RATE_WINDOW_NS) / 1e6 }); },
  };
}

// Keep the disclosure, focus, and selected text attached to the routing name
// as status changes. Each destructive action captures a specific revision.
function modelRow(id, change, remove) {
  const group = element("tbody");
  group.append(byId("model-row").content.cloneNode(true));
  const [row, detail] = group.rows;
  const [name, state, placement, limits, requests, throughput, actions] = row.cells;
  const [toggle, service, endpoint, error] = name.children, [gate, trim, discard] = actions.children;
  const raw = detail.querySelector("pre");
  let model, activity;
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
  trim.onclick = () => change("trim", model);
  discard.onclick = () => remove(model, discard);
  function update(next, timeNs, serverChanged) {
    if (serverChanged || !model || model.loom.incarnation !== next.loom.incarnation || model.loom.kind !== next.loom.kind) {
      activity = modelThroughput(throughput, next);
    }
    model = next;
    const { loom } = model, status = loom.status;
    const modalities = [model.input_modalities, model.output_modalities].map(list => list?.join(", "));
    setText(service, modalities.some(Boolean) ? loom.kind + " · " + modalities.map(x => x || "—").join(" → ") : loom.kind);
    setText(endpoint, loom.endpoint || "");
    setText(error, modelErrorMessage(loom));
    const weights = Object.entries(loom.parameters ?? {}).flatMap(([name, part]) => {
      if (part.active == null) return [];
      const amount = part.committed_bytes == null ? (part.active ? "active" : "cold") + " · " + part.backing : bytes(part.committed_bytes);
      return (name === "primary" ? "Weights " : "Projector ") + amount + (part.pinned ? " · pinned" : "");
    });
    lines(state, status.admission, [loom.registration, status.phase].filter(Boolean).join(" · "), weights.join(" / "));
    lines(placement, fact("Device", loom.device) || "—", fact("Pool", loom.pool), fact("Variant", loom.variants?.selected));
    const output = [fact("Default", model.limits?.default_output_tokens), fact("Max", model.limits?.max_output_tokens)]
      .filter(Boolean).join(" · ");
    const reasoning = model.supported_reasoning_levels?.join(", ") ||
      (model.reasoning == null ? null : model.reasoning ? "supported" : "unsupported");
    lines(limits, fact("Context", model.context_length) || (output || reasoning ? "" : "—"),
      output && "Output · " + output, fact("Reasoning", reasoning));
    lines(requests, status.active_requests + " active", status.queued_requests + " queued · " + status.held_requests + " held",
      (loom.counters ? integer(loom.counters.completed) : "—") + " completed");
    activity.sample(loom.counters, timeNs);
    setText(gate, status.admission === "open" ? "Drain" : "Reopen");
    gate.hidden = !loom.admission_revision || !!loom.error;
    gate.disabled = status.admission !== "open" && loom.parameter_operation !== "idle";
    trim.hidden = !loom.admission_revision || !("trim_blocker" in loom);
    trim.disabled = !!loom.trim_blocker;
    trim.title = loom.trim_blocker || "Release idle weights and keep sessions";
    setText(trim, loom.parameter_operation === "deactivating" ? "Trimming…" : "Trim");
    discard.hidden = !loom.admission_revision;
    showStatus();
  }
  return { group, update, pause: () => activity.pause(), draw: () => activity.draw() };
}

export function openManagement() {
  const rows = byId("model-rows"), notice = byId("management-status"), state = byId("inventory-state");
  const register = byId("new-model"), editor = byId("deployment-editor");
  const download = byId("download-config");
  const removal = byId("remove-model"), [confirm, cancel] = removal.querySelectorAll("button");
  const models = new Map();
  let busy = false, failure = "", downloadURL, serverIdentity;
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
      const { data, server } = await response.json();
      if (signal.aborted) return;
      const timeNs = server.time_ns == null ? null : BigInt(server.time_ns);
      const serverChanged = serverIdentity !== server.identity;
      serverIdentity = server.identity;
      const missing = new Set(models.keys());
      for (const model of data) {
        let view = models.get(model.id);
        if (!view) {
          view = modelRow(model.id, change, remove);
          models.set(model.id, view);
          rows.append(view.group);
        }
        view.update(model, timeNs, serverChanged);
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
      for (const view of models.values()) view.draw();
    } catch (error) {
      if (signal.aborted) return;
      pause();
      setText(state, "Reconnecting…");
      setText(notice, [failure, error.message].filter(Boolean).join(" · "));
    } finally {
      if (!signal.aborted && !document.hidden) poll(2000);
    }
  });
  function sync() { poll(busy || document.hidden ? undefined : 0); }
  function pause() {
    for (const view of models.values()) view.pause();
  }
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
  function suspend() {
    poll();
    pause();
  }
  document.addEventListener("visibilitychange", () => document.hidden ? suspend() : sync());
  window.addEventListener("pagehide", suspend);
  window.addEventListener("pageshow", (event) => { if (event.persisted) sync(); });
  sync();
}
