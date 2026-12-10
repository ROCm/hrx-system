// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native receipts are flat numeric records. Keep new measurements available
// in exported chats and the inspector without tying either to a server build.
export function requestTimings(value) {
  if (value == null) return;
  if (typeof value !== "object" || Array.isArray(value) ||
      Object.entries(value).some(([key, n]) =>
        !/^[a-z][a-z0-9_]*$/.test(key) || !Number.isFinite(n) || n < 0))
    throw Error("Invalid server timings");
  return value;
}

const ms = value => value.toLocaleString(undefined, { maximumFractionDigits: 3 }) + " ms";
const speed = value => value.toFixed(1) + " tok/s";
const factor = value => value.toLocaleString(undefined, { maximumSignificantDigits: 3 }) + " RTF";

export function timingLabel(t) {
  if (t.predicted_ms === 0) return "No decode interval";
  if (t.predicted_per_second != null) return speed(t.predicted_per_second) + " decode";
  if (t.image_ready_ms != null) return ms(t.image_ready_ms) + " to image";
  if (t.service_realtime_factor != null) return factor(t.service_realtime_factor);
  return "Server timings";
}

export function timingRows(t) {
  const rows = [];
  for (const [label, duration, throughput] of [
    ["Server queue", t.queue_ms],
    ["Prefill", t.prompt_ms, t.prompt_per_second],
    ["Decode", t.predicted_ms, t.predicted_per_second],
    ["Image ready", t.image_ready_ms],
    ["First transcript", t.first_transcript_ms],
    ["Server elapsed", t.service_ms],
  ]) {
    if (duration != null) rows.push([label,
      ms(duration) + (duration > 0 && throughput != null ? " · " + speed(throughput) : "")]);
  }
  if (t.draft_n > 0 && t.draft_n_accepted != null)
    rows.push(["Draft accepted", t.draft_n_accepted + " / " + t.draft_n +
      " · " + Math.round(100 * t.draft_n_accepted / t.draft_n) + "%"]);
  if (t.service_realtime_factor != null) rows.push(["Real-time factor", factor(t.service_realtime_factor)]);
  return rows;
}
