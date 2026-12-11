// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Topics describe the work held at one owner observation. Timeline values
// are decimal uint64 strings and can differ by one above Number's precision.
export function pendingTextWork(topics, fields) {
  const value = key => fields.get(key)?.value;
  const parts = [];
  const epoch = value("text_cohort.epoch");
  if (epoch != null) parts.push("Epoch " + epoch);
  for (const { topic } of topics) {
    const operation = /^text_(device|cpu)_(.+)$/.exec(topic);
    const wait = topic === "text_work_wait" ? "work" : topic === "text_feedback_wait" ? "readback" : "";
    if (!operation && !wait) continue;
    const failure = value(topic + ".failure_code");
    if (failure == null) continue;
    const label = operation
      ? (operation[1] === "cpu" ? "CPU " : "Device ") + operation[2].replaceAll("_", " ")
      : wait;
    if (BigInt(failure)) parts.push(label + " failed (" + failure + ")");
    else if (operation) parts.push(label + (BigInt(value(topic + ".published")) ? " ready" : ""));
    else if (BigInt(value(topic + ".observed")) < BigInt(value(topic + ".target")))
      parts.push("Waiting for " + wait);
  }
  const rows = BigInt(value("text.backpressured_rows") ?? 0);
  if (rows) parts.push(rows + (rows === 1n ? " row" : " rows") + " awaiting output credit");
  return parts.join(" · ");
}
