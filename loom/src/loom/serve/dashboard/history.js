// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The picker retains navigation fields. Model settings, queued messages, and
// private transcripts belong to the workspace and can dwarf a fleet's titles.
export function chatHistory(headers, { id, family = id } = {}, previous) {
  const rows = headers.map(({ id, title, family, pinned, parent, checkpoint }) => ({
    id, title, family, pinned, parent, checkpoint: checkpoint && !checkpoint.error,
  }));
  const labels = new Map();
  for (const group of Map.groupBy(rows, (row) => row.title).values()) {
    const shared = group.length > 1;
    const full = shared && new Set(group.map((row) => row.id.slice(0, 6))).size < group.length;
    for (const row of group) {
      // A surviving choice keeps its visible ID when its namesake is removed.
      row.suffix = full
        ? row.id
        : previous?.get(row.id)?.suffix || (shared ? row.id.slice(0, 6) : "");
      row.shared = shared;
      labels.set(row.id, row);
    }
  }
  return {
    labels,
    choices: rows.filter((row) => !row.family || row.pinned || row.id === id),
    peers: rows.filter((row) => row.family === family),
    alternatives: Map.groupBy(
      rows.filter((row) => row.parent?.id === id && row.parent.action),
      (row) => row.parent.count,
    ),
  };
}
