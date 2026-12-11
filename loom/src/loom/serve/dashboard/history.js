// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The picker retains navigation fields. Model settings, queued messages, and
// private transcripts belong to the workspace and can dwarf a fleet's titles.
export function chatHistory(headers, { id, family = id } = {}, previous) {
  const rows = headers.map(({ id, title, task, family, pinned, parent, checkpoint, working, inbox, updated }) => ({
    id, title, task, family, pinned, parent, working, updated, queued: !!inbox?.length,
    checkpoint: checkpoint && !checkpoint.error,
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

export const idlePeerLimit = 4;

// Keep every running or parked peer, then the most recently used idle
// peers. The full family remains available through the chat picker.
export function activityRows(peers, selected, state) {
  const family = selected.family || selected.id;
  const rows = [];
  for (const peer of peers) {
    if (peer.id !== selected.id && peer.family === family) rows.push([peer, state(peer)]);
  }
  rows.sort(([a, x], [b, y]) => x - y || b.updated - a.updated);
  const firstIdle = rows.findIndex(([, rank]) => rank === 3);
  return firstIdle < 0 ? rows : rows.slice(0, firstIdle + idlePeerLimit);
}
