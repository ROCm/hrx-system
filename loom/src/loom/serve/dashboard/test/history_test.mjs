// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";
import { activityRows, chatHistory } from "../history.js";
import { emptySession, forkSession } from "../storage.js";

test("the chat picker stays small as families grow", () => {
  const root = emptySession("local"), other = emptySession("local");
  const agents = Array.from({ length: 200 }, (_, i) => {
    const family = i < 150 ? root.id : other.id;
    const title = "scout-" + i;
    return { ...emptySession("local", {}, family + "." + title), family, title };
  });
  const selected = agents[0], pinned = agents.at(-1);
  selected.title = "Tree inventory";
  selected.task = "Count the trees";
  pinned.pinned = true;
  const fork = forkSession(selected, 0, "chat", {});
  fork.parent.action = "retry";
  const rows = [pinned, root, fork, other, ...agents.slice(0, -1)];

  const ids = (rows) => rows.map((row) => row.id);
  const home = chatHistory(rows, root);
  assert.deepEqual(ids(home.choices), ids([pinned, root, fork, other]));
  assert.deepEqual(ids(home.peers), ids(agents.slice(0, 150)));
  const [first] = home.peers;
  assert.equal(first.title, "Tree inventory");
  assert.equal(first.task, "Count the trees");
  assert(!("settings" in home.peers[0] || "entries" in home.peers[0]));
  const agent = chatHistory(rows, selected);
  assert.deepEqual(ids(agent.choices), [...ids(home.choices), selected.id]);
  assert.deepEqual(agent.peers, home.peers);
  assert.deepEqual(ids(agent.alternatives.get(0)), [fork.id]);
  assert.equal(chatHistory(rows, fork).labels.get(selected.id).title, selected.title);
  const orphan = chatHistory(rows.filter((row) => row !== root), selected);
  assert(!orphan.labels.has(root.id));
  assert.deepEqual(orphan.peers, home.peers);
  assert.deepEqual(chatHistory(rows, emptySession("local")).peers, []);
});

test("a surviving namesake retains the ID shown before deletion", () => {
  const rows = ["aaaaaa", "bbbbbb", "aaaaaa"].map((prefix, index) => ({
    id: prefix + String(index).padStart(26, "0"), title: "Review",
  }));
  const short = chatHistory(rows.slice(0, 2), rows[0]);
  assert.equal(short.labels.get(rows[0].id).suffix, "aaaaaa");
  const all = chatHistory(rows, rows[0], short.labels);
  assert.deepEqual(rows.map((row) => all.labels.get(row.id).suffix), rows.map((row) => row.id));
  const last = chatHistory([rows[0]], rows[0], all.labels).labels.get(rows[0].id);
  assert.equal(last.suffix, rows[0].id);
  assert.equal(last.shared, false);
});

test("activity includes every running descendant and bounds recently idle peers", () => {
  const root = {id: "home"}, child = {id: "child", family: root.id};
  const peers = Array.from({length: 16}, (_, i) =>
    ({id: String(i), family: root.id, updated: i, rank: i < 5 ? i % 3 : 3}));
  peers.push(child, {id: "stranger", family: "other", rank: 0});
  const result = activityRows(peers, child, (row) => row.rank);
  assert.deepEqual(result.map(([row]) => row.id), ["3","0","4","1","2","15","14","13","12"]);
  assert.deepEqual(activityRows(peers, {id: "empty"}, () => 0), []);
});
