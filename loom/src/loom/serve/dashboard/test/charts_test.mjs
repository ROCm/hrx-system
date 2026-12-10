// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from "node:assert/strict";
import test from "node:test";
import { CounterRate, drawChart, Ring } from "../charts.js";
import { pendingTextWork } from "../model-work.js";

test("model work follows the current observation and exact host timeline", () => {
  function sample(gauges) {
    const fields = new Map(), topics = [];
    for (const [topic, values] of Object.entries(gauges)) {
      topics.push({ topic });
      for (const [name, value] of Object.entries(values))
        fields.set(topic + "." + name, { value: String(value) });
    }
    return pendingTextWork(topics, fields);
  }
  const target = 2n ** 60n + 1n;
  const wait = { target, observed: target - 1n, failure_code: 0 };
  assert.equal(sample({
    text: { backpressured_rows: 1 }, text_cohort: { epoch: 42 },
    text_device_epoch_allocations: { published: 0, failure_code: 0 },
    text_work_wait: wait, text_feedback_wait: { ...wait, target: 0 },
  }), "Epoch 42 · Device epoch allocations · Waiting for work · 1 row awaiting output credit");
  assert.equal(sample({
    text_device_epoch: { published: 1, failure_code: 0 },
    text_cpu_prepare: { published: 0, failure_code: 0 },
    text_work_wait: { ...wait, observed: target }, text_feedback_wait: wait,
  }), "Device epoch ready · CPU prepare · Waiting for readback");
  assert.equal(sample({ text_feedback_wait: { ...wait, failure_code: 13 } }), "readback failed (13)");
  assert.equal(sample({ text: { backpressured_rows: 0 } }), "");
  assert.equal(sample({ embedding: { items: 3 } }), "");
});

test("rates retain single events above double precision and restart across observation gaps", () => {
  const rate = new CounterRate(), second = 1000000000n, base = 2n ** 60n;
  const sample = (time, total) => rate.push(BigInt(time) * second, total?.toString());
  assert.ok(Number.isNaN(sample(0, base)));
  assert.equal(sample(2, base + 1n), 0.5);
  assert.equal(sample(5, base + 5n), 1);
  assert.ok(Number.isNaN(sample(11, base + 90n)));
  assert.equal(sample(13, base + 90n), 0);
  assert.ok(Number.isNaN(sample(15, 3n)));
  assert.ok(Number.isNaN(sample(17, null)));
  assert.ok(Number.isNaN(sample(19, 5n)));
  assert.equal(sample(21, 7n), 1);
});

test("bounded sparklines connect regular polls and leave missed intervals blank", (t) => {
  const ring = new Ring("gold", 4);
  for (const time of [0, 2001, 4002, 12000, 14001]) ring.push(time, 1);
  const retained = [];
  ring.each((time) => retained.push(time));
  assert.deepEqual(retained, [2001, 4002, 12000, 14001]);

  const path = [];
  const context = {
    setTransform() {}, clearRect() {}, beginPath() {}, stroke() {}, arc() {}, fill() {},
    moveTo(x) { path.push(["start", x]); }, lineTo(x) { path.push(["connect", x]); },
  };
  const canvas = { clientWidth: 60, clientHeight: 24, getContext: () => context };
  globalThis.devicePixelRatio = 1;
  t.after(() => delete globalThis.devicePixelRatio);
  drawChart(canvas, [ring], 14001, 60000, { maxGapMs: 5000 });
  assert.deepEqual(path.map(([op]) => op), ["start", "connect", "start", "connect"]);
  assert.equal(path.at(-1)[1], 60);
  ring.clear();
  assert.equal(ring.count, 0);
});
