// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

export const RATE_WINDOW_NS = 5000000000n;

const formats = [];
function formatNumber(value, digits) {
  const formatter = formats[digits] ??= new Intl.NumberFormat(undefined, { maximumFractionDigits: digits });
  return formatter.format(value);
}
export const format = value => Number.isFinite(value) ? formatNumber(value, value < 10 ? 1 : 0) : "—";
export const formatRate = value => value > 0 && value < 0.1 ? value.toPrecision(2) : format(value);
export const integer = value => formatNumber(BigInt(value), 0);

export const scaled = (value, base, units) => {
  if (!Number.isFinite(value)) return "—";
  let unit = 0;
  while (value >= base && unit < units.length - 1) {
    value /= base;
    ++unit;
  }
  return `${format(value)} ${units[unit]}`;
};
export const bytes = (value) => scaled(value, 1024, ["B", "KiB", "MiB", "GiB", "TiB"]);

// Fixed history, independent of server uptime, counter magnitude, and traffic.
export class Ring {
  constructor(color, capacity = 512) {
    this.color = color;
    this.times = new Float64Array(capacity);
    this.values = new Float64Array(capacity);
    this.clear();
  }
  clear() {
    this.count = 0;
    this.next = 0;
    this.peak = NaN;
  }
  push(time, value) {
    this.times[this.next] = time;
    this.values[this.next] = value;
    this.next = (this.next + 1) % this.times.length;
    this.count = Math.min(this.count + 1, this.times.length);
    if (Number.isFinite(value)) this.peak = Math.max(this.peak || 0, value);
  }
  each(callback) {
    for (let i = 0; i < this.count; ++i) {
      const index =
        (this.next - this.count + i + this.times.length) % this.times.length;
      callback(this.times[index], this.values[index]);
    }
  }
}

// Retain exact counters, not an unweighted mean of interval rates. The oldest
// sample brackets the five-second boundary; warm-up uses only observed time.
// Each sample enters and leaves this fixed window once. A reset or an interval
// longer than the window starts a new baseline instead of inventing activity.
export class CounterRate {
  constructor() {
    this.times = new BigUint64Array(64);
    this.values = new BigUint64Array(64);
    this.first = 0;
    this.count = 0;
    this.peak = NaN;
    this.value = NaN;
  }
  reset() {
    this.count = 0;
    this.value = NaN;
  }
  push(time, raw, unchangedUntil = 0n) {
    if (raw == null) {
      this.reset();
      return NaN;
    }
    const value = BigInt(raw);
    if (this.count) {
      const last = (this.first + this.count - 1) % this.times.length;
      // A matching source revision proves the old value persisted through a
      // sampled boundary. Bridge quiet periods, never an unobserved gap or a
      // reconnect, so the first burst after idleness remains measurable.
      if (
        time - this.times[last] > RATE_WINDOW_NS &&
        unchangedUntil >= time - RATE_WINDOW_NS &&
        unchangedUntil > this.times[last] &&
        value >= this.values[last]
      ) {
        this.first = last;
        this.count = 1;
        this.times[last] = time - RATE_WINDOW_NS;
      }
      if (
        time <= this.times[last] ||
        time - this.times[last] > RATE_WINDOW_NS ||
        value < this.values[last]
      )
        this.reset();
    }
    if (this.count === this.times.length) {
      this.first = (this.first + 1) % this.times.length;
      --this.count;
    }
    const index = (this.first + this.count++) % this.times.length;
    this.times[index] = time;
    this.values[index] = value;
    while (this.count > 1) {
      const next = (this.first + 1) % this.times.length;
      if (this.times[next] > time - RATE_WINDOW_NS) break;
      this.first = next;
      --this.count;
    }
    const elapsed = time - this.times[this.first];
    this.value =
      elapsed > 0n
        ? Number(value - this.values[this.first]) / (Number(elapsed) / 1e9)
        : NaN;
    // A short warm-up interval is not a five-second throughput peak. Baseline
    // resets preserve observed peaks; replacing the source replaces this object.
    if (elapsed >= RATE_WINDOW_NS)
      this.peak = Math.max(this.peak || 0, this.value);
    return this.value;
  }
}

export function drawChart(canvas, series, now, windowMs, { grid, extend, maxGapMs = 2000 } = {}) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const left = grid ? 35 : 0;
  const top = grid ? 10 : 3;
  const bottom = height - 3;
  let maximum = 1;
  for (const ring of series) {
    let last = NaN;
    ring.each((time, value) => {
      if (time <= now) last = value;
      if (time >= now - windowMs && time <= now && Number.isFinite(value))
        maximum = Math.max(maximum, value);
    });
    if (extend && Number.isFinite(last)) maximum = Math.max(maximum, last);
  }
  maximum *= 1.15;
  if (grid) {
    context.font = "9px ui-monospace, monospace";
    context.fillStyle = grid.dim;
    context.strokeStyle = grid.rule;
    context.lineWidth = 0.7;
    for (let i = 0; i <= 4; ++i) {
      const y = top + ((bottom - top) * i) / 4;
      context.fillText(format(maximum * (1 - i / 4)), 0, y + 3);
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(width, y);
      context.stroke();
    }
  }
  const x = (time) => left + ((time - now + windowMs) / windowMs) * (width - left);
  const y = (value) => bottom - (value / maximum) * (bottom - top);
  for (const ring of series) {
    context.strokeStyle = ring.color;
    context.fillStyle = ring.color;
    context.lineWidth = grid ? 1.7 : 1.4;
    context.beginPath();
    let lastTime, lastValue, connected;
    ring.each((time, value) => {
      if (time > now) return;
      if (time >= now - windowMs && Number.isFinite(value)) {
        if (connected && time - lastTime <= maxGapMs) context.lineTo(x(time), y(value));
        else context.moveTo(x(time), y(value));
        connected = true;
      } else connected = false;
      lastTime = time;
      lastValue = value;
    });
    context.stroke();
    if (!Number.isFinite(lastValue)) continue;
    if (connected) {
      context.beginPath();
      context.arc(x(lastTime), y(lastValue), grid ? 2.5 : 2, 0, 2 * Math.PI);
      context.fill();
    }
    // Extend the last observation visually without inventing history samples.
    if (extend) {
      context.beginPath();
      context.moveTo(Math.max(left, x(lastTime)), y(lastValue));
      context.lineTo(width, y(lastValue));
      context.setLineDash([2, 4]);
      context.globalAlpha = .5;
      context.stroke();
      context.globalAlpha = 1;
      context.setLineDash([]);
    }
  }
}
