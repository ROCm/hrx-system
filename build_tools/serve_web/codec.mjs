// Copyright 2026 The IREE Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The build and browser predict the same next bit from already decoded bytes.
// Each prediction divides one integer interval. The encoder emits its common
// leading bytes and the decoder selects the subinterval containing its input.
function transcode(length, chooseBit, shiftByte) {
  let low = 0;
  let high = 0xffffffff;
  const bytes = new Uint8Array(length);
  predict(bytes, (chance, index, shift) => {
    const middle = low + Math.floor((high - low) * (4096 - chance) / 4096);
    const bit = chooseBit(middle, index, shift);
    if (bit) low = middle + 1;
    else high = middle;
    while ((low >>> 24) === (high >>> 24)) {
      shiftByte(low >>> 24);
      low = (low << 8) >>> 0;
      high = (high << 8 | 255) >>> 0;
    }
    return bit;
  });
  return { bytes, low };
}

export function pack(source) {
  const packed = [];
  const { low } = transcode(source.length,
    (_, index, shift) => source[index] >>> shift & 1,
    (byte) => packed.push(byte));
  for (let shift = 24; shift >= 0; shift -= 8) packed.push(low >>> shift & 255);
  return Uint8Array.from(packed);
}

export function unpack(packed, length) {
  let code = new DataView(packed.buffer, packed.byteOffset, packed.byteLength).getUint32(0);
  let offset = 4;
  const { bytes } = transcode(length, (middle) => Number(code > middle), () => {
    code = (code << 8 | packed[offset++]) >>> 0;
  });
  if (offset !== packed.length) throw Error("Invalid workspace payload length");
  return bytes;
}

const combine = (prefix, symbol) => Math.imul(prefix ^ symbol, 16777619);
const tableSize = 1 << 18;

// Fixed-point log odds and their inverse keep the bitstream identical across
// JS engines. The quadratic interpolates log2 within each power of two.
function probabilityTables() {
  const logs = new Int16Array(4097);
  for (let value = 1; value < logs.length; ++value) {
    const power = 31 - Math.clz32(value);
    const fraction = ((value - (1 << power)) << 8) >>> power;
    logs[value] = power * 256 + fraction + ((11 * fraction * (256 - fraction) + 4096) >>> 13);
  }
  const odds = new Int16Array(256);
  const updates = new Uint8Array(512);
  // Each state holds two four-bit counts. Halving after twelve observations
  // gives recent observations more influence and keeps both counts in range.
  for (let pair = 0; pair < odds.length; ++pair) {
    const ones = pair & 15, zeros = pair >>> 4;
    odds[pair] = logs[4 * ones + 1] - logs[4 * zeros + 1];
    for (let bit = 0; bit < 2; ++bit) {
      let nextZeros = zeros + 1 - bit, nextOnes = ones + bit;
      if (nextZeros + nextOnes >= 12) {
        nextZeros = (nextZeros + 1) >>> 1;
        nextOnes = (nextOnes + 1) >>> 1;
      }
      updates[pair * 2 + bit] = nextZeros * 16 + nextOnes;
    }
  }
  const chances = new Uint16Array(6145);
  let chance = 1;
  for (let index = 0; index < chances.length; ++index) {
    while (chance < 4095 && logs[chance] - logs[4096 - chance] < index - 3072) ++chance;
    chances[index] = chance;
  }
  return { logs, odds, chances, updates };
}

// Identifier spelling and intervening punctuation recur across JS, HTML and
// CSS. Their recent history helps predict the next byte.
function characterKind(byte) {
  if (byte >= 97 && byte <= 122) return 1;
  if (byte >= 65 && byte <= 90) return 2;
  if (byte >= 48 && byte <= 57) return 3;
  if (byte === 36 || byte === 95) return 4;
  return 32 + (byte & 31);
}

function predict(bytes, transferBit) {
  const { logs, odds, chances, updates } = probabilityTables();
  // The first seven contexts retain suffix hashes for byte orders zero to six.
  const contexts = new Uint32Array(16);
  const suffix = contexts.subarray(0, 7);
  const tokens = new Uint32Array(6);
  const counts = new Uint8Array(contexts.length * tableSize);
  const slots = new Uint32Array(contexts.length);
  // Three independent lookbacks predict continuations after short suffixes,
  // long suffixes, and words. Only previously reconstructed bytes participate.
  const recent = new Uint32Array(3 * 65536);
  const lookbacks = new Uint32Array(3);
  const cursor = new Uint32Array(3);
  const matches = new Uint8Array(3);
  const scores = new Int16Array(contexts.length + matches.length);
  const width = scores.length;
  const weights = new Int32Array((1024 + 256 + 1024) * width).fill(143);
  let word = 0, previousWord = 0, punctuation = 0;
  let previous = 0, quote = 0, escaped = false;
  for (let index = 0; index < bytes.length; ++index) {
    const words = combine(word, previousWord);
    contexts.set([
      word, words, combine(word, punctuation), combine(word, tokens[5]),
      combine(quote, word), combine(tokens[3], quote), combine(quote, suffix[2]),
      combine(previousWord, punctuation), combine(previous, tokens[5]),
    ], suffix.length);
    lookbacks[0] = suffix[3];
    lookbacks[1] = suffix[6];
    lookbacks[2] = words;
    for (let history = 0; history < matches.length; ++history) {
      const key = lookbacks[history];
      const slot = history * 65536 + ((key ^ key >>> 16) & 65535);
      const position = recent[slot] - 1;
      if (!matches[history] && position >= 0) {
        let matched = 0;
        while (matched < 64 && matched < position &&
               bytes[index - matched - 1] === bytes[position - matched - 1]) ++matched;
        if (matched >= 3) {
          cursor[history] = position;
          matches[history] = matched;
        }
      }
      recent[slot] = index + 1;
    }
    const phase = Number(Boolean(word)) + 2 * Number(Boolean(quote));
    const kindBefore = characterKind(previous) & 31;
    let prefix = 1;
    let matching = 7;
    for (let shift = 7; shift >= 0; --shift) {
      for (let i = 0; i < contexts.length; ++i) {
        const hash = combine(contexts[i], prefix);
        const slot = i * tableSize + (Math.imul(hash ^ hash >>> 16, 0x45d9f3b) & (tableSize - 1));
        slots[i] = slot;
        scores[i] = odds[counts[slot]];
      }
      for (let i = 0; i < matches.length; ++i) {
        const bit = bytes[cursor[i]] >>> shift & 1;
        scores[contexts.length + i] = matching & (1 << i) ? (bit ? 1 : -1) * logs[matches[i] + 1] : 0;
      }
      // Three banks learn separate weights for the surrounding text, the bits
      // already known, and the preceding byte. Their 4:1:2 blend has a total
      // scale of 7 * 1024. Quantize each update after observing the bit.
      const local = ((7 - shift) * 32 + kindBefore + 256 * phase) * width;
      const tree = (1024 + prefix) * width;
      const byte = (1280 + (7 - shift) * 128 + (previous & 127)) * width;
      let sum = 0;
      for (let i = 0; i < width; ++i)
        sum += (4 * weights[local + i] + weights[tree + i] + 2 * weights[byte + i]) * scores[i];
      const chance = chances[Math.max(0, Math.min(6144, 3072 + Math.round(sum / 7168)))];
      const bit = transferBit(chance, index, shift);
      const error = bit * 4096 - chance;
      for (let i = 0; i < width; ++i) {
        const gradient = error * scores[i];
        const adjustment = (gradient + 131072) >> 18;
        weights[local + i] += adjustment;
        weights[byte + i] += adjustment;
        weights[tree + i] += (gradient + 65536) >> 17;
      }
      for (let i = 0; i < slots.length; ++i)
        counts[slots[i]] = updates[counts[slots[i]] * 2 + bit];
      for (let i = 0; i < matches.length; ++i)
        if ((bytes[cursor[i]] >>> shift & 1) !== bit) matching &= ~(1 << i);
      prefix = prefix * 2 + bit;
    }
    const value = bytes[index] = prefix & 255;
    for (let i = 0; i < matches.length; ++i) {
      if (matches[i] && bytes[cursor[i]] === value) {
        ++cursor[i];
        matches[i] = Math.min(64, matches[i] + 1);
      } else matches[i] = 0;
    }
    for (let i = suffix.length - 1; i; --i) suffix[i] = combine(suffix[i - 1], value + 1);
    const kind = characterKind(value);
    let token = 0;
    if (kind <= 4) {
      if (!word) token = 128 + Number(kind > 2);
      word = combine(word, value);
    } else {
      if (word) { previousWord = word; word = 0; }
      if (value > 32) punctuation = value;
      token = value;
    }
    if (token)
      for (let i = tokens.length - 1; i; --i) tokens[i] = combine(tokens[i - 1], token);
    if (!escaped && (value === 34 || value === 39 || value === 96))
      quote = quote === value ? 0 : quote || value;
    escaped = Boolean(quote) && value === 92 && !escaped;
    previous = value;
  }
}
