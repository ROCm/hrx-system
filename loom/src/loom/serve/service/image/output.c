// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/output.h"

#include <string.h>

// PNG's reflected IEEE CRC-32 polynomial, indexed one nibble at a time.
static uint32_t loom_serve_image_crc32(const uint8_t* data,
                                       iree_host_size_t length) {
  static const uint32_t table[16] = {
      0x00000000, 0x1db71064, 0x3b6e20c8, 0x26d930ac, 0x76dc4190, 0x6b6b51f4,
      0x4db26158, 0x5005713c, 0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c,
      0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c};
  uint32_t crc = UINT32_MAX;
  for (iree_host_size_t i = 0; i < length; ++i) {
    crc ^= data[i];
    crc = (crc >> 4) ^ table[crc & 15];
    crc = (crc >> 4) ^ table[crc & 15];
  }
  return ~crc;
}

static void loom_serve_image_store_be32(uint8_t* target, uint32_t value) {
  target[0] = (uint8_t)(value >> 24);
  target[1] = (uint8_t)(value >> 16);
  target[2] = (uint8_t)(value >> 8);
  target[3] = (uint8_t)value;
}

iree_status_t loom_serve_image_rgba8_png_size(uint32_t width, uint32_t height,
                                              iree_host_size_t* out_length) {
  *out_length = 0;
  const uint64_t pixels = (uint64_t)width * height;
  if (!width || !height || width > INT32_MAX || height > INT32_MAX ||
      pixels > IREE_HOST_SIZE_MAX / 4) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected exact positive packed RGBA8 shape");
  }
  const uint64_t row_length = (uint64_t)width * 4 + 1;
  const uint64_t raw_length = row_length * height;
  const uint64_t blocks = (raw_length + 65534) / 65535;
  const uint64_t idat_length = raw_length + 5 * blocks + 6;
  if (raw_length > INT32_MAX || idat_length > INT32_MAX ||
      idat_length + 57 > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "image exceeds one PNG data chunk");
  }
  *out_length = (iree_host_size_t)idat_length + 57;
  return iree_ok_status();
}

iree_status_t loom_serve_image_encode_rgba8_png(uint32_t width, uint32_t height,
                                                iree_const_byte_span_t rgba,
                                                iree_allocator_t host_allocator,
                                                iree_byte_span_t* out_png) {
  *out_png = iree_byte_span_empty();
  iree_host_size_t encoded_length = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_image_rgba8_png_size(width, height, &encoded_length));
  const uint64_t pixels = (uint64_t)width * height;
  if (rgba.data_length != pixels * 4) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected exact positive packed RGBA8 shape");
  }
  const uint64_t row_length = (uint64_t)width * 4 + 1;
  const uint64_t raw_length = row_length * height;
  const uint64_t blocks = (raw_length + 65534) / 65535;
  const uint64_t idat_length = encoded_length - 57;
  uint8_t* png = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, encoded_length, (void**)&png));
  memcpy(png, "\x89PNG\r\n\x1a\n", 8);
  loom_serve_image_store_be32(png + 8, 13);
  memcpy(png + 12, "IHDR", 4);
  loom_serve_image_store_be32(png + 16, width);
  loom_serve_image_store_be32(png + 20, height);
  png[24] = 8;
  png[25] = 6;
  memset(png + 26, 0, 3);
  loom_serve_image_store_be32(png + 29, loom_serve_image_crc32(png + 12, 17));
  loom_serve_image_store_be32(png + 33, (uint32_t)idat_length);
  memcpy(png + 37, "IDAT", 4);
  png[41] = 0x78;
  png[42] = 0x01;
  for (uint64_t block = 0; block < blocks; ++block) {
    uint8_t* header = png + 43 + block * (65535 + 5);
    const uint16_t length =
        (uint16_t)iree_min(65535, raw_length - block * 65535);
    header[0] = block + 1 == blocks ? 1 : 0;
    iree_unaligned_store_le_u16(header + 1, length);
    iree_unaligned_store_le_u16(header + 3, (uint16_t)~length);
  }
  uint32_t adler_first = 1;
  uint32_t adler_second = 0;
  for (uint64_t i = 0; i < raw_length; ++i) {
    const uint64_t column = i % row_length;
    const uint8_t value = column ? rgba.data[i - i / row_length - 1] : 0;
    // Five-byte stored-block headers interrupt the logical filtered stream.
    png[43 + i + 5 * (i / 65535 + 1)] = value;
    adler_first = (adler_first + value) % 65521;
    adler_second = (adler_second + adler_first) % 65521;
  }
  loom_serve_image_store_be32(png + 41 + idat_length - 4,
                              (adler_second << 16) | adler_first);
  loom_serve_image_store_be32(
      png + 41 + idat_length,
      loom_serve_image_crc32(png + 37, (iree_host_size_t)idat_length + 4));
  uint8_t* end = png + 45 + idat_length;
  loom_serve_image_store_be32(end, 0);
  memcpy(end + 4, "IEND", 4);
  loom_serve_image_store_be32(end + 8, loom_serve_image_crc32(end + 4, 4));
  *out_png = iree_make_byte_span(png, encoded_length);
  return iree_ok_status();
}

// RIFF chunks use little-endian integers. All payloads written below are even.
static void video_le32(uint8_t* p, uint32_t value) {
  for (int i = 0; i < 4; ++i) p[i] = (uint8_t)(value >> (8 * i));
}
static uint8_t* video_chunk(uint8_t* p, const char* tag, uint32_t size) {
  memcpy(p, tag, 4);
  video_le32(p + 4, size);
  return p + 8;
}
static uint8_t* video_list(uint8_t* p, const char* tag, uint32_t size) {
  p = video_chunk(p, "LIST", size);
  memcpy(p, tag, 4);
  return p + 4;
}

iree_status_t loom_serve_video_size(uint32_t width, uint32_t height,
                                   uint32_t frames, uint32_t samples,
                                   iree_host_size_t* out_length) {
  *out_length = 0;
  if (!width || !height || !frames || width > INT16_MAX || height > INT16_MAX ||
      frames > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "unsupported AVI geometry");
  }
  uint64_t raw = (uint64_t)width * height * frames * 4 + (uint64_t)samples * 2;
  if (raw + (uint64_t)frames * 16 + 512 > INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "clip exceeds AVI size limit");
  }
  *out_length = (iree_host_size_t)raw;
  return iree_ok_status();
}

static uint8_t* video_stream(uint8_t* cursor, bool audio, uint32_t rate,
                             uint32_t length, uint32_t width, uint32_t height) {
  uint32_t format_size = audio ? 16 : 40;
  cursor = video_list(cursor, "strl", 4 + 64 + 8 + format_size);
  uint8_t* stream = video_chunk(cursor, "strh", 56);
  memcpy(stream, audio ? "auds" : "vidsDIB ", audio ? 4 : 8);
  video_le32(stream + 20, 1);
  video_le32(stream + 24, rate);
  video_le32(stream + 32, length);
  video_le32(stream + 40, UINT32_MAX);
  video_le32(stream + 44, audio ? 2 : 0);
  if (!audio) video_le32(stream + 52, width | (height << 16));
  uint8_t* fmt = video_chunk(stream + 56, "strf", format_size);
  if (audio) {
    video_le32(fmt, 1 | (1u << 16));  // PCM, mono
    video_le32(fmt + 4, rate);
    video_le32(fmt + 8, rate * 2);
    video_le32(fmt + 12, 2 | (16u << 16));
  } else {
    video_le32(fmt, 40);
    video_le32(fmt + 4, width);
    video_le32(fmt + 8, height);
    video_le32(fmt + 12, 1 | (32u << 16));  // One plane, 32-bit BGRX.
    video_le32(fmt + 20, width * height * 4);
  }
  return fmt + format_size;
}

iree_status_t loom_serve_video_encode_avi(
    uint32_t width, uint32_t height, uint32_t frames, uint32_t fps,
    uint32_t rate, uint32_t samples, iree_const_byte_span_t raw,
    iree_allocator_t allocator, iree_byte_span_t* output) {
  *output = iree_byte_span_empty();
  iree_host_size_t raw_size = 0;
  IREE_RETURN_IF_ERROR(loom_serve_video_size(width, height, frames, samples, &raw_size));
  if (raw.data_length != raw_size || !fps || fps > 1000 ||
      rate > 384000 || (!rate != !samples)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid video timing or clip buffer");
  }
  uint32_t header = 4 + 64 + 124 + (samples ? 100 : 0);
  uint32_t movie = 4 + raw_size + frames * (samples ? 16 : 8);
  uint32_t total = 12 + 8 + header + 8 + movie;
  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(allocator, total, (void**)&data));
  uint8_t* cursor = video_chunk(data, "RIFF", total - 8);
  memcpy(cursor, "AVI ", 4);
  cursor = video_list(cursor + 4, "hdrl", header);
  uint8_t* main = video_chunk(cursor, "avih", 56);
  video_le32(main, 1000000 / fps);
  video_le32(main + 16, frames);
  video_le32(main + 24, samples ? 2 : 1);
  video_le32(main + 32, width);
  video_le32(main + 36, height);
  cursor = video_stream(main + 56, false, fps, frames, width, height);
  if (samples) cursor = video_stream(cursor, true, rate, samples, 0, 0);
  cursor = video_list(cursor, "movi", movie);
  uint32_t frame_bytes = width * height * 4;
  const uint8_t* pcm = raw.data + frames * frame_bytes;
  for (uint32_t i = 0; i < frames; ++i) {
    cursor = video_chunk(cursor, "00db", frame_bytes);
    for (uint32_t y = height; y-- > 0;) {
      const uint8_t* row = raw.data + i * frame_bytes + y * width * 4;
      for (uint32_t x = 0; x < width; ++x, row += 4, cursor += 4) {
        cursor[0] = row[2];
        cursor[1] = row[1];
        cursor[2] = row[0];
        cursor[3] = row[3];
      }
    }
    if (samples) {
      uint32_t first = (uint64_t)i * samples / frames;
      uint32_t end = (uint64_t)(i + 1) * samples / frames;
      uint32_t length = (end - first) * 2;
      cursor = video_chunk(cursor, "01wb", length);
      memcpy(cursor, pcm + first * 2, length);
      cursor += length;
    }
  }
  *output = iree_make_byte_span(data, total);
  return iree_ok_status();
}
