// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/media/image.h"

#include <string.h>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "loom/serve/media/image_codec.h"

// Ordinary data URLs and bare video frames decode directly from the request.
// Only JSON escapes need a temporary transport buffer.
static iree_status_t loom_serve_media_image_source_decode(
    loom_serve_media_image_source_t source, iree_host_size_t maximum_length,
    iree_allocator_t host_allocator,
    loom_serve_media_image_format_t* out_format, iree_byte_span_t* out_data) {
  const bool has_escapes =
      source.value.size > 0 &&
      memchr(source.value.data, '\\', source.value.size) != NULL;
  iree_host_size_t transport_length = source.value.size;
  if (has_escapes) {
    IREE_RETURN_IF_ERROR(
        iree_json_unescape_string(source.value, 0, NULL, &transport_length));
  }
  const iree_host_size_t maximum_encoded_length =
      iree_base64_encoded_size(maximum_length);
  iree_host_size_t maximum_transport_length = 0;
  if (maximum_encoded_length == IREE_HOST_SIZE_MAX ||
      !iree_host_size_checked_add(
          maximum_encoded_length,
          source.format
              ? 0
              : sizeof("data:image/x-portable-arbitrarymap;base64,") - 1,
          &maximum_transport_length) ||
      transport_length > maximum_transport_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoded image exceeds the compressed byte bound");
  }
  if (!transport_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoded image is empty");
  }

  char* scratch = NULL;
  iree_string_view_t encoded = source.value;
  iree_status_t status = iree_ok_status();
  if (has_escapes) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        host_allocator, transport_length, (void**)&scratch));
    status = iree_json_unescape_string(source.value, transport_length, scratch,
                                       &transport_length);
    encoded = iree_make_string_view(scratch, transport_length);
  }
  loom_serve_media_image_format_t format = source.format;
  if (iree_status_is_ok(status) && !format) {
    if (iree_string_view_consume_prefix(&encoded,
                                        IREE_SV("data:image/png;base64,"))) {
      format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/jpeg;base64,")) ||
               iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/jpg;base64,"))) {
      format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/gif;base64,"))) {
      format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_GIF;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/webp;base64,"))) {
      format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_WEBP;
    } else if (iree_string_view_consume_prefix(
                   &encoded,
                   IREE_SV("data:image/x-portable-arbitrarymap;base64,"))) {
      format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM;
    } else {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "image_url must be a base64 PNG, JPEG, GIF, WebP, or PAM data URL");
    }
  }
  iree_host_size_t decoded_length = 0;
  if (iree_status_is_ok(status)) {
    decoded_length = iree_base64_decoded_size(encoded);
    if (!decoded_length || decoded_length == IREE_HOST_SIZE_MAX ||
        decoded_length > maximum_length) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "compressed image must contain between 1 and %" PRIhsz " bytes",
          maximum_length);
    }
  }
  uint8_t* data = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_uninitialized(host_allocator, decoded_length,
                                                 (void**)&data);
  }
  if (iree_status_is_ok(status)) {
    status = iree_base64_decode(
        encoded, iree_make_byte_span(data, decoded_length), &decoded_length);
  }
  iree_allocator_free(host_allocator, scratch);
  if (iree_status_is_ok(status)) {
    *out_format = format;
    *out_data = iree_make_byte_span(data, decoded_length);
  } else {
    iree_allocator_free(host_allocator, data);
  }
  return status;
}

static iree_status_t loom_serve_media_image_inspect_compressed(
    loom_serve_media_image_format_t format, iree_const_byte_span_t compressed,
    const loom_serve_media_image_limits_t* limits,
    loom_serve_media_image_info_t* out_info) {
  memset(out_info, 0, sizeof(*out_info));
  const loom_serve_media_image_codec_t* codec =
      loom_serve_media_image_codec(format);
  if (!codec) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "image codec is disabled in this build");
  }
  loom_serve_media_image_inspection_t inspection = {
      .data = compressed,
  };
  codec->inspect(1, &inspection);
  iree_status_t status = inspection.status;
  *out_info = inspection.info;
  uint64_t pixel_count = 0;
  if (iree_status_is_ok(status)) {
    pixel_count = (uint64_t)out_info->width * (uint64_t)out_info->height;
    if (!out_info->width || !out_info->height ||
        out_info->width > limits->width || out_info->height > limits->height ||
        pixel_count > limits->pixels) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "image geometry %" PRIu32 "x%" PRIu32
                                " exceeds the configured bound",
                                out_info->width, out_info->height);
    }
  }
  if (iree_status_is_ok(status)) {
    if (pixel_count > IREE_HOST_SIZE_MAX / out_info->pixel_format) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "image pixel storage size overflow");
    }
  }
  if (iree_status_is_ok(status)) {
    const bool swaps_axes = out_info->orientation >= 5;
    out_info->display_width = swaps_axes ? out_info->height : out_info->width;
    out_info->display_height = swaps_axes ? out_info->width : out_info->height;
    out_info->compressed_length = compressed.data_length;
    out_info->pixel_length =
        (iree_host_size_t)pixel_count * out_info->pixel_format;
    loom_serve_media_digest_compute(compressed, &out_info->digest);
  } else {
    memset(out_info, 0, sizeof(*out_info));
  }
  return status;
}

iree_status_t loom_serve_media_image_input_initialize(
    loom_serve_media_image_source_t source,
    const loom_serve_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_serve_media_image_input_t* out_input) {
  memset(out_input, 0, sizeof(*out_input));
  loom_serve_media_image_format_t format;
  iree_byte_span_t compressed;
  IREE_RETURN_IF_ERROR(loom_serve_media_image_source_decode(
      source, limits->compressed_bytes, host_allocator, &format, &compressed));
  iree_status_t status = loom_serve_media_image_inspect_compressed(
      format,
      iree_make_const_byte_span(compressed.data, compressed.data_length),
      limits, &out_input->info);
  if (iree_status_is_ok(status)) {
    out_input->host_allocator = host_allocator;
    out_input->compressed_data = compressed.data;
  } else {
    iree_allocator_free(host_allocator, compressed.data);
  }
  return status;
}

static bool loom_serve_media_image_is_space(char value) {
  return value == ' ' || value == '\t';
}

static iree_string_view_t loom_serve_media_image_trim_spaces(
    iree_string_view_t value) {
  while (value.size && loom_serve_media_image_is_space(value.data[0])) {
    ++value.data;
    --value.size;
  }
  while (value.size &&
         loom_serve_media_image_is_space(value.data[value.size - 1])) {
    --value.size;
  }
  return value;
}

static iree_status_t loom_serve_media_image_sniff_bytes(
    iree_const_byte_span_t bytes, loom_serve_media_image_format_t* out_format) {
  *out_format = (loom_serve_media_image_format_t)0;
  static const uint8_t kPngMagic[8] = {0x89, 'P',  'N',  'G',
                                       0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.data_length >= sizeof(kPngMagic) &&
      memcmp(bytes.data, kPngMagic, sizeof(kPngMagic)) == 0) {
    *out_format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG;
    return iree_ok_status();
  }
  if (bytes.data_length >= 3 && bytes.data[0] == 0xFF &&
      bytes.data[1] == 0xD8 && bytes.data[2] == 0xFF) {
    *out_format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG;
    return iree_ok_status();
  }
  if (bytes.data_length >= 6 && (memcmp(bytes.data, "GIF87a", 6) == 0 ||
                                 memcmp(bytes.data, "GIF89a", 6) == 0)) {
    *out_format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_GIF;
    return iree_ok_status();
  }
  if (bytes.data_length >= 12 && memcmp(bytes.data, "RIFF", 4) == 0 &&
      memcmp(bytes.data + 8, "WEBP", 4) == 0) {
    *out_format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_WEBP;
    return iree_ok_status();
  }
  if (bytes.data_length >= 3 && bytes.data[0] == 'P' && bytes.data[1] == '7' &&
      (bytes.data[2] == '\n' || bytes.data[2] == '\r' || bytes.data[2] == ' ' ||
       bytes.data[2] == '\t')) {
    *out_format = LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM;
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "image input must be PNG, JPEG, GIF, WebP, or PAM");
}

static iree_status_t loom_serve_media_image_check_content_type(
    iree_string_view_t content_type, loom_serve_media_image_format_t sniffed) {
  if (!content_type.size) {
    return iree_ok_status();
  }
  iree_string_view_t media_type;
  iree_string_view_t params;
  iree_string_view_split(content_type, ';', &media_type, &params);
  media_type = loom_serve_media_image_trim_spaces(media_type);
  if (!media_type.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image Content-Type is empty");
  }
  if (iree_string_view_equal_case(media_type,
                                  IREE_SV("application/octet-stream"))) {
    return iree_ok_status();
  }
  static const struct {
    const char* mime_type;
    loom_serve_media_image_format_t format;
  } kMimeFormats[] = {
      {"image/png", LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG},
      {"image/jpeg", LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG},
      {"image/jpg", LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG},
      {"image/gif", LOOM_SERVE_MEDIA_IMAGE_FORMAT_GIF},
      {"image/webp", LOOM_SERVE_MEDIA_IMAGE_FORMAT_WEBP},
      {"image/x-portable-arbitrarymap", LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM},
  };
  loom_serve_media_image_format_t declared = (loom_serve_media_image_format_t)0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kMimeFormats); ++i) {
    if (iree_string_view_equal_case(
            media_type, iree_make_cstring_view(kMimeFormats[i].mime_type))) {
      declared = kMimeFormats[i].format;
      break;
    }
  }
  if (!declared) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported image Content-Type '%.*s'",
                            (int)media_type.size, media_type.data);
  }
  if (declared != sniffed) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "image Content-Type does not match binary signature");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_media_image_input_initialize_bytes(
    iree_const_byte_span_t bytes, iree_string_view_t content_type,
    const loom_serve_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_serve_media_image_input_t* out_input) {
  if (out_input) {
    memset(out_input, 0, sizeof(*out_input));
  }
  if (!out_input || !limits) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image input initialization requires output and "
                            "limits");
  }
  if (!bytes.data_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoded image is empty");
  }
  if (!bytes.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoded image bytes must not be null");
  }
  if (bytes.data_length > limits->compressed_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "compressed image must contain between 1 and %" PRIhsz " bytes",
        limits->compressed_bytes);
  }
  loom_serve_media_image_format_t format = (loom_serve_media_image_format_t)0;
  IREE_RETURN_IF_ERROR(loom_serve_media_image_sniff_bytes(bytes, &format));
  IREE_RETURN_IF_ERROR(
      loom_serve_media_image_check_content_type(content_type, format));
  IREE_RETURN_IF_ERROR(loom_serve_media_image_inspect_compressed(
      format, bytes, limits, &out_input->info));
  uint8_t* allocation = NULL;
  iree_status_t status = iree_allocator_malloc_uninitialized(
      host_allocator, bytes.data_length, (void**)&allocation);
  if (iree_status_is_ok(status)) {
    memcpy(allocation, bytes.data, bytes.data_length);
    out_input->host_allocator = host_allocator;
    out_input->compressed_data = allocation;
  } else {
    memset(out_input, 0, sizeof(*out_input));
  }
  return status;
}

void loom_serve_media_image_input_release_data(
    loom_serve_media_image_input_t* input) {
  iree_allocator_free(input->host_allocator, input->compressed_data);
  input->compressed_data = NULL;
}

iree_status_t loom_serve_media_image_inspect(
    loom_serve_media_image_source_t source,
    const loom_serve_media_image_limits_t* limits,
    iree_allocator_t host_allocator, loom_serve_media_image_info_t* out_info) {
  loom_serve_media_image_input_t input;
  iree_status_t status = loom_serve_media_image_input_initialize(
      source, limits, host_allocator, &input);
  *out_info = input.info;
  loom_serve_media_image_input_release_data(&input);
  return status;
}

iree_status_t loom_serve_media_image_decode_batch(
    iree_host_size_t count, const loom_serve_media_image_input_t* const* inputs,
    const iree_byte_span_t* pixels, iree_allocator_t host_allocator,
    iree_status_t* out_statuses) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    out_statuses[i] = iree_ok_status();
  }
  if (!count) {
    return iree_ok_status();
  }
  iree_host_size_t scratch_bytes = 0;
  if (!iree_host_size_checked_mul(
          count, sizeof(loom_serve_media_image_decoding_t), &scratch_bytes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "image batch scratch size overflow");
  }
  loom_serve_media_image_decoding_t* decoding = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, scratch_bytes, (void**)&decoding));
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (pixels[i].data_length != inputs[i]->info.pixel_length) {
      out_statuses[i] = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "pixel destination has %zu bytes but image requires %zu",
          pixels[i].data_length, inputs[i]->info.pixel_length);
    }
  }
  const loom_serve_media_image_codec_t* const* codecs = NULL;
  const iree_host_size_t codec_count = loom_serve_media_image_codecs(&codecs);
  for (iree_host_size_t c = 0; c < codec_count; ++c) {
    iree_host_size_t selected_count = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i]->info.format == codecs[c]->format &&
          iree_status_is_ok(out_statuses[i])) {
        decoding[selected_count++] = (loom_serve_media_image_decoding_t){
            .data = iree_make_const_byte_span(
                inputs[i]->compressed_data, inputs[i]->info.compressed_length),
            .info = &inputs[i]->info,
            .pixels = pixels[i]};
      }
    }
    if (!selected_count) {
      continue;
    }
    codecs[c]->decode(selected_count, decoding);
    iree_host_size_t selected_index = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i]->info.format == codecs[c]->format &&
          iree_status_is_ok(out_statuses[i])) {
        out_statuses[i] = decoding[selected_index++].status;
      }
    }
  }
  iree_allocator_free(host_allocator, decoding);
  return iree_ok_status();
}
