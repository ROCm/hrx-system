// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/media/image.h"

#include <string.h>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "loom/service/media/image_codecs.h"

// Ordinary data URLs and bare video frames decode directly from the request.
// Only JSON escapes need a temporary transport buffer.
static iree_status_t loom_service_media_image_source_decode(
    loom_service_media_image_source_t source, iree_host_size_t maximum_length,
    iree_allocator_t host_allocator, iree_codec_image_format_t* out_format,
    iree_byte_span_t* out_data) {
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
  iree_codec_image_format_t format = source.format;
  if (iree_status_is_ok(status) && !format) {
    if (iree_string_view_consume_prefix(&encoded,
                                        IREE_SV("data:image/png;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_PNG;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/jpeg;base64,")) ||
               iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/jpg;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_JPEG;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/gif;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_GIF;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/webp;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_WEBP;
    } else if (iree_string_view_consume_prefix(
                   &encoded,
                   IREE_SV("data:image/x-portable-arbitrarymap;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_PAM;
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

static iree_status_t loom_service_media_image_inspect_compressed(
    iree_codec_image_format_t format, iree_const_byte_span_t compressed,
    const loom_service_media_image_limits_t* limits,
    loom_service_media_image_info_t* out_info) {
  memset(out_info, 0, sizeof(*out_info));
  const iree_codec_image_codec_t* codec =
      loom_service_media_image_codec(format);
  if (!codec) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "image codec is disabled in this build");
  }
  iree_codec_image_inspection_t inspection = {
      .data = compressed,
  };
  codec->inspect(1, &inspection);
  iree_status_t status = inspection.status;
  out_info->image = inspection.info;
  uint64_t pixel_count = 0;
  if (iree_status_is_ok(status)) {
    pixel_count =
        (uint64_t)out_info->image.width * (uint64_t)out_info->image.height;
    if (!out_info->image.width || !out_info->image.height ||
        out_info->image.width > limits->width ||
        out_info->image.height > limits->height ||
        pixel_count > limits->pixels) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "image geometry %" PRIu32 "x%" PRIu32
                                " exceeds the configured bound",
                                out_info->image.width, out_info->image.height);
    }
  }
  if (iree_status_is_ok(status)) {
    if (pixel_count > IREE_HOST_SIZE_MAX / out_info->image.pixel_format) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "image pixel storage size overflow");
    }
  }
  if (iree_status_is_ok(status)) {
    const bool swaps_axes = out_info->image.orientation >= 5;
    out_info->display_width =
        swaps_axes ? out_info->image.height : out_info->image.width;
    out_info->display_height =
        swaps_axes ? out_info->image.width : out_info->image.height;
    out_info->compressed_length = compressed.data_length;
    out_info->pixel_length =
        (iree_host_size_t)pixel_count * out_info->image.pixel_format;
    loom_service_media_digest_compute(compressed, &out_info->digest);
  } else {
    memset(out_info, 0, sizeof(*out_info));
  }
  return status;
}

iree_status_t loom_service_media_image_input_initialize(
    loom_service_media_image_source_t source,
    const loom_service_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_service_media_image_input_t* out_input) {
  memset(out_input, 0, sizeof(*out_input));
  iree_codec_image_format_t format;
  iree_byte_span_t compressed;
  IREE_RETURN_IF_ERROR(loom_service_media_image_source_decode(
      source, limits->compressed_bytes, host_allocator, &format, &compressed));
  iree_status_t status = loom_service_media_image_inspect_compressed(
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

void loom_service_media_image_input_release_data(
    loom_service_media_image_input_t* input) {
  iree_allocator_free(input->host_allocator, input->compressed_data);
  input->compressed_data = NULL;
}

iree_status_t loom_service_media_image_inspect(
    loom_service_media_image_source_t source,
    const loom_service_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_service_media_image_info_t* out_info) {
  loom_service_media_image_input_t input;
  iree_status_t status = loom_service_media_image_input_initialize(
      source, limits, host_allocator, &input);
  *out_info = input.info;
  loom_service_media_image_input_release_data(&input);
  return status;
}

iree_status_t loom_service_media_image_decode_batch(
    iree_host_size_t count,
    const loom_service_media_image_input_t* const* inputs,
    const iree_byte_span_t* pixels, iree_allocator_t host_allocator,
    iree_status_t* out_statuses) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    out_statuses[i] = iree_ok_status();
  }
  if (!count) {
    return iree_ok_status();
  }
  iree_host_size_t scratch_bytes = 0;
  if (!iree_host_size_checked_mul(count, sizeof(iree_codec_image_decoding_t),
                                  &scratch_bytes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "image batch scratch size overflow");
  }
  iree_codec_image_decoding_t* decoding = NULL;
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
  const iree_codec_image_codec_t* const* codecs = NULL;
  const iree_host_size_t codec_count = loom_service_media_image_codecs(&codecs);
  for (iree_host_size_t c = 0; c < codec_count; ++c) {
    iree_host_size_t selected_count = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i]->info.image.format == codecs[c]->format &&
          iree_status_is_ok(out_statuses[i])) {
        decoding[selected_count++] = (iree_codec_image_decoding_t){
            .data = iree_make_const_byte_span(
                inputs[i]->compressed_data, inputs[i]->info.compressed_length),
            .info = &inputs[i]->info.image,
            .pixels = pixels[i]};
      }
    }
    if (!selected_count) {
      continue;
    }
    codecs[c]->decode(selected_count, decoding);
    iree_host_size_t selected_index = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i]->info.image.format == codecs[c]->format &&
          iree_status_is_ok(out_statuses[i])) {
        out_statuses[i] = decoding[selected_index++].status;
      }
    }
  }
  iree_allocator_free(host_allocator, decoding);
  return iree_ok_status();
}
