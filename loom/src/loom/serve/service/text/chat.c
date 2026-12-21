// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/chat.h"

#include <limits.h>
#include <math.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/base/threading/mutex.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/input.h"
#include "loom/serve/service/text/chat_fields.h"
#include "loom/serve/service/text/tool_schemas.h"
#include "loom/util/json.h"

// Public request objects are extensible. Normalize explicitly nullable fields
// after parsing so null still participates in duplicate-field detection. The
// borrowed original request remains unchanged for source policy.
static iree_status_t loom_serve_text_chat_request_fields(
    iree_string_view_t object, iree_host_size_t count,
    loom_serve_text_chat_field_t* fields) {
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      object, count, fields, LOOM_SERVE_TEXT_CHAT_FIELDS_IGNORE_UNKNOWN));
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (fields[i].type == IREE_JSON_VALUE_TYPE_NULL) {
      fields[i].value = iree_string_view_empty();
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_chat_append_decoded(
    iree_string_builder_t* output, iree_string_view_t raw) {
  char* data = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, raw.size, &data, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, capacity, data, &length));
  iree_string_builder_commit_append(output, length);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_chat_quote(iree_string_builder_t* output,
                                                iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

static iree_status_t loom_serve_text_chat_text_part(void* user_data,
                                                    iree_host_size_t index,
                                                    iree_json_value_type_t type,
                                                    iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat content parts must be text objects");
  }
  loom_serve_text_chat_field_t fields[] = {
      {"type", LOOM_SERVE_TEXT_CHAT_STRING},
      {"text", LOOM_SERVE_TEXT_CHAT_STRING}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      value, IREE_ARRAYSIZE(fields), fields));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[1]));
  if (!iree_string_view_equal(fields[0].value, IREE_SV("text"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "only text content is supported");
  }
  return loom_serve_text_chat_append_decoded(user_data, fields[1].value);
}

static iree_status_t loom_serve_text_chat_text_content(
    const loom_serve_text_chat_field_t* field, iree_string_builder_t* output) {
  iree_string_builder_reset(output);
  if (!field->value.data || field->type == IREE_JSON_VALUE_TYPE_NULL) {
    return iree_ok_status();
  }
  if (field->type == IREE_JSON_VALUE_TYPE_STRING) {
    return loom_serve_text_chat_append_decoded(output, field->value);
  }
  return iree_json_enumerate_array_typed(
      field->value, loom_serve_text_chat_text_part, output);
}

// Request-wide metadata for client-selected JPEG frames. The timestamp table
// is built once, then shared by every video content part as in media_io_kwargs.
typedef struct loom_serve_text_chat_video_options_t {
  // Source frame rate used to turn frame indices into seconds.
  double fps;
  // Number of source frames, or zero when the client omitted it.
  uint64_t total_num_frames;
  // Per-clip transport bound; zero means all supplied frames were requested.
  iree_host_size_t maximum_frames;
  // Optional array of native doubles corresponding to frames_indices.
  iree_string_builder_t timestamps;
} loom_serve_text_chat_video_options_t;

typedef struct loom_serve_text_chat_video_indices_t {
  // Request-wide destination for the validated timestamps.
  loom_serve_text_chat_video_options_t* options;
  // Model input limit bounding timestamp storage before inspecting any image.
  iree_host_size_t maximum_count;
  // Last accepted source index, establishing presentation order.
  uint64_t last_index;
} loom_serve_text_chat_video_indices_t;

static iree_status_t loom_serve_text_chat_video_index(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_chat_video_indices_t* indices = user_data;
  loom_serve_text_chat_video_options_t* options = indices->options;
  if (type != IREE_JSON_VALUE_TYPE_NUMBER || index >= indices->maximum_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "video frames_indices must contain integers within "
                            "the model input count bound");
  }
  uint64_t frame_index = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(value, &frame_index));
  const double timestamp = (double)frame_index / options->fps;
  if ((index && frame_index < indices->last_index) || !isfinite(timestamp)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "video frames_indices must be nondecreasing and "
                            "produce finite timestamps");
  }
  indices->last_index = frame_index;
  return iree_string_builder_append_string(
      &options->timestamps,
      iree_make_string_view((const char*)&timestamp, sizeof(timestamp)));
}

static iree_status_t loom_serve_text_chat_video_options_read(
    iree_string_view_t object, iree_host_size_t maximum_count,
    loom_serve_text_chat_video_options_t* options) {
  options->fps = 1.0;
  options->maximum_frames = 32;
  if (!object.data) {
    return iree_ok_status();
  }
  loom_serve_text_chat_field_t modalities[] = {
      {"video", LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      object, IREE_ARRAYSIZE(modalities), modalities));
  if (!modalities[0].value.data) {
    return iree_ok_status();
  }
  loom_serve_text_chat_field_t fields[] = {
      {"fps", LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"frames_indices",
       LOOM_SERVE_TEXT_CHAT_ARRAY | LOOM_SERVE_TEXT_CHAT_NULL},
      {"total_num_frames",
       LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"duration", LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"num_frames", LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"do_sample_frames",
       LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      modalities[0].value, IREE_ARRAYSIZE(fields), fields));
  if (fields[0].value.data &&
      (!iree_string_view_atod(fields[0].value, &options->fps) ||
       !isfinite(options->fps) || options->fps <= 0.0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "video fps must be positive and finite");
  }
  if (fields[1].value.data) {
    loom_serve_text_chat_video_indices_t indices = {
        .options = options, .maximum_count = maximum_count};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[1].value, loom_serve_text_chat_video_index, &indices));
    if (!options->timestamps.size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "video frames_indices must not be empty");
    }
  }
  if (fields[2].value.data) {
    IREE_RETURN_IF_ERROR(
        iree_json_parse_uint64(fields[2].value, &options->total_num_frames));
    if (!options->total_num_frames) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "video total_num_frames must be positive");
    }
  }
  if (fields[3].value.data) {
    double duration = 0.0;
    if (!iree_string_view_atod(fields[3].value, &duration) ||
        !isfinite(duration) || duration < 0.0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "video duration must be finite and nonnegative");
    }
    // Duration and total_num_frames describe the original clip. Client-selected
    // frames already establish this request's timeline without resampling.
  }
  if (fields[4].value.data) {
    int64_t num_frames = 0;
    IREE_RETURN_IF_ERROR(iree_json_parse_int64(fields[4].value, &num_frames));
    if (num_frames != -1) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "video num_frames supports only -1 (all supplied "
                              "frames); select frames in the client");
    }
    options->maximum_frames = 0;
  }
  if (fields[5].type == IREE_JSON_VALUE_TYPE_TRUE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "video requires do_sample_frames=false; select "
                            "frames in the client");
  }
  return iree_ok_status();
}

typedef struct loom_serve_text_chat_content_t {
  // Request receiving inspected image descriptors.
  loom_serve_text_chat_t* chat;
  // Validated request-wide video timing and frame-selection options.
  const loom_serve_text_chat_video_options_t* video;
  // Message ordinal containing these parts.
  iree_host_size_t message_ordinal;
  // Decoded text concatenated in content-part order.
  iree_string_builder_t* text;
  // Little-endian source-policy content records.
  iree_string_builder_t* records;
  // Message-local display geometry and presentation times.
  iree_string_builder_t* frames;
  // Request input base corresponding to frame zero in this message.
  iree_host_size_t first_image;
  // Number of complete records in records.
  iree_host_size_t count;
} loom_serve_text_chat_content_t;

static iree_status_t loom_serve_text_chat_content_record(
    loom_serve_text_chat_content_t* content,
    loom_serve_text_chat_content_kind_t kind, uint32_t text_offset,
    uint32_t text_length, uint32_t image_begin, uint32_t image_count,
    loom_serve_text_chat_image_detail_t detail) {
  if (content->count >= LOOM_SERVE_TEXT_CHAT_MAX_CONTENT_PART_COUNT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat messages support at most %d ordered content parts",
        LOOM_SERVE_TEXT_CHAT_MAX_CONTENT_PART_COUNT);
  }
  uint8_t record[LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_COUNT * sizeof(uint32_t)] =
      {0};
  iree_unaligned_store_le_u32(
      record + LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_KIND * sizeof(uint32_t),
      kind);
  iree_unaligned_store_le_u32(
      record +
          LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_TEXT_OFFSET * sizeof(uint32_t),
      text_offset);
  iree_unaligned_store_le_u32(
      record +
          LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_TEXT_LENGTH * sizeof(uint32_t),
      text_length);
  iree_unaligned_store_le_u32(
      record +
          LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_IMAGE_BEGIN * sizeof(uint32_t),
      image_begin);
  iree_unaligned_store_le_u32(
      record +
          LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_IMAGE_COUNT * sizeof(uint32_t),
      image_count);
  iree_unaligned_store_le_u32(
      record +
          LOOM_SERVE_TEXT_CHAT_CONTENT_FIELD_IMAGE_DETAIL * sizeof(uint32_t),
      detail);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
      content->records,
      iree_make_string_view((const char*)record, sizeof(record))));
  ++content->count;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_chat_media_detail(
    const loom_serve_text_chat_field_t* field,
    loom_serve_text_chat_image_detail_t* out_detail) {
  *out_detail = LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO;
  if (!field->value.data ||
      iree_string_view_equal(field->value, IREE_SV("auto"))) {
    return iree_ok_status();
  }
  if (iree_string_view_equal(field->value, IREE_SV("low"))) {
    *out_detail = LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_LOW;
  } else if (iree_string_view_equal(field->value, IREE_SV("high"))) {
    *out_detail = LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_HIGH;
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image detail must be auto, low, or high");
  }
  return iree_ok_status();
}

// Inspect one input and publish its established facts to both the native
// request and the message-local source frame table. Pixels remain deferred.
static iree_status_t loom_serve_text_chat_inspect_image(
    loom_serve_text_chat_content_t* content, iree_host_size_t content_ordinal,
    loom_serve_text_chat_content_kind_t kind,
    loom_service_media_image_source_t source,
    loom_serve_text_chat_image_detail_t detail, double timestamp) {
  if (content->message_ordinal > UINT32_MAX || content_ordinal > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "chat content ordinal exceeds 32 bits");
  }
  if (!content->chat->policy->images.maximum_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "this model does not accept image input");
  }
  if (content->chat->images.count >=
      content->chat->policy->images.maximum_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat request supports at most %zu image occurrences",
        content->chat->policy->images.maximum_count);
  }
  const iree_host_size_t image_index = content->chat->images.count;
  const iree_host_size_t required_capacity = image_index + 1;
  if (required_capacity > content->chat->images.capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        content->chat->host_allocator, required_capacity,
        sizeof(*content->chat->images.values), &content->chat->images.capacity,
        (void**)&content->chat->images.values));
  }
  loom_serve_text_chat_image_t* image =
      &content->chat->images.values[image_index];
  *image = (loom_serve_text_chat_image_t){
      .detail = detail,
      .kind = kind,
      .timestamp = timestamp,
      .message_ordinal = (uint32_t)content->message_ordinal,
      .content_ordinal = (uint32_t)content_ordinal,
      .text_offset = (uint32_t)content->text->size,
  };
  const loom_service_media_image_limits_t* limits =
      &content->chat->policy->images.limits;
  if (iree_any_bit_set(content->chat->flags,
                       LOOM_SERVE_TEXT_REQUEST_FLAG_COUNT_INPUT)) {
    IREE_RETURN_IF_ERROR(loom_service_media_image_inspect(
        source, limits, content->chat->host_allocator, &image->input.info));
  } else {
    IREE_RETURN_IF_ERROR(loom_service_media_image_input_initialize(
        source, limits, content->chat->host_allocator, &image->input));
  }
  ++content->chat->images.count;
  uint8_t frame[LOOM_SERVE_TEXT_CHAT_FRAME_BYTES];
  iree_unaligned_store_le_u32(frame + LOOM_SERVE_TEXT_CHAT_FRAME_WIDTH_OFFSET,
                              image->input.info.display_width);
  iree_unaligned_store_le_u32(frame + LOOM_SERVE_TEXT_CHAT_FRAME_HEIGHT_OFFSET,
                              image->input.info.display_height);
  iree_unaligned_store_le_f64(
      frame + LOOM_SERVE_TEXT_CHAT_FRAME_TIMESTAMP_OFFSET, timestamp);
  return iree_string_builder_append_string(
      content->frames,
      iree_make_string_view((const char*)frame, sizeof(frame)));
}

// Image and video descriptors start with a required "url" field. A bare
// string supplies just that field. Both forms borrow the original JSON string
// so transport decoding can consume escapes without copying the payload.
static iree_status_t loom_serve_text_chat_media_fields(
    const loom_serve_text_chat_field_t* field, iree_host_size_t count,
    loom_serve_text_chat_field_t* fields) {
  if (field->type == IREE_JSON_VALUE_TYPE_STRING) {
    fields[0].type = field->type;
    fields[0].value = field->value;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_request_fields(field->value, count, fields));
  return loom_serve_text_chat_required(&fields[0]);
}

static iree_status_t loom_serve_text_chat_image_part(
    loom_serve_text_chat_content_t* content, iree_host_size_t content_ordinal,
    const loom_serve_text_chat_field_t* field) {
  loom_serve_text_chat_field_t fields[] = {
      {"url", LOOM_SERVE_TEXT_CHAT_STRING},
      {"detail", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL}};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_media_fields(field, IREE_ARRAYSIZE(fields), fields));
  loom_serve_text_chat_image_detail_t detail;
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_media_detail(&fields[1], &detail));
  const uint32_t image_begin =
      (uint32_t)(content->chat->images.count - content->first_image);
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_inspect_image(
      content, content_ordinal, LOOM_SERVE_TEXT_CHAT_CONTENT_IMAGE,
      loom_service_media_image_source_from_data_url(fields[0].value), detail,
      0.0));
  return loom_serve_text_chat_content_record(content,
                                             LOOM_SERVE_TEXT_CHAT_CONTENT_IMAGE,
                                             0, 0, image_begin, 1, detail);
}

// Split a validated JSON string without copying the clip. A comma may itself
// be escaped as \u002c; other complete escapes remain in the borrowed slice
// for the image transport decoder. JSON parsing already checked escape bounds.
static iree_string_view_t loom_serve_text_chat_video_component(
    iree_string_view_t* cursor) {
  iree_host_size_t offset = 0;
  iree_host_size_t delimiter_length = 0;
  while (offset < cursor->size) {
    const char* data = cursor->data + offset;
    if (*data == ',') {
      delimiter_length = 1;
      break;
    }
    if (*data == '\\') {
      if (data[1] == 'u' && data[2] == '0' && data[3] == '0' &&
          data[4] == '2' && (data[5] == 'c' || data[5] == 'C')) {
        delimiter_length = 6;
        break;
      }
      offset += data[1] == 'u' ? 6 : 2;
    } else {
      ++offset;
    }
  }
  const iree_string_view_t component =
      iree_string_view_substr(*cursor, 0, offset);
  *cursor = delimiter_length
                ? iree_string_view_substr(*cursor, offset + delimiter_length,
                                          IREE_HOST_SIZE_MAX)
                : iree_string_view_empty();
  return component;
}

static iree_status_t loom_serve_text_chat_video_part(
    loom_serve_text_chat_content_t* content, iree_host_size_t content_ordinal,
    const loom_serve_text_chat_field_t* field) {
  loom_serve_text_chat_field_t fields[] = {
      {"url", LOOM_SERVE_TEXT_CHAT_STRING}};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_media_fields(field, IREE_ARRAYSIZE(fields), fields));
  iree_string_view_t cursor = fields[0].value;
  const iree_string_view_t header =
      loom_serve_text_chat_video_component(&cursor);
  char prefix[sizeof("data:video/jpeg;base64") - 1];
  iree_host_size_t prefix_length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(header, 0, NULL, &prefix_length));
  if (!cursor.data || prefix_length != sizeof(prefix)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "video_url requires a data:video/jpeg;base64 "
                            "frame sequence; containers and remote URLs are "
                            "not supported");
  }
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(header, sizeof(prefix), prefix,
                                                 &prefix_length));
  if (!iree_string_view_equal_case(iree_make_string_view(prefix, prefix_length),
                                   IREE_SV("data:video/jpeg;base64"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "video_url requires data:video/jpeg;base64");
  }
  const loom_serve_text_chat_video_options_t* options = content->video;
  const iree_host_size_t timestamp_count =
      options->timestamps.size / sizeof(double);
  const char* timestamps = iree_string_builder_buffer(&options->timestamps);
  const iree_host_size_t first = content->chat->images.count;
  iree_host_size_t count = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && cursor.data) {
    if (options->maximum_frames && count >= options->maximum_frames) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "video has more than 32 frames; set media_io_kwargs.video.num_frames "
          "to -1 to consume every supplied frame");
    } else if (timestamp_count && count >= timestamp_count) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "video frames_indices must match the supplied "
                                "frame count");
    } else {
      double timestamp = (double)count / options->fps;
      if (timestamp_count) {
        memcpy(&timestamp, timestamps + count * sizeof(double),
               sizeof(timestamp));
      }
      if (!isfinite(timestamp)) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "video fps produces a nonfinite timestamp");
      } else {
        const loom_service_media_image_source_t source = {
            .value = loom_serve_text_chat_video_component(&cursor),
            .format = IREE_CODEC_IMAGE_FORMAT_JPEG,
        };
        status = loom_serve_text_chat_inspect_image(
            content, content_ordinal, LOOM_SERVE_TEXT_CHAT_CONTENT_VIDEO,
            source, LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO, timestamp);
        ++count;
      }
    }
  }
  IREE_RETURN_IF_ERROR(status);
  if (timestamp_count && count != timestamp_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "video frames_indices must match the supplied frame count");
  }
  if (options->total_num_frames && options->total_num_frames < count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "video total_num_frames must cover the supplied frames");
  }
  return loom_serve_text_chat_content_record(
      content, LOOM_SERVE_TEXT_CHAT_CONTENT_VIDEO, 0, 0,
      (uint32_t)(first - content->first_image), (uint32_t)count,
      LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO);
}

static iree_status_t loom_serve_text_chat_ordered_content_part(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_chat_content_t* content = user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "chat content parts must be objects");
  }
  loom_serve_text_chat_field_t fields[] = {
      {"type", LOOM_SERVE_TEXT_CHAT_STRING},
      {"text", LOOM_SERVE_TEXT_CHAT_STRING},
      {"image_url", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_OBJECT},
      {"video_url", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_OBJECT}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      value, IREE_ARRAYSIZE(fields), fields));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[0]));
  if (iree_string_view_equal(fields[0].value, IREE_SV("text"))) {
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[1]));
    if (fields[2].value.data || fields[3].value.data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "text content parts cannot contain media");
    }
    if (content->text->size > UINT32_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "decoded chat content exceeds 4 GiB");
    }
    const uint32_t offset = (uint32_t)content->text->size;
    IREE_RETURN_IF_ERROR(
        loom_serve_text_chat_append_decoded(content->text, fields[1].value));
    if (content->text->size > UINT32_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "decoded chat content exceeds 4 GiB");
    }
    const iree_host_size_t length = content->text->size - offset;
    return loom_serve_text_chat_content_record(
        content, LOOM_SERVE_TEXT_CHAT_CONTENT_TEXT, offset, (uint32_t)length, 0,
        0, LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO);
  }
  if (iree_string_view_equal(fields[0].value, IREE_SV("image_url"))) {
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[2]));
    if (fields[1].value.data || fields[3].value.data) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "image content parts cannot contain text or video_url");
    }
    return loom_serve_text_chat_image_part(content, index, &fields[2]);
  }
  if (iree_string_view_equal(fields[0].value, IREE_SV("video_url"))) {
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[3]));
    if (fields[1].value.data || fields[2].value.data) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "video content parts cannot contain text or image_url");
    }
    return loom_serve_text_chat_video_part(content, index, &fields[3]);
  }
  return iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      "content part type must be text, image_url, or video_url");
}

static iree_status_t loom_serve_text_chat_ordered_content(
    const loom_serve_text_chat_field_t* field, loom_serve_text_chat_t* chat,
    iree_host_size_t message_ordinal,
    const loom_serve_text_chat_video_options_t* video,
    iree_string_builder_t* text, iree_string_builder_t* records,
    iree_string_builder_t* frames, iree_host_size_t* out_count) {
  iree_string_builder_reset(text);
  iree_string_builder_reset(records);
  iree_string_builder_reset(frames);
  *out_count = 0;
  if (!field->value.data || field->type == IREE_JSON_VALUE_TYPE_NULL) {
    return iree_ok_status();
  }
  if (field->type == IREE_JSON_VALUE_TYPE_STRING) {
    return loom_serve_text_chat_append_decoded(text, field->value);
  }
  loom_serve_text_chat_content_t content = {.chat = chat,
                                            .video = video,
                                            .message_ordinal = message_ordinal,
                                            .text = text,
                                            .records = records,
                                            .frames = frames,
                                            .first_image = chat->images.count,
                                            .count = 0};
  // Each successful visitor commits exactly one record. On failure the
  // committed prefix length is the ordinal of the offending part.
  iree_status_t status = iree_json_enumerate_array_typed(
      field->value, loom_serve_text_chat_ordered_content_part, &content);
  *out_count = content.count;
  return status;
}

typedef struct loom_serve_text_delimiter_mask_entry_t {
  char delimiter[64];
  uint8_t delimiter_len;
  uint32_t* mask;
} loom_serve_text_delimiter_mask_entry_t;

typedef struct loom_serve_text_tool_prefix_mask_entry_t {
  char prefix[64];
  uint8_t prefix_len;
  uint32_t* normal_mask;
  uint32_t* first_mask;
} loom_serve_text_tool_prefix_mask_entry_t;

struct loom_serve_text_delimiter_mask_cache_t {
  iree_slim_mutex_t mutex;
  iree_allocator_t host_allocator;
  loom_serve_text_delimiter_mask_entry_t* entries;
  iree_host_size_t count;
  iree_host_size_t capacity;
  loom_serve_text_tool_prefix_mask_entry_t* tool_entries;
  iree_host_size_t tool_count;
  iree_host_size_t tool_capacity;
};

void loom_serve_text_delimiter_mask_cache_destroy(
    loom_serve_text_delimiter_mask_cache_t* cache) {
  if (!cache) {
    return;
  }
  for (iree_host_size_t i = 0; i < cache->count; ++i) {
    iree_allocator_free(cache->host_allocator, cache->entries[i].mask);
  }
  iree_allocator_free(cache->host_allocator, cache->entries);
  for (iree_host_size_t i = 0; i < cache->tool_count; ++i) {
    if (cache->tool_entries[i].first_mask &&
        cache->tool_entries[i].first_mask !=
            cache->tool_entries[i].normal_mask) {
      iree_allocator_free(cache->host_allocator,
                          cache->tool_entries[i].first_mask);
    }
    iree_allocator_free(cache->host_allocator,
                        cache->tool_entries[i].normal_mask);
  }
  iree_allocator_free(cache->host_allocator, cache->tool_entries);
  iree_slim_mutex_deinitialize(&cache->mutex);
  iree_allocator_free(cache->host_allocator, cache);
}

static iree_status_t loom_serve_text_delimiter_mask_cache_get(
    loom_serve_text_delimiter_mask_cache_t* cache,
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t delim,
    const uint32_t** out_mask) {
  *out_mask = NULL;
  if (!cache) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "delimiter static-mask cache not initialized");
  }
  iree_slim_mutex_lock(&cache->mutex);
  for (iree_host_size_t i = 0; i < cache->count; ++i) {
    if (cache->entries[i].delimiter_len == delim.size &&
        memcmp(cache->entries[i].delimiter, delim.data, delim.size) == 0) {
      *out_mask = cache->entries[i].mask;
      iree_slim_mutex_unlock(&cache->mutex);
      return iree_ok_status();
    }
  }
  uint32_t* mask = NULL;
  iree_status_t status = loom_serve_text_grammar_build_delimiter_mask(
      vocab_cache, model_vocab_size, eos_token, delim, cache->host_allocator,
      &mask);
  if (iree_status_is_ok(status)) {
    if (cache->count == cache->capacity) {
      const iree_host_size_t next_cap =
          cache->capacity ? cache->capacity * 2u : 4u;
      status = iree_allocator_realloc_array(cache->host_allocator, next_cap,
                                            sizeof(*cache->entries),
                                            (void**)&cache->entries);
      if (iree_status_is_ok(status)) {
        cache->capacity = next_cap;
      }
    }
    if (iree_status_is_ok(status)) {
      loom_serve_text_delimiter_mask_entry_t* slot =
          &cache->entries[cache->count++];
      memset(slot, 0, sizeof(*slot));
      slot->delimiter_len = (uint8_t)delim.size;
      memcpy(slot->delimiter, delim.data, delim.size);
      slot->mask = mask;
      *out_mask = mask;
      mask = NULL;
    }
  }
  iree_slim_mutex_unlock(&cache->mutex);
  if (mask) {
    iree_allocator_free(cache->host_allocator, mask);
  }
  return status;
}

static iree_status_t loom_serve_text_tool_prefix_mask_cache_get(
    loom_serve_text_delimiter_mask_cache_t* cache,
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t tool_prefix,
    const uint32_t** out_normal_mask, const uint32_t** out_first_mask) {
  *out_normal_mask = NULL;
  *out_first_mask = NULL;
  if (!cache) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "delimiter static-mask cache not initialized");
  }
  if (!tool_prefix.size || tool_prefix.size > 64) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool_prefix length must be in 1..64 bytes");
  }
  iree_slim_mutex_lock(&cache->mutex);
  for (iree_host_size_t i = 0; i < cache->tool_count; ++i) {
    if (cache->tool_entries[i].prefix_len == tool_prefix.size &&
        memcmp(cache->tool_entries[i].prefix, tool_prefix.data,
               tool_prefix.size) == 0) {
      *out_normal_mask = cache->tool_entries[i].normal_mask;
      *out_first_mask = cache->tool_entries[i].first_mask;
      iree_slim_mutex_unlock(&cache->mutex);
      return iree_ok_status();
    }
  }
  uint32_t* normal_mask = NULL;
  uint32_t* first_mask = NULL;
  iree_status_t status = loom_serve_text_grammar_build_tool_prefix_pos0_mask(
      vocab_cache, model_vocab_size, eos_token, tool_prefix,
      /*is_first_token=*/false, cache->host_allocator, &normal_mask);
  if (iree_status_is_ok(status)) {
    if (vocab_cache->position_sensitive) {
      status = loom_serve_text_grammar_build_tool_prefix_pos0_mask(
          vocab_cache, model_vocab_size, eos_token, tool_prefix,
          /*is_first_token=*/true, cache->host_allocator, &first_mask);
    } else {
      first_mask = normal_mask;
    }
  }
  if (iree_status_is_ok(status)) {
    if (cache->tool_count == cache->tool_capacity) {
      const iree_host_size_t next_cap =
          cache->tool_capacity ? cache->tool_capacity * 2u : 4u;
      status = iree_allocator_realloc_array(cache->host_allocator, next_cap,
                                            sizeof(*cache->tool_entries),
                                            (void**)&cache->tool_entries);
      if (iree_status_is_ok(status)) {
        cache->tool_capacity = next_cap;
      }
    }
    if (iree_status_is_ok(status)) {
      loom_serve_text_tool_prefix_mask_entry_t* slot =
          &cache->tool_entries[cache->tool_count++];
      memset(slot, 0, sizeof(*slot));
      slot->prefix_len = (uint8_t)tool_prefix.size;
      memcpy(slot->prefix, tool_prefix.data, tool_prefix.size);
      slot->normal_mask = normal_mask;
      slot->first_mask = first_mask;
      *out_normal_mask = normal_mask;
      *out_first_mask = first_mask;
      normal_mask = NULL;
      first_mask = NULL;
    }
  }
  iree_slim_mutex_unlock(&cache->mutex);
  if (first_mask && first_mask != normal_mask) {
    iree_allocator_free(cache->host_allocator, first_mask);
  }
  if (normal_mask) {
    iree_allocator_free(cache->host_allocator, normal_mask);
  }
  return status;
}

static iree_status_t loom_serve_text_validate_constrained_marker(
    const iree_tokenizer_t* tokenizer, int32_t model_vocab_size,
    int32_t eos_token, iree_allocator_t host_allocator,
    iree_string_view_t label, iree_string_view_t marker) {
  if (!marker.size || !tokenizer) {
    return iree_ok_status();
  }
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(tokenizer);
  if (!vocab) {
    return iree_ok_status();
  }
  const int32_t exact_id = iree_tokenizer_vocab_lookup(vocab, marker);
  if (exact_id >= 0) {
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(vocab, exact_id);
    if (exact_id >= model_vocab_size || exact_id == eos_token ||
        iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                    IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "constrained %.*s '%.*s' resolves to special or excluded token %d",
          (int)label.size, label.data, (int)marker.size, marker.data, exact_id);
    }
  }
  int32_t ids[64] = {0};
  iree_host_size_t token_count = 0;
  iree_status_t enc_status = iree_tokenizer_encode(
      tokenizer, marker, IREE_TOKENIZER_ENCODE_FLAG_NONE,
      iree_tokenizer_make_token_output(ids, NULL, NULL, IREE_ARRAYSIZE(ids)),
      host_allocator, &token_count);
  if (iree_status_is_ok(enc_status)) {
    const iree_host_size_t cap = iree_tokenizer_vocab_capacity(vocab);
    for (iree_host_size_t i = 0; i < token_count; ++i) {
      const int32_t id = ids[i];
      const iree_tokenizer_token_attr_t attrs =
          (id >= 0 && (iree_host_size_t)id < cap)
              ? iree_tokenizer_vocab_token_attrs(vocab, id)
              : IREE_TOKENIZER_TOKEN_ATTR_UNUSED;
      if (id < 0 || id >= model_vocab_size || id == eos_token ||
          iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                      IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "constrained %.*s '%.*s' encodes through special or excluded token "
            "%d",
            (int)label.size, label.data, (int)marker.size, marker.data, id);
      }
    }
  } else {
    iree_status_ignore(enc_status);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_chat_query_constrained_state(
    const loom_serve_text_chat_policy_t* policy, int64_t state,
    loom_serve_text_constrained_mode_t* out_mode, char* out_delim,
    uint8_t* out_delim_len, char* out_tool_prefix, uint8_t* out_tool_len) {
  iree_vm_variant_t argument = iree_vm_variant_from_i64(state);
  iree_vm_variant_t results[3] = {0};
  iree_status_t status =
      iree_vm_invoke(policy->invocation, policy->chat_constrained_state,
                     iree_vm_variant_span_from_ptr(&argument, 1),
                     iree_vm_variant_span_from_array(results));
  int32_t vm_mode = 0;
  iree_vm_buffer_t* delim_buf = NULL;
  iree_vm_buffer_t* tool_buf = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(results[0], &vm_mode);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[1], &delim_buf);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[2], &tool_buf);
  }
  if (iree_status_is_ok(status) && (!delim_buf || !tool_buf)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat_constrained_state returned null delimiter/tool buffer");
  }
  iree_const_byte_span_t delim_bytes = iree_const_byte_span_empty();
  iree_const_byte_span_t tool_bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        delim_buf, 0, iree_vm_buffer_length(delim_buf), &delim_bytes);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        tool_buf, 0, iree_vm_buffer_length(tool_buf), &tool_bytes);
  }
  if (iree_status_is_ok(status) && (vm_mode != 0 && vm_mode != 1)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat_constrained_state mode %d must be 0 (reasoning) or 1 (content)",
        vm_mode);
  }
  if (iree_status_is_ok(status) &&
      (delim_bytes.data_length > 64 || tool_bytes.data_length > 64)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat_constrained_state delimiter/tool_prefix exceeds 64 bytes");
  }
  if (iree_status_is_ok(status) &&
      (!iree_unicode_utf8_validate(iree_make_string_view(
           (const char*)delim_bytes.data, delim_bytes.data_length)) ||
       !iree_unicode_utf8_validate(iree_make_string_view(
           (const char*)tool_bytes.data, tool_bytes.data_length)))) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat_constrained_state returned non-UTF-8 delimiter/tool_prefix");
  }
  const loom_serve_text_constrained_mode_t mapped_mode =
      (vm_mode == 0) ? LOOM_SERVE_TEXT_CONSTRAINED_REASONING
                     : LOOM_SERVE_TEXT_CONSTRAINED_CONTENT;
  if (iree_status_is_ok(status) &&
      mapped_mode == LOOM_SERVE_TEXT_CONSTRAINED_REASONING &&
      delim_bytes.data_length == 0) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat_constrained_state reasoning mode requires closing_delimiter");
  }
  if (iree_status_is_ok(status)) {
    *out_mode = mapped_mode;
    if (out_delim && out_delim_len) {
      *out_delim_len = (uint8_t)delim_bytes.data_length;
      if (delim_bytes.data_length) {
        memcpy(out_delim, delim_bytes.data, delim_bytes.data_length);
      }
    }
    if (out_tool_prefix && out_tool_len) {
      *out_tool_len = (uint8_t)tool_bytes.data_length;
      if (tool_bytes.data_length) {
        memcpy(out_tool_prefix, tool_bytes.data, tool_bytes.data_length);
      }
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

iree_status_t loom_serve_text_chat_policy_bind_constrained(
    loom_serve_text_chat_policy_t* policy, loom_runtime_tokenizer_t* tokenizer,
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token,
    iree_allocator_t host_allocator) {
  loom_serve_text_delimiter_mask_cache_destroy(
      policy->constrained.delimiter_cache);
  policy->constrained.delimiter_cache = NULL;
  policy->constrained.supported = true;
  policy->constrained.tokenizer = tokenizer;
  policy->constrained.vocab_cache = vocab_cache;
  policy->constrained.model_vocab_size = model_vocab_size;
  policy->constrained.eos_token = eos_token;
  policy->constrained.host_allocator = host_allocator;
  if (policy->has_constrained_state) {
    loom_serve_text_delimiter_mask_cache_t* cache = NULL;
    IREE_RETURN_IF_ERROR(
        iree_allocator_malloc(host_allocator, sizeof(*cache), (void**)&cache));
    memset(cache, 0, sizeof(*cache));
    iree_slim_mutex_initialize(&cache->mutex);
    cache->host_allocator = host_allocator;
    policy->constrained.delimiter_cache = cache;

    const iree_tokenizer_t* tok =
        tokenizer ? loom_runtime_tokenizer_value(tokenizer)
                  : (vocab_cache ? vocab_cache->tokenizer : NULL);
    for (int64_t probe_state = 0; probe_state <= 1; ++probe_state) {
      loom_serve_text_constrained_mode_t mode =
          LOOM_SERVE_TEXT_CONSTRAINED_NONE;
      char delim[64] = {0};
      uint8_t delim_len = 0;
      char tool[64] = {0};
      uint8_t tool_len = 0;
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_query_constrained_state(
          policy, probe_state, &mode, delim, &delim_len, tool, &tool_len));
      IREE_RETURN_IF_ERROR(loom_serve_text_validate_constrained_marker(
          tok, model_vocab_size, eos_token, host_allocator,
          IREE_SV("closing_delimiter"),
          iree_make_string_view(delim, delim_len)));
      IREE_RETURN_IF_ERROR(loom_serve_text_validate_constrained_marker(
          tok, model_vocab_size, eos_token, host_allocator,
          IREE_SV("tool_prefix"), iree_make_string_view(tool, tool_len)));
      if (vocab_cache && mode == LOOM_SERVE_TEXT_CONSTRAINED_REASONING &&
          delim_len > 0) {
        const uint32_t* unused = NULL;
        IREE_RETURN_IF_ERROR(loom_serve_text_delimiter_mask_cache_get(
            cache, vocab_cache, model_vocab_size, eos_token,
            iree_make_string_view(delim, delim_len), &unused));
      }
      if (vocab_cache && mode == LOOM_SERVE_TEXT_CONSTRAINED_CONTENT &&
          tool_len > 0) {
        const uint32_t* unused_normal = NULL;
        const uint32_t* unused_first = NULL;
        IREE_RETURN_IF_ERROR(loom_serve_text_tool_prefix_mask_cache_get(
            cache, vocab_cache, model_vocab_size, eos_token,
            iree_make_string_view(tool, tool_len), &unused_normal,
            &unused_first));
      }
    }
  }
  return iree_ok_status();
}

// Borrow the request's bytes through this synchronous call. A context returned
// by chat_begin can alias its inputs, which live through the entire render.
static iree_status_t loom_serve_text_chat_invoke_renderer(
    const loom_serve_text_chat_policy_t* policy, iree_vm_function_t function,
    iree_host_size_t input_count, const iree_string_view_t* inputs,
    iree_host_size_t scalar_count, const int64_t* scalars,
    iree_vm_buffer_t* context, iree_allocator_t scratch_allocator,
    iree_vm_variant_span_t results, bool* out_explained) {
  *out_explained = false;
  // chat_message has the largest signature: seven byte strings, four i64s,
  // and the optional context. Only initialized arguments need releasing.
  iree_vm_variant_t arguments[12];
  iree_host_size_t count = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < input_count && iree_status_is_ok(status);
       ++i) {
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_wrap(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_byte_span((void*)inputs[i].data, inputs[i].size),
        iree_vm_buffer_release_callback_null(), scratch_allocator, &buffer);
    if (iree_status_is_ok(status)) {
      arguments[count++] =
          iree_vm_buffer_variant_from_ptr_move(&policy->types, &buffer);
    }
  }
  for (iree_host_size_t i = 0; i < scalar_count; ++i) {
    arguments[count++] = iree_vm_variant_from_i64(scalars[i]);
  }
  if (context) {
    arguments[count++] =
        iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, context);
  }
  iree_vm_variant_span_t args = iree_vm_variant_span_from_ptr(arguments, count);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_input_invoke(policy->input_module, policy->invocation,
                                       function, args, results, out_explained);
  }
  iree_vm_variant_span_reset(args);
  return status;
}

static iree_status_t loom_serve_text_chat_render(
    const loom_serve_text_chat_policy_t* policy, iree_vm_function_t function,
    iree_host_size_t input_count, const iree_string_view_t* inputs,
    iree_host_size_t scalar_count, const int64_t* scalars,
    iree_vm_buffer_t* context, iree_string_builder_t* output,
    iree_allocator_t scratch_allocator, int64_t* out_state,
    iree_vm_buffer_t** out_context, bool* out_explained) {
  iree_vm_variant_t results[3] = {0};
  const iree_host_size_t result_count =
      1 + (out_state != NULL) + (out_context != NULL);
  iree_status_t status = loom_serve_text_chat_invoke_renderer(
      policy, function, input_count, inputs, scalar_count, scalars, context,
      scratch_allocator, iree_vm_variant_span_from_ptr(results, result_count),
      out_explained);
  iree_vm_buffer_t* rendered = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[0], &rendered);
  }
  if (iree_status_is_ok(status) && !rendered) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source returned a null chat fragment");
  }
  int64_t state = 0;
  if (iree_status_is_ok(status) && out_state) {
    status = iree_vm_i64_from_variant(results[1], &state);
  }
  if (iree_status_is_ok(status) && out_context) {
    iree_vm_buffer_t* result = NULL;
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[2], &result);
    if (iree_status_is_ok(status)) {
      if (result) {
        status = iree_vm_buffer_subspan(
            result, 0, iree_vm_buffer_length(result),
            IREE_VM_BUFFER_ACCESS_FLAG_READ, scratch_allocator, out_context);
      } else {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "source returned a null chat render context");
      }
    }
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(rendered, 0,
                                     iree_vm_buffer_length(rendered), &bytes);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        output,
        iree_make_string_view((const char*)bytes.data, bytes.data_length));
  }
  if (iree_status_is_ok(status) && out_state) {
    *out_state = state;
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

// Message rendering additionally establishes the exact source marker plan.
// The plan is checked before either the fragment or rendering state commits.
static iree_status_t loom_serve_text_chat_render_message(
    const loom_serve_text_chat_policy_t* policy, iree_host_size_t input_count,
    const iree_string_view_t* inputs, iree_host_size_t scalar_count,
    const int64_t* scalars, iree_vm_buffer_t* context,
    iree_host_size_t first_image, loom_serve_text_chat_t* chat,
    int64_t* out_state, bool* out_explained) {
  iree_vm_variant_t results[4] = {0};
  iree_status_t status = loom_serve_text_chat_invoke_renderer(
      policy, policy->chat_message, input_count, inputs, scalar_count, scalars,
      context, chat->host_allocator, iree_vm_variant_span_from_array(results),
      out_explained);
  iree_vm_buffer_t* fragment = NULL;
  iree_vm_buffer_t* plan = NULL;
  int64_t state = 0;
  int64_t projection_count = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[0], &fragment);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[1], &state);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[2], &plan);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[3], &projection_count);
  }
  if (iree_status_is_ok(status) &&
      (projection_count < 0 ||
       (uint64_t)projection_count > chat->images.count - first_image)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source returned an invalid projection count");
  }
  if (iree_status_is_ok(status) && (!fragment || !plan)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source returned null message storage");
  }
  iree_const_byte_span_t fragment_bytes = iree_const_byte_span_empty();
  iree_const_byte_span_t plan_bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        fragment, 0, iree_vm_buffer_length(fragment), &fragment_bytes);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(plan, 0, iree_vm_buffer_length(plan),
                                     &plan_bytes);
  }
  const iree_host_size_t prompt_offset =
      iree_string_builder_size(&chat->prompt);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_media_apply_message_plan(
        chat, first_image, prompt_offset, fragment_bytes.data_length,
        (iree_host_size_t)projection_count, plan_bytes);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &chat->prompt, iree_make_string_view((const char*)fragment_bytes.data,
                                             fragment_bytes.data_length));
  }
  if (iree_status_is_ok(status)) {
    *out_state = state;
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

// The returned buffers borrow references in |results|. Resetting the results
// releases them before another call on the same source invocation.
static iree_status_t loom_serve_text_chat_invoke_input(
    const loom_serve_text_chat_policy_t* policy, iree_vm_buffer_t* input,
    iree_vm_buffer_t* media_plan, iree_host_size_t marker_count,
    loom_serve_text_chat_input_format_t format,
    loom_serve_text_chat_boundary_t boundary, int64_t capacity,
    iree_vm_variant_span_t results, iree_vm_buffer_t** out_tokens,
    int64_t* out_count, iree_vm_buffer_t** out_spans, bool* out_explained) {
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, input),
      iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, media_plan),
      iree_vm_variant_from_i64((int64_t)marker_count),
      iree_vm_variant_from_i32(format),
      iree_vm_variant_from_i32(boundary),
      iree_vm_variant_from_i64(capacity)};
  IREE_RETURN_IF_ERROR(loom_runtime_input_invoke(
      policy->input_module, policy->invocation, policy->prepare_input,
      iree_vm_variant_span_from_array(arguments), results, out_explained));
  IREE_RETURN_IF_ERROR(iree_vm_buffer_ptr_from_variant_borrowed(
      &policy->types, results.data[0], out_tokens));
  IREE_RETURN_IF_ERROR(iree_vm_i64_from_variant(results.data[1], out_count));
  return iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                  results.data[2], out_spans);
}

iree_status_t loom_serve_text_chat_prepare_input(
    const loom_serve_text_chat_t* chat, iree_host_size_t prompt_offset,
    loom_serve_text_chat_input_format_t format,
    loom_serve_text_chat_boundary_t boundary, iree_host_size_t capacity,
    iree_host_size_t input_shift, iree_allocator_t host_allocator,
    iree_vm_buffer_t** out_tokens, iree_host_size_t* out_count,
    loom_serve_text_media_span_t** out_media_spans,
    iree_host_size_t* out_media_span_count, bool* out_explained) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_explained = false;
  if (out_tokens) {
    *out_tokens = NULL;
  }
  *out_count = 0;
  *out_media_spans = NULL;
  *out_media_span_count = 0;
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  const iree_string_view_t prompt = iree_string_builder_view(&chat->prompt);
  if (prompt_offset > prompt.size) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "input begins beyond the rendered prompt"));
  }
  const iree_string_view_t text =
      iree_string_view_substr(prompt, prompt_offset, IREE_HOST_SIZE_MAX);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, text.size);
  iree_vm_buffer_t* media_plan = NULL;
  iree_host_size_t marker_count = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, loom_serve_text_media_build_input_plan(
              chat, prompt_offset, host_allocator, &media_plan, &marker_count));
  iree_vm_buffer_t* input = NULL;
  iree_status_t status = iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)text.data, text.size),
      iree_vm_buffer_release_callback_null(), host_allocator, &input);
  iree_vm_variant_t results[3] = {0};
  iree_vm_buffer_t* output = NULL;
  iree_vm_buffer_t* media_spans = NULL;
  int64_t count = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_invoke_input(
        policy, input, media_plan, marker_count, format, boundary, capacity,
        iree_vm_variant_span_from_array(results), &output, &count, &media_spans,
        out_explained);
  }
  int64_t minimum_count = 0;
  if (iree_status_is_ok(status) && count > 0 && (uint64_t)count > capacity &&
      output && !iree_vm_buffer_length(output) && media_spans &&
      !iree_vm_buffer_length(media_spans)) {
    if (out_tokens) {
      *out_explained = true;
      status =
          iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                           "input exceeds the available context size of "
                           "%zu tokens; compact history or shorten the prompt",
                           capacity);
    } else {
      minimum_count = count;
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
      status = loom_serve_text_chat_invoke_input(
          policy, input, media_plan, marker_count, format, boundary, -1,
          iree_vm_variant_span_from_array(results), &output, &count,
          &media_spans, out_explained);
    }
  }
  if (iree_status_is_ok(status) &&
      (!output || !media_spans || count < minimum_count ||
       (minimum_count ? iree_vm_buffer_length(output) != 0
                      : (uint64_t)count > capacity) ||
       (uint64_t)count > SIZE_MAX / sizeof(int32_t) - input_shift)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source input returned invalid token storage");
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status) && !minimum_count) {
    status =
        iree_vm_buffer_map_read(output, 0, count * sizeof(int32_t), &bytes);
  }
  iree_const_byte_span_t span_bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        media_spans, 0, iree_vm_buffer_length(media_spans), &span_bytes);
  }
  loom_serve_text_media_span_t* parsed_spans = NULL;
  iree_host_size_t parsed_span_count = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_media_parse_spans(
        chat, chat->projections.count - marker_count, span_bytes,
        (iree_host_size_t)count, input_shift, host_allocator, &parsed_spans,
        &parsed_span_count);
  }
  iree_vm_buffer_t* tokens = NULL;
  if (iree_status_is_ok(status) && out_tokens) {
    status = iree_vm_buffer_create(
        ((iree_host_size_t)count + input_shift) * sizeof(int32_t),
        iree_alignof(int32_t), host_allocator, &tokens);
  }
  if (iree_status_is_ok(status)) {
    if (tokens) {
      int32_t* token_values = iree_vm_buffer_data(tokens);
      for (iree_host_size_t i = 0; i < (iree_host_size_t)count; ++i) {
        token_values[input_shift + i] =
            (int32_t)iree_unaligned_load_le_u32(bytes.data + i * 4);
      }
      *out_tokens = tokens;
    }
    *out_count = (iree_host_size_t)count;
    *out_media_spans = parsed_spans;
    *out_media_span_count = parsed_span_count;
  } else {
    iree_vm_buffer_release(tokens);
    iree_allocator_free(host_allocator, parsed_spans);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_buffer_release(input);
  iree_vm_buffer_release(media_plan);
  IREE_RETURN_AND_END_ZONE(z0, status);
}

// The formatter borrows decoded strings from scratch and object arguments
// directly from the request. Only assistant history admits the object form.
static iree_status_t loom_serve_text_chat_function_decode(
    iree_string_view_t value, uint32_t argument_types,
    loom_serve_text_chat_field_flags_t flags, iree_string_builder_t* scratch,
    iree_string_view_t* out_name, iree_string_view_t* out_arguments) {
  loom_serve_text_chat_field_t fields[] = {
      {"name", LOOM_SERVE_TEXT_CHAT_STRING}, {"arguments", argument_types}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      value, IREE_ARRAYSIZE(fields), fields, flags));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[0]));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[1]));
  iree_string_builder_reset(scratch);
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_append_decoded(scratch, fields[0].value));
  if (fields[1].type == IREE_JSON_VALUE_TYPE_OBJECT) {
    *out_name = iree_string_builder_view(scratch);
    *out_arguments = fields[1].value;
    return iree_ok_status();
  }
  const iree_host_size_t name_length = iree_string_builder_size(scratch);
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_append_decoded(scratch, fields[1].value));
  const iree_string_view_t decoded = iree_string_builder_view(scratch);
  *out_name = iree_string_view_substr(decoded, 0, name_length);
  *out_arguments =
      iree_string_view_substr(decoded, name_length, IREE_HOST_SIZE_MAX);
  return iree_ok_status();
}

// Input wrappers borrow only for this synchronous invocation. Source owns the
// returned bytes until they are appended; no references escape into a request.
static iree_status_t loom_serve_text_chat_function_render(
    const loom_serve_text_chat_policy_t* policy, iree_string_view_t name,
    iree_string_view_t arguments, iree_host_size_t ordinal,
    iree_string_builder_t* output, iree_allocator_t scratch_allocator,
    bool* out_explained) {
  const iree_string_view_t inputs[] = {name, arguments};
  const int64_t call_ordinal = (int64_t)ordinal;
  iree_vm_variant_t results[2] = {0};
  iree_status_t status = loom_serve_text_chat_invoke_renderer(
      policy, policy->render_tool, IREE_ARRAYSIZE(inputs), inputs, 1,
      &call_ordinal, NULL, scratch_allocator,
      iree_vm_variant_span_from_array(results), out_explained);
  iree_vm_buffer_t* rendered = NULL;
  int64_t length = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                      results[0], &rendered);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[1], &length);
  }
  if (iree_status_is_ok(status) &&
      (!rendered || length < 0 || (uint64_t)length > SIZE_MAX)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source tool formatter returned invalid storage");
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status =
        iree_vm_buffer_map_read(rendered, 0, (iree_host_size_t)length, &bytes);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        output,
        iree_make_string_view((const char*)bytes.data, bytes.data_length));
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

typedef struct loom_serve_text_chat_history_t {
  // Expected deployment identity, borrowed only while rendering the request.
  iree_string_view_t model_name;
  // Failed operation, populated as a rejected visitor unwinds.
  loom_serve_text_request_location_t failure;
  // Request validation or an explicit explanation from a failed renderer.
  bool has_explanation;
  // Request being rendered.
  loom_serve_text_chat_t* chat;
  // Request-wide video timing, shared by every content part.
  loom_serve_text_chat_video_options_t video;
  // Decoded message content scratch.
  iree_string_builder_t scratch;
  // Ordered source-policy content records for one message.
  iree_string_builder_t content_records;
  // Message-local display geometry and presentation time for inspected inputs.
  iree_string_builder_t frame_records;
  // Decoded function name and string arguments for one formatter invocation.
  iree_string_builder_t arguments;
  // Decoded reasoning content for one message.
  iree_string_builder_t reasoning;
  // Canonical tool calls for one message.
  iree_string_builder_t calls;
  // Source-owned rendering state, with no native interpretation.
  int64_t state;
  // Optional read-only source context owned from chat_begin through chat_end.
  iree_vm_buffer_t* context;
} loom_serve_text_chat_history_t;

typedef struct loom_serve_text_chat_history_calls_t {
  // Borrowed renderer and scratch for the duration of this message.
  loom_serve_text_chat_history_t* history;
  // Only assistant messages can replay calls with an implicit function type.
  bool assistant;
} loom_serve_text_chat_history_calls_t;

static iree_status_t loom_serve_text_chat_history_tool_decode(
    iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value, bool assistant, iree_string_builder_t* scratch,
    iree_string_view_t* out_name, iree_string_view_t* out_arguments) {
  if (index >= LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool_calls must contain at most %d entries",
                            LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT);
  }
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected a tool call object");
  }
  loom_serve_text_chat_field_t fields[] = {
      {"id", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
      {"type", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
      {"function", LOOM_SERVE_TEXT_CHAT_OBJECT},
      {"custom", LOOM_SERVE_TEXT_CHAT_ANY}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      value, IREE_ARRAYSIZE(fields), fields));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[2]));
  // Omitted and null tags are equivalent. An empty string is an explicit tag.
  const bool is_function =
      fields[1].value.data
          ? iree_string_view_equal(fields[1].value, IREE_SV("function"))
          : assistant;
  if (!is_function) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool call type must be 'function'");
  }
  if (fields[3].value.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tool call cannot contain both 'function' and 'custom'");
  }
  const uint32_t argument_types = LOOM_SERVE_TEXT_CHAT_STRING |
                                  (assistant ? LOOM_SERVE_TEXT_CHAT_OBJECT : 0);
  return loom_serve_text_chat_function_decode(
      fields[2].value, argument_types,
      LOOM_SERVE_TEXT_CHAT_FIELDS_IGNORE_UNKNOWN, scratch, out_name,
      out_arguments);
}

static iree_status_t loom_serve_text_chat_history_tool(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  const loom_serve_text_chat_history_calls_t* calls = user_data;
  loom_serve_text_chat_history_t* history = calls->history;
  iree_string_view_t name, arguments;
  iree_status_t status = loom_serve_text_chat_history_tool_decode(
      index, type, value, calls->assistant, &history->arguments, &name,
      &arguments);
  if (!iree_status_is_ok(status)) {
    history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL;
    history->failure.element_ordinal = index;
    return status;
  }
  bool explained;
  status = loom_serve_text_chat_function_render(
      history->chat->policy, name, arguments, index, &history->calls,
      history->chat->host_allocator, &explained);
  if (!iree_status_is_ok(status)) {
    history->has_explanation = explained;
    history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_RENDER_TOOL;
    history->failure.element_ordinal = index;
  }
  return status;
}

static iree_status_t loom_serve_text_chat_process_message(
    loom_serve_text_chat_history_t* history, iree_host_size_t index,
    iree_json_value_type_t type, iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "messages must contain objects");
  }
  loom_serve_text_chat_field_t fields[] = {
      {"role", LOOM_SERVE_TEXT_CHAT_STRING},
      {"content", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_ARRAY |
                      LOOM_SERVE_TEXT_CHAT_NULL},
      {"reasoning_content",
       LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
      {"tool_calls", LOOM_SERVE_TEXT_CHAT_ARRAY | LOOM_SERVE_TEXT_CHAT_NULL},
      {"tool_call_id", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
      {"name", LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL}};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      value, IREE_ARRAYSIZE(fields), fields));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[0]));
  const iree_host_size_t first_image = history->chat->images.count;
  iree_host_size_t content_count = 0;
  iree_status_t status = loom_serve_text_chat_ordered_content(
      &fields[1], history->chat, index, &history->video, &history->scratch,
      &history->content_records, &history->frame_records, &content_count);
  if (!iree_status_is_ok(status)) {
    if (fields[1].type == IREE_JSON_VALUE_TYPE_ARRAY) {
      history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART;
      history->failure.element_ordinal = content_count;
    }
    return status;
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_text_content(&fields[2], &history->reasoning));
  iree_string_builder_reset(&history->calls);
  if (fields[3].value.data) {
    loom_serve_text_chat_history_calls_t calls = {
        .history = history,
        .assistant =
            iree_string_view_equal(fields[0].value, IREE_SV("assistant")),
    };
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[3].value, loom_serve_text_chat_history_tool, &calls));
  }
  const iree_string_view_t inputs[] = {
      value,
      fields[0].value,
      iree_string_builder_view(&history->scratch),
      iree_string_builder_view(&history->content_records),
      iree_string_builder_view(&history->frame_records),
      iree_string_builder_view(&history->reasoning),
      iree_string_builder_view(&history->calls)};
  const int64_t scalars[] = {history->state, (int64_t)index,
                             (fields[2].value.data ? 1 : 0) |
                                 (fields[3].value.data ? 2 : 0) |
                                 (fields[4].value.data ? 4 : 0),
                             (int64_t)content_count};
  bool explained;
  status = loom_serve_text_chat_render_message(
      history->chat->policy, IREE_ARRAYSIZE(inputs), inputs,
      IREE_ARRAYSIZE(scalars), scalars, history->context, first_image,
      history->chat, &history->state, &explained);
  if (!iree_status_is_ok(status)) {
    history->has_explanation = explained;
    history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_MESSAGE;
  }
  return status;
}

// Add the path after both visitors have contributed their coordinates. If
// contextual storage failed, the join may promote the full secondary cause.
static iree_status_t loom_serve_text_chat_history_message(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_chat_history_t* history = user_data;
  iree_status_t status =
      loom_serve_text_chat_process_message(history, index, type, value);
  if (iree_status_is_ok(status)) {
    return status;
  }
  if (history->failure.stage == LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT) {
    history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_MESSAGE;
  }
  history->failure.message_ordinal = index;
  const iree_status_code_t code = iree_status_code(status);
  iree_string_view_t message = iree_status_message(status);
  if (!message.size) {
    message = iree_make_cstring_view(iree_status_code_string(code));
  }
  char buffer[LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY];
  const char* path =
      loom_serve_text_request_history_path(history->failure, buffer);
  iree_status_t contextual = iree_make_status(
      code, "%s: %.*s", path,
      (int)iree_min(message.size, (iree_host_size_t)INT_MAX), message.data);
  history->has_explanation =
      history->has_explanation && iree_status_message(contextual).size != 0;
  return iree_status_join(contextual, status);
}

static iree_status_t loom_serve_text_chat_tool_limit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (index >= LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tools must contain at most %d entries",
                            LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT);
  }
  *(bool*)user_data = true;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_chat_remap_transition_status(
    iree_status_t status, bool is_initial_query) {
  if (!is_initial_query && iree_status_is_invalid_argument(status)) {
    const iree_string_view_t msg = iree_status_message(status);
    iree_status_t converted =
        iree_make_status(IREE_STATUS_INTERNAL, "%.*s", (int)msg.size, msg.data);
    iree_status_ignore(status);
    return converted;
  }
  return status;
}

static iree_status_t loom_serve_text_chat_apply_constrained_state(
    loom_serve_text_chat_t* chat, int64_t state, bool is_initial_query) {
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  const loom_serve_text_constrained_mode_t prev_mode = chat->constrained.mode;
  loom_serve_text_constrained_mode_t next_mode =
      LOOM_SERVE_TEXT_CONSTRAINED_NONE;
  char dbuf[64] = {0};
  uint8_t dlen = 0;
  char tbuf[64] = {0};
  uint8_t tlen = 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_remap_transition_status(
      loom_serve_text_chat_query_constrained_state(policy, state, &next_mode,
                                                   dbuf, &dlen, tbuf, &tlen),
      is_initial_query));
  const iree_tokenizer_t* tokenizer =
      chat->constrained.vocab_cache
          ? chat->constrained.vocab_cache->tokenizer
          : (policy->constrained.tokenizer
                 ? loom_runtime_tokenizer_value(policy->constrained.tokenizer)
                 : NULL);
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_remap_transition_status(
      loom_serve_text_validate_constrained_marker(
          tokenizer, policy->constrained.model_vocab_size,
          policy->constrained.eos_token, chat->host_allocator,
          IREE_SV("closing_delimiter"), iree_make_string_view(dbuf, dlen)),
      is_initial_query));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_remap_transition_status(
      loom_serve_text_validate_constrained_marker(
          tokenizer, policy->constrained.model_vocab_size,
          policy->constrained.eos_token, chat->host_allocator,
          IREE_SV("tool_prefix"), iree_make_string_view(tbuf, tlen)),
      is_initial_query));
  chat->constrained.mode = next_mode;
  chat->constrained.closing_delimiter_len = dlen;
  if (dlen) {
    memcpy(chat->constrained.closing_delimiter, dbuf, dlen);
  }
  if (chat->constrained.tools_enabled &&
      next_mode == LOOM_SERVE_TEXT_CONSTRAINED_CONTENT) {
    if (tlen == 0) {
      return iree_make_status(
          is_initial_query ? IREE_STATUS_INVALID_ARGUMENT
                           : IREE_STATUS_INTERNAL,
          "constrained response_format cannot be combined with active tools");
    }
    if (is_initial_query || prev_mode != LOOM_SERVE_TEXT_CONSTRAINED_CONTENT) {
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_remap_transition_status(
          loom_serve_text_grammar_set_tool_prefix(
              chat->grammar, iree_make_string_view(tbuf, tlen),
              !chat->constrained.tool_choice_required),
          is_initial_query));
      if (policy->constrained.delimiter_cache &&
          chat->constrained.vocab_cache) {
        const uint32_t* normal_mask = NULL;
        const uint32_t* first_mask = NULL;
        IREE_RETURN_IF_ERROR(loom_serve_text_chat_remap_transition_status(
            loom_serve_text_tool_prefix_mask_cache_get(
                policy->constrained.delimiter_cache,
                chat->constrained.vocab_cache,
                policy->constrained.model_vocab_size,
                policy->constrained.eos_token,
                iree_make_string_view(tbuf, tlen), &normal_mask, &first_mask),
            is_initial_query));
        loom_serve_text_grammar_bind_tool_prefix_pos0_masks(
            chat->grammar, normal_mask, first_mask);
      }
    }
  }
  return iree_ok_status();
}

static bool loom_serve_text_response_ends_after_delimiter(
    iree_string_view_t response, iree_string_view_t delim) {
  if (!delim.size || response.size < delim.size) {
    return false;
  }
  const iree_host_size_t max_tail =
      (response.size - delim.size < 4u) ? (response.size - delim.size) : 4u;
  for (iree_host_size_t rem = 0; rem <= max_tail; ++rem) {
    const iree_host_size_t tail_off = response.size - rem;
    bool all_ws = true;
    for (iree_host_size_t j = tail_off; j < response.size; ++j) {
      const char ch = response.data[j];
      if (ch != ' ' && ch != '\n' && ch != '\t' && ch != '\r') {
        all_ws = false;
        break;
      }
    }
    if (!all_ws) {
      break;
    }
    if (memcmp(response.data + tail_off - delim.size, delim.data, delim.size) ==
        0) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_serve_text_chat_request_render(
    loom_serve_text_request_document_t document,
    loom_serve_text_chat_history_t* history) {
  enum {
    CHAT_FIELD_MODEL = 0,
    CHAT_FIELD_MESSAGES,
    CHAT_FIELD_STREAM,
    CHAT_FIELD_TOOLS,
    CHAT_FIELD_MAX_TOKENS,
    CHAT_FIELD_MAX_COMPLETION_TOKENS,
    CHAT_FIELD_STREAM_OPTIONS,
    CHAT_FIELD_MEDIA_IO_KWARGS,
    CHAT_FIELD_RESPONSE_FORMAT,
  };
  loom_serve_text_chat_field_t fields[] = {
      {"model", LOOM_SERVE_TEXT_CHAT_STRING},
      {"messages", LOOM_SERVE_TEXT_CHAT_ARRAY},
      {"stream", LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
      {"tools", LOOM_SERVE_TEXT_CHAT_ARRAY | LOOM_SERVE_TEXT_CHAT_NULL},
      {"max_tokens", LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"max_completion_tokens",
       LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"stream_options",
       LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL},
      {"media_io_kwargs",
       LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL},
      {"response_format",
       LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL}};
  // Only native transport and resource controls are decoded here. Source
  // receives the complete request and owns its model-specific options.
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
      document.object, IREE_ARRAYSIZE(fields), fields));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_required(&fields[CHAT_FIELD_MESSAGES]));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_chat_required(&fields[CHAT_FIELD_MODEL]));
  iree_string_view_t messages =
      iree_string_view_remove_prefix(fields[CHAT_FIELD_MESSAGES].value, 1);
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&messages));
  if (iree_string_view_starts_with_char(messages, ']')) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "chat field 'messages' must contain at least one message");
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_video_options_read(
      fields[CHAT_FIELD_MEDIA_IO_KWARGS].value,
      history->chat->policy->images.maximum_count, &history->video));
  iree_string_builder_reset(&history->scratch);
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_append_decoded(
      &history->scratch, fields[CHAT_FIELD_MODEL].value));
  if (!iree_string_view_equal(iree_string_builder_view(&history->scratch),
                              history->model_name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model %.*s",
                            (int)history->model_name.size,
                            history->model_name.data);
  }
  if (fields[2].value.data && fields[2].type == IREE_JSON_VALUE_TYPE_TRUE) {
    history->chat->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM;
  }
  const iree_string_view_t limit =
      fields[CHAT_FIELD_MAX_COMPLETION_TOKENS].value.data
          ? fields[CHAT_FIELD_MAX_COMPLETION_TOKENS].value
          : fields[CHAT_FIELD_MAX_TOKENS].value;
  if (limit.data) {
    uint64_t max_tokens = 0;
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(limit, &max_tokens));
    if (!max_tokens || max_tokens > INT32_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "output limit must be in [1, %d]", INT32_MAX);
    }
    history->chat->max_tokens = (iree_host_size_t)max_tokens;
    history->chat->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS;
  }
  if (fields[CHAT_FIELD_STREAM_OPTIONS].value.data &&
      iree_any_bit_set(history->chat->flags,
                       LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    loom_serve_text_chat_field_t options[] = {
        {"include_usage",
         LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL}};
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
        fields[CHAT_FIELD_STREAM_OPTIONS].value, IREE_ARRAYSIZE(options),
        options));
    if (options[0].value.data && options[0].type == IREE_JSON_VALUE_TYPE_TRUE) {
      history->chat->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE;
    }
  }
  const iree_string_view_t tools = fields[CHAT_FIELD_TOOLS].value.data
                                       ? fields[CHAT_FIELD_TOOLS].value
                                       : IREE_SV("[]");
  bool has_tools = false;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      tools, loom_serve_text_chat_tool_limit, &has_tools));
  const iree_string_view_t body = iree_make_string_view(
      (const char*)iree_vm_buffer_const_data(document.body),
      iree_vm_buffer_length(document.body));
  const iree_string_view_t inputs[] = {body, tools};
  if (fields[CHAT_FIELD_RESPONSE_FORMAT].value.data) {
    loom_serve_text_chat_field_t rf_fields[] = {
        {"type", LOOM_SERVE_TEXT_CHAT_STRING},
        {"json_schema",
         LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL}};
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
        fields[CHAT_FIELD_RESPONSE_FORMAT].value, IREE_ARRAYSIZE(rf_fields),
        rf_fields));
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&rf_fields[0]));
    iree_string_builder_reset(&history->scratch);
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_append_decoded(
        &history->scratch, rf_fields[0].value));
    const iree_string_view_t rf_type =
        iree_string_builder_view(&history->scratch);
    const bool is_json_object =
        iree_string_view_equal(rf_type, IREE_SV("json_object"));
    const bool is_json_schema =
        iree_string_view_equal(rf_type, IREE_SV("json_schema"));
    if (is_json_object || is_json_schema) {
      if (is_json_object && rf_fields[1].value.data) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "response_format 'json_schema' object requires type 'json_schema'");
      }
      if (is_json_schema && !rf_fields[1].value.data) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "response_format type 'json_schema' requires 'json_schema' "
            "object");
      }
      if (!history->chat->policy->constrained.supported) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "model package or tokenizer does not support constrained "
            "response_format");
      }
      enum {
        CONSTRAINED_FIELD_STOP = 0,
        CONSTRAINED_FIELD_TOOL_CHOICE,
        CONSTRAINED_FIELD_ENABLE_THINKING,
        CONSTRAINED_FIELD_REASONING_EFFORT,
        CONSTRAINED_FIELD_CHAT_TEMPLATE_KWARGS,
      };
      loom_serve_text_chat_field_t cg_fields[] = {
          {"stop", LOOM_SERVE_TEXT_CHAT_ANY},
          {"tool_choice", LOOM_SERVE_TEXT_CHAT_ANY},
          {"enable_thinking", LOOM_SERVE_TEXT_CHAT_ANY},
          {"reasoning_effort", LOOM_SERVE_TEXT_CHAT_ANY},
          {"chat_template_kwargs",
           LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL}};
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
          document.object, IREE_ARRAYSIZE(cg_fields), cg_fields));
      if (cg_fields[CONSTRAINED_FIELD_STOP].value.data) {
        if (cg_fields[CONSTRAINED_FIELD_STOP].type ==
            IREE_JSON_VALUE_TYPE_STRING) {
          iree_string_builder_reset(&history->scratch);
          IREE_RETURN_IF_ERROR(loom_serve_text_chat_append_decoded(
              &history->scratch, cg_fields[CONSTRAINED_FIELD_STOP].value));
          if (iree_string_builder_size(&history->scratch) > 0) {
            return iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "stop sequences are not supported with constrained "
                "response_format");
          }
        } else if (cg_fields[CONSTRAINED_FIELD_STOP].type ==
                   IREE_JSON_VALUE_TYPE_ARRAY) {
          iree_string_view_t stop_items = iree_string_view_remove_prefix(
              cg_fields[CONSTRAINED_FIELD_STOP].value, 1);
          IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&stop_items));
          if (!iree_string_view_starts_with_char(stop_items, ']')) {
            return iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "stop sequences are not supported with constrained "
                "response_format");
          }
        } else {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "stop sequences are not supported with constrained "
              "response_format");
        }
      }
      typedef enum {
        TOOL_CHOICE_NONE = 0,
        TOOL_CHOICE_AUTO = 1,
        TOOL_CHOICE_REQUIRED = 2,
      } tool_choice_mode_t;
      tool_choice_mode_t tool_choice_mode = TOOL_CHOICE_NONE;
      char content_tool_prefix[64] = {0};
      uint8_t content_tool_prefix_len = 0;
      if (has_tools) {
        tool_choice_mode = TOOL_CHOICE_AUTO;
        if (cg_fields[CONSTRAINED_FIELD_TOOL_CHOICE].value.data) {
          if (cg_fields[CONSTRAINED_FIELD_TOOL_CHOICE].type ==
              IREE_JSON_VALUE_TYPE_STRING) {
            iree_string_builder_reset(&history->scratch);
            IREE_RETURN_IF_ERROR(loom_serve_text_chat_append_decoded(
                &history->scratch,
                cg_fields[CONSTRAINED_FIELD_TOOL_CHOICE].value));
            const iree_string_view_t tc =
                iree_string_builder_view(&history->scratch);
            if (iree_string_view_equal(tc, IREE_SV("none"))) {
              tool_choice_mode = TOOL_CHOICE_NONE;
            } else if (iree_string_view_equal(tc, IREE_SV("auto"))) {
              tool_choice_mode = TOOL_CHOICE_AUTO;
            } else if (iree_string_view_equal(tc, IREE_SV("required"))) {
              tool_choice_mode = TOOL_CHOICE_REQUIRED;
            } else {
              return iree_make_status(
                  IREE_STATUS_INVALID_ARGUMENT,
                  "unsupported tool_choice '%.*s' with constrained "
                  "response_format",
                  (int)tc.size, tc.data);
            }
          } else if (cg_fields[CONSTRAINED_FIELD_TOOL_CHOICE].type ==
                     IREE_JSON_VALUE_TYPE_OBJECT) {
            tool_choice_mode = TOOL_CHOICE_REQUIRED;
          } else if (cg_fields[CONSTRAINED_FIELD_TOOL_CHOICE].type !=
                     IREE_JSON_VALUE_TYPE_NULL) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "unsupported tool_choice type with "
                                    "constrained response_format");
          }
        }
        if (tool_choice_mode != TOOL_CHOICE_NONE) {
          if (!history->chat->policy->has_constrained_state) {
            return iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "constrained response_format cannot be combined with active "
                "tools");
          }
          loom_serve_text_constrained_mode_t c_mode =
              LOOM_SERVE_TEXT_CONSTRAINED_NONE;
          IREE_RETURN_IF_ERROR(loom_serve_text_chat_query_constrained_state(
              history->chat->policy, 0, &c_mode, NULL, NULL,
              content_tool_prefix, &content_tool_prefix_len));
          if (c_mode != LOOM_SERVE_TEXT_CONSTRAINED_CONTENT ||
              content_tool_prefix_len == 0) {
            return iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "constrained response_format cannot be combined with active "
                "tools");
          }
          const iree_tokenizer_t* tok =
              history->chat->policy->constrained.vocab_cache
                  ? history->chat->policy->constrained.vocab_cache->tokenizer
                  : (history->chat->policy->constrained.tokenizer
                         ? loom_runtime_tokenizer_value(
                               history->chat->policy->constrained.tokenizer)
                         : NULL);
          IREE_RETURN_IF_ERROR(loom_serve_text_validate_constrained_marker(
              tok, history->chat->policy->constrained.model_vocab_size,
              history->chat->policy->constrained.eos_token,
              history->chat->host_allocator, IREE_SV("tool_prefix"),
              iree_make_string_view(content_tool_prefix,
                                    content_tool_prefix_len)));
        }
      }
      if (!history->chat->policy->has_constrained_state &&
          history->chat->policy->reasoning.support ==
              LOOM_SERVE_REASONING_SUPPORTED) {
        loom_serve_text_chat_field_t kwargs_fields[] = {
            {"enable_thinking", LOOM_SERVE_TEXT_CHAT_ANY},
            {"reasoning_effort", LOOM_SERVE_TEXT_CHAT_ANY}};
        if (cg_fields[CONSTRAINED_FIELD_CHAT_TEMPLATE_KWARGS].value.data &&
            cg_fields[CONSTRAINED_FIELD_CHAT_TEMPLATE_KWARGS].type ==
                IREE_JSON_VALUE_TYPE_OBJECT) {
          IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
              cg_fields[CONSTRAINED_FIELD_CHAT_TEMPLATE_KWARGS].value,
              IREE_ARRAYSIZE(kwargs_fields), kwargs_fields));
        }
        const loom_serve_text_chat_field_t* enable_field =
            cg_fields[CONSTRAINED_FIELD_ENABLE_THINKING].value.data
                ? &cg_fields[CONSTRAINED_FIELD_ENABLE_THINKING]
                : &kwargs_fields[0];
        const loom_serve_text_chat_field_t* effort_field =
            cg_fields[CONSTRAINED_FIELD_REASONING_EFFORT].value.data
                ? &cg_fields[CONSTRAINED_FIELD_REASONING_EFFORT]
                : &kwargs_fields[1];
        bool thinking_enabled = false;
        if (enable_field->value.data) {
          if (enable_field->type == IREE_JSON_VALUE_TYPE_TRUE) {
            thinking_enabled = true;
          } else if (enable_field->type != IREE_JSON_VALUE_TYPE_FALSE) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "enable_thinking must be boolean or null");
          }
        } else if (effort_field->value.data) {
          if (effort_field->type != IREE_JSON_VALUE_TYPE_STRING) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "reasoning_effort must be string or null");
          }
          iree_string_builder_reset(&history->scratch);
          IREE_RETURN_IF_ERROR(loom_serve_text_chat_append_decoded(
              &history->scratch, effort_field->value));
          thinking_enabled = !iree_string_view_equal(
              iree_string_builder_view(&history->scratch), IREE_SV("none"));
        } else {
          thinking_enabled =
              !(history->chat->policy->reasoning.efforts != 0 &&
                history->chat->policy->reasoning.default_effort ==
                    LOOM_SERVE_REASONING_EFFORT_NONE);
        }
        if (thinking_enabled) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "structured output with thinking enabled is not supported by "
              "this model; disable thinking (enable_thinking:false or "
              "reasoning_effort:none)");
        }
      }
      const loom_runtime_vocab_mask_cache_t* vocab_cache =
          history->chat->policy->constrained.vocab_cache;
      if (!vocab_cache && history->chat->policy->constrained.tokenizer) {
        IREE_RETURN_IF_ERROR(loom_runtime_tokenizer_acquire_vocab_mask_cache(
            history->chat->policy->constrained.tokenizer, &vocab_cache));
      }
      history->chat->constrained.vocab_cache = vocab_cache;
      if (is_json_object) {
        IREE_RETURN_IF_ERROR(loom_serve_text_grammar_create_json_object(
            vocab_cache, history->chat->policy->constrained.model_vocab_size,
            history->chat->policy->constrained.eos_token,
            history->chat->host_allocator, &history->chat->grammar));
      } else {
        static const iree_string_view_t kAllowedSchemaKeys[] = {
            IREE_SVL("name"),
            IREE_SVL("description"),
            IREE_SVL("strict"),
            IREE_SVL("schema"),
        };
        IREE_RETURN_IF_ERROR(iree_json_validate_object_keys(
            rf_fields[1].value, kAllowedSchemaKeys,
            IREE_ARRAYSIZE(kAllowedSchemaKeys)));
        loom_serve_text_chat_field_t js_fields[] = {
            {"name", LOOM_SERVE_TEXT_CHAT_STRING},
            {"description",
             LOOM_SERVE_TEXT_CHAT_STRING | LOOM_SERVE_TEXT_CHAT_NULL},
            {"strict", LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
            {"schema",
             LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_BOOL}};
        IREE_RETURN_IF_ERROR(loom_serve_text_chat_request_fields(
            rf_fields[1].value, IREE_ARRAYSIZE(js_fields), js_fields));
        IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&js_fields[0]));
        IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&js_fields[3]));
        iree_string_builder_reset(&history->scratch);
        IREE_RETURN_IF_ERROR(loom_serve_text_chat_append_decoded(
            &history->scratch, js_fields[0].value));
        const iree_string_view_t schema_name =
            iree_string_builder_view(&history->scratch);
        bool valid_name = schema_name.size >= 1 && schema_name.size <= 64;
        for (iree_host_size_t i = 0; valid_name && i < schema_name.size; ++i) {
          const char ch = schema_name.data[i];
          valid_name = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                       (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        }
        if (!valid_name) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "response_format.json_schema.name must be 1..64 characters of "
              "[a-zA-Z0-9_-]");
        }
        const bool strict = js_fields[2].value.data &&
                            js_fields[2].type == IREE_JSON_VALUE_TYPE_TRUE;
        iree_string_view_t schema_json = js_fields[3].value;
        if (js_fields[3].type == IREE_JSON_VALUE_TYPE_TRUE) {
          schema_json = IREE_SV("true");
        } else if (js_fields[3].type == IREE_JSON_VALUE_TYPE_FALSE) {
          schema_json = IREE_SV("false");
        }
        bool compile_cap_exceeded = false;
        iree_status_t schema_status =
            loom_serve_text_grammar_create_json_schema(
                vocab_cache,
                history->chat->policy->constrained.model_vocab_size,
                history->chat->policy->constrained.eos_token, schema_json,
                strict, history->chat->host_allocator, &compile_cap_exceeded,
                &history->chat->grammar);
        if (!iree_status_is_ok(schema_status)) {
          if (compile_cap_exceeded) {
            iree_string_view_t msg = iree_status_message(schema_status);
            iree_status_t converted = iree_make_status(
                IREE_STATUS_OUT_OF_RANGE, "%.*s", (int)msg.size, msg.data);
            iree_status_ignore(schema_status);
            return converted;
          }
          return schema_status;
        }
      }
      if (history->chat->grammar && tool_choice_mode != TOOL_CHOICE_NONE) {
        history->chat->constrained.tools_enabled = true;
        history->chat->constrained.tool_choice_required =
            (tool_choice_mode == TOOL_CHOICE_REQUIRED);
      }
    } else if (iree_string_view_equal(rf_type, IREE_SV("text"))) {
      if (rf_fields[1].value.data) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "response_format 'json_schema' object requires type 'json_schema'");
      }
    } else {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported response_format.type '%.*s'",
                              (int)rf_type.size, rf_type.data);
    }
  }
  IREE_TRACE_ZONE_BEGIN_NAMED(z_begin, "loom_serve_text_chat_begin");
  bool explained;
  iree_status_t status = loom_serve_text_chat_render(
      history->chat->policy, history->chat->policy->chat_begin,
      IREE_ARRAYSIZE(inputs), inputs, 0, NULL, NULL, &history->chat->prompt,
      history->chat->host_allocator, &history->state,
      history->chat->policy->has_render_context ? &history->context : NULL,
      &explained);
  IREE_TRACE_ZONE_END(z_begin);
  if (!iree_status_is_ok(status)) {
    history->has_explanation = explained;
    history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_BEGIN;
    return status;
  }
  IREE_TRACE_ZONE_BEGIN_NAMED(z_messages, "loom_serve_text_chat_messages");
  status = iree_json_enumerate_array_typed(fields[CHAT_FIELD_MESSAGES].value,
                                           loom_serve_text_chat_history_message,
                                           history);
  IREE_TRACE_ZONE_END(z_messages);
  IREE_RETURN_IF_ERROR(status);
  IREE_TRACE_ZONE_BEGIN_NAMED(z_end, "loom_serve_text_chat_end");
  status = loom_serve_text_chat_render(
      history->chat->policy, history->chat->policy->chat_end, 0, NULL, 1,
      &history->state, history->context, &history->chat->prompt,
      history->chat->host_allocator, &history->chat->output.initial_state, NULL,
      &explained);
  IREE_TRACE_ZONE_END(z_end);
  if (!iree_status_is_ok(status)) {
    history->has_explanation = explained;
    history->failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_END;
    return status;
  }
  history->chat->output.state = history->chat->output.initial_state;
  if (has_tools &&
      !iree_any_bit_set(history->chat->flags,
                        LOOM_SERVE_TEXT_REQUEST_FLAG_COUNT_INPUT)) {
    // Only parse_tools needs these declarations after the render completes.
    char* schemas = NULL;
    history->has_explanation = false;
    IREE_RETURN_IF_ERROR(iree_allocator_clone(
        history->chat->host_allocator,
        iree_make_const_byte_span(tools.data, tools.size), (void**)&schemas));
    history->chat->tool_schemas = iree_make_string_view(schemas, tools.size);
  }
  if (history->chat->grammar) {
    if (history->chat->policy->has_constrained_state) {
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_apply_constrained_state(
          history->chat, history->chat->output.state,
          /*is_initial_query=*/true));
    } else {
      history->chat->constrained.mode = LOOM_SERVE_TEXT_CONSTRAINED_CONTENT;
      loom_serve_text_chat_output_t initial_output = {0};
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_output_next(
          history->chat, iree_string_view_empty(),
          LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING, history->chat->host_allocator,
          &initial_output));
      history->chat->output.cursor = 0;
      history->chat->output.state = history->chat->output.initial_state;
      if (initial_output.kind == LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "structured output with thinking enabled is not supported by this "
            "model; disable thinking (enable_thinking:false or "
            "reasoning_effort:none)");
      }
    }
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_chat_resolve_options(loom_serve_text_chat_t* chat,
                                                   iree_vm_buffer_t* body,
                                                   uint64_t request_id,
                                                   bool* out_explained) {
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&policy->types,
                                               policy->defaults),
      iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, body),
      iree_vm_variant_from_i64((int64_t)request_id)};
  iree_vm_variant_t result = {0};
  iree_status_t status = loom_runtime_input_invoke(
      policy->input_module, policy->invocation, policy->request_options,
      iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_ptr(&result, 1), out_explained);
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&policy->types, &result,
                                                  &chat->options);
  }
  if (iree_status_is_ok(status) && !chat->options) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source request options must not be null");
  }
  iree_vm_variant_reset(&result);
  return status;
}

void loom_serve_text_chat_initialize_storage(
    const loom_serve_text_chat_policy_t* policy,
    iree_host_size_t default_max_tokens, iree_allocator_t host_allocator,
    loom_serve_text_chat_t* out_chat) {
  memset(out_chat, 0, sizeof(*out_chat));
  out_chat->policy = policy;
  out_chat->max_tokens = default_max_tokens;
  out_chat->host_allocator = host_allocator;
  iree_string_builder_initialize(host_allocator, &out_chat->prompt);
  iree_string_builder_initialize(host_allocator,
                                 &out_chat->projections.metadata);
  iree_string_builder_initialize(host_allocator, &out_chat->output.content);
  iree_string_builder_initialize(host_allocator, &out_chat->output.reasoning);
  iree_string_builder_initialize(host_allocator, &out_chat->output.controls);
}

iree_status_t loom_serve_text_chat_initialize(
    const loom_serve_text_chat_policy_t* policy, iree_string_view_t model_name,
    loom_serve_text_request_document_t document, uint64_t request_id,
    loom_serve_text_request_flags_t flags, iree_host_size_t default_max_tokens,
    iree_allocator_t host_allocator, loom_serve_text_chat_t* out_chat,
    loom_serve_text_request_failure_t* out_failure) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_vm_buffer_length(document.body));
  loom_serve_text_chat_initialize_storage(policy, default_max_tokens,
                                          host_allocator, out_chat);
  out_chat->flags = flags;
  loom_serve_text_chat_history_t history = {
      .model_name = model_name,
      .failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT,
      .has_explanation = true,
      .chat = out_chat};
  iree_string_builder_initialize(host_allocator, &history.video.timestamps);
  iree_string_builder_initialize(host_allocator, &history.scratch);
  iree_string_builder_initialize(host_allocator, &history.content_records);
  iree_string_builder_initialize(host_allocator, &history.frame_records);
  iree_string_builder_initialize(host_allocator, &history.arguments);
  iree_string_builder_initialize(host_allocator, &history.reasoning);
  iree_string_builder_initialize(host_allocator, &history.calls);
  IREE_TRACE_ZONE_BEGIN_NAMED(z_render, "loom_serve_text_chat_request_render");
  iree_status_t status =
      loom_serve_text_chat_request_render(document, &history);
  iree_vm_buffer_release(history.context);
  IREE_TRACE_ZONE_END(z_render);
  if (iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_BEGIN_NAMED(z_options,
                                "loom_serve_text_chat_resolve_options");
    history.failure.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_REQUEST_OPTIONS;
    status = loom_serve_text_chat_resolve_options(
        out_chat, document.body, request_id, &history.has_explanation);
    IREE_TRACE_ZONE_END(z_options);
  }
  iree_string_builder_deinitialize(&history.calls);
  iree_string_builder_deinitialize(&history.reasoning);
  iree_string_builder_deinitialize(&history.arguments);
  iree_string_builder_deinitialize(&history.frame_records);
  iree_string_builder_deinitialize(&history.content_records);
  iree_string_builder_deinitialize(&history.scratch);
  iree_string_builder_deinitialize(&history.video.timestamps);
  if (!iree_status_is_ok(status)) {
    out_failure->location = history.failure;
    out_failure->has_explanation = history.has_explanation;
    loom_serve_text_chat_deinitialize(out_chat);
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

void loom_serve_text_chat_release_images(loom_serve_text_chat_t* chat) {
  for (iree_host_size_t i = 0; i < chat->images.count; ++i) {
    loom_service_media_image_input_release_data(&chat->images.values[i].input);
  }
  iree_allocator_free(chat->host_allocator, chat->images.values);
  memset(&chat->images, 0, sizeof(chat->images));
}

void loom_serve_text_chat_deinitialize(loom_serve_text_chat_t* chat) {
  iree_allocator_free(chat->host_allocator, chat->constrained.dynamic_mask);
  loom_serve_text_grammar_free(chat->grammar);
  loom_serve_text_chat_release_images(chat);
  iree_string_builder_deinitialize(&chat->projections.metadata);
  iree_allocator_free(chat->host_allocator, chat->projections.values);
  iree_allocator_free(chat->host_allocator, (void*)chat->tool_schemas.data);
  iree_vm_buffer_release(chat->options);
  iree_string_builder_deinitialize(&chat->output.controls);
  iree_string_builder_deinitialize(&chat->output.reasoning);
  iree_string_builder_deinitialize(&chat->output.content);
  iree_string_builder_deinitialize(&chat->prompt);
  memset(chat, 0, sizeof(*chat));
}

// Each record is (begin, end, token ID) in absolute response byte coordinates.
enum { LOOM_SERVE_TEXT_CHAT_CONTROL_SIZE = 3 * sizeof(int64_t) };

static iree_string_view_t loom_serve_text_chat_pending_controls(
    const loom_serve_text_chat_t* chat) {
  return iree_string_view_substr(
      iree_string_builder_view(&chat->output.controls),
      chat->output.control_offset, IREE_HOST_SIZE_MAX);
}

iree_status_t loom_serve_text_chat_append_control(loom_serve_text_chat_t* chat,
                                                  int32_t token_id,
                                                  iree_host_size_t begin,
                                                  iree_host_size_t end) {
  uint8_t record[LOOM_SERVE_TEXT_CHAT_CONTROL_SIZE];
  iree_unaligned_store_le_u64(record, begin);
  iree_unaligned_store_le_u64(record + sizeof(int64_t), end);
  iree_unaligned_store_le_u64(record + 2 * sizeof(int64_t), token_id);
  return iree_string_builder_append_string(
      &chat->output.controls,
      iree_make_string_view((const char*)record, sizeof(record)));
}

// Retire records in order without moving the tail on every streaming update.
static void loom_serve_text_chat_retire_controls(loom_serve_text_chat_t* chat) {
  const iree_string_view_t records =
      iree_string_builder_view(&chat->output.controls);
  iree_host_size_t offset = chat->output.control_offset;
  while (offset < records.size &&
         iree_unaligned_load_le_u64(records.data + offset + sizeof(int64_t)) <=
             chat->output.cursor) {
    offset += LOOM_SERVE_TEXT_CHAT_CONTROL_SIZE;
  }
  if (offset && offset == records.size) {
    iree_string_builder_reset(&chat->output.controls);
    offset = 0;
  }
  chat->output.control_offset = offset;
}

iree_status_t loom_serve_text_chat_compute_token_mask(
    loom_serve_text_chat_t* chat, iree_string_view_t response,
    const uint32_t** out_mask) {
  *out_mask = NULL;
  if (!chat->grammar ||
      chat->constrained.mode == LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED) {
    return iree_ok_status();
  }
  if (chat->constrained.mode == LOOM_SERVE_TEXT_CONSTRAINED_CONTENT) {
    *out_mask = loom_serve_text_grammar_compute_mask(chat->grammar);
    return iree_ok_status();
  }
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  const loom_runtime_vocab_mask_cache_t* vocab_cache =
      chat->constrained.vocab_cache;
  if (!policy->constrained.supported || !vocab_cache ||
      !chat->constrained.closing_delimiter_len) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "reasoning mode missing closing delimiter");
  }
  const iree_string_view_t delim =
      iree_make_string_view(chat->constrained.closing_delimiter,
                            chat->constrained.closing_delimiter_len);
  if (loom_serve_text_response_ends_after_delimiter(response, delim)) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "source remained in reasoning mode after closing delimiter");
  }
  const iree_host_size_t mask_words =
      ((iree_host_size_t)policy->constrained.model_vocab_size + 31u) / 32u;
  const uint32_t* static_mask = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_text_delimiter_mask_cache_get(
      policy->constrained.delimiter_cache, vocab_cache,
      policy->constrained.model_vocab_size, policy->constrained.eos_token,
      delim, &static_mask));
  if (!chat->constrained.dynamic_mask) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        chat->host_allocator, mask_words * sizeof(uint32_t),
        (void**)&chat->constrained.dynamic_mask));
  }
  memcpy(chat->constrained.dynamic_mask, static_mask,
         mask_words * sizeof(uint32_t));
  loom_serve_text_grammar_patch_delimiter_mask(
      vocab_cache, policy->constrained.model_vocab_size,
      policy->constrained.eos_token, delim, response,
      loom_serve_text_grammar_is_first_token(chat->grammar),
      chat->constrained.dynamic_mask);
  *out_mask = chat->constrained.dynamic_mask;
  return iree_ok_status();
}

iree_status_t loom_serve_text_chat_output_next(
    loom_serve_text_chat_t* chat, iree_string_view_t response,
    loom_serve_text_chat_output_phase_t phase,
    iree_allocator_t scratch_allocator,
    loom_serve_text_chat_output_t* out_output) {
  memset(out_output, 0, sizeof(*out_output));
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  iree_vm_buffer_t* input = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)response.data, response.size),
      iree_vm_buffer_release_callback_null(), scratch_allocator, &input));
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_move(&policy->types, &input),
      iree_vm_variant_from_i64(chat->output.cursor),
      iree_vm_variant_from_i64(chat->output.state),
      iree_vm_variant_from_i32(phase), iree_vm_variant_empty()};
  iree_host_size_t argument_count = IREE_ARRAYSIZE(arguments) - 1;
  iree_status_t status = iree_ok_status();
  if (policy->has_output_controls) {
    const iree_string_view_t pending =
        loom_serve_text_chat_pending_controls(chat);
    status = iree_vm_buffer_wrap(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_byte_span((void*)pending.data, pending.size),
        iree_vm_buffer_release_callback_null(), scratch_allocator, &input);
    if (iree_status_is_ok(status)) {
      arguments[argument_count++] =
          iree_vm_buffer_variant_from_ptr_move(&policy->types, &input);
    }
  }
  iree_vm_variant_t results[4] = {0};
  if (iree_status_is_ok(status)) {
    const iree_vm_variant_span_t inputs =
        iree_vm_variant_span_from_ptr(arguments, argument_count);
    const iree_vm_variant_span_t outputs =
        iree_vm_variant_span_from_array(results);
    if (phase == LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE) {
      status = loom_runtime_input_invoke(
          policy->input_module, policy->invocation, policy->output_next, inputs,
          outputs, &out_output->has_explanation);
    } else {
      iree_vm_error_t* raised = NULL;
      status = iree_vm_invoke(policy->invocation, policy->output_next, inputs,
                              outputs, &raised);
      if (iree_status_is_ok(status) && raised) {
        status = iree_vm_error_consume_status(raised);
      }
    }
  }
  int64_t values[4] = {0};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(values) && iree_status_is_ok(status); ++i) {
    status = iree_vm_i64_from_variant(results[i], &values[i]);
  }
  const int64_t kind = values[0];
  const int64_t begin = values[1];
  const int64_t end = values[2];
  if (iree_status_is_ok(status) &&
      (kind < LOOM_SERVE_TEXT_CHAT_OUTPUT_HIDDEN ||
       kind > LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING || begin < 0 ||
       (uint64_t)begin < chat->output.cursor || end < begin ||
       (uint64_t)end > response.size ||
       ((uint64_t)end == chat->output.cursor &&
        values[3] != chat->output.state))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source returned an invalid output span");
  }
  iree_string_view_t text = iree_string_view_empty();
  if (iree_status_is_ok(status) && kind != LOOM_SERVE_TEXT_CHAT_OUTPUT_HIDDEN) {
    text = iree_string_view_substr(response, begin, end - begin);
    status = iree_string_builder_append_string(
        kind == LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT ? &chat->output.content
                                                    : &chat->output.reasoning,
        text);
  }
  if (iree_status_is_ok(status)) {
    const int64_t prev_state = chat->output.state;
    *out_output = (loom_serve_text_chat_output_t){
        .advanced = (uint64_t)end != chat->output.cursor,
        .kind = (loom_serve_text_chat_output_kind_t)kind,
        .text = text};
    chat->output.cursor = (iree_host_size_t)end;
    chat->output.state = values[3];
    if (iree_string_builder_size(&chat->output.controls)) {
      loom_serve_text_chat_retire_controls(chat);
    }
    if (chat->grammar && policy->has_constrained_state &&
        phase != LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE &&
        values[3] != prev_state &&
        chat->constrained.mode != LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED &&
        !loom_serve_text_grammar_entered_tool_call(chat->grammar)) {
      status = loom_serve_text_chat_apply_constrained_state(
          chat, values[3], /*is_initial_query=*/false);
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

void loom_serve_text_chat_completion_deinitialize(
    loom_serve_text_chat_completion_t* completion) {
  loom_serve_text_chat_media_identity_deinitialize(&completion->media);
  iree_vm_buffer_release(completion->consumed_tokens);
  iree_vm_buffer_release(completion->storage);
  memset(completion, 0, sizeof(*completion));
}

void loom_serve_text_chat_completion_retain(
    const loom_serve_text_chat_completion_t* source,
    loom_serve_text_chat_completion_t* out_completion) {
  *out_completion = *source;
  iree_vm_buffer_retain(out_completion->storage);
  iree_vm_buffer_retain(out_completion->consumed_tokens);
  loom_serve_text_chat_media_identity_retain(&source->media,
                                             &out_completion->media);
}

bool loom_serve_text_chat_completion_is_prefix(
    const loom_serve_text_chat_completion_t* completion,
    const loom_serve_text_chat_t* chat) {
  return iree_string_view_starts_with(iree_string_builder_view(&chat->prompt),
                                      completion->transcript) &&
         loom_serve_text_chat_media_identity_matches_transcript(
             &completion->media, chat, completion->transcript.size);
}

// Returned buffers may alias any argument. Owned input clones make every such
// result independent of HTTP claims, mutable builders and invocation storage.
static iree_status_t loom_serve_text_chat_checkpoint(
    const loom_serve_text_chat_t* chat, iree_string_view_t response,
    iree_string_view_t tools, iree_allocator_t host_allocator,
    loom_serve_text_chat_completion_t* out_completion, bool* out_explained) {
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  const iree_string_view_t inputs[] = {
      iree_string_builder_view(&chat->prompt), response,
      iree_string_builder_view(&chat->output.content),
      iree_string_builder_view(&chat->output.reasoning), tools};
  iree_vm_variant_t arguments[7] = {0};
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(inputs) && iree_status_is_ok(status); ++i) {
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(inputs[i].data, inputs[i].size), 1,
        host_allocator, &buffer);
    if (iree_status_is_ok(status)) {
      arguments[i] =
          iree_vm_buffer_variant_from_ptr_move(&policy->types, &buffer);
    }
  }
  arguments[5] = iree_vm_variant_from_i64(chat->output.initial_state);
  arguments[6] = iree_vm_variant_from_i64(chat->output.state);
  iree_vm_variant_t results[2] = {0};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_input_invoke(
        policy->input_module, policy->invocation, policy->complete_text,
        iree_vm_variant_span_from_array(arguments),
        iree_vm_variant_span_from_array(results), out_explained);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&policy->types, &results[0],
                                                  &out_completion->storage);
  }
  int32_t reusable = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(results[1], &reusable);
  }
  if (iree_status_is_ok(status) && reusable != 0 && reusable != 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source returned invalid checkpoint eligibility");
  }
  if (iree_status_is_ok(status) && !out_completion->storage) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source returned null checkpoint storage");
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        out_completion->storage, 0,
        iree_vm_buffer_length(out_completion->storage), &bytes);
  }
  if (iree_status_is_ok(status)) {
    out_completion->transcript =
        iree_make_string_view((const char*)bytes.data, bytes.data_length);
    out_completion->reusable = reusable != 0;
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

typedef struct loom_serve_text_chat_completion_tools_t {
  // Batch allocator for synchronous VM argument wrappers.
  iree_allocator_t scratch_allocator;
  // Source policy used for canonical history formatting.
  const loom_serve_text_chat_policy_t* policy;
  // Request-unique namespace for transport tool IDs.
  uint64_t request_id;
  // Owned validated records, published only after canonical history succeeds.
  loom_serve_text_tool_calls_t* calls;
  // Exclusively borrowed formatting storage, reused across completions.
  loom_serve_text_chat_scratch_t* scratch;
  // Content-free owner and coordinates for a record-local failure.
  loom_serve_text_chat_completion_failure_t* failure;
} loom_serve_text_chat_completion_tools_t;

static iree_status_t loom_serve_text_chat_completion_fail(
    iree_status_t status, loom_serve_text_chat_completion_failure_stage_t stage,
    iree_host_size_t response_offset, iree_host_size_t call_ordinal,
    loom_serve_text_chat_completion_failure_t* out_failure) {
  const iree_status_code_t code = iree_status_code(status);
  const bool explained = out_failure->has_explanation;
  *out_failure = (loom_serve_text_chat_completion_failure_t){
      .code = code,
      .stage = stage,
      .response_offset = response_offset,
      .call_ordinal = call_ordinal,
  };
  iree_string_view_t message = iree_status_message(status);
  if (!message.size) {
    message = iree_make_cstring_view(iree_status_code_string(code));
  }
  const int message_length =
      (int)iree_min(message.size, (iree_host_size_t)INT_MAX);
  iree_status_t contextual = iree_ok_status();
  switch (stage) {
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_OUTPUT_NEXT:
      contextual = iree_make_status(
          code, "source output_next failed while completing response: %.*s",
          message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_PARSE_TOOLS:
      contextual = iree_make_status(
          code,
          "source parse_tools failed for response suffix beginning at byte "
          "%" PRIhsz ": %.*s",
          response_offset, message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORDS:
      contextual = iree_make_status(
          code, "source parse_tools returned invalid tool-call records: %.*s",
          message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORD:
      contextual =
          iree_make_status(code, "tool call record %" PRIhsz " failed: %.*s",
                           call_ordinal, message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_RENDER_TOOL:
      contextual = iree_make_status(
          code, "source render_tool failed for tool call %" PRIhsz ": %.*s",
          call_ordinal, message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_COMPLETE_TEXT:
      contextual = iree_make_status(code, "source complete_text failed: %.*s",
                                    message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_MEDIA_IDENTITY:
      contextual = iree_make_status(
          code, "completed response media identity failed: %.*s",
          message_length, message.data);
      break;
    case LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_NONE:
      contextual =
          iree_make_status(code, "generated response translation failed: %.*s",
                           message_length, message.data);
      break;
  }
  // A code-only contextual status can acquire the entire secondary cause
  // as its primary message during the join.
  out_failure->has_explanation =
      explained && iree_status_message(contextual).size != 0;
  return iree_status_join(contextual, status);
}

static iree_status_t loom_serve_text_chat_completion_tool(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_chat_completion_tools_t* tools = user_data;
  iree_status_t status = iree_ok_status();
  if (type != IREE_JSON_VALUE_TYPE_OBJECT ||
      index >= LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "source tool calls must contain at most %d objects",
                         LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT);
  }
  loom_serve_text_chat_field_t call[] = {
      {"type", LOOM_SERVE_TEXT_CHAT_STRING},
      {"function", LOOM_SERVE_TEXT_CHAT_OBJECT}};
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_chat_fields_read(value, IREE_ARRAYSIZE(call), call, 0);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_required(&call[1]);
  }
  if (iree_status_is_ok(status) &&
      !iree_string_view_equal(call[0].value, IREE_SV("function"))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source tool call must be a function");
  }
  iree_string_view_t name, arguments;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_function_decode(
        call[1].value, LOOM_SERVE_TEXT_CHAT_STRING, 0,
        &tools->scratch->arguments, &name, &arguments);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_tool_calls_append(tools->calls, tools->request_id,
                                               name, arguments);
  }
  if (!iree_status_is_ok(status)) {
    return loom_serve_text_chat_completion_fail(
        status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORD, 0, index,
        tools->failure);
  }
  const loom_serve_text_tool_call_t decoded_call =
      loom_serve_text_tool_calls_at(tools->calls, index);
  status = loom_serve_text_chat_function_render(
      tools->policy, decoded_call.name, decoded_call.arguments, index,
      &tools->scratch->rendered, tools->scratch_allocator,
      &tools->failure->has_explanation);
  if (!iree_status_is_ok(status)) {
    status = loom_serve_text_chat_completion_fail(
        status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_RENDER_TOOL, 0, index,
        tools->failure);
  }
  return status;
}

// parse_tools produces a new document. Validate all of it before the visitor
// passes any decoded name or argument string back to render_tool.
static iree_status_t loom_serve_text_chat_read_tool_calls(
    iree_string_view_t document,
    loom_serve_text_chat_completion_tools_t* tools) {
  if (!iree_unicode_utf8_validate(document)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool-call JSON must be UTF-8");
  }
  iree_string_view_t array;
  IREE_RETURN_IF_ERROR(iree_json_consume_array(&document, &array));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&document));
  if (document.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing data after tool-call array");
  }
  return iree_json_enumerate_array_typed(
      array, loom_serve_text_chat_completion_tool, tools);
}

void loom_serve_text_chat_scratch_initialize(
    iree_allocator_t host_allocator,
    loom_serve_text_chat_scratch_t* out_scratch) {
  iree_string_builder_initialize(host_allocator, &out_scratch->parsed);
  iree_string_builder_initialize(host_allocator, &out_scratch->rendered);
  iree_string_builder_initialize(host_allocator, &out_scratch->arguments);
}

void loom_serve_text_chat_scratch_deinitialize(
    loom_serve_text_chat_scratch_t* scratch) {
  iree_string_builder_deinitialize(&scratch->arguments);
  iree_string_builder_deinitialize(&scratch->rendered);
  iree_string_builder_deinitialize(&scratch->parsed);
}

iree_status_t loom_serve_text_chat_complete(
    loom_serve_text_chat_t* chat, iree_string_view_t response, bool truncated,
    uint64_t request_id, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* scratch, iree_allocator_t scratch_allocator,
    loom_serve_text_chat_completion_t* inout_completion,
    loom_serve_text_chat_completion_failure_t* out_failure) {
  *out_failure = (loom_serve_text_chat_completion_failure_t){0};
  loom_serve_text_tool_calls_reset(tool_calls);
  loom_serve_text_chat_completion_t result = {0};
  iree_string_builder_reset(&scratch->parsed);
  iree_string_builder_reset(&scratch->rendered);
  iree_string_builder_reset(&scratch->arguments);
  loom_serve_text_chat_output_t output = {0};
  iree_status_t status = iree_ok_status();
  do {
    status = loom_serve_text_chat_output_next(
        chat, response, LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE, scratch_allocator,
        &output);
  } while (iree_status_is_ok(status) && output.advanced);
  if (!iree_status_is_ok(status)) {
    out_failure->has_explanation = output.has_explanation;
    status = loom_serve_text_chat_completion_fail(
        status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_OUTPUT_NEXT, 0, 0,
        out_failure);
  }
  const iree_host_size_t response_offset = chat->output.cursor;
  const iree_host_size_t omitted_controls =
      chat->policy->has_output_controls ? 0 : 1;
  const iree_string_view_t inputs[] = {
      chat->tool_schemas.data ? chat->tool_schemas : IREE_SV("[]"),
      iree_string_view_substr(response, response_offset, IREE_HOST_SIZE_MAX),
      loom_serve_text_chat_pending_controls(chat)};
  loom_serve_text_chat_completion_tools_t tools = {
      .scratch_allocator = scratch_allocator,
      .policy = chat->policy,
      .request_id = request_id,
      .calls = tool_calls,
      .scratch = scratch,
      .failure = out_failure};
  const int64_t arguments[] = {truncated, (int64_t)response_offset};
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_render(
        chat->policy, chat->policy->parse_tools,
        IREE_ARRAYSIZE(inputs) - omitted_controls, inputs,
        IREE_ARRAYSIZE(arguments) - omitted_controls, arguments, NULL,
        &scratch->parsed, scratch_allocator, NULL, NULL,
        &out_failure->has_explanation);
    if (!iree_status_is_ok(status)) {
      status = loom_serve_text_chat_completion_fail(
          status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_PARSE_TOOLS,
          response_offset, 0, out_failure);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_read_tool_calls(
        iree_string_builder_view(&scratch->parsed), &tools);
    if (!iree_status_is_ok(status) &&
        out_failure->stage == LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_NONE) {
      status = loom_serve_text_chat_completion_fail(
          status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORDS, 0, 0,
          out_failure);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_checkpoint(
        chat, response, iree_string_builder_view(&scratch->rendered),
        chat->host_allocator, &result, &out_failure->has_explanation);
    if (!iree_status_is_ok(status)) {
      status = loom_serve_text_chat_completion_fail(
          status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_COMPLETE_TEXT, 0, 0,
          out_failure);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_media_identity_initialize(
        chat, chat->host_allocator, &result.media);
    if (!iree_status_is_ok(status)) {
      status = loom_serve_text_chat_completion_fail(
          status, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_MEDIA_IDENTITY, 0, 0,
          out_failure);
    }
  }
  if (iree_status_is_ok(status)) {
    iree_allocator_free(chat->host_allocator, (void*)chat->tool_schemas.data);
    chat->tool_schemas = iree_string_view_empty();
    loom_serve_text_chat_completion_deinitialize(inout_completion);
    *inout_completion = result;
  } else {
    loom_serve_text_tool_calls_reset(tool_calls);
    loom_serve_text_chat_completion_deinitialize(&result);
  }
  return status;
}

iree_status_t loom_serve_text_chat_event(
    const loom_serve_text_response_t* response, iree_string_view_t delta,
    iree_string_view_t finish_reason, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "data: "));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_begin(
      response, "chat.completion.chunk", output));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, ",\"choices\":[{\"index\":0,\"delta\":"));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(output, delta));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"finish_reason\":"));
  if (finish_reason.size) {
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_quote(output, finish_reason));
  } else {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "null"));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"logprobs\":null}]"));
  if (iree_any_bit_set(response->flags,
                       LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE)) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"usage\":null"));
  }
  return iree_string_builder_append_cstring(output, "}\n\n");
}

iree_status_t loom_serve_text_chat_usage(
    const loom_serve_text_response_t* response, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "data: "));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_begin(
      response, "chat.completion.chunk", output));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"choices\":[],\"usage\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_usage(response, output));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"timings\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_timings(response, output));
  return iree_string_builder_append_cstring(output, "}\n\n");
}

iree_status_t loom_serve_text_chat_response(
    const loom_serve_text_response_t* response, iree_string_view_t content,
    iree_string_view_t reasoning,
    const loom_serve_text_tool_calls_t* tool_calls,
    iree_string_view_t finish_reason, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(
      loom_serve_text_response_begin(response, "chat.completion", output));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output,
      ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
      "\"content\":"));
  if (tool_calls && tool_calls->count && !content.size) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "null"));
  } else {
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_quote(output, content));
  }
  if (reasoning.size) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"reasoning_content\":"));
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_quote(output, reasoning));
  }
  if (tool_calls && tool_calls->count) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"tool_calls\":"));
    IREE_RETURN_IF_ERROR(
        loom_serve_text_tool_calls_write_json(tool_calls, false, output));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, "},\"finish_reason\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_quote(output, finish_reason));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, ",\"logprobs\":null}],\"usage\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_usage(response, output));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"timings\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_timings(response, output));
  return iree_string_builder_append_cstring(output, "}");
}
