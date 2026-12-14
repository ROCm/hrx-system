// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/transport/http/request.h"

#include <string.h>

#include "iree/io/vec_stream.h"

#define LOOM_SERVE_HTTP_BODY_BLOCK_SIZE (64 * 1024)
#define LOOM_SERVE_HTTP_RECEIVE_SCRATCH_SIZE (16 * 1024)

typedef enum loom_serve_http_request_parser_phase_e {
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_HEADERS = 0,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_SIZE,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_DATA,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_CR,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_LF,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_TRAILERS,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY_COMPLETE,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE,
  LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED,
} loom_serve_http_request_parser_phase_t;

typedef enum loom_serve_http_request_receive_target_e {
  LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_NONE = 0,
  LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_SCRATCH,
  LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_BODY,
} loom_serve_http_request_receive_target_t;

typedef struct loom_serve_http_request_range_t {
  // Byte offset into the retained request storage.
  iree_host_size_t offset;
  // Byte length of the referenced request content.
  iree_host_size_t length;
} loom_serve_http_request_range_t;

typedef struct loom_serve_http_header_record_t {
  // Case-preserving header-name range.
  loom_serve_http_request_range_t name;
  // Header-value range with surrounding optional whitespace removed.
  loom_serve_http_request_range_t value;
} loom_serve_http_header_record_t;

typedef struct loom_serve_http_header_record_list_t {
  // Preallocated header records in wire order.
  loom_serve_http_header_record_t* values;
  // Number of populated records in |values|.
  iree_host_size_t count;
  // Maximum number of records available in |values|.
  iree_host_size_t capacity;
} loom_serve_http_header_record_list_t;

struct loom_serve_http_request_parser_t {
  // Allocator owning the parser and all retained storage.
  iree_allocator_t host_allocator;
  // Hard request storage and structure limits.
  loom_serve_http_request_limits_t limits;
  // Active framing phase or terminal lifecycle state.
  loom_serve_http_request_parser_phase_t phase;
  // Client rejection established at the external request boundary.
  loom_serve_http_request_rejection_t rejection;
  // Initial request headers retained contiguously for public string views.
  iree_string_builder_t header_storage;
  // Mutable segmented sink receiving transfer-decoded body bytes.
  iree_io_stream_t* body_stream;
  // Already-prepared transport receive destination.
  iree_byte_span_t receive_buffer;
  // Kind of storage referenced by |receive_buffer|.
  loom_serve_http_request_receive_target_t receive_target;
  // Complete post-request bytes retained at the start of receive_scratch for a
  // possible protocol transition.
  iree_host_size_t protocol_receive_length;
  // Stable receive storage used outside active body transfer decoding.
  uint8_t receive_scratch[LOOM_SERVE_HTTP_RECEIVE_SCRATCH_SIZE];
  // Reused partial chunk-size or trailer line, including its CRLF.
  iree_string_builder_t framing_line;
  // Request method range established with the request line.
  loom_serve_http_request_range_t method;
  // Origin-form target range established with the request line.
  loom_serve_http_request_range_t target;
  // Parsed header ranges retained for final public header pairs.
  loom_serve_http_header_record_list_t header_records;
  // Total header bytes including the terminal empty line.
  iree_host_size_t header_length;
  // Body bytes remaining in Content-Length framing or the current chunk.
  iree_host_size_t body_remaining;
  // Cumulative chunk framing bytes charged independently of decoded content.
  iree_host_size_t framing_length;
  // Final contiguous public header pairs.
  iree_string_pair_t* header_pairs;
  // Parsed form metadata owning retained slices of the completed body.
  loom_serve_http_multipart_t* multipart;
  // Completed request owning its body and borrowing the headers above.
  loom_serve_http_request_t request;
};

static iree_string_view_t loom_serve_http_request_storage_view(
    const loom_serve_http_request_parser_t* parser) {
  return iree_string_builder_view(&parser->header_storage);
}

static iree_string_view_t loom_serve_http_request_range_view(
    const loom_serve_http_request_parser_t* parser,
    loom_serve_http_request_range_t range) {
  const iree_string_view_t storage =
      loom_serve_http_request_storage_view(parser);
  return iree_make_string_view(
      storage.data ? storage.data + range.offset : NULL, range.length);
}

static iree_status_t loom_serve_http_request_reject(
    loom_serve_http_request_parser_t* parser,
    loom_serve_http_request_rejection_t rejection, iree_status_t status) {
  parser->rejection = rejection;
  return status;
}

static bool loom_serve_http_is_token_character(uint8_t value) {
  if ((value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
      (value >= '0' && value <= '9')) {
    return true;
  }
  switch (value) {
    case '!':
    case '#':
    case '$':
    case '%':
    case '&':
    case '\'':
    case '*':
    case '+':
    case '-':
    case '.':
    case '^':
    case '_':
    case '`':
    case '|':
    case '~':
      return true;
    default:
      return false;
  }
}

bool loom_serve_http_token_valid(iree_string_view_t value) {
  if (!value.size || !value.data) {
    return false;
  }
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    if (!loom_serve_http_is_token_character((uint8_t)value.data[i])) {
      return false;
    }
  }
  return true;
}

bool loom_serve_http_field_value_valid(iree_string_view_t value) {
  if (value.size && !value.data) {
    return false;
  }
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    const uint8_t byte = (uint8_t)value.data[i];
    if (byte != '\t' && (byte < 0x20 || byte > 0x7E)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_serve_http_validate_token(iree_string_view_t value,
                                                    const char* field_name) {
  if (!loom_serve_http_token_valid(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP %s is empty or contains an invalid byte",
                            field_name);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_validate_target(
    iree_string_view_t target) {
  if (iree_string_view_is_empty(target) || target.data[0] != '/') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP request target must use origin form");
  }
  for (iree_host_size_t i = 0; i < target.size; ++i) {
    const uint8_t value = (uint8_t)target.data[i];
    if (value < 0x21 || value > 0x7E || value == '#') {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP request target contains an invalid byte");
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_validate_header_value(
    iree_string_view_t value) {
  if (!loom_serve_http_field_value_valid(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP header value contains an invalid byte");
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_parse_content_length(
    iree_string_view_t value, iree_host_size_t* out_length) {
  if (iree_string_view_is_empty(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP Content-Length is empty");
  }
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    const uint8_t byte = (uint8_t)value.data[i];
    if (byte < '0' || byte > '9') {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP Content-Length is not decimal");
    }
    iree_host_size_t scaled_length = 0;
    if (!iree_host_size_checked_mul(length, 10, &scaled_length) ||
        !iree_host_size_checked_add(scaled_length, byte - '0', &length)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP Content-Length overflows host storage");
    }
  }
  *out_length = length;
  return iree_ok_status();
}

static bool loom_serve_http_header_name_equal(
    const loom_serve_http_request_parser_t* parser,
    const loom_serve_http_header_record_t* record, iree_string_view_t name) {
  return iree_string_view_equal_case(
      loom_serve_http_request_range_view(parser, record->name), name);
}

static iree_status_t loom_serve_http_parse_request_line(
    loom_serve_http_request_parser_t* parser, iree_string_view_t line) {
  const iree_host_size_t method_end = iree_string_view_find_char(line, ' ', 0);
  if (method_end == IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP request line has no target");
  }
  const iree_host_size_t target_end =
      iree_string_view_find_char(line, ' ', method_end + 1);
  if (target_end == IREE_STRING_VIEW_NPOS ||
      iree_string_view_find_char(line, ' ', target_end + 1) !=
          IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP request line has invalid spacing");
  }
  const iree_string_view_t method =
      iree_make_string_view(line.data, method_end);
  const iree_string_view_t target = iree_make_string_view(
      line.data + method_end + 1, target_end - method_end - 1);
  const iree_string_view_t version = iree_make_string_view(
      line.data + target_end + 1, line.size - target_end - 1);
  IREE_RETURN_IF_ERROR(loom_serve_http_validate_token(method, "method"));
  IREE_RETURN_IF_ERROR(loom_serve_http_validate_target(target));
  if (!iree_string_view_equal(version, IREE_SV("HTTP/1.1"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP version must be HTTP/1.1");
  }
  const iree_string_view_t storage =
      loom_serve_http_request_storage_view(parser);
  parser->method = (loom_serve_http_request_range_t){
      .offset = (iree_host_size_t)(method.data - storage.data),
      .length = method.size,
  };
  parser->target = (loom_serve_http_request_range_t){
      .offset = (iree_host_size_t)(target.data - storage.data),
      .length = target.size,
  };
  return iree_ok_status();
}

static iree_status_t loom_serve_http_append_header_record(
    loom_serve_http_request_parser_t* parser, iree_string_view_t name,
    iree_string_view_t value) {
  loom_serve_http_header_record_list_t* records = &parser->header_records;
  if (records->count == records->capacity) {
    return loom_serve_http_request_reject(
        parser, LOOM_SERVE_HTTP_REQUEST_REJECTION_HEADERS_TOO_LARGE,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "HTTP request header capacity exhausted"));
  }
  for (iree_host_size_t i = 0; i < records->count; ++i) {
    if (loom_serve_http_header_name_equal(parser, &records->values[i], name)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP request header is duplicated");
    }
  }
  const iree_string_view_t storage =
      loom_serve_http_request_storage_view(parser);
  records->values[records->count++] = (loom_serve_http_header_record_t){
      .name =
          {
              .offset = (iree_host_size_t)(name.data - storage.data),
              .length = name.size,
          },
      .value =
          {
              .offset = (iree_host_size_t)(value.data - storage.data),
              .length = value.size,
          },
  };
  return iree_ok_status();
}

static iree_status_t loom_serve_http_parse_field_line(
    iree_string_view_t line, iree_string_pair_t* out_field) {
  const iree_host_size_t colon = iree_string_view_find_char(line, ':', 0);
  if (colon == IREE_STRING_VIEW_NPOS || colon == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP field line has no valid name");
  }
  const iree_string_view_t name = iree_make_string_view(line.data, colon);
  IREE_RETURN_IF_ERROR(loom_serve_http_validate_token(name, "field name"));
  iree_host_size_t value_start = colon + 1;
  while (value_start < line.size &&
         (line.data[value_start] == ' ' || line.data[value_start] == '\t')) {
    ++value_start;
  }
  iree_host_size_t value_end = line.size;
  while (value_end > value_start && (line.data[value_end - 1] == ' ' ||
                                     line.data[value_end - 1] == '\t')) {
    --value_end;
  }
  const iree_string_view_t value =
      iree_make_string_view(line.data + value_start, value_end - value_start);
  IREE_RETURN_IF_ERROR(loom_serve_http_validate_header_value(value));
  *out_field = (iree_string_pair_t){.key = name, .value = value};
  return iree_ok_status();
}

static iree_status_t loom_serve_http_parse_headers(
    loom_serve_http_request_parser_t* parser, bool* out_expect_continue) {
  const iree_string_view_t storage =
      loom_serve_http_request_storage_view(parser);
  const iree_host_size_t request_line_end =
      iree_string_view_find(storage, IREE_SV("\r\n"), 0);
  if (request_line_end == IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP request line is incomplete");
  }
  IREE_RETURN_IF_ERROR(loom_serve_http_parse_request_line(
      parser, iree_make_string_view(storage.data, request_line_end)));

  bool has_host = false;
  bool has_content_length = false;
  bool is_chunked = false;
  bool expect_continue = false;
  iree_host_size_t content_length = 0;
  iree_host_size_t cursor = request_line_end + 2;
  while (cursor < parser->header_length) {
    const iree_host_size_t line_end =
        iree_string_view_find(storage, IREE_SV("\r\n"), cursor);
    if (line_end == IREE_STRING_VIEW_NPOS ||
        line_end + 2 > parser->header_length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP header line is incomplete");
    }
    if (line_end == cursor) {
      cursor += 2;
      break;
    }
    const iree_string_view_t line =
        iree_make_string_view(storage.data + cursor, line_end - cursor);
    iree_string_pair_t field;
    IREE_RETURN_IF_ERROR(loom_serve_http_parse_field_line(line, &field));
    const iree_string_view_t name = field.key;
    const iree_string_view_t value = field.value;
    IREE_RETURN_IF_ERROR(
        loom_serve_http_append_header_record(parser, name, value));

    if (iree_string_view_equal_case(name, IREE_SV("Host"))) {
      if (iree_string_view_is_empty(value)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "HTTP Host is empty");
      }
      has_host = true;
    } else if (iree_string_view_equal_case(name, IREE_SV("Content-Length"))) {
      has_content_length = true;
      IREE_RETURN_IF_ERROR(
          loom_serve_http_parse_content_length(value, &content_length));
    } else if (iree_string_view_equal_case(name,
                                           IREE_SV("Transfer-Encoding"))) {
      if (!iree_string_view_equal_case(value, IREE_SV("chunked"))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "HTTP Transfer-Encoding must be chunked");
      }
      is_chunked = true;
    } else if (iree_string_view_equal_case(name, IREE_SV("Expect"))) {
      if (!iree_string_view_equal_case(value, IREE_SV("100-continue"))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unsupported HTTP expectation");
      }
      expect_continue = true;
    } else if (iree_string_view_equal_case(name, IREE_SV("Content-Encoding")) &&
               !iree_string_view_equal_case(value, IREE_SV("identity"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP Content-Encoding is unsupported");
    }
    cursor = line_end + 2;
  }
  if (cursor != parser->header_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP headers have invalid line endings");
  }
  if (!has_host) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP Host is required");
  }
  if (has_content_length && is_chunked) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "HTTP Content-Length and Transfer-Encoding conflict");
  }
  if (content_length > parser->limits.body_byte_capacity) {
    return loom_serve_http_request_reject(
        parser, LOOM_SERVE_HTTP_REQUEST_REJECTION_BODY_TOO_LARGE,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "HTTP request body capacity exhausted"));
  }
  parser->body_remaining = content_length;
  *out_expect_continue = expect_continue && (is_chunked || content_length != 0);
  parser->phase = is_chunked ? LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_SIZE
                             : LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY;
  return iree_ok_status();
}

static iree_status_t loom_serve_http_complete_request(
    loom_serve_http_request_parser_t* parser) {
  const iree_host_size_t header_count = parser->header_records.count;
  iree_status_t status = iree_allocator_malloc_array(
      parser->host_allocator, header_count, sizeof(*parser->header_pairs),
      (void**)&parser->header_pairs);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  for (iree_host_size_t i = 0; i < header_count; ++i) {
    parser->header_pairs[i] = (iree_string_pair_t){
        .key = loom_serve_http_request_range_view(
            parser, parser->header_records.values[i].name),
        .value = loom_serve_http_request_range_view(
            parser, parser->header_records.values[i].value),
    };
  }
  parser->request = (loom_serve_http_request_t){
      .method = loom_serve_http_request_range_view(parser, parser->method),
      .target = loom_serve_http_request_range_view(parser, parser->target),
      .headers =
          {
              .count = header_count,
              .pairs = parser->header_pairs,
          },
  };
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_move_contents(parser->body_stream,
                                                        &parser->request.body));
  iree_string_view_split(parser->request.target, '?', &parser->request.path,
                         NULL);
  iree_string_view_t content_type;
  if (loom_serve_http_request_lookup_header(
          &parser->request, IREE_SV("Content-Type"), &content_type)) {
    iree_string_view_split(content_type, ';', &parser->request.media_type,
                           NULL);
    parser->request.media_type =
        iree_string_view_trim(parser->request.media_type);
    status = loom_serve_http_multipart_parse(
        content_type, parser->request.body,
        parser->limits.multipart_header_byte_capacity,
        parser->limits.multipart_part_capacity, parser->host_allocator,
        &parser->multipart);
  }
  if (iree_status_is_ok(status) && !parser->multipart) {
    iree_const_byte_span_t body_span;
    if (!iree_byte_sequence_try_get_contiguous_span(parser->request.body,
                                                    &body_span)) {
      iree_byte_span_t clone = iree_byte_span_empty();
      status = iree_byte_sequence_clone(parser->request.body,
                                        parser->host_allocator, &clone);
      iree_byte_sequence_t* contiguous_sequence = NULL;
      if (iree_status_is_ok(status)) {
        status = iree_byte_sequence_create_from_span_move(
            &clone, parser->host_allocator, &contiguous_sequence);
      }
      iree_allocator_free(parser->host_allocator, clone.data);
      if (iree_status_is_ok(status)) {
        iree_byte_sequence_release(parser->request.body);
        parser->request.body = contiguous_sequence;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    parser->request.multipart = parser->multipart;
    parser->phase = LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE;
  }
  return status;
}

static iree_status_t loom_serve_http_append_body_bytes(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t chunk) {
  if (chunk.data_length > parser->body_remaining) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "HTTP request contains trailing or pipelined bytes");
  }
  if (chunk.data_length != 0) {
    IREE_RETURN_IF_ERROR(iree_io_stream_write(parser->body_stream,
                                              chunk.data_length, chunk.data));
  }
  parser->body_remaining -= chunk.data_length;
  if (parser->body_remaining == 0) {
    return loom_serve_http_complete_request(parser);
  }
  return iree_ok_status();
}

static void loom_serve_http_skip_whitespace(iree_string_view_t value,
                                            iree_host_size_t* cursor) {
  while (*cursor < value.size &&
         (value.data[*cursor] == ' ' || value.data[*cursor] == '\t')) {
    ++*cursor;
  }
}

// RFC 9112 section 7.1.1 requires ignoring unrecognized extensions. Parse their
// complete grammar so quoted semicolons/escapes cannot alter chunk framing.
static bool loom_serve_http_validate_chunk_extensions(iree_string_view_t line,
                                                      iree_host_size_t cursor) {
  while (cursor < line.size) {
    loom_serve_http_skip_whitespace(line, &cursor);
    if (cursor == line.size || line.data[cursor++] != ';') {
      return false;
    }
    loom_serve_http_skip_whitespace(line, &cursor);
    const iree_host_size_t name_start = cursor;
    while (cursor < line.size &&
           loom_serve_http_is_token_character((uint8_t)line.data[cursor])) {
      ++cursor;
    }
    if (cursor == name_start) {
      return false;
    }
    const iree_host_size_t name_end = cursor;
    loom_serve_http_skip_whitespace(line, &cursor);
    if (cursor == line.size || line.data[cursor] != '=') {
      cursor = name_end;
      continue;
    }
    ++cursor;
    loom_serve_http_skip_whitespace(line, &cursor);
    if (cursor == line.size) {
      return false;
    }
    if (line.data[cursor] == '"') {
      ++cursor;
      while (cursor < line.size && line.data[cursor] != '"') {
        uint8_t byte = (uint8_t)line.data[cursor++];
        if (byte == '\\') {
          if (cursor == line.size) {
            return false;
          }
          byte = (uint8_t)line.data[cursor++];
        }
        if ((byte < 0x20 && byte != '\t') || byte == 0x7F) {
          return false;
        }
      }
      if (cursor == line.size) {
        return false;
      }
      ++cursor;
    } else {
      const iree_host_size_t value_start = cursor;
      while (cursor < line.size &&
             loom_serve_http_is_token_character((uint8_t)line.data[cursor])) {
        ++cursor;
      }
      if (cursor == value_start) {
        return false;
      }
    }
  }
  return true;
}

static iree_status_t loom_serve_http_parse_chunk_size(
    loom_serve_http_request_parser_t* parser, iree_string_view_t line,
    iree_host_size_t pending_body_length) {
  iree_host_size_t cursor = 0;
  iree_host_size_t length = 0;
  while (cursor < line.size) {
    const uint8_t byte = (uint8_t)line.data[cursor];
    uint8_t digit = 0;
    if (byte >= '0' && byte <= '9') {
      digit = byte - '0';
    } else if (byte >= 'a' && byte <= 'f') {
      digit = byte - 'a' + 10;
    } else if (byte >= 'A' && byte <= 'F') {
      digit = byte - 'A' + 10;
    } else {
      break;
    }
    iree_host_size_t scaled_length = 0;
    if (!iree_host_size_checked_mul(length, 16, &scaled_length) ||
        !iree_host_size_checked_add(scaled_length, digit, &length)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP chunk size overflows host storage");
    }
    ++cursor;
  }
  if (cursor == 0 || !loom_serve_http_validate_chunk_extensions(line, cursor)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP chunk size or extensions are invalid");
  }
  const iree_host_size_t body_length =
      (iree_host_size_t)iree_io_stream_length(parser->body_stream);
  if (pending_body_length > parser->limits.body_byte_capacity - body_length ||
      length > parser->limits.body_byte_capacity - body_length -
                   pending_body_length) {
    return loom_serve_http_request_reject(
        parser, LOOM_SERVE_HTTP_REQUEST_REJECTION_BODY_TOO_LARGE,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "HTTP request body capacity exhausted"));
  }
  parser->body_remaining = length;
  parser->phase = length ? LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_DATA
                         : LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_TRAILERS;
  return iree_ok_status();
}

// Consumes at most one framing line. The caller advances even for a partial
// line; cumulative framing bytes bound storage and work across all chunks.
static iree_status_t loom_serve_http_append_framing_line(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t bytes,
    iree_host_size_t pending_body_length, iree_host_size_t* out_consumed) {
  const iree_host_size_t available =
      parser->limits.header_byte_capacity - parser->framing_length;
  const iree_host_size_t scan_length = iree_min(bytes.data_length, available);
  const uint8_t* newline = memchr(bytes.data, '\n', scan_length);
  const iree_host_size_t length =
      newline ? (iree_host_size_t)(newline - bytes.data) + 1
              : bytes.data_length;
  if (!newline && length >= available) {
    return loom_serve_http_request_reject(
        parser, LOOM_SERVE_HTTP_REQUEST_REJECTION_CONTENT_TOO_LARGE,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "HTTP chunk framing capacity exhausted"));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
      &parser->framing_line,
      iree_make_string_view((const char*)bytes.data, length)));
  parser->framing_length += length;
  *out_consumed = length;
  if (!newline) {
    return iree_ok_status();
  }
  iree_string_view_t line = iree_string_builder_view(&parser->framing_line);
  if (line.size < 2 || line.data[line.size - 2] != '\r') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP chunk framing requires CRLF");
  }
  line.size -= 2;
  iree_status_t status = iree_ok_status();
  if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_SIZE) {
    status =
        loom_serve_http_parse_chunk_size(parser, line, pending_body_length);
  } else if (iree_string_view_is_empty(line)) {
    parser->phase = LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY_COMPLETE;
  } else {
    // RFC 9112 section 7.1.2 permits discarding trailers. They cannot supply
    // authentication, routing, framing or other initial-header semantics.
    iree_string_pair_t ignored;
    status = loom_serve_http_parse_field_line(line, &ignored);
  }
  iree_string_builder_reset(&parser->framing_line);
  return status;
}

// Decodes chunked transfer framing from |bytes|. When |direct_output| is
// non-NULL, payload bytes are compacted into its prefix instead of copied to
// the body stream. The caller then publishes |out_direct_length| bytes with
// one vec-stream commit.
static iree_status_t loom_serve_http_decode_chunked_bytes(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t bytes,
    uint8_t* direct_output, iree_host_size_t* out_direct_length) {
  iree_host_size_t cursor = 0;
  iree_host_size_t direct_length = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && cursor < bytes.data_length) {
    switch (parser->phase) {
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_SIZE:
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_TRAILERS: {
        iree_host_size_t consumed = 0;
        status = loom_serve_http_append_framing_line(
            parser,
            iree_make_const_byte_span(bytes.data + cursor,
                                      bytes.data_length - cursor),
            direct_length, &consumed);
        cursor += consumed;
        break;
      }
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_DATA: {
        const iree_host_size_t length =
            iree_min(parser->body_remaining, bytes.data_length - cursor);
        if (direct_output) {
          if (length != 0 &&
              direct_output + direct_length != bytes.data + cursor) {
            memmove(direct_output + direct_length, bytes.data + cursor, length);
          }
          direct_length += length;
        } else {
          status = iree_io_stream_write(parser->body_stream, length,
                                        bytes.data + cursor);
        }
        parser->body_remaining -= length;
        cursor += length;
        if (parser->body_remaining == 0) {
          parser->phase = LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_CR;
        }
        break;
      }
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_CR:
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_LF: {
        const bool is_carriage_return =
            parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_CR;
        if (parser->framing_length == parser->limits.header_byte_capacity) {
          status = loom_serve_http_request_reject(
              parser, LOOM_SERVE_HTTP_REQUEST_REJECTION_CONTENT_TOO_LARGE,
              iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                               "HTTP chunk framing capacity exhausted"));
        } else if (bytes.data[cursor++] != (is_carriage_return ? '\r' : '\n')) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "HTTP chunk data requires CRLF");
        } else {
          ++parser->framing_length;
          parser->phase = is_carriage_return
                              ? LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_LF
                              : LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_SIZE;
        }
        break;
      }
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE:
      case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY_COMPLETE:
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "HTTP request contains trailing or pipelined bytes");
        break;
      default:
        IREE_CHECK_UNREACHABLE("chunk decoder requires active chunk framing");
    }
  }
  *out_direct_length = direct_length;
  return status;
}

static iree_status_t loom_serve_http_append_chunked_bytes(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t bytes) {
  iree_host_size_t ignored_direct_length = 0;
  iree_status_t status = loom_serve_http_decode_chunked_bytes(
      parser, bytes, /*direct_output=*/NULL, &ignored_direct_length);
  if (iree_status_is_ok(status) &&
      parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY_COMPLETE) {
    status = loom_serve_http_complete_request(parser);
  }
  return status;
}

static void loom_serve_http_request_parser_record_failure(
    loom_serve_http_request_parser_t* parser, iree_status_code_t status_code) {
  if (parser->rejection == LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE) {
    switch (status_code) {
      case IREE_STATUS_INVALID_ARGUMENT:
      case IREE_STATUS_DATA_LOSS:
        parser->rejection = LOOM_SERVE_HTTP_REQUEST_REJECTION_BAD_REQUEST;
        break;
      case IREE_STATUS_OUT_OF_RANGE:
        parser->rejection = LOOM_SERVE_HTTP_REQUEST_REJECTION_CONTENT_TOO_LARGE;
        break;
      default:
        break;
    }
  }
  parser->phase = LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED;
}

static void loom_serve_http_request_parser_prepare_scratch(
    loom_serve_http_request_parser_t* parser) {
  parser->receive_buffer = iree_make_byte_span(
      parser->receive_scratch + parser->protocol_receive_length,
      IREE_ARRAYSIZE(parser->receive_scratch) -
          parser->protocol_receive_length);
  parser->receive_target = LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_SCRATCH;
}

static iree_status_t loom_serve_http_request_parser_cancel_receive(
    loom_serve_http_request_parser_t* parser) {
  const loom_serve_http_request_receive_target_t target =
      parser->receive_target;
  parser->receive_buffer = iree_byte_span_empty();
  parser->receive_target = LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_NONE;
  return target == LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_BODY
             ? iree_io_vec_stream_commit_write(parser->body_stream, 0)
             : iree_ok_status();
}

void loom_serve_http_request_parser_free(
    loom_serve_http_request_parser_t* parser) {
  if (!parser) {
    return;
  }
  iree_allocator_t host_allocator = parser->host_allocator;
  loom_serve_http_multipart_free(parser->multipart);
  iree_byte_sequence_release(parser->request.body);
  iree_io_stream_release(parser->body_stream);
  iree_allocator_free(host_allocator, parser->header_pairs);
  iree_allocator_free(host_allocator, parser->header_records.values);
  iree_string_builder_deinitialize(&parser->framing_line);
  iree_string_builder_deinitialize(&parser->header_storage);
  iree_allocator_free(host_allocator, parser);
}

iree_status_t loom_serve_http_request_parser_allocate(
    loom_serve_http_request_limits_t limits, iree_allocator_t host_allocator,
    loom_serve_http_request_parser_t** out_parser) {
  if (!out_parser) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_parser is required");
  }
  *out_parser = NULL;
  if (limits.header_byte_capacity == 0 || limits.header_capacity == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "HTTP header byte and record capacities must be nonzero");
  }

  loom_serve_http_request_parser_t* parser = NULL;
  iree_status_t status =
      iree_allocator_malloc(host_allocator, sizeof(*parser), (void**)&parser);
  if (iree_status_is_ok(status)) {
    memset(parser, 0, sizeof(*parser));
    parser->host_allocator = host_allocator;
    parser->limits = limits;
    parser->phase = LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_HEADERS;
    iree_string_builder_initialize(host_allocator, &parser->header_storage);
    iree_string_builder_initialize(host_allocator, &parser->framing_line);
  }
  if (iree_status_is_ok(status)) {
    status = iree_io_vec_stream_create(IREE_IO_STREAM_MODE_WRITABLE,
                                       LOOM_SERVE_HTTP_BODY_BLOCK_SIZE,
                                       host_allocator, &parser->body_stream);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc_array(host_allocator, limits.header_capacity,
                                    sizeof(*parser->header_records.values),
                                    (void**)&parser->header_records.values);
  }
  if (iree_status_is_ok(status)) {
    parser->header_records.capacity = limits.header_capacity;
    *out_parser = parser;
  } else {
    loom_serve_http_request_parser_free(parser);
  }
  return status;
}

iree_status_t loom_serve_http_request_parser_prepare_receive(
    loom_serve_http_request_parser_t* parser) {
  if (!parser) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP request parser is required");
  }
  if (parser->receive_target != LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_NONE) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP receive buffer is already prepared");
  }
  switch (parser->phase) {
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_HEADERS:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED:
      loom_serve_http_request_parser_prepare_scratch(parser);
      return iree_ok_status();
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_SIZE:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_DATA:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_CR:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_CHUNK_LF:
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_TRAILERS: {
      IREE_RETURN_IF_ERROR(iree_io_vec_stream_begin_write(
          parser->body_stream, &parser->receive_buffer));
      parser->receive_target = LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_BODY;
      return iree_ok_status();
    }
    case LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY_COMPLETE:
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "HTTP body completion must retire its receive buffer");
    default:
      IREE_CHECK_UNREACHABLE("unknown HTTP request parser phase");
  }
}

iree_byte_span_t loom_serve_http_request_parser_receive_buffer(
    loom_serve_http_request_parser_t* parser) {
  IREE_ASSERT_ARGUMENT(parser);
  IREE_ASSERT(parser->receive_target !=
              LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_NONE);
  IREE_ASSERT(!iree_byte_span_is_empty(parser->receive_buffer));
  return parser->receive_buffer;
}

iree_status_t loom_serve_http_request_parser_retain_protocol_receive(
    loom_serve_http_request_parser_t* parser, iree_host_size_t length) {
  IREE_ASSERT_ARGUMENT(parser);
  IREE_ASSERT(parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE);
  IREE_ASSERT(parser->receive_target ==
              LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_SCRATCH);
  if (length >= parser->receive_buffer.data_length) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "post-request protocol bytes exceed retained HTTP receive scratch");
  }
  parser->protocol_receive_length += length;
  parser->receive_buffer =
      iree_make_byte_span(parser->receive_buffer.data + length,
                          parser->receive_buffer.data_length - length);
  return iree_ok_status();
}

iree_status_t loom_serve_http_request_parser_append_protocol_receive(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t bytes) {
  IREE_ASSERT_ARGUMENT(parser);
  IREE_ASSERT(parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE);
  if (bytes.data_length > IREE_ARRAYSIZE(parser->receive_scratch) -
                              parser->protocol_receive_length) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "post-request protocol bytes exceed retained HTTP receive scratch");
  }
  memmove(parser->receive_scratch + parser->protocol_receive_length, bytes.data,
          bytes.data_length);
  parser->protocol_receive_length += bytes.data_length;
  return iree_ok_status();
}

iree_const_byte_span_t loom_serve_http_request_parser_take_protocol_receive(
    loom_serve_http_request_parser_t* parser) {
  IREE_ASSERT_ARGUMENT(parser);
  IREE_ASSERT(parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE);
  const iree_const_byte_span_t bytes = iree_make_const_byte_span(
      parser->receive_scratch, parser->protocol_receive_length);
  parser->protocol_receive_length = 0;
  if (parser->receive_target ==
      LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_SCRATCH) {
    parser->receive_buffer = iree_make_byte_span(
        parser->receive_scratch, IREE_ARRAYSIZE(parser->receive_scratch));
  }
  return bytes;
}

bool loom_serve_http_request_may_upgrade(
    const loom_serve_http_request_t* request) {
  iree_string_view_t upgrade;
  iree_string_view_t connection;
  if (!loom_serve_http_request_lookup_header(request, IREE_SV("Upgrade"),
                                             &upgrade) ||
      iree_string_view_is_empty(upgrade) ||
      !loom_serve_http_request_lookup_header(request, IREE_SV("Connection"),
                                             &connection)) {
    return false;
  }
  while (!iree_string_view_is_empty(connection)) {
    iree_string_view_t token;
    iree_string_view_split(connection, ',', &token, &connection);
    if (iree_string_view_equal_case(iree_string_view_trim(token),
                                    IREE_SV("upgrade"))) {
      return true;
    }
  }
  return false;
}

iree_status_t loom_serve_http_request_parser_feed(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t chunk,
    const loom_serve_http_request_t** out_request, bool* out_send_continue) {
  if (out_send_continue) {
    *out_send_continue = false;
  }
  if (!parser || !out_request || (chunk.data_length != 0 && !chunk.data)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "active HTTP parser, valid bytes, and out_request are required");
  }
  *out_request = NULL;
  if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE ||
      parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP request parser is not active");
  }

  iree_host_size_t consumed_length = 0;
  bool expect_continue = false;
  iree_status_t status = iree_ok_status();
  if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_HEADERS) {
    const iree_host_size_t old_length =
        iree_string_builder_size(&parser->header_storage);
    const iree_host_size_t available_length =
        parser->limits.header_byte_capacity - old_length;
    const iree_host_size_t append_length =
        iree_min(chunk.data_length, available_length);
    if (append_length != 0) {
      status = iree_string_builder_append_string(
          &parser->header_storage,
          iree_make_string_view((const char*)chunk.data, append_length));
    }
    consumed_length = append_length;
    if (iree_status_is_ok(status)) {
      const iree_string_view_t storage =
          loom_serve_http_request_storage_view(parser);
      const iree_host_size_t scan_offset = old_length > 3 ? old_length - 3 : 0;
      const iree_host_size_t delimiter =
          iree_string_view_find(storage, IREE_SV("\r\n\r\n"), scan_offset);
      if (delimiter != IREE_STRING_VIEW_NPOS) {
        parser->header_length = delimiter + 4;
        status = loom_serve_http_parse_headers(parser, &expect_continue);
        // Replay lookahead from the caller's bytes through the selected body
        // decoder; retained header storage contains only headers.
        consumed_length = parser->header_length - old_length;
        iree_string_builder_reset(&parser->header_storage);
        iree_string_builder_commit_append(&parser->header_storage,
                                          parser->header_length);
      } else if (storage.size == parser->limits.header_byte_capacity) {
        status = loom_serve_http_request_reject(
            parser, LOOM_SERVE_HTTP_REQUEST_REJECTION_HEADERS_TOO_LARGE,
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                             "HTTP request header capacity exhausted"));
      }
    }
  }
  if (iree_status_is_ok(status) &&
      parser->phase != LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_HEADERS) {
    const iree_const_byte_span_t body_bytes = iree_make_const_byte_span(
        chunk.data ? chunk.data + consumed_length : NULL,
        chunk.data_length - consumed_length);
    if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY &&
        parser->body_remaining == 0) {
      status = loom_serve_http_complete_request(parser);
      if (iree_status_is_ok(status) && body_bytes.data_length) {
        status = loom_serve_http_request_may_upgrade(&parser->request)
                     ? loom_serve_http_request_parser_append_protocol_receive(
                           parser, body_bytes)
                     : iree_make_status(
                           IREE_STATUS_INVALID_ARGUMENT,
                           "HTTP request contains trailing or pipelined bytes");
      }
    } else if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE &&
               loom_serve_http_request_may_upgrade(&parser->request)) {
      // A body-free upgrade request and its first protocol packet commonly
      // share one native receive. Preserve that suffix until the application
      // either installs a protocol receiver or closes its one-request HTTP
      // connection. This server never interprets it as a pipelined request.
      status = loom_serve_http_request_parser_append_protocol_receive(
          parser, body_bytes);
    } else if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY) {
      status = loom_serve_http_append_body_bytes(parser, body_bytes);
    } else {
      status = loom_serve_http_append_chunked_bytes(parser, body_bytes);
    }
  }
  if (iree_status_is_ok(status) &&
      parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE) {
    *out_request = &parser->request;
  } else if (!iree_status_is_ok(status)) {
    loom_serve_http_request_parser_record_failure(parser,
                                                  iree_status_code(status));
  } else if (out_send_continue) {
    *out_send_continue =
        expect_continue && consumed_length == chunk.data_length;
  }
  return status;
}

iree_status_t loom_serve_http_request_parser_consume_receive(
    loom_serve_http_request_parser_t* parser, iree_host_size_t length,
    const loom_serve_http_request_t** out_request, bool* out_send_continue) {
  if (out_send_continue) {
    *out_send_continue = false;
  }
  if (!parser || !out_request ||
      parser->receive_target == LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_NONE ||
      length > parser->receive_buffer.data_length) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "prepared HTTP receive buffer, valid length, and out_request are "
        "required");
  }
  *out_request = NULL;

  const loom_serve_http_request_receive_target_t target =
      parser->receive_target;
  const iree_byte_span_t receive_buffer = parser->receive_buffer;
  parser->receive_buffer = iree_byte_span_empty();
  parser->receive_target = LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_NONE;

  iree_status_t status = iree_ok_status();
  if (target == LOOM_SERVE_HTTP_REQUEST_RECEIVE_TARGET_SCRATCH) {
    status = loom_serve_http_request_parser_feed(
        parser, iree_make_const_byte_span(receive_buffer.data, length),
        out_request, out_send_continue);
  } else if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY) {
    if (length > parser->body_remaining) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "HTTP request contains trailing or pipelined bytes");
      status = iree_status_join(
          status, iree_io_vec_stream_commit_write(parser->body_stream, 0));
    } else {
      status = iree_io_vec_stream_commit_write(parser->body_stream, length);
      if (iree_status_is_ok(status)) {
        parser->body_remaining -= length;
        if (parser->body_remaining == 0) {
          status = loom_serve_http_complete_request(parser);
        }
      }
    }
  } else {
    iree_host_size_t decoded_length = 0;
    status = loom_serve_http_decode_chunked_bytes(
        parser, iree_make_const_byte_span(receive_buffer.data, length),
        receive_buffer.data, &decoded_length);
    if (iree_status_is_ok(status)) {
      status =
          iree_io_vec_stream_commit_write(parser->body_stream, decoded_length);
      if (iree_status_is_ok(status) &&
          parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_BODY_COMPLETE) {
        status = loom_serve_http_complete_request(parser);
      }
    } else {
      status = iree_status_join(
          status, iree_io_vec_stream_commit_write(parser->body_stream, 0));
    }
  }

  if (!iree_status_is_ok(status) &&
      parser->phase != LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED &&
      parser->phase != LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE) {
    loom_serve_http_request_parser_record_failure(parser,
                                                  iree_status_code(status));
  }
  if (!iree_status_is_ok(status)) {
    // A rejection response or upgraded protocol may keep receiving after this
    // callback returns. Terminal scratch is allocation-free and remains valid
    // through carrier deactivation.
    loom_serve_http_request_parser_prepare_scratch(parser);
    return status;
  }

  if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE) {
    *out_request = &parser->request;
  }

  status = loom_serve_http_request_parser_prepare_receive(parser);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_request_parser_record_failure(parser,
                                                  iree_status_code(status));
    loom_serve_http_request_parser_prepare_scratch(parser);
  }
  return status;
}

iree_status_t loom_serve_http_request_parser_finalize(
    loom_serve_http_request_parser_t* parser,
    const loom_serve_http_request_t** out_request) {
  if (!parser || !out_request) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP parser and out_request are required");
  }
  *out_request = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_http_request_parser_cancel_receive(parser));
  if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_COMPLETE) {
    *out_request = &parser->request;
    return iree_ok_status();
  }
  if (parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP request parser has failed");
  }
  const bool missing_headers =
      parser->phase == LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_HEADERS;
  parser->phase = LOOM_SERVE_HTTP_REQUEST_PARSER_PHASE_FAILED;
  parser->rejection = LOOM_SERVE_HTTP_REQUEST_REJECTION_BAD_REQUEST;
  return iree_make_status(IREE_STATUS_DATA_LOSS,
                          missing_headers
                              ? "HTTP connection ended inside the headers"
                              : "HTTP connection ended inside the body");
}

iree_byte_sequence_t* loom_serve_http_request_parser_take_body(
    loom_serve_http_request_parser_t* parser) {
  iree_byte_sequence_t* body = parser->request.body;
  parser->request.body = NULL;
  return body;
}

loom_serve_http_request_rejection_t loom_serve_http_request_parser_rejection(
    const loom_serve_http_request_parser_t* parser) {
  return parser ? parser->rejection : LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE;
}

bool loom_serve_http_request_lookup_header(
    const loom_serve_http_request_t* request, iree_string_view_t name,
    iree_string_view_t* out_value) {
  if (out_value) {
    *out_value = iree_string_view_empty();
  }
  if (!request || !out_value || (name.size != 0 && !name.data)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < request->headers.count; ++i) {
    if (iree_string_view_equal_case(request->headers.pairs[i].key, name)) {
      *out_value = request->headers.pairs[i].value;
      return true;
    }
  }
  return false;
}

iree_string_view_t loom_serve_http_request_media_type(
    const loom_serve_http_request_t* request) {
  return request ? request->media_type : iree_string_view_empty();
}

uint64_t loom_serve_http_request_body_length(
    const loom_serve_http_request_t* request) {
  return request && request->body ? iree_byte_sequence_length(request->body)
                                  : 0;
}

iree_string_view_t loom_serve_http_request_body_text(
    const loom_serve_http_request_t* request) {
  if (!request || !request->body) {
    return iree_string_view_empty();
  }
  IREE_ASSERT(!request->multipart);
  iree_const_byte_span_t body_span;
  const bool is_contiguous =
      iree_byte_sequence_try_get_contiguous_span(request->body, &body_span);
  IREE_ASSERT(is_contiguous);
  return iree_make_string_view((const char*)body_span.data,
                               body_span.data_length);
}
