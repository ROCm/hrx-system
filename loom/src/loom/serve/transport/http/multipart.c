// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/transport/http/multipart.h"

#include <string.h>

struct loom_serve_http_multipart_t {
  // Allocator owning this object, records and normalized metadata.
  iree_allocator_t host_allocator;
  // Fixed record storage bounded at the external parsing boundary.
  loom_serve_http_part_t* parts;
  // Number of fully parsed records.
  iree_host_size_t count;
  // Stable unquoted metadata arena, bounded by cumulative wire header bytes.
  char* metadata;
  // Occupied bytes in the stable metadata arena.
  iree_host_size_t metadata_length;
};

typedef struct loom_serve_http_multipart_parameter_t {
  // Case-preserving parameter name borrowed from the field value.
  iree_string_view_t name;
  // Raw value excluding surrounding quotes, with quoted pairs still escaped.
  iree_string_view_t value;
  // Whether quoted-pair decoding applies to value.
  bool quoted;
} loom_serve_http_multipart_parameter_t;

static bool multipart_is_space(char value) {
  return value == ' ' || value == '\t';
}

static iree_string_view_t multipart_trim(iree_string_view_t value) {
  while (value.size && multipart_is_space(value.data[0])) {
    ++value.data;
    --value.size;
  }
  while (value.size && multipart_is_space(value.data[value.size - 1])) {
    --value.size;
  }
  return value;
}

// MIME tokens exclude tspecials; this differs from HTTP's tchar grammar.
static bool multipart_is_token(uint8_t value) {
  return value > 0x20 && value < 0x7F &&
         strchr("()<>@,;:\\\"/[]?=", value) == NULL;
}

static iree_string_view_t multipart_take_token(iree_string_view_t* cursor) {
  iree_host_size_t length = 0;
  while (length < cursor->size &&
         multipart_is_token((uint8_t)cursor->data[length])) {
    ++length;
  }
  const iree_string_view_t token = iree_make_string_view(cursor->data, length);
  *cursor = iree_string_view_substr(*cursor, length, IREE_STRING_VIEW_NPOS);
  return token;
}

// A nonempty cursor contains exactly one next parameter or malformed input.
static iree_status_t multipart_take_parameter(
    iree_string_view_t* cursor,
    loom_serve_http_multipart_parameter_t* out_parameter) {
  *cursor = multipart_trim(*cursor);
  if (!cursor->size || cursor->data[0] != ';') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart parameter requires a semicolon");
  }
  *cursor = multipart_trim(
      iree_string_view_substr(*cursor, 1, IREE_STRING_VIEW_NPOS));
  const iree_string_view_t name = multipart_take_token(cursor);
  *cursor = multipart_trim(*cursor);
  if (!name.size || !cursor->size || cursor->data[0] != '=') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart parameter requires name=value");
  }
  *cursor = multipart_trim(
      iree_string_view_substr(*cursor, 1, IREE_STRING_VIEW_NPOS));
  const bool quoted = cursor->size && cursor->data[0] == '"';
  iree_string_view_t value;
  if (quoted) {
    iree_host_size_t length = 1;
    while (length < cursor->size && cursor->data[length] != '"') {
      uint8_t byte = (uint8_t)cursor->data[length++];
      if (byte == '\\') {
        if (length == cursor->size) {
          break;
        }
        byte = (uint8_t)cursor->data[length++];
      }
      if ((byte < 0x20 && byte != '\t') || byte == 0x7F) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "multipart quoted value contains a control byte");
      }
    }
    if (length == cursor->size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart quoted value is unterminated");
    }
    value = iree_make_string_view(cursor->data + 1, length - 1);
    *cursor =
        iree_string_view_substr(*cursor, length + 1, IREE_STRING_VIEW_NPOS);
  } else {
    value = multipart_take_token(cursor);
    if (!value.size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart parameter value is empty");
    }
  }
  *cursor = multipart_trim(*cursor);
  if (cursor->size && cursor->data[0] != ';') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart parameter has trailing bytes");
  }
  *out_parameter = (loom_serve_http_multipart_parameter_t){
      .name = name, .value = value, .quoted = quoted};
  return iree_ok_status();
}

// The parameter parser has already validated every quoted pair.
static iree_host_size_t multipart_unquote(
    loom_serve_http_multipart_parameter_t parameter, char* target) {
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < parameter.value.size; ++i) {
    if (parameter.quoted && parameter.value.data[i] == '\\') {
      ++i;
    }
    target[length++] = parameter.value.data[i];
  }
  return length;
}

static iree_status_t multipart_boundary(iree_string_view_t parameters,
                                        char* boundary,
                                        iree_host_size_t* out_length) {
  iree_host_size_t length = 0;
  bool found = false;
  while (parameters.size) {
    loom_serve_http_multipart_parameter_t parameter;
    IREE_RETURN_IF_ERROR(multipart_take_parameter(&parameters, &parameter));
    if (!iree_string_view_equal_case(parameter.name, IREE_SV("boundary"))) {
      continue;
    }
    if (found || parameter.value.size > 140) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart requires one bounded boundary");
    }
    // At most 70 decoded bytes, each possibly a two-byte quoted pair.
    char decoded[140];
    length = multipart_unquote(parameter, decoded);
    if (!length || length > 70 || decoded[length - 1] == ' ') {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart boundary must contain 1-70 bytes");
    }
    for (iree_host_size_t i = 0; i < length; ++i) {
      const uint8_t value = (uint8_t)decoded[i];
      if (!((value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
            (value >= '0' && value <= '9') ||
            (value && strchr("'()+_,-./:=? ", value)))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart boundary contains an invalid byte");
      }
    }
    memcpy(boundary, decoded, length);
    found = true;
  }
  if (!found) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart boundary is required");
  }
  *out_length = length;
  return iree_ok_status();
}

// Stored metadata is a subset of the charged wire headers and cannot exceed
// their cumulative byte bound. Each selected field is stored exactly once.
static iree_string_view_t multipart_store(
    loom_serve_http_multipart_t* multipart,
    loom_serve_http_multipart_parameter_t parameter) {
  char* target = multipart->metadata + multipart->metadata_length;
  const iree_host_size_t length = multipart_unquote(parameter, target);
  multipart->metadata_length += length;
  return iree_make_string_view(target, length);
}

static iree_status_t multipart_disposition(
    loom_serve_http_multipart_t* multipart, iree_string_view_t value,
    loom_serve_http_part_t* part) {
  if (!iree_string_view_equal_case(multipart_take_token(&value),
                                   IREE_SV("form-data"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart disposition must be form-data");
  }
  value = multipart_trim(value);
  while (value.size) {
    loom_serve_http_multipart_parameter_t parameter;
    IREE_RETURN_IF_ERROR(multipart_take_parameter(&value, &parameter));
    iree_string_view_t* target = NULL;
    if (iree_string_view_equal_case(parameter.name, IREE_SV("name"))) {
      target = &part->name;
    } else if (iree_string_view_equal_case(parameter.name,
                                           IREE_SV("filename"))) {
      target = &part->filename;
    } else if (iree_string_view_equal_case(parameter.name,
                                           IREE_SV("filename*"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart filename* is not supported");
    }
    if (target) {
      if (target->data) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart disposition parameter is repeated");
      }
      *target = multipart_store(multipart, parameter);
    }
  }
  if (!part->name.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart field name is required");
  }
  return iree_ok_status();
}

static iree_status_t multipart_validate_content_type(iree_string_view_t value) {
  const iree_string_view_t type = multipart_take_token(&value);
  if (!type.size || !value.size || value.data[0] != '/') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart Content-Type requires type/subtype");
  }
  value = iree_string_view_substr(value, 1, IREE_STRING_VIEW_NPOS);
  if (!multipart_take_token(&value).size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart Content-Type requires a subtype");
  }
  if (iree_string_view_equal_case(type, IREE_SV("multipart"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "nested multipart fields are unsupported");
  }
  value = multipart_trim(value);
  while (value.size) {
    loom_serve_http_multipart_parameter_t parameter;
    IREE_RETURN_IF_ERROR(multipart_take_parameter(&value, &parameter));
  }
  return iree_ok_status();
}

// Unfolds one logical MIME header. The empty line ends the header section.
static iree_status_t multipart_header(iree_string_view_t* cursor,
                                      iree_host_size_t* remaining_header_bytes,
                                      iree_string_builder_t* scratch,
                                      iree_string_view_t* out_name,
                                      iree_string_view_t* out_value) {
  *out_name = iree_string_view_empty();
  *out_value = iree_string_view_empty();
  iree_string_builder_reset(scratch);
  bool first = true;
  do {
    const iree_string_view_t bounded = iree_string_view_substr(
        *cursor, 0, iree_min(cursor->size, *remaining_header_bytes));
    const iree_host_size_t end =
        iree_string_view_find(bounded, IREE_SV("\r\n"), 0);
    if (end == IREE_STRING_VIEW_NPOS) {
      return iree_make_status(
          cursor->size >= *remaining_header_bytes
              ? IREE_STATUS_OUT_OF_RANGE
              : IREE_STATUS_INVALID_ARGUMENT,
          "multipart header is truncated or exceeds capacity");
    }
    iree_string_view_t line = iree_make_string_view(cursor->data, end);
    *remaining_header_bytes -= end + 2;
    *cursor = iree_string_view_substr(*cursor, end + 2, IREE_STRING_VIEW_NPOS);
    if (first && !line.size) {
      return iree_ok_status();
    }
    if (first) {
      const iree_host_size_t colon = iree_string_view_find_char(line, ':', 0);
      if (colon == IREE_STRING_VIEW_NPOS || !colon) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart header name is missing");
      }
      *out_name = iree_make_string_view(line.data, colon);
      for (iree_host_size_t i = 0; i < colon; ++i) {
        const uint8_t byte = (uint8_t)line.data[i];
        if (byte < 0x21 || byte > 0x7E) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "multipart header name contains an invalid byte");
        }
      }
      line = iree_string_view_substr(line, colon + 1, IREE_STRING_VIEW_NPOS);
    } else {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(scratch, " "));
    }
    line = multipart_trim(line);
    for (iree_host_size_t i = 0; i < line.size; ++i) {
      const uint8_t byte = (uint8_t)line.data[i];
      if ((byte < 0x20 && byte != '\t') || byte == 0x7F) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart header contains a control byte");
      }
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(scratch, line));
    first = false;
  } while (cursor->size && multipart_is_space(cursor->data[0]));
  *out_value = multipart_trim(iree_string_builder_view(scratch));
  return iree_ok_status();
}

typedef enum multipart_parser_phase_e {
  MULTIPART_PARSER_PHASE_FIRST_DELIMITER = 0,
  MULTIPART_PARSER_PHASE_DELIMITER_SUFFIX,
  MULTIPART_PARSER_PHASE_HEADERS,
  MULTIPART_PARSER_PHASE_CONTENT,
  MULTIPART_PARSER_PHASE_COMPLETE,
} multipart_parser_phase_t;

typedef enum multipart_delimiter_suffix_e {
  MULTIPART_DELIMITER_SUFFIX_START = 0,
  MULTIPART_DELIMITER_SUFFIX_CLOSE_HYPHEN,
  MULTIPART_DELIMITER_SUFFIX_PADDING,
  MULTIPART_DELIMITER_SUFFIX_LINE_FEED,
} multipart_delimiter_suffix_t;

typedef struct multipart_parser_t {
  // Destination owning normalized metadata and completed part slices.
  loom_serve_http_multipart_t* multipart;
  // Complete immutable body from which part slices are retained.
  iree_byte_sequence_t* body;
  // Current parsing state across arbitrary input segment boundaries.
  multipart_parser_phase_t phase;
  // Search phase to resume if a delimiter prefix has an invalid suffix.
  multipart_parser_phase_t search_phase;
  // Suffix grammar state after one complete boundary marker.
  multipart_delimiter_suffix_t suffix;
  // Whether the current delimiter candidate is terminal.
  bool delimiter_closing;
  // Whether the body-start boundary marker remains a possible match.
  bool initial_active;
  // Number of matched bytes in the body-start marker.
  iree_host_size_t initial_match;
  // Marker including the CRLF required after preamble or part content.
  char marker[74];
  // Number of significant bytes in |marker|.
  iree_host_size_t marker_length;
  // Number of currently matched regular marker bytes.
  iree_host_size_t marker_match;
  // Logical position of the next byte to consume.
  uint64_t offset;
  // Logical position of the current delimiter candidate's first byte.
  uint64_t delimiter_begin;
  // Logical position of the current part's first content byte.
  uint64_t content_begin;
  // Uncharged cumulative MIME header bytes still available.
  iree_host_size_t remaining_header_bytes;
  // Maximum number of part records available in the destination.
  iree_host_size_t part_capacity;
  // Complete contiguous headers for the current part only.
  iree_string_builder_t headers;
  // Reused unfolded value storage while parsing one header.
  iree_string_builder_t* scratch;
  // Metadata and eventual payload slice for the current part.
  loom_serve_http_part_t part;
} multipart_parser_t;

static iree_status_t multipart_parse_headers(multipart_parser_t* parser) {
  iree_string_view_t cursor = iree_string_builder_view(&parser->headers);
  iree_host_size_t available = cursor.size;
  bool disposition = false;
  bool transfer_encoding = false;
  while (true) {
    iree_string_view_t name, value;
    IREE_RETURN_IF_ERROR(
        multipart_header(&cursor, &available, parser->scratch, &name, &value));
    if (!name.size) {
      break;
    }
    if (iree_string_view_equal_case(name, IREE_SV("Content-Disposition"))) {
      if (disposition) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart disposition is repeated");
      }
      disposition = true;
      IREE_RETURN_IF_ERROR(
          multipart_disposition(parser->multipart, value, &parser->part));
    } else if (iree_string_view_equal_case(name, IREE_SV("Content-Type"))) {
      if (parser->part.content_type.data || !value.size) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart content type is empty or repeated");
      }
      IREE_RETURN_IF_ERROR(multipart_validate_content_type(value));
      parser->part.content_type = multipart_store(
          parser->multipart,
          (loom_serve_http_multipart_parameter_t){.value = value});
    } else if (iree_string_view_equal_case(
                   name, IREE_SV("Content-Transfer-Encoding"))) {
      if (transfer_encoding ||
          (!iree_string_view_equal_case(value, IREE_SV("binary")) &&
           !iree_string_view_equal_case(value, IREE_SV("7bit")) &&
           !iree_string_view_equal_case(value, IREE_SV("8bit")))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "multipart transfer encoding is unsupported");
      }
      transfer_encoding = true;
    }
  }
  if (!disposition) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart Content-Disposition is required");
  }
  return iree_ok_status();
}

static iree_status_t multipart_commit_part(multipart_parser_t* parser) {
  const uint64_t content_length =
      parser->delimiter_begin - parser->content_begin;
  IREE_RETURN_IF_ERROR(iree_byte_sequence_create_slice(
      parser->body, parser->content_begin, content_length,
      parser->multipart->host_allocator, &parser->part.contents));
  parser->multipart->parts[parser->multipart->count++] = parser->part;
  parser->part = (loom_serve_http_part_t){0};
  return iree_ok_status();
}

static iree_status_t multipart_accept_delimiter(multipart_parser_t* parser) {
  if (parser->search_phase == MULTIPART_PARSER_PHASE_CONTENT) {
    IREE_RETURN_IF_ERROR(multipart_commit_part(parser));
  }
  if (parser->delimiter_closing) {
    parser->phase = MULTIPART_PARSER_PHASE_COMPLETE;
    return iree_ok_status();
  }
  if (parser->multipart->count == parser->part_capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "multipart part capacity exhausted");
  }
  iree_string_builder_reset(&parser->headers);
  parser->part = (loom_serve_http_part_t){0};
  parser->phase = MULTIPART_PARSER_PHASE_HEADERS;
  return iree_ok_status();
}

static void multipart_search_regular_marker(multipart_parser_t* parser,
                                            uint8_t byte) {
  if (!parser->marker_match) {
    if (byte == '\r') {
      parser->delimiter_begin = parser->offset;
      parser->marker_match = 1;
    }
    return;
  }
  if (byte == (uint8_t)parser->marker[parser->marker_match]) {
    if (++parser->marker_match == parser->marker_length) {
      parser->marker_match = 0;
      parser->search_phase = parser->phase;
      parser->phase = MULTIPART_PARSER_PHASE_DELIMITER_SUFFIX;
      parser->suffix = MULTIPART_DELIMITER_SUFFIX_START;
      parser->delimiter_closing = false;
    }
    return;
  }
  parser->marker_match = byte == '\r' ? 1 : 0;
  if (parser->marker_match) {
    parser->delimiter_begin = parser->offset;
  }
}

static void multipart_search_byte(multipart_parser_t* parser, uint8_t byte) {
  if (parser->phase == MULTIPART_PARSER_PHASE_FIRST_DELIMITER &&
      parser->initial_active) {
    if (byte == (uint8_t)parser->marker[parser->initial_match + 2]) {
      if (++parser->initial_match == parser->marker_length - 2) {
        parser->initial_active = false;
        parser->delimiter_begin = 0;
        parser->search_phase = parser->phase;
        parser->phase = MULTIPART_PARSER_PHASE_DELIMITER_SUFFIX;
        parser->suffix = MULTIPART_DELIMITER_SUFFIX_START;
        parser->delimiter_closing = false;
      }
      return;
    }
    parser->initial_active = false;
  }
  multipart_search_regular_marker(parser, byte);
}

static void multipart_reject_delimiter(multipart_parser_t* parser,
                                       uint8_t byte) {
  parser->phase = parser->search_phase;
  parser->marker_match = 0;
  multipart_search_regular_marker(parser, byte);
}

static iree_status_t multipart_consume_delimiter_suffix(
    multipart_parser_t* parser, uint8_t byte) {
  switch (parser->suffix) {
    case MULTIPART_DELIMITER_SUFFIX_START:
      if (byte == '-') {
        parser->suffix = MULTIPART_DELIMITER_SUFFIX_CLOSE_HYPHEN;
      } else if (multipart_is_space((char)byte)) {
        parser->suffix = MULTIPART_DELIMITER_SUFFIX_PADDING;
      } else if (byte == '\r') {
        parser->suffix = MULTIPART_DELIMITER_SUFFIX_LINE_FEED;
      } else {
        multipart_reject_delimiter(parser, byte);
      }
      break;
    case MULTIPART_DELIMITER_SUFFIX_CLOSE_HYPHEN:
      if (byte == '-') {
        parser->delimiter_closing = true;
        parser->suffix = MULTIPART_DELIMITER_SUFFIX_PADDING;
      } else {
        multipart_reject_delimiter(parser, byte);
      }
      break;
    case MULTIPART_DELIMITER_SUFFIX_PADDING:
      if (multipart_is_space((char)byte)) {
        break;
      }
      if (byte == '\r') {
        parser->suffix = MULTIPART_DELIMITER_SUFFIX_LINE_FEED;
      } else {
        multipart_reject_delimiter(parser, byte);
      }
      break;
    case MULTIPART_DELIMITER_SUFFIX_LINE_FEED:
      if (byte == '\n') {
        return multipart_accept_delimiter(parser);
      }
      multipart_reject_delimiter(parser, byte);
      break;
  }
  return iree_ok_status();
}

static iree_status_t multipart_consume_header_byte(multipart_parser_t* parser,
                                                   uint8_t byte) {
  if (!parser->remaining_header_bytes) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "multipart header is truncated or exceeds capacity");
  }
  const char character = (char)byte;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
      &parser->headers, iree_make_string_view(&character, 1)));
  --parser->remaining_header_bytes;
  const iree_string_view_t headers = iree_string_builder_view(&parser->headers);
  if (headers.size < 4 ||
      memcmp(headers.data + headers.size - 4, "\r\n\r\n", 4) != 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(multipart_parse_headers(parser));
  parser->content_begin = parser->offset + 1;
  parser->marker_match = 0;
  parser->phase = MULTIPART_PARSER_PHASE_CONTENT;
  return iree_ok_status();
}

static iree_status_t multipart_consume_segment(void* user_data,
                                               iree_const_byte_span_t segment) {
  multipart_parser_t* parser = (multipart_parser_t*)user_data;
  iree_host_size_t i = 0;
  while (i < segment.data_length) {
    if ((parser->phase == MULTIPART_PARSER_PHASE_CONTENT ||
         (parser->phase == MULTIPART_PARSER_PHASE_FIRST_DELIMITER &&
          !parser->initial_active)) &&
        !parser->marker_match) {
      const uint8_t* carriage_return =
          memchr(segment.data + i, '\r', segment.data_length - i);
      if (!carriage_return) {
        parser->offset += segment.data_length - i;
        break;
      }
      const iree_host_size_t skip =
          (iree_host_size_t)(carriage_return - (segment.data + i));
      parser->offset += skip;
      i += skip;
    }
    const uint8_t byte = segment.data[i++];
    iree_status_t status = iree_ok_status();
    switch (parser->phase) {
      case MULTIPART_PARSER_PHASE_FIRST_DELIMITER:
      case MULTIPART_PARSER_PHASE_CONTENT:
        multipart_search_byte(parser, byte);
        break;
      case MULTIPART_PARSER_PHASE_DELIMITER_SUFFIX:
        status = multipart_consume_delimiter_suffix(parser, byte);
        break;
      case MULTIPART_PARSER_PHASE_HEADERS:
        status = multipart_consume_header_byte(parser, byte);
        break;
      case MULTIPART_PARSER_PHASE_COMPLETE:
        return iree_ok_status();
    }
    ++parser->offset;
    if (!iree_status_is_ok(status)) {
      return status;
    }
  }
  return iree_ok_status();
}

static iree_status_t multipart_parse_parts(
    loom_serve_http_multipart_t* multipart, iree_byte_sequence_t* body,
    iree_string_view_t boundary, iree_host_size_t header_byte_capacity,
    iree_host_size_t part_capacity, iree_string_builder_t* scratch) {
  multipart_parser_t parser = {
      .multipart = multipart,
      .body = body,
      .phase = MULTIPART_PARSER_PHASE_FIRST_DELIMITER,
      .initial_active = true,
      .marker = {'\r', '\n', '-', '-'},
      .marker_length = boundary.size + 4,
      .remaining_header_bytes = header_byte_capacity,
      .part_capacity = part_capacity,
      .scratch = scratch,
  };
  memcpy(parser.marker + 4, boundary.data, boundary.size);
  iree_string_builder_initialize(multipart->host_allocator, &parser.headers);
  iree_status_t status = iree_byte_sequence_enumerate(
      body, (iree_byte_sequence_segment_callback_t){
                .fn = multipart_consume_segment, .user_data = &parser});
  if (iree_status_is_ok(status) &&
      parser.phase == MULTIPART_PARSER_PHASE_DELIMITER_SUFFIX &&
      parser.delimiter_closing &&
      parser.suffix == MULTIPART_DELIMITER_SUFFIX_PADDING) {
    status = multipart_accept_delimiter(&parser);
  }
  if (iree_status_is_ok(status) &&
      parser.phase != MULTIPART_PARSER_PHASE_COMPLETE) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart delimiter is missing or truncated");
  }
  iree_string_builder_deinitialize(&parser.headers);
  return status;
}

void loom_serve_http_multipart_free(loom_serve_http_multipart_t* multipart) {
  if (!multipart) {
    return;
  }
  const iree_allocator_t allocator = multipart->host_allocator;
  for (iree_host_size_t i = 0; i < multipart->count; ++i) {
    iree_byte_sequence_release(multipart->parts[i].contents);
  }
  iree_allocator_free(allocator, multipart->metadata);
  iree_allocator_free(allocator, multipart->parts);
  iree_allocator_free(allocator, multipart);
}

iree_status_t loom_serve_http_multipart_parse(
    iree_string_view_t content_type, iree_byte_sequence_t* body,
    iree_host_size_t header_byte_capacity, iree_host_size_t part_capacity,
    iree_allocator_t host_allocator,
    loom_serve_http_multipart_t** out_multipart) {
  if (out_multipart) {
    *out_multipart = NULL;
  }
  if (!out_multipart || (content_type.size && !content_type.data) || !body) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart requires valid content and output");
  }
  const iree_host_size_t separator =
      iree_string_view_find_char(content_type, ';', 0);
  const iree_string_view_t media_type =
      multipart_trim(iree_string_view_substr(content_type, 0, separator));
  if (!iree_string_view_equal_case(media_type,
                                   IREE_SV("multipart/form-data"))) {
    return iree_ok_status();
  }
  if (!header_byte_capacity || !part_capacity) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "multipart capacities must be nonzero");
  }
  char boundary[70];
  iree_host_size_t boundary_length = 0;
  IREE_RETURN_IF_ERROR(
      multipart_boundary(separator == IREE_STRING_VIEW_NPOS
                             ? iree_string_view_empty()
                             : iree_string_view_substr(content_type, separator,
                                                       IREE_STRING_VIEW_NPOS),
                         boundary, &boundary_length));
  loom_serve_http_multipart_t* multipart = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*multipart),
                                             (void**)&multipart));
  memset(multipart, 0, sizeof(*multipart));
  multipart->host_allocator = host_allocator;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, part_capacity, sizeof(*multipart->parts),
      (void**)&multipart->parts);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, header_byte_capacity,
                                   (void**)&multipart->metadata);
  }
  iree_string_builder_t scratch;
  iree_string_builder_initialize(host_allocator, &scratch);
  if (iree_status_is_ok(status)) {
    status = multipart_parse_parts(
        multipart, body, iree_make_string_view(boundary, boundary_length),
        header_byte_capacity, part_capacity, &scratch);
  }
  iree_string_builder_deinitialize(&scratch);
  if (iree_status_is_ok(status)) {
    *out_multipart = multipart;
  } else {
    loom_serve_http_multipart_free(multipart);
  }
  return status;
}

loom_serve_http_part_list_t loom_serve_http_multipart_parts(
    const loom_serve_http_multipart_t* multipart) {
  return (loom_serve_http_part_list_t){
      .count = multipart ? multipart->count : 0,
      .values = multipart ? multipart->parts : NULL,
  };
}
