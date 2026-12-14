// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_TOOL_XML_H_
#define LOOM_SERVE_SERVICE_TEXT_TOOL_XML_H_

#include "iree/base/api.h"
#include "iree/vm/environment.h"
#include "iree/vm/module.h"
#include "loom/serve/service/text/tool_schemas.h"

#ifdef __cplusplus
extern "C" {
#endif

// Creates tools.parse_xml(schemas: buffer, text: buffer, truncated: i64).
// Both buffers contain UTF-8. The result is a JSON array of standard
// function tool calls, with JSON-encoded argument strings and no assigned IDs.
// Parameter type hints distinguish literal strings from JSON values; they do
// not constrain generated names or arguments. Unknown arguments remain literal
// strings, and duplicate members retain their original order. The harness owns
// required-field, schema, permission, and execution validation.
// With truncated != 0, a valid but incomplete final call is omitted. Malformed
// framing still fails the entire call list. With truncated == 0, incomplete
// framing also fails. No missing delimiters, names, or values are invented.
// Source explicitly selects this grammar by importing it; native chat handling
// consumes only the returned function records. The environment outlives the
// module and every returned buffer.
iree_status_t loom_serve_text_tool_xml_module_create(
    iree_vm_environment_t* environment, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module);

//===----------------------------------------------------------------------===//
// Incremental XML tool-call streaming
//===----------------------------------------------------------------------===//

// Streams generated XML tool calls incrementally while the model is still
// writing them. The final tools.parse_xml result stays authoritative: this
// stream emits each call's header once <function=NAME> completes, then an exact
// prefix of the JSON argument document parse_xml will produce. Values parse_xml
// always quotes stream as they arrive; values it may emit as raw JSON or null
// wait for their closing tag. Framing newlines, partial closing tags, and
// incomplete UTF-8 sequences are held back until decided. After completion, the
// caller verifies every published prefix against the authoritative parse and
// emits only any remaining suffix, so concatenated deltas equal the final parse
// byte for byte. Unexpected framing stops the stream without failing; the final
// parse decides success or failure unchanged.
typedef struct loom_serve_text_tool_stream_call_t {
  // Function name bytes in the stream's names storage.
  iree_host_size_t name_offset;
  iree_host_size_t name_length;
  // Start of this call's published arguments in the arguments storage.
  iree_host_size_t arguments_offset;
} loom_serve_text_tool_stream_call_t;

typedef struct loom_serve_text_tool_stream_t {
  // Allocator for every owned builder and the call array.
  iree_allocator_t host_allocator;
  // Tool declarations, parsed when the first call starts.
  loom_serve_text_tool_schemas_t schemas;
  bool schemas_ready;
  // A tool marker was found at origin; origin stays fixed afterwards.
  bool started;
  // No further deltas will be published for this response.
  bool stopped;
  // Grammar position (loom_serve_text_tool_stream_state_e).
  uint8_t state;
  // Response offset where content publication stopped before the first call.
  iree_host_size_t origin;
  // Tool-text bytes consumed by the grammar, relative to origin.
  iree_host_size_t position;
  // Parameter properties of the open call, borrowed from the request body.
  iree_string_view_t properties;
  // Parameters completed in the open call.
  iree_host_size_t parameter_count;
  // Open parameter, as offsets relative to origin.
  iree_host_size_t name_begin;
  iree_host_size_t name_length;
  iree_host_size_t value_begin;
  iree_host_size_t value_start;
  iree_host_size_t value_published;
  iree_host_size_t search_from;
  // Bytes of the open parameter's argument piece already published.
  iree_host_size_t piece_published;
  // The open parameter's framing newline has been resolved.
  bool framed;
  // parse_xml always quotes the open parameter's value.
  bool streams;
  // Calls whose header was published.
  iree_host_size_t call_count;
  iree_host_size_t call_capacity;
  loom_serve_text_tool_stream_call_t* calls;
  // Published function names and argument prefixes.
  iree_string_builder_t names;
  iree_string_builder_t arguments;
  // Reusable formatting storage.
  iree_string_builder_t piece;
  iree_string_builder_t key_scratch;
} loom_serve_text_tool_stream_t;

void loom_serve_text_tool_stream_initialize(
    iree_allocator_t host_allocator, loom_serve_text_tool_stream_t* out_stream);
void loom_serve_text_tool_stream_deinitialize(
    loom_serve_text_tool_stream_t* stream);
// Forgets the previous response, keeping reusable storage.
void loom_serve_text_tool_stream_reset(loom_serve_text_tool_stream_t* stream);

// Receives one typed tool-call delta: either an opening header (nonempty id and
// name, empty arguments) or an incremental argument fragment (empty id and
// name, nonempty arguments). Views are borrowed for this call only.
typedef iree_status_t (*loom_serve_text_tool_stream_emit_t)(
    void* user_data, iree_host_size_t index, iree_string_view_t id,
    iree_string_view_t name, iree_string_view_t arguments);

// Advances over |response|, the whole decoded response so far. |origin| is the
// offset where source content publication stopped (the chat output cursor).
// Streaming starts only when |schemas| declares at least one tool and the
// response continues at |origin| (ignoring leading whitespace) with
// <tool_call>. Call IDs use |request_id| matching loom_serve_text_tool_calls.
// Only allocation and emit failures are returned; grammar surprises stop the
// stream instead.
iree_status_t loom_serve_text_tool_stream_update(
    loom_serve_text_tool_stream_t* stream, iree_string_view_t schemas,
    iree_string_view_t response, iree_host_size_t origin, uint64_t request_id,
    loom_serve_text_tool_stream_emit_t emit, void* user_data);

// Number of calls whose header was published.
iree_host_size_t loom_serve_text_tool_stream_count(
    const loom_serve_text_tool_stream_t* stream);
// Response offset where streaming started (meaningful when count > 0).
iree_host_size_t loom_serve_text_tool_stream_origin(
    const loom_serve_text_tool_stream_t* stream);
// True when the most recently published call has not yet closed </tool_call>.
bool loom_serve_text_tool_stream_has_open_call(
    const loom_serve_text_tool_stream_t* stream);
// Published name of call |index|.
iree_string_view_t loom_serve_text_tool_stream_name(
    const loom_serve_text_tool_stream_t* stream, iree_host_size_t index);
// Published argument prefix of call |index|.
iree_string_view_t loom_serve_text_tool_stream_arguments(
    const loom_serve_text_tool_stream_t* stream, iree_host_size_t index);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_TOOL_XML_H_
