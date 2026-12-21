// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Observes the source chat/input/completion path without device execution.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "iree/base/tooling/flags.h"
#include "iree/io/file_contents.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "loom/serve/service/text/decoder.h"
#include "loom/serve/testing/text_policy.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

IREE_FLAG(string, control, "", "Chat control VM program (.loom or .loombc).");
IREE_FLAG(string, model, "", "Local model card supplying the text program.");
IREE_FLAG(string, preset, "", "Model-card preset to select.");
IREE_FLAG(string, tokenizer, "", "Hugging Face tokenizer.json path.");
IREE_FLAG(string, request, "", "Chat Completions request JSON file.");
IREE_FLAG(string, options, "{}", "Deployment options JSON object.");
IREE_FLAG(string, response, "",
          "Optional raw generated text file to complete.");
IREE_FLAG(string, response_tokens, "",
          "Selected non-terminal response IDs as little-endian i32 values. "
          "Mutually exclusive with --response.");
IREE_FLAG(bool, response_truncated, false,
          "The generated response stopped at its token limit instead of EOS.");
IREE_FLAG(bool, count_only, false,
          "Report the fresh input position count and media spans.");
IREE_FLAG(
    int32_t, capacity, 262144,
    "Execution window offered to the model's input policy, in positions.");
IREE_FLAG(int32_t, response_chunk_size, 0,
          "Output bytes or selected IDs per policy call. Zero completes once.");

static iree_string_view_t loom_serve_text_request_check_file_text(
    iree_io_file_contents_t* contents) {
  return iree_make_string_view((const char*)contents->const_buffer.data,
                               contents->const_buffer.data_length);
}

static iree_status_t loom_serve_text_request_check_report(
    const loom_serve_text_chat_t* chat, iree_host_size_t token_count,
    const int32_t* tokens, iree_host_size_t media_span_count,
    const loom_serve_text_media_span_t* media_spans,
    const loom_serve_text_chat_completion_t* completion,
    iree_string_view_t tool_calls) {
  loom_output_stream_t stream;
  loom_output_stream_for_file(stdout, &stream);
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("model"), chat->policy->name));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("prompt"), iree_string_builder_view(&chat->prompt)));
  loom_json_array_writer_t array;
  iree_status_t status = iree_ok_status();
  if (FLAG_count_only) {
    status = loom_json_object_write_host_size_field(
        &object, IREE_SV("input_tokens"), token_count);
  } else {
    IREE_RETURN_IF_ERROR(
        loom_json_object_begin_field(&object, IREE_SV("tokens")));
    IREE_RETURN_IF_ERROR(loom_json_array_begin(&stream, &array));
    for (iree_host_size_t i = 0; i < token_count && iree_status_is_ok(status);
         ++i) {
      status = loom_json_array_write_int32_element(&array, tokens[i]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_array_end(&array);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_object_begin_field(&object, IREE_SV("media_spans"));
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_array_begin(&stream, &array);
  }
  for (iree_host_size_t i = 0;
       i < media_span_count && iree_status_is_ok(status); ++i) {
    status = loom_json_array_begin_element(&array);
    loom_json_array_writer_t span;
    if (iree_status_is_ok(status)) {
      status = loom_json_array_begin(&stream, &span);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_array_write_host_size_element(
          &span, media_spans[i].projection_index);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_array_write_host_size_element(
          &span, media_spans[i].input_offset);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_array_write_host_size_element(
          &span, media_spans[i].input_count);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_array_end(&span);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_array_end(&array);
  }
  iree_const_byte_span_t options = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        chat->options, 0, iree_vm_buffer_length(chat->options), &options);
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_object_begin_field(&object, IREE_SV("request_options"));
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_array_begin(&stream, &array);
  }
  for (iree_host_size_t i = 0;
       i < options.data_length && iree_status_is_ok(status); ++i) {
    status = loom_json_array_write_int32_element(&array, options.data[i]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_array_end(&array);
  }
  if (iree_status_is_ok(status) && completion) {
    status = loom_json_object_write_host_size_field(
        &object, IREE_SV("output_cursor"), chat->output.cursor);
    if (iree_status_is_ok(status)) {
      status = loom_json_object_write_string_field(
          &object, IREE_SV("content"),
          iree_string_builder_view(&chat->output.content));
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_object_write_string_field(
          &object, IREE_SV("reasoning_content"),
          iree_string_builder_view(&chat->output.reasoning));
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_object_write_bool_field(&object, IREE_SV("reusable"),
                                                 completion->reusable);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_object_write_string_field(
          &object, IREE_SV("checkpoint"), completion->transcript);
    }
    if (iree_status_is_ok(status)) {
      status = loom_json_object_begin_field(&object, IREE_SV("tool_calls"));
    }
    if (iree_status_is_ok(status)) {
      status = loom_output_stream_write(&stream, tool_calls);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_object_end(&object);
  }
  if (iree_status_is_ok(status)) {
    status = loom_output_stream_write_cstring(&stream, "\n");
  }
  if (iree_status_is_ok(status) && fflush(stdout) != 0) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "failed to flush request observation");
  }
  return status;
}

static void loom_serve_text_request_release_file(void* user_data,
                                                 iree_byte_span_t storage) {
  iree_io_file_contents_free((iree_io_file_contents_t*)user_data);
}

// Replays either authored output bytes or accepted token IDs. Token spans
// become visible to source policy only as their corresponding chunk arrives.
static iree_status_t loom_serve_text_request_check_decode(
    const iree_tokenizer_t* tokenizer, loom_serve_text_chat_t* chat,
    iree_string_view_t input, iree_arena_allocator_t* arena,
    iree_allocator_t host_allocator, iree_string_builder_t* decoded,
    iree_string_view_t* out_response) {
  const bool ids = FLAG_response_tokens[0] != 0;
  const iree_host_size_t stride = ids ? sizeof(int32_t) : 1;
  if (input.size % stride != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--response_tokens requires whole i32 IDs");
  }
  const iree_host_size_t count = input.size / stride;
  const iree_host_size_t chunk_size =
      FLAG_response_chunk_size ? (iree_host_size_t)FLAG_response_chunk_size
                               : count;
  loom_serve_text_decoder_t decoder = {0};
  iree_status_t status = iree_ok_status();
  if (ids) {
    status =
        loom_serve_text_decoder_initialize(tokenizer, host_allocator, &decoder);
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_decoder_begin(&decoder, chat);
    }
  }
  for (iree_host_size_t begin = 0;
       begin < count && iree_status_is_ok(status);) {
    const iree_host_size_t end = begin + iree_min(chunk_size, count - begin);
    if (ids) {
      const iree_tokenizer_vocab_t* vocabulary =
          iree_tokenizer_vocab(tokenizer);
      for (iree_host_size_t i = begin; i < end && iree_status_is_ok(status);
           ++i) {
        const int32_t id =
            (int32_t)iree_unaligned_load_le_u32(input.data + i * stride);
        if (id < 0 ||
            (iree_host_size_t)id >= iree_tokenizer_vocab_capacity(vocabulary) ||
            iree_any_bit_set(iree_tokenizer_vocab_token_attrs(vocabulary, id),
                             IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "unknown response token %" PRId32, id);
        } else {
          status = loom_serve_text_decoder_append(&decoder, 1, &id, decoded);
        }
      }
    }
    if (FLAG_response_chunk_size && iree_status_is_ok(status)) {
      const iree_string_view_t text =
          ids ? iree_string_builder_view(decoded)
              : iree_string_view_substr(input, 0, end);
      loom_serve_text_chat_output_t output;
      do {
        status = loom_serve_text_chat_output_next(
            chat, text, LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
            iree_arena_allocator(arena), &output);
      } while (iree_status_is_ok(status) && output.advanced);
      iree_arena_reset(arena);
    }
    begin = end;
  }
  if (ids && iree_status_is_ok(status)) {
    status = loom_serve_text_decoder_finalize(&decoder, decoded);
  }
  loom_serve_text_decoder_deinitialize(&decoder, host_allocator);
  *out_response = ids ? iree_string_builder_view(decoded) : input;
  return status;
}

static iree_status_t loom_serve_text_request_check_run(
    iree_allocator_t host_allocator) {
  loom_runtime_compilation_report_t compilation = {0};
  if (FLAG_response[0] && FLAG_response_tokens[0]) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--response and --response_tokens are mutually exclusive");
  }
  if ((!!FLAG_control[0] == !!FLAG_model[0]) ||
      (FLAG_preset[0] && !FLAG_model[0]) || !FLAG_tokenizer[0] ||
      !FLAG_request[0] || FLAG_capacity <= 0 || FLAG_response_chunk_size < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "exactly one of --control or --model, --tokenizer, and --request "
        "are required; --preset requires --model; "
        "capacity must be positive");
  }
  const char* response_path =
      FLAG_response_tokens[0] ? FLAG_response_tokens : FLAG_response;
  const loom_runtime_sources_t requested_sources = {
      .base_directory = IREE_SV("."),
      .control = iree_make_cstring_view(FLAG_control),
      .reference = {
          .path = iree_make_cstring_view(FLAG_model),
          .selector = {.preset = iree_make_cstring_view(FLAG_preset)}}};
  loom_serve_test_text_policy_t* policy_owner = NULL;
  iree_status_t status = loom_serve_test_text_policy_allocate(
      &requested_sources, iree_make_cstring_view(FLAG_tokenizer),
      iree_make_cstring_view(FLAG_options), &compilation, host_allocator,
      &policy_owner);
  iree_io_file_contents_t* request = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_io_file_contents_read(iree_make_cstring_view(FLAG_request),
                                        host_allocator, &request);
  }
  iree_vm_buffer_t* body = NULL;
  if (iree_status_is_ok(status)) {
    const iree_vm_buffer_release_callback_t release = {
        .function = loom_serve_text_request_release_file,
        .user_data = request,
    };
    status =
        iree_vm_buffer_wrap(IREE_VM_BUFFER_ACCESS_FLAG_READ, request->buffer,
                            release, host_allocator, &body);
    if (!iree_status_is_ok(status)) {
      iree_io_file_contents_free(request);
    }
  }
  loom_serve_text_chat_t chat = {0};
  bool chat_initialized = false;
  if (iree_status_is_ok(status)) {
    const loom_serve_text_chat_policy_t* policy =
        loom_serve_test_text_policy_chat(policy_owner);
    loom_serve_text_request_document_t document;
    status = loom_serve_text_request_parse_document(
        LOOM_SERVE_TEXT_PROTOCOL_CHAT, body, &document);
    if (iree_status_is_ok(status)) {
      loom_serve_text_request_failure_t failure;
      status = loom_serve_text_chat_initialize(
          policy, policy->name, document, 1,
          FLAG_count_only && !response_path[0]
              ? LOOM_SERVE_TEXT_REQUEST_FLAG_COUNT_INPUT
              : 0,
          128, host_allocator, &chat, &failure);
    }
    iree_vm_buffer_release(body);
    chat_initialized = iree_status_is_ok(status);
  }
  iree_vm_buffer_t* tokens = NULL;
  iree_host_size_t token_count = 0;
  loom_serve_text_media_span_t* media_spans = NULL;
  iree_host_size_t media_span_count = 0;
  if (iree_status_is_ok(status)) {
    bool explained;
    status = loom_serve_text_chat_prepare_input(
        &chat, NULL, LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED,
        LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH, FLAG_capacity, host_allocator,
        FLAG_count_only ? NULL : &tokens, &token_count, &media_spans,
        &media_span_count, &explained);
  }
  iree_io_file_contents_t* response = NULL;
  if (iree_status_is_ok(status) && response_path[0]) {
    status = iree_io_file_contents_read(iree_make_cstring_view(response_path),
                                        host_allocator, &response);
  }
  iree_string_builder_t tool_calls;
  iree_string_builder_initialize(host_allocator, &tool_calls);
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator, &scratch);
  loom_serve_text_tool_calls_t calls;
  loom_serve_text_tool_calls_initialize(host_allocator, &calls);
  loom_serve_text_chat_completion_failure_t completion_failure;
  loom_serve_text_chat_completion_t completion = {0};
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(64 * 1024, host_allocator, &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  iree_string_builder_t decoded;
  iree_string_builder_initialize(host_allocator, &decoded);
  iree_string_view_t text = iree_string_view_empty();
  if (iree_status_is_ok(status) && response) {
    status = loom_serve_text_request_check_decode(
        loom_serve_test_text_policy_tokenizer(policy_owner), &chat,
        loom_serve_text_request_check_file_text(response), &arena,
        host_allocator, &decoded, &text);
  }
  if (iree_status_is_ok(status) && response) {
    status = loom_serve_text_chat_complete(
        &chat, text, FLAG_response_truncated, 1, &calls, &scratch,
        iree_arena_allocator(&arena), &completion, &completion_failure);
  }
  if (iree_status_is_ok(status) && response) {
    status = loom_serve_text_tool_calls_write_json(
        &calls,
        iree_any_bit_set(chat.flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM),
        &tool_calls);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_request_check_report(
        &chat, token_count, tokens ? iree_vm_buffer_const_data(tokens) : NULL,
        media_span_count, media_spans, response ? &completion : NULL,
        iree_string_builder_view(&tool_calls));
  }
  loom_serve_text_chat_completion_deinitialize(&completion);
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_tool_calls_deinitialize(&calls);
  iree_string_builder_deinitialize(&tool_calls);
  iree_string_builder_deinitialize(&decoded);
  iree_io_file_contents_free(response);
  iree_vm_buffer_release(tokens);
  iree_allocator_free(host_allocator, media_spans);
  if (chat_initialized) {
    loom_serve_text_chat_deinitialize(&chat);
  }
  loom_serve_test_text_policy_free(policy_owner);
  loom_output_stream_t output;
  loom_output_stream_for_file(stderr, &output);
  status = iree_status_join(
      status, loom_runtime_compilation_write(&compilation, &output));
  return status;
}

int main(int argc, char** argv) {
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  iree_status_t status =
      loom_serve_text_request_check_run(iree_allocator_system());
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
