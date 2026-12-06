// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_CHAT_H_
#define LOOM_SERVE_SERVICE_TEXT_CHAT_H_

#include "iree/base/api.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/program/program.h"
#include "loom/runtime/program/tokenizer_cache.h"
#include "loom/runtime/program/vocab_mask_cache.h"
#include "loom/serve/service/reasoning.h"
#include "loom/serve/service/text/grammar.h"
#include "loom/serve/service/text/media.h"
#include "loom/serve/service/text/request.h"
#include "loom/serve/service/text/response.h"
#include "loom/serve/service/text/tool_calls.h"

#ifdef __cplusplus
extern "C" {
#endif

// Protocol resource bound for ordered content parts in one message. The HTTP
// body has an independent byte bound; this limits the compact source-policy
// record set created from pathologically small JSON objects.
#define LOOM_SERVE_TEXT_CHAT_MAX_CONTENT_PART_COUNT 4096

// Optional service role for source-owned reasoning/tool constrained states.
#define LOOM_SERVE_TEXT_ROLE_CHAT_CONSTRAINED_STATE "chat_constrained_state"

// Constrained decoding mode. Source chat_constrained_state returns 0 or 1;
// LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED (3) is host-internal after matching
// tool_prefix.
typedef enum loom_serve_text_constrained_mode_e {
  LOOM_SERVE_TEXT_CONSTRAINED_NONE = 0,
  LOOM_SERVE_TEXT_CONSTRAINED_REASONING = 1,
  LOOM_SERVE_TEXT_CONSTRAINED_CONTENT = 2,
  LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED = 3,
} loom_serve_text_constrained_mode_t;

typedef struct loom_serve_text_delimiter_mask_cache_t
    loom_serve_text_delimiter_mask_cache_t;

// Cold-resolved chat functions in the model's shared source VM. The model
// serializes calls and outlives every request borrowing this policy.
typedef struct loom_serve_text_chat_policy_t {
  // Canonical buffer identity borrowed from the model environment.
  iree_vm_ref_types_t types;
  // Invocation borrowed from the model-wide program.
  iree_vm_invocation_t* invocation;
  // Synchronous input capability borrowed from the same program.
  iree_vm_module_t* input_module;
  // Owned source-declared public model identity.
  iree_vm_buffer_t* name_storage;
  // UTF-8 identity borrowing name_storage.
  iree_string_view_t name;
  // Owned source-validated deployment defaults, opaque to native code.
  iree_vm_buffer_t* defaults;
  // Cold source declaration from chat_reasoning(), copied at publication.
  loom_serve_reasoning_t reasoning;
  // Resolves request JSON and nonce against defaults into owned opaque bytes.
  iree_vm_function_t request_options;
  // Optional source state classifier for constrained decoding over reasoning
  // and tool calls: chat_constrained_state(state: i64) -> (mode, closing_delim,
  // tool_prefix).
  bool has_constrained_state;
  iree_vm_function_t chat_constrained_state;
  // chat_image_limits() returns five i64 bounds: occurrence count, compressed
  // bytes, encoded width, encoded height, and pixels. All zero disables images;
  // otherwise each is positive and count is at most MAX_CONTENT_PART_COUNT.
  struct {
    // Maximum image occurrences in one request.
    iree_host_size_t maximum_count;
    // Per-image compressed-byte and encoded-geometry bounds.
    loom_service_media_image_limits_t limits;
  } images;
  // True when chat_begin returns a third buffer for this request. The same
  // read-only buffer is the final argument to each chat_message and chat_end.
  bool has_render_context;
  // True when output_next and parse_tools consume original special token spans.
  bool has_output_controls;
  // Initial fragment, opaque scalar state, and optional request context.
  iree_vm_function_t chat_begin;
  // chat_message(raw, role, text, parts, frames, reasoning, calls, state,
  // ordinal, fields, part_count[, context]) returns (fragment, next_state,
  // plan, count). The first seven arguments, context, fragment, and plan are
  // buffers. The other values are i64. Bits 0, 1, and 2 of fields indicate
  // reasoning, calls, and tool ID.
  // parts, frames, and plan use the ordered records defined in media.h.
  iree_vm_function_t chat_message;
  // Final prompt fragment, conversation validation and initial output state.
  iree_vm_function_t chat_end;
  // parse_tools(schemas, suffix, truncated) or, with output controls,
  // parse_tools(schemas, suffix, controls, truncated, suffix_origin) returns
  // one complete UTF-8 JSON array of standard function-call records, omitting
  // an unfinished call at the token limit.
  iree_vm_function_t parse_tools;
  // Canonical tool formatter shared by input history and generated output.
  iree_vm_function_t render_tool;
  // prepare_input(text, markers, marker_count, format, boundary, capacity)
  // returns (tokens, count, spans). Buffers carry text, the native marker plan,
  // i32 token IDs, and media.h spans. Counts/capacity are i64; format/boundary
  // are i32. Source determines exact logical image rows without token scanning.
  iree_vm_function_t prepare_input;
  // output_next(response, cursor, state, phase[, controls]) returns the next
  // typed output span and opaque parser state. Both callbacks see controls
  // whose end exceeds the cursor, in absolute response byte coordinates.
  iree_vm_function_t output_next;
  // complete_text(prompt, response, content, reasoning, tools, initial_state,
  // final_state) returns (owned transcript buffer, reusable i32 boolean).
  // Response preserves the complete decoded output before parsing or
  // normalization. Source authorizes reuse only when its canonical transcript
  // still represents that output; otherwise the next request replays history.
  iree_vm_function_t complete_text;
  // Constrained-output deployment capability populated by the owning model
  // control (false/NULL/0 for legacy 14-arg sources or unsupported tokenizers).
  // vocab_cache is built lazily on tokenizer upon first constrained admission
  // unless pre-supplied directly (e.g., unit tests).
  struct {
    bool supported;
    loom_runtime_tokenizer_t* tokenizer;
    const loom_runtime_vocab_mask_cache_t* vocab_cache;
    int32_t model_vocab_size;
    int32_t eos_token;
    iree_allocator_t host_allocator;
    loom_serve_text_delimiter_mask_cache_t* delimiter_cache;
  } constrained;
} loom_serve_text_chat_policy_t;

// Binds deployment tokenizer, optional prebuilt |vocab_cache|, and model vocab
// limits. Production passes |vocab_cache| == NULL at load time so unconstrained
// deployments avoid building the vocabulary index or precomputing full-vocab
// masks; the first constrained request builds |vocab_cache| lazily and
// populates |delimiter_cache| (reasoning delimiters and position-0 tool
// prefix masks). Unit tests may pass a non-NULL |vocab_cache| to validate and
// pre-populate states 0 and 1 at bind time.
iree_status_t loom_serve_text_chat_policy_bind_constrained(
    loom_serve_text_chat_policy_t* policy, loom_runtime_tokenizer_t* tokenizer,
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token,
    iree_allocator_t host_allocator);

// Releases a policy-owned delimiter/tool-prefix static mask cache.
void loom_serve_text_delimiter_mask_cache_destroy(
    loom_serve_text_delimiter_mask_cache_t* cache);

// Calls request_defaults(options) once and retains its opaque result. Options
// has owned backing that source may retain. The program/environment outlive
// the policy and every chat initialized from it.
iree_status_t loom_serve_text_chat_policy_initialize(
    iree_vm_environment_t* environment, loom_runtime_program_t* program,
    iree_vm_module_t* input_module, iree_vm_buffer_t* options,
    loom_serve_text_chat_policy_t* out_policy);

// Releases the owned identity/defaults; functions borrow the model program.
void loom_serve_text_chat_policy_deinitialize(
    loom_serve_text_chat_policy_t* policy);

// Source input format. Rendered text passes through unchanged; user content
// receives one user envelope and the assistant generation prefix.
typedef enum loom_serve_text_chat_input_format_e {
  LOOM_SERVE_TEXT_CHAT_INPUT_RENDERED = 0,
  LOOM_SERVE_TEXT_CHAT_INPUT_USER = 1,
} loom_serve_text_chat_input_format_t;

// Framing before the new text. Retained callers separately preserve the exact
// selected-but-unconsumed token ID; this operation never reconstructs that ID
// from the canonical transcript. TERMINATED means that ID already ends the
// prior turn; OPEN requires the source program to close it.
typedef enum loom_serve_text_chat_boundary_e {
  LOOM_SERVE_TEXT_CHAT_BOUNDARY_FRESH = 0,
  LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN = 1,
  LOOM_SERVE_TEXT_CHAT_BOUNDARY_TERMINATED = 2,
} loom_serve_text_chat_boundary_t;

// Frames and encodes the rendered prompt suffix beginning at prompt_offset in
// the shared source VM. Source receives the exact checked marker plan and
// returns token IDs plus one logical input span per included image. On success,
// out_tokens owns exact writable native-endian storage for input_shift prefix
// IDs followed by at most capacity encoded IDs. The caller fills any prefix
// before publishing immutable input. A null out_tokens validates and counts the
// same input without copying IDs. A source can report insufficient capacity
// with two empty buffers and a count above capacity. Only a count query
// repeats that call with capacity -1 to obtain the full count and spans. All
// outputs are empty on failure; no source VM references escape. Tokens and
// media spans use host_allocator. On failure |out_explained| identifies a
// primary message intended for the owner of the input.
iree_status_t loom_serve_text_chat_prepare_input(
    const loom_serve_text_chat_t* chat, iree_host_size_t prompt_offset,
    loom_serve_text_chat_input_format_t format,
    loom_serve_text_chat_boundary_t boundary, iree_host_size_t capacity,
    iree_host_size_t input_shift, iree_allocator_t host_allocator,
    iree_vm_buffer_t** out_tokens, iree_host_size_t* out_count,
    loom_serve_text_media_span_t** out_media_spans,
    iree_host_size_t* out_media_span_count, bool* out_explained);

// One validated chat request independent of its input transport.
typedef struct loom_serve_text_chat_t {
  // Source policy borrowed from the model for the request lifetime.
  const loom_serve_text_chat_policy_t* policy;
  // Owned source-validated request parameters, copied to model state at bind.
  iree_vm_buffer_t* options;
  // Source-rendered canonical prompt ending at its generation boundary.
  iree_string_builder_t prompt;
  // Incremental output owned by this request, independent of transport mode.
  struct {
    // Source state at the generation boundary, used for canonical history.
    int64_t initial_state;
    // Source-private current parser state.
    int64_t state;
    // Consumed byte frontier in the accumulated decoded response.
    iree_host_size_t cursor;
    // Ordered little-endian i64 triples (byte begin, byte end, tokenizer ID).
    // Each half-open span contains the special token's vocabulary spelling.
    iree_string_builder_t controls;
    // Byte offset of the first record not fully consumed by output_next.
    iree_host_size_t control_offset;
    // Answer bytes without source framing.
    iree_string_builder_t content;
    // Reasoning bytes without source framing.
    iree_string_builder_t reasoning;
  } output;
  // Maximum selected output tokens, including a terminal EOS prediction.
  // Preparation fits the deployment default to the input before admission.
  iree_host_size_t max_tokens;
  // Validated request options.
  loom_serve_text_request_flags_t flags;
  // Request-scoped grammar PDA for constrained response_format, or NULL.
  loom_serve_text_grammar_t* grammar;
  // Constrained output phase tracking across reasoning / content / tool tail.
  struct {
    loom_serve_text_constrained_mode_t mode;
    bool tools_enabled;
    bool tool_choice_required;
    const loom_runtime_vocab_mask_cache_t* vocab_cache;
    char closing_delimiter[64];
    uint8_t closing_delimiter_len;
    uint32_t* dynamic_mask;
  } constrained;
  // Owned JSON declarations for output parsing, empty when no tools apply.
  iree_string_view_t tool_schemas;
  // Host allocator owning request metadata and image descriptors.
  iree_allocator_t host_allocator;
  // Ordered inspected image occurrences through language admission.
  struct {
    // Number of populated image descriptors.
    iree_host_size_t count;
    // Allocated descriptor capacity.
    iree_host_size_t capacity;
    // Dynamically sized descriptors in message/part order.
    loom_serve_text_chat_image_t* values;
  } images;
  // Checked source projections in prompt order, independent of input storage.
  struct {
    // Number of committed projections.
    iree_host_size_t count;
    // Allocated projection capacity.
    iree_host_size_t capacity;
    // Owned source plans; no decoded pixels or device results are stored here.
    loom_serve_text_media_projection_t* values;
    // Owned concatenated source-private preprocessing metadata.
    iree_string_builder_t metadata;
  } projections;
} loom_serve_text_chat_t;

// Records a complete special token appended to the decoded response. Ordinary
// text that happens to spell a delimiter has no record. The terminal EOS is
// counted for usage but never belongs to the response.
iree_status_t loom_serve_text_chat_append_control(loom_serve_text_chat_t* chat,
                                                  int32_t token_id,
                                                  iree_host_size_t begin,
                                                  iree_host_size_t end);

// Returns whether |chat| still enforces per-token bitmask constraints
// (disarms once tool_choice matches tool_prefix and enters UNMASKED mode).
static inline bool loom_serve_text_chat_is_constrained(
    const loom_serve_text_chat_t* chat) {
  return chat && chat->grammar != NULL &&
         chat->constrained.mode != LOOM_SERVE_TEXT_CONSTRAINED_UNMASKED;
}

// Validates and renders the supported chat request. Unknown execution options
// fail instead of pretending to implement unsupported execution modes. Source
// policy interprets sampling, model_options and enable_thinking from the
// original body. request_id is a unique nonce for source-owned default seeds;
// an explicit seed can override it independently of row or session identity.
// model_name is the expected deployment route, independent of policy->name.
// COUNT_INPUT discards each compressed payload immediately after inspection.
// The caller may release the read-only body after this call. Source options
// can retain it independently. Failure releases partial storage and sets
// |out_failure| to the operation, history coordinates, and whether the
// primary message is an explanation for the caller.
iree_status_t loom_serve_text_chat_initialize(
    const loom_serve_text_chat_policy_t* policy, iree_string_view_t model_name,
    loom_serve_text_request_document_t document, uint64_t request_id,
    loom_serve_text_request_flags_t flags, iree_host_size_t default_max_tokens,
    iree_allocator_t host_allocator, loom_serve_text_chat_t* out_chat,
    loom_serve_text_request_failure_t* out_failure);
void loom_serve_text_chat_deinitialize(loom_serve_text_chat_t* chat);

// Releases the inspected frames and any skipped payloads once admission
// commits the prefix. The projection plan and its identities remain valid.
void loom_serve_text_chat_release_images(loom_serve_text_chat_t* chat);

// Infallibly initializes storage shared by chat and raw-completion request
// parsing. This does not render input or resolve source request options. The
// caller deinitializes out_chat after its parsing transaction completes.
void loom_serve_text_chat_initialize_storage(
    const loom_serve_text_chat_policy_t* policy,
    iree_host_size_t default_max_tokens, iree_allocator_t host_allocator,
    loom_serve_text_chat_t* out_chat);

// Resolves source-owned execution options from the complete original request.
// The initialized request retains the returned opaque buffer through row bind.
// Only input.require can supply a caller explanation for an options failure.
iree_status_t loom_serve_text_chat_resolve_options(loom_serve_text_chat_t* chat,
                                                   iree_vm_buffer_t* body,
                                                   uint64_t request_id,
                                                   bool* out_explained);

// Source output phase. Final text releases incomplete marker prefixes; complete
// tool syntax remains withheld for structured parsing in either phase.
typedef enum loom_serve_text_chat_output_phase_e {
  LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING = 0,
  LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE = 1,
} loom_serve_text_chat_output_phase_t;

// Model-neutral output channels. Hidden spans consume framing without exposing
// it on the wire. Source controls all model-specific delimiters and
// transitions.
typedef enum loom_serve_text_chat_output_kind_e {
  LOOM_SERVE_TEXT_CHAT_OUTPUT_HIDDEN = 0,
  LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT = 1,
  LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING = 2,
} loom_serve_text_chat_output_kind_t;

typedef struct loom_serve_text_chat_output_t {
  // True if this call consumed bytes; false means wait or parse the tool
  // suffix.
  bool advanced;
  // Whether a final output failure carries a source-authored explanation.
  bool has_explanation;
  // Destination of text; hidden spans have no visible bytes.
  loom_serve_text_chat_output_kind_t kind;
  // Borrowed response bytes, valid until the caller changes response storage.
  iree_string_view_t text;
} loom_serve_text_chat_output_t;

// Computes the active next-token constraint mask for |chat| given |response|
// accumulated so far (reasoning delimiter boundary mask in REASONING, grammar
// mask in CONTENT, or NULL in NONE or UNMASKED).
iree_status_t loom_serve_text_chat_compute_token_mask(
    loom_serve_text_chat_t* chat, iree_string_view_t response,
    const uint32_t** out_mask);

// Consumes one source-defined span and appends it to the request's channel.
// output_next(response, cursor, state, phase[, controls]) returns (kind, begin,
// end, state). Bounds are cursor <= begin <= end <= response.size; end advances
// the cursor, while [cursor, begin) is framing. No progress leaves parser state
// unchanged. Response is borrowed synchronously; published bytes are never
// retracted. scratch_allocator owns only temporary VM argument wrappers; all
// references to that storage retire before return, so it may be a batch arena.
iree_status_t loom_serve_text_chat_output_next(
    loom_serve_text_chat_t* chat, iree_string_view_t response,
    loom_serve_text_chat_output_phase_t phase,
    iree_allocator_t scratch_allocator,
    loom_serve_text_chat_output_t* out_output);

// Completed response metadata and the identity of its retained model state.
// The source environment outlives this value; request/body/response storage
// need not. The final unconsumed prediction belongs to the native endpoint.
typedef struct loom_serve_text_chat_completion_t {
  // Owned VM storage, including any backing aliased by the source result.
  iree_vm_buffer_t* storage;
  // Canonical transcript borrowing storage, not request or invocation memory.
  iree_string_view_t transcript;
  // Source authorization to reuse device state for this canonical transcript.
  // A truncated source construct can require replay despite valid wire output.
  bool reusable;
  // Immutable native int32 IDs consumed from position zero. Attached by the
  // session after successful generation, absent for policy-only completions.
  iree_vm_buffer_t* consumed_tokens;
  // Exact ordered media identity contributing to this completed history.
  loom_serve_text_chat_media_identity_t media;
} loom_serve_text_chat_completion_t;

// Releases a completed checkpoint; zero-initialized values are accepted.
void loom_serve_text_chat_completion_deinitialize(
    loom_serve_text_chat_completion_t* completion);

// Copies a completed checkpoint reference. Source and target may be released
// independently; transcript, consumed IDs and media remain immutable.
void loom_serve_text_chat_completion_retain(
    const loom_serve_text_chat_completion_t* source,
    loom_serve_text_chat_completion_t* out_completion);

// Whether the request extends both the canonical transcript and exact ordered
// media identity of a completed checkpoint.
bool loom_serve_text_chat_completion_is_prefix(
    const loom_serve_text_chat_completion_t* completion,
    const loom_serve_text_chat_t* chat);

// Reusable completion formatting buffers, exclusively borrowed for one call.
// A service shares one instance across its rows. No views into this storage
// escape into completed histories; only capacity survives between calls.
typedef struct loom_serve_text_chat_scratch_t {
  // Standard function records returned by the source parser.
  iree_string_builder_t parsed;
  // Canonical model-format tool fragments used to construct retained history.
  iree_string_builder_t rendered;
  // Decoded JSON arguments of the current generated function call.
  iree_string_builder_t arguments;
} loom_serve_text_chat_scratch_t;

// Owner of a failed generated-response translation step. Coordinates are
// meaningful only for the stages that name them and never reference response
// bytes. This record is safe to retain after the source status is consumed.
typedef enum loom_serve_text_chat_completion_failure_stage_e {
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_NONE = 0,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_OUTPUT_NEXT,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_PARSE_TOOLS,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORDS,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORD,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_RENDER_TOOL,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_COMPLETE_TEXT,
  LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_MEDIA_IDENTITY,
} loom_serve_text_chat_completion_failure_stage_t;

typedef struct loom_serve_text_chat_completion_failure_t {
  // Native failure code, independent of the source-authored status message.
  iree_status_code_t code;
  // Translation owner that produced or received the failure.
  loom_serve_text_chat_completion_failure_stage_t stage;
  // Absolute beginning of the suffix passed to parse_tools.
  iree_host_size_t response_offset;
  // Zero-based returned call ordinal for record-local failures.
  iree_host_size_t call_ordinal;
  // The returned status has a primary explanation authored for this response.
  // The coordinates remain independent of its contents and lifetime.
  bool has_explanation;
} loom_serve_text_chat_completion_failure_t;

// Initializes empty builders; backing grows lazily and is reused by completion.
void loom_serve_text_chat_scratch_initialize(
    iree_allocator_t host_allocator,
    loom_serve_text_chat_scratch_t* out_scratch);
void loom_serve_text_chat_scratch_deinitialize(
    loom_serve_text_chat_scratch_t* scratch);

// Invokes source parsing of the generated suffix into typed function calls.
// Returns the source-owned canonical completed transcript and replaces the
// reusable tool_calls table with owned validated records. Transport encoding
// consumes that table only after this entire transaction succeeds.
// Finishes output parsing before translating the remaining structured suffix.
// Plain text responses produce an empty table. Source parser failures never
// submit a partial executable call to the agent.
// truncated identifies a token-limit stop, allowing source to omit an
// unfinished call. The original response still determines canonical history
// reusability.
//
// Success releases tool declarations and replaces the prior completion. Failure
// leaves completion unchanged and tool_calls empty. out_failure receives the
// content-free owning stage and only coordinates available at that boundary;
// it is empty on success. The checkpoint validates subsequent client history;
// it does not replace original generated tokens in device state.
//
// scratch_allocator owns call-local argument wrappers only. Retained history
// uses the request's host allocator, independent of temporary formatting work.
// scratch is reset on entry and may be reused immediately after return.
iree_status_t loom_serve_text_chat_complete(
    loom_serve_text_chat_t* chat, iree_string_view_t response, bool truncated,
    uint64_t request_id, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* scratch, iree_allocator_t scratch_allocator,
    loom_serve_text_chat_completion_t* inout_completion,
    loom_serve_text_chat_completion_failure_t* out_failure);

// Appends one SSE chat event. Delta is already serialized JSON; finish_reason
// is empty for nonterminal events. Requested usage is null until the final
// usage-only chunk, emitted by chat_usage.
iree_status_t loom_serve_text_chat_event(
    const loom_serve_text_response_t* response, iree_string_view_t delta,
    iree_string_view_t finish_reason, iree_string_builder_t* output);
iree_status_t loom_serve_text_chat_usage(
    const loom_serve_text_response_t* response, iree_string_builder_t* output);

// Appends a complete JSON chat response, without HTTP headers. Content is
// decoded answer text; reasoning is independently decoded thought text and is
// omitted from the wire when empty. tool_calls is the validated table or NULL
// when no tools were produced. Nonstreamed completions always include usage.
iree_status_t loom_serve_text_chat_response(
    const loom_serve_text_response_t* response, iree_string_view_t content,
    iree_string_view_t reasoning,
    const loom_serve_text_tool_calls_t* tool_calls,
    iree_string_view_t finish_reason, iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_CHAT_H_
