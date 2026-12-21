// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PROGRAM_INPUT_H_
#define LOOM_RUNTIME_PROGRAM_INPUT_H_

#include "iree/tokenizer/tokenizer.h"
#include "iree/vm/environment.h"
#include "iree/vm/module.h"
#include "iree/vm/sync.h"

#ifdef __cplusplus
extern "C" {
#endif

// Storage option for the Loom encode imports. Only the tokenizer flags
// in the low bits are passed to the tokenizer.
enum { LOOM_RUNTIME_INPUT_ENCODE_FLAG_ALLOW_SHORT_BUFFER = 1u << 16 };

// Each byte range is a little-endian u32 (tag, start, length) triple.
enum { LOOM_RUNTIME_INPUT_MARKER_SIZE = 3 * sizeof(uint32_t) };

// Checks the order, extent and UTF-8 boundaries of model-authored ranges.
iree_status_t loom_runtime_input_validate_controls(
    iree_string_view_t text, iree_const_byte_span_t controls);

// Synchronous model-input capabilities, with no model policy or device access.
// The "input" module exports:
//   buffer_at(index ordinal, index count, view<[count]xref<vm.buffer>>)
//       -> buffer
//   require(i32 condition, buffer diagnostic)
//   encode(buffer text, i32 flags, i64 capacity)
//       -> (buffer little_endian_ids, i64 count)
//   encode_marked(buffer text, i32 flags, i64 capacity, buffer markers)
//       -> (buffer little_endian_ids, i64 count)
//   encode_prompt(buffer text, i32 flags, i64 capacity, buffer controls)
//       -> (buffer little_endian_ids, i64 count)
//   decode(buffer little_endian_ids, i32 flags, i64 byte_capacity)
//       -> (buffer text, i64 byte_length)
//   lookup(buffer token) -> i32 id
// encode retains at most capacity IDs and returns a zero-padded capacity*4
// byte buffer plus its live count. ALLOW_SHORT_BUFFER (65536) permits any
// length from count to capacity in whole ID slots, with unused slots still
// zeroed. The ID sequence and count are independent of this storage option.
// A capacity of -1 measures the complete input with the same flags, returning
// an empty ID buffer and the exact count. Other negative capacities are
// invalid. Measurements, small prefixes, and complete ByteLevel encodes can
// start with a streaming window. Encoder workspace may grow for text that
// must be processed together.
//
// Tokenizer flags use iree_tokenizer_encode_flags_t.
// ADD_SPECIAL_TOKENS (4) enables tokenizer-defined framing, and
// NO_SPECIAL_TOKEN_MATCHING (8) encodes literal special-token spellings as
// ordinary text. Zero selects raw encoding with special-token matching. Every
// call starts a fresh input; AT_INPUT_START is implicit and TRACK_OFFSETS has
// no result channel in this ID-only capability. Other flag bits are rejected.
// A caller requiring the entire text requests one more ID than its limit and
// rejects a returned count above that limit instead of accepting truncation.
//
// encode_marked performs the same encoding and translates a read/write
// table disjoint from the text. Each little-endian u32 (tag, start, length)
// triple selects a nonempty input byte range, ordered and non-overlapping.
// On success start and length are output token positions and counts. Each
// range must cover whole, consecutive pre-normalization matches of the same
// ID and byte width. A partial, missing, or truncated match yields (tag, 0,
// 0). Tags are opaque. The returned count must fit u32. The table is only
// usable on success. Measurement resolves markers without retaining IDs.
//
// encode_prompt uses the same table and capacity conventions. Each range
// must name a whole UTF-8 spelling with a vocabulary ID (as in lookup).
// It emits exactly that ID, independent of the token's matching attributes.
// Each nonempty gap is one literal input with NO_SPECIAL_TOKEN_MATCHING.
// Framing comes from the source, so ADD_SPECIAL_TOKENS is invalid. Only
// source-authored controls belong in the table. An empty table keeps the
// whole prompt literal. An omitted control in a bounded prefix resolves to
// (tag, 0, 0). All spellings must exist even when measuring or truncating.
//
// decode consumes every ID and returns a zero-padded byte_capacity buffer with
// its live UTF-8 byte length. Insufficient capacity fails with
// RESOURCE_EXHAUSTED; it never returns partial text. Flags use
// iree_tokenizer_decode_flags_t: SKIP_SPECIAL_TOKENS (1) omits special tokens;
// zero retains them. Other flag bits, partial I32 words, and IDs absent from
// the vocabulary are rejected. Every call starts fresh decoder state, including
// tokenizer-defined leading space handling. Callers pass only live IDs,
// excluding encode's padding. lookup returns -1 for missing vocabulary tokens.
// buffer_at selects an owning buffer reference from a borrowed read-only
// selection. The selected storage survives retirement of the input span.
// An index outside the span fails with OUT_OF_RANGE.
//
// require propagates INVALID_ARGUMENT with the source diagnostic when condition
// is zero. The environment and optional tokenizer are borrowed for the module
// lifetime. buffer_at and require work without a tokenizer.
// Encoding, decoding, and lookup then fail with FAILED_PRECONDITION. No
// request bytes are retained after a call. On failure *out_module is NULL.
iree_status_t loom_runtime_input_module_create(
    iree_vm_environment_t* environment, const iree_tokenizer_t* tokenizer,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module);

// Invokes one policy function for a single request. Only input.require can
// explain a source failure to that caller. All other failures, including
// failures of other input imports, leave |out_explained| false. The original
// status always transfers to the owner. The owner serializes use of this
// invocation and its private input module for the duration of the call.
iree_status_t loom_runtime_input_invoke(iree_vm_module_t* module,
                                        iree_vm_invocation_t* invocation,
                                        iree_vm_function_t function,
                                        iree_vm_variant_span_t arguments,
                                        iree_vm_variant_span_t results,
                                        bool* out_explained);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PROGRAM_INPUT_H_
