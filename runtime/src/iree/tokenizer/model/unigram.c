// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/model/unigram.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/vocab/vocab_trie.h"

// Viterbi keeps one best incoming edge per byte position. When the entire
// segment and its output fit, those edges form a dense predecessor table.
// Otherwise a rolling frontier holds future edges. Each settled edge joins
// a tree rooted at the last published token. Vocabulary width bounds the
// frontier, while ambiguous paths may grow in the encoder's workspace.
#define IREE_TOKENIZER_UNIGRAM_NO_NODE UINT32_MAX

typedef struct iree_tokenizer_unigram_edge_t {
  // Cumulative score in forward traversal order.
  double score;
  // Vocabulary or configured unknown ID.
  iree_tokenizer_token_id_t token_id;
  // Predecessor byte position or path node, or NO_NODE for an unreached end.
  uint32_t parent;
} iree_tokenizer_unigram_edge_t;

enum iree_tokenizer_unigram_node_kind_e {
  IREE_TOKENIZER_UNIGRAM_NODE_TOKEN = 0,
  IREE_TOKENIZER_UNIGRAM_NODE_RUN,
  IREE_TOKENIZER_UNIGRAM_NODE_SCALAR,
};

typedef struct iree_tokenizer_unigram_node_t {
  // Logical transformed-input position after the last piece in this node.
  iree_host_size_t end;
  // Predecessor index, or the next free index when the node is retired.
  uint32_t parent;
  // XOR of the indices of settled children.
  uint32_t child_xor;
  union {
    // Vocabulary edge, including a literal spelling of the unknown token.
    iree_tokenizer_token_id_t token_id;
    // Synthetic unknown scalar, owned independently of the input.
    uint8_t unknown_bytes[IREE_UNICODE_UTF8_MAX_BYTE_LENGTH];
  };
  // Settled children plus frontier edges. Each byte length contributes at
  // most one edge, bounded by the uint16_t vocabulary spelling length.
  uint16_t child_count;
  // One piece, repeated copies of one ID, or a synthetic unknown scalar.
  // The parent and this node delimit the bytes represented by each form.
  uint8_t kind;
} iree_tokenizer_unigram_node_t;
static_assert(sizeof(iree_tokenizer_unigram_node_t) <= 24,
              "Unigram path nodes must fit in 24 bytes");

typedef struct iree_tokenizer_unigram_model_t {
  // Immutable model interface.
  iree_tokenizer_model_t base;
  // Allocator owning the model and its trie.
  iree_allocator_t allocator;
  // Borrowed immutable vocabulary, which outlives the model.
  const iree_tokenizer_vocab_t* vocab;
  // Owned prefix lookup table.
  iree_tokenizer_vocab_trie_t* trie;
  // Configured unknown ID, or INVALID when unknown transitions are forbidden.
  iree_tokenizer_token_id_t unknown_id;
  // Every byte has a fallback ID, so no later byte can prevent expansion.
  bool complete_byte_fallback;
  // Score of a character-level unknown transition.
  double unknown_score;
  // Output policy for selected unknown pieces.
  iree_tokenizer_unigram_flags_t flags;
  // Edge slots available when the inline tree storage is idle.
  uint32_t dense_capacity;
  // Byte value to fallback token ID, or INVALID for absent byte tokens.
  iree_tokenizer_token_id_t byte_to_token[256];
  // Maximum token bytes, with room for one complete Unicode scalar.
  iree_host_size_t lookahead;
  // Number of future-end slots and initial inline path nodes.
  iree_host_size_t frontier_capacity;
  // State slab offset of the initial settled path nodes.
  iree_host_size_t nodes_offset;
  // State slab offset of retained input suffix storage (twice lookahead).
  iree_host_size_t suffix_offset;
  // State slab offset of inline fused-unknown storage (lookahead bytes).
  iree_host_size_t unknown_offset;
} iree_tokenizer_unigram_model_t;

typedef struct iree_tokenizer_unigram_state_t {
  // Model dispatch interface; the model outlives this state.
  iree_tokenizer_model_state_t base;
  // Caller-controlled policy for path and output storage growth.
  iree_allocator_t workspace_allocator;
  // Inline or owned pool; all tree links are indices across reallocation.
  iree_tokenizer_unigram_node_t* nodes;
  // Allocated node slots, retained across reset.
  iree_host_size_t node_capacity;
  // Initialized slots at the high-water mark of this segment.
  uint32_t node_count;
  // First reusable node, or NO_NODE.
  uint32_t free_head;
  // Last published path node, or NO_NODE between segments.
  uint32_t root;
  union {
    // Settled node at the next scalar start while a root is live.
    uint32_t current;
    // Leading slots that may contain stale parents between segments.
    uint32_t dirty_edges;
  };
  // Start of retained suffix bytes in the bounded inline suffix allocation.
  iree_host_size_t suffix_start;
  // Number of retained input bytes awaiting further lookahead.
  iree_host_size_t suffix_length;
  // Inline or owned spelling awaiting vocabulary lookup or byte expansion.
  uint8_t* unknown_bytes;
  // Allocated unknown bytes, retained across reset.
  iree_host_size_t unknown_capacity;
  // Buffered spelling bytes. Nonzero while an unknown run awaits output.
  iree_host_size_t unknown_length;
  // First byte of the selected unknown run in logical input coordinates.
  iree_host_size_t unknown_start;
  // Next buffered byte to emit, including across changes in output credit.
  iree_host_size_t unknown_cursor;
  // Single output ID, or INVALID while byte expansion remains possible.
  iree_tokenizer_token_id_t unknown_token;
  // Whether the run is closed and its output representation has been selected.
  bool unknown_ready;
  // Ring position of the current score, from zero through lookahead.
  uint16_t frontier_slot;
  // Rolling frontier followed by inline path nodes, or a dense edge table
  // covering both regions. Suffix and unknown byte buffers follow them.
  iree_tokenizer_unigram_edge_t frontier[];
} iree_tokenizer_unigram_state_t;

static const iree_tokenizer_model_vtable_t iree_tokenizer_unigram_model_vtable;

static const iree_tokenizer_unigram_model_t* iree_tokenizer_unigram_model(
    const iree_tokenizer_unigram_state_t* state) {
  return (const iree_tokenizer_unigram_model_t*)state->base.model;
}

static iree_tokenizer_unigram_node_t* iree_tokenizer_unigram_inline_nodes(
    iree_tokenizer_unigram_state_t* state) {
  const iree_tokenizer_unigram_model_t* model =
      iree_tokenizer_unigram_model(state);
  return (iree_tokenizer_unigram_node_t*)((uint8_t*)state +
                                          model->nodes_offset);
}

static uint8_t* iree_tokenizer_unigram_suffix(
    iree_tokenizer_unigram_state_t* state) {
  return (uint8_t*)state + iree_tokenizer_unigram_model(state)->suffix_offset;
}

static uint8_t* iree_tokenizer_unigram_inline_unknown(
    iree_tokenizer_unigram_state_t* state) {
  return (uint8_t*)state + iree_tokenizer_unigram_model(state)->unknown_offset;
}

// Reset invalidates all live indices without walking or clearing the pool.
// Grown allocations remain owned and reusable by this encoder.
static void iree_tokenizer_unigram_state_reset(
    iree_tokenizer_model_state_t* base_state) {
  iree_tokenizer_unigram_state_t* state =
      (iree_tokenizer_unigram_state_t*)base_state;
  // A fresh zero-initialized state or an interrupted stream has no clean
  // frontier. Between segments the recorded extent survives reset.
  if (state->root != IREE_TOKENIZER_UNIGRAM_NO_NODE) {
    state->root = IREE_TOKENIZER_UNIGRAM_NO_NODE;
    state->dirty_edges =
        (uint32_t)iree_tokenizer_unigram_model(state)->frontier_capacity;
  }
  state->suffix_start = 0;
  state->suffix_length = 0;
  state->unknown_length = 0;
  state->unknown_cursor = 0;
  state->unknown_ready = false;
}

static void iree_tokenizer_unigram_state_initialize(
    const iree_tokenizer_model_t* base_model, void* storage,
    iree_allocator_t workspace_allocator,
    iree_tokenizer_model_state_t** out_state) {
  iree_tokenizer_unigram_state_t* state =
      (iree_tokenizer_unigram_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.model = base_model;
  state->workspace_allocator = workspace_allocator;
  state->nodes = iree_tokenizer_unigram_inline_nodes(state);
  state->node_capacity = iree_tokenizer_unigram_model(state)->frontier_capacity;
  state->unknown_bytes = iree_tokenizer_unigram_inline_unknown(state);
  state->unknown_capacity = iree_tokenizer_unigram_model(state)->lookahead;
  iree_tokenizer_unigram_state_reset(&state->base);
  *out_state = &state->base;
}

static void iree_tokenizer_unigram_state_deinitialize(
    iree_tokenizer_model_state_t* base_state) {
  iree_tokenizer_unigram_state_t* state =
      (iree_tokenizer_unigram_state_t*)base_state;
  if (state->nodes != iree_tokenizer_unigram_inline_nodes(state)) {
    iree_allocator_free(state->workspace_allocator, state->nodes);
  }
  if (state->unknown_bytes != iree_tokenizer_unigram_inline_unknown(state)) {
    iree_allocator_free(state->workspace_allocator, state->unknown_bytes);
  }
}

static void iree_tokenizer_unigram_begin(iree_tokenizer_unigram_state_t* state,
                                         iree_host_size_t position) {
  state->node_count = 1;
  state->free_head = IREE_TOKENIZER_UNIGRAM_NO_NODE;
  state->root = 0;
  state->current = 0;
  state->nodes[0] = (iree_tokenizer_unigram_node_t){
      .end = position,
      .parent = IREE_TOKENIZER_UNIGRAM_NO_NODE,
  };
  state->frontier_slot = 0;
}

// Reuse the intermediate slot of two identical settled edges. The parent
// has already offered every edge. If its only child is the current node,
// no competing path or frontier score refers to that intermediate position.
// All references to the current node and its end stay valid.
static uint32_t iree_tokenizer_unigram_compact_path(
    iree_tokenizer_unigram_state_t* state) {
  iree_tokenizer_unigram_node_t* child = &state->nodes[state->current];
  const uint32_t index = child->parent;
  if (index == IREE_TOKENIZER_UNIGRAM_NO_NODE || index == state->root) {
    return IREE_TOKENIZER_UNIGRAM_NO_NODE;
  }
  const iree_tokenizer_unigram_node_t* parent = &state->nodes[index];
  if (parent->child_count != 1 ||
      parent->kind == IREE_TOKENIZER_UNIGRAM_NODE_SCALAR ||
      child->kind == IREE_TOKENIZER_UNIGRAM_NODE_SCALAR ||
      parent->token_id != child->token_id ||
      child->token_id == iree_tokenizer_unigram_model(state)->unknown_id) {
    return IREE_TOKENIZER_UNIGRAM_NO_NODE;
  }
  // Replace one settled child in the grandparent's XOR. Its count is
  // unchanged, and each copy of the spelling has the same byte width.
  state->nodes[parent->parent].child_xor ^= index ^ state->current;
  child->parent = parent->parent;
  child->kind = IREE_TOKENIZER_UNIGRAM_NODE_RUN;
  return index;
}

static iree_status_t iree_tokenizer_unigram_allocate_node(
    iree_tokenizer_unigram_state_t* state, uint32_t* out_index) {
  if (state->free_head != IREE_TOKENIZER_UNIGRAM_NO_NODE) {
    *out_index = state->free_head;
    state->free_head = state->nodes[*out_index].parent;
    return iree_ok_status();
  }
  if (state->node_count == state->node_capacity) {
    // With no retired slots the most recently settled node is still live.
    uint32_t index = iree_tokenizer_unigram_compact_path(state);
    if (index != IREE_TOKENIZER_UNIGRAM_NO_NODE) {
      *out_index = index;
      return iree_ok_status();
    }
    if (state->node_capacity == UINT32_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "Unigram path node index capacity exhausted");
    }
    iree_host_size_t capacity = state->node_capacity > UINT32_MAX / 2
                                    ? UINT32_MAX
                                    : state->node_capacity * 2;
    if (state->nodes == iree_tokenizer_unigram_inline_nodes(state)) {
      iree_tokenizer_unigram_node_t* nodes = NULL;
      IREE_RETURN_IF_ERROR(iree_allocator_malloc_array_uninitialized(
          state->workspace_allocator, capacity, sizeof(*nodes),
          (void**)&nodes));
      memcpy(nodes, state->nodes, state->node_count * sizeof(*nodes));
      state->nodes = nodes;
    } else {
      IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
          state->workspace_allocator, capacity, sizeof(*state->nodes),
          (void**)&state->nodes));
    }
    state->node_capacity = capacity;
  }
  *out_index = state->node_count++;
  return iree_ok_status();
}

static void iree_tokenizer_unigram_free_node(
    iree_tokenizer_unigram_state_t* state, uint32_t index) {
  state->nodes[index].parent = state->free_head;
  state->free_head = index;
}

// Called only after a start has offered all its edges. Losing its last
// child can release an arbitrarily long chain of predecessors.
static void iree_tokenizer_unigram_retire(iree_tokenizer_unigram_state_t* state,
                                          uint32_t index) {
  while (index != state->root && state->nodes[index].child_count == 0) {
    uint32_t parent = state->nodes[index].parent;
    --state->nodes[parent].child_count;
    state->nodes[parent].child_xor ^= index;
    iree_tokenizer_unigram_free_node(state, index);
    index = parent;
  }
}

// Each edge spans at most the lookahead, one less than the ring capacity.
// Only the path nodes need absolute positions.
static inline iree_host_size_t iree_tokenizer_unigram_next_slot(
    const iree_tokenizer_unigram_state_t* state, iree_host_size_t length) {
  iree_host_size_t capacity =
      iree_tokenizer_unigram_model(state)->frontier_capacity;
  iree_host_size_t slot = state->frontier_slot + length;
  return slot < capacity ? slot : slot - capacity;
}

// An equal score keeps the earliest start. In the rolling frontier the
// winning edge also owns a reference to its predecessor in the tree.
static inline bool iree_tokenizer_unigram_offer(
    iree_tokenizer_unigram_state_t* state, bool dense, uint32_t parent,
    iree_host_size_t length, iree_tokenizer_token_id_t token_id, double score) {
  iree_host_size_t destination =
      dense ? parent + length : iree_tokenizer_unigram_next_slot(state, length);
  iree_tokenizer_unigram_edge_t* edge = &state->frontier[destination];
  if (edge->parent != IREE_TOKENIZER_UNIGRAM_NO_NODE) {
    if (!(score > edge->score)) {
      return false;
    }
    if (!dense) {
      --state->nodes[edge->parent].child_count;
      iree_tokenizer_unigram_retire(state, edge->parent);
    }
  }
  if (!dense) {
    ++state->nodes[parent].child_count;
  }
  *edge = (iree_tokenizer_unigram_edge_t){
      .score = score, .token_id = token_id, .parent = parent};
  return true;
}

// No later start can contribute to the next scalar end. Transfer the
// frontier reference to a settled child. A synthetic unknown can reach
// only this end, so its bytes are still available in the current input.
static iree_status_t iree_tokenizer_unigram_settle(
    iree_tokenizer_unigram_state_t* state, iree_host_size_t width,
    iree_host_size_t end, const uint8_t* unknown_bytes) {
  iree_tokenizer_unigram_retire(state, state->current);
  state->frontier_slot =
      (uint16_t)iree_tokenizer_unigram_next_slot(state, width);
  iree_tokenizer_unigram_edge_t* edge = &state->frontier[state->frontier_slot];
  uint32_t index;
  IREE_RETURN_IF_ERROR(iree_tokenizer_unigram_allocate_node(state, &index));
  state->nodes[index] = (iree_tokenizer_unigram_node_t){
      .end = end,
      .parent = edge->parent,
      .token_id = edge->token_id,
      .kind = IREE_TOKENIZER_UNIGRAM_NODE_TOKEN,
  };
  if (unknown_bytes) {
    state->nodes[index].kind = IREE_TOKENIZER_UNIGRAM_NODE_SCALAR;
    memcpy(state->nodes[index].unknown_bytes, unknown_bytes, width);
  }
  state->nodes[edge->parent].child_xor ^= index;
  state->current = index;
  edge->parent = IREE_TOKENIZER_UNIGRAM_NO_NODE;
  return iree_ok_status();
}

// Both layouts examine the same edges in the same order. Inlining lets the
// dense loop drop the tree and second span. A stream can use that span for
// a new arrival following a retained suffix, copying only a split scalar.
static IREE_ATTRIBUTE_ALWAYS_INLINE iree_status_t iree_tokenizer_unigram_step(
    iree_tokenizer_unigram_state_t* state, iree_string_view_t first,
    iree_string_view_t second, bool dense, uint32_t slot,
    iree_host_size_t position, iree_host_size_t* out_width) {
  const iree_tokenizer_unigram_model_t* model =
      iree_tokenizer_unigram_model(state);
  uint32_t parent = dense ? slot : state->current;
  double score = state->frontier[slot].score;
  const uint8_t* bytes = (const uint8_t*)first.data;
  uint8_t joined[IREE_UNICODE_UTF8_MAX_BYTE_LENGTH];
  iree_host_size_t width = 1;
  if (bytes[0] >= 0x80) {
    width = iree_unicode_utf8_sequence_length(bytes[0]);
    if (IREE_UNLIKELY(width > first.size)) {
      if (width - first.size > second.size) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "Unigram input ends inside UTF-8 at byte %" PRIhsz, position);
      }
      memcpy(joined, first.data, first.size);
      memcpy(joined + first.size, second.data, width - first.size);
      bytes = joined;
    }
    if (!iree_unicode_utf8_is_valid_sequence(bytes, width)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Unigram input is not UTF-8 at byte %" PRIhsz,
                              position);
    }
  }
  iree_tokenizer_trie_cursor_t cursor;
  iree_tokenizer_trie_cursor_reset(&cursor, model->trie);
  bool has_scalar = false;
  for (iree_host_size_t i = 0; i < first.size + second.size; ++i) {
    uint8_t byte =
        (uint8_t)(i < first.size ? first.data[i] : second.data[i - first.size]);
    if (!iree_tokenizer_trie_cursor_advance(&cursor, byte)) {
      break;
    }
    int32_t token_id = iree_tokenizer_trie_cursor_token_id(&cursor);
    if (token_id >= 0) {
      iree_host_size_t length = iree_tokenizer_trie_cursor_depth(&cursor);
      iree_tokenizer_unigram_offer(
          state, dense, parent, length, token_id,
          score + iree_tokenizer_vocab_token_score(model->vocab, token_id));
      has_scalar |= length == width;
    }
  }
  bool unknown =
      !has_scalar && iree_tokenizer_unigram_offer(state, dense, parent, width,
                                                  model->unknown_id,
                                                  score + model->unknown_score);
  if (unknown && model->unknown_id == IREE_TOKENIZER_TOKEN_ID_INVALID) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Unigram encountered unknown input without an "
                            "unknown token at byte %" PRIhsz,
                            position);
  }
  *out_width = width;
  return dense ? iree_ok_status()
               : iree_tokenizer_unigram_settle(state, width, position + width,
                                               unknown ? bytes : NULL);
}

// One unavailable byte rules out expansion of the entire fused spelling.
static bool iree_tokenizer_unigram_can_expand(
    const iree_tokenizer_unigram_model_t* model, const uint8_t* bytes,
    iree_host_size_t length) {
  if (model->complete_byte_fallback) {
    return true;
  }
  if (iree_any_bit_set(model->flags,
                       IREE_TOKENIZER_UNIGRAM_FLAG_NO_BYTE_FALLBACK)) {
    return false;
  }
  iree_host_size_t i = 0;
  while (i < length &&
         model->byte_to_token[bytes[i]] != IREE_TOKENIZER_TOKEN_ID_INVALID) {
    ++i;
  }
  return i == length;
}

// A winning run of unknown edges can still name a single vocabulary piece.
// The full spelling is available whenever the run fits within lookahead.
// Longer runs may already have released bytes and cannot match.
static IREE_ATTRIBUTE_NOINLINE iree_tokenizer_token_id_t
iree_tokenizer_unigram_resolve_unknown(
    const iree_tokenizer_unigram_model_t* model, const uint8_t* bytes,
    iree_host_size_t run_length, iree_tokenizer_token_id_t fallback) {
  if (run_length <= model->lookahead) {
    int32_t token_id = iree_tokenizer_vocab_lookup_model_token(
        model->vocab, iree_make_string_view((const char*)bytes, run_length));
    if (token_id != IREE_TOKENIZER_TOKEN_ID_INVALID) {
      return token_id;
    }
  }
  return fallback;
}

static iree_status_t iree_tokenizer_unigram_append_unknown(
    iree_tokenizer_unigram_state_t* state,
    const iree_tokenizer_unigram_node_t* node) {
  const iree_tokenizer_unigram_model_t* model =
      iree_tokenizer_unigram_model(state);
  // The vocabulary spelling of the unknown ID itself can win a scored edge.
  iree_string_view_t piece =
      node->kind == IREE_TOKENIZER_UNIGRAM_NODE_SCALAR
          ? iree_make_string_view((const char*)node->unknown_bytes,
                                  node->end - state->nodes[state->root].end)
          : iree_tokenizer_vocab_token_text(model->vocab, node->token_id);
  if (state->unknown_token == IREE_TOKENIZER_TOKEN_ID_INVALID &&
      !iree_tokenizer_unigram_can_expand(model, (const uint8_t*)piece.data,
                                         piece.size)) {
    state->unknown_token = model->unknown_id;
  }
  // A fused spelling may still resolve to a vocabulary ID even if one byte
  // is missing. Beyond the longest spelling only the span can change.
  if (state->unknown_token != IREE_TOKENIZER_TOKEN_ID_INVALID &&
      node->end - state->unknown_start > model->lookahead) {
    return iree_ok_status();
  }
  // Each buffered byte belongs to the span [unknown_start, node->end).
  iree_host_size_t length = state->unknown_length + piece.size;
  if (length > state->unknown_capacity) {
    if (state->unknown_bytes == iree_tokenizer_unigram_inline_unknown(state)) {
      iree_host_size_t capacity = iree_max(length, state->unknown_capacity * 2);
      uint8_t* bytes = NULL;
      IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
          state->workspace_allocator, capacity, (void**)&bytes));
      memcpy(bytes, state->unknown_bytes, state->unknown_length);
      state->unknown_bytes = bytes;
      state->unknown_capacity = capacity;
    } else {
      IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
          state->workspace_allocator, length, 1, &state->unknown_capacity,
          (void**)&state->unknown_bytes));
    }
  }
  memcpy(state->unknown_bytes + state->unknown_length, piece.data, piece.size);
  state->unknown_length = length;
  return iree_ok_status();
}

static void iree_tokenizer_unigram_close_unknown(
    iree_tokenizer_unigram_state_t* state) {
  state->unknown_token = iree_tokenizer_unigram_resolve_unknown(
      iree_tokenizer_unigram_model(state), state->unknown_bytes,
      state->nodes[state->root].end - state->unknown_start,
      state->unknown_token);
  state->unknown_ready = true;
}

static void iree_tokenizer_unigram_emit(iree_tokenizer_token_output_t output,
                                        iree_host_size_t* count,
                                        iree_tokenizer_token_id_t token_id,
                                        iree_host_size_t start,
                                        iree_host_size_t end) {
  output.token_ids[*count] = token_id;
  if (output.token_offsets) {
    output.token_offsets[*count] = (iree_tokenizer_offset_t){start, end};
  }
  ++*count;
}

// With at least one output slot, emit a whole-run ID or expand as many
// bytes as fit. Returns how many spelling bytes were retired.
static IREE_ATTRIBUTE_NOINLINE iree_host_size_t
iree_tokenizer_unigram_emit_unknown(const iree_tokenizer_unigram_model_t* model,
                                    iree_tokenizer_token_output_t output,
                                    iree_host_size_t* count,
                                    const uint8_t* bytes,
                                    iree_host_size_t length,
                                    iree_tokenizer_token_id_t token_id,
                                    iree_host_size_t start,
                                    iree_host_size_t end) {
  if (token_id != IREE_TOKENIZER_TOKEN_ID_INVALID) {
    iree_tokenizer_unigram_emit(output, count, token_id, start, end);
    return length;
  }
  length = iree_min(length, output.capacity - *count);
  for (iree_host_size_t i = 0; i < length; ++i) {
    iree_tokenizer_unigram_emit(output, count, model->byte_to_token[bytes[i]],
                                start, end);
  }
  return length;
}

static void iree_tokenizer_unigram_drain_unknown(
    iree_tokenizer_unigram_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* count) {
  state->unknown_cursor += iree_tokenizer_unigram_emit_unknown(
      iree_tokenizer_unigram_model(state), output, count,
      state->unknown_bytes + state->unknown_cursor,
      state->unknown_length - state->unknown_cursor, state->unknown_token,
      state->unknown_start, state->nodes[state->root].end);
  if (state->unknown_cursor == state->unknown_length) {
    state->unknown_length = 0;
    state->unknown_cursor = 0;
    state->unknown_ready = false;
  }
}

static iree_status_t iree_tokenizer_unigram_publish(
    iree_tokenizer_unigram_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* count) {
  const iree_tokenizer_unigram_model_t* model =
      iree_tokenizer_unigram_model(state);
  iree_status_t status = iree_ok_status();
  while (*count < output.capacity && iree_status_is_ok(status)) {
    if (state->unknown_ready) {
      iree_tokenizer_unigram_drain_unknown(state, output, count);
      continue;
    }
    iree_tokenizer_unigram_node_t* root = &state->nodes[state->root];
    if (root->child_count != 1) {
      break;
    }
    // The path to the current node is settled and reachable from the root.
    // A sole child must lie on that path, so the XOR identifies a real node
    // and every future end shares this prefix.
    uint32_t child = root->child_xor;
    const iree_tokenizer_unigram_node_t* node = &state->nodes[child];
    const bool single_token = node->kind == IREE_TOKENIZER_UNIGRAM_NODE_TOKEN &&
                              node->token_id != model->unknown_id;
    const bool unknown =
        !single_token && node->kind != IREE_TOKENIZER_UNIGRAM_NODE_RUN;
    if (state->unknown_length && !unknown) {
      iree_tokenizer_unigram_close_unknown(state);
      continue;
    }
    if (IREE_LIKELY(single_token)) {
      iree_tokenizer_unigram_emit(output, count, node->token_id, root->end,
                                  node->end);
    } else if (node->kind == IREE_TOKENIZER_UNIGRAM_NODE_RUN) {
      // The root is the last published position. Advance it within the
      // run so even one output slot can resume with exact byte offsets.
      const iree_host_size_t width =
          iree_tokenizer_vocab_tokens(model->vocab)[node->token_id]
              .string_length;
      do {
        iree_tokenizer_unigram_emit(output, count, node->token_id, root->end,
                                    root->end + width);
        root->end += width;
      } while (root->end < node->end && *count < output.capacity);
      if (root->end != node->end) {
        break;
      }
    } else {
      if (!state->unknown_length) {
        state->unknown_start = root->end;
        state->unknown_token = IREE_TOKENIZER_TOKEN_ID_INVALID;
      } else if (model->complete_byte_fallback && !output.token_offsets &&
                 state->unknown_length >
                     model->lookahead - (node->end - root->end)) {
        // This committed edge rules out a vocabulary match for the whole
        // run. Emit the buffered IDs before appending it. Keep the original
        // start in case the next call requests offsets and must await the end.
        iree_tokenizer_unigram_drain_unknown(state, output, count);
        if (state->unknown_length) {
          break;
        }
      }
      status = iree_tokenizer_unigram_append_unknown(state, node);
    }
    if (iree_status_is_ok(status)) {
      uint32_t previous = state->root;
      state->root = child;
      state->nodes[child].parent = IREE_TOKENIZER_UNIGRAM_NO_NODE;
      iree_tokenizer_unigram_free_node(state, previous);
      if (unknown &&
          iree_any_bit_set(model->flags,
                           IREE_TOKENIZER_UNIGRAM_FLAG_NO_FUSE_UNK)) {
        iree_tokenizer_unigram_close_unknown(state);
      }
    }
  }
  return status;
}

// Only the unresolved suffix is copied. Full input and new arrivals remain
// borrowed while traversing; no whole-segment buffer or prefix replay exists.
static void iree_tokenizer_unigram_retain_suffix(
    iree_tokenizer_unigram_state_t* state, iree_string_view_t input) {
  uint8_t* suffix = iree_tokenizer_unigram_suffix(state);
  iree_host_size_t capacity =
      iree_tokenizer_unigram_model(state)->lookahead * 2;
  if (state->suffix_start + state->suffix_length + input.size > capacity) {
    memmove(suffix, suffix + state->suffix_start, state->suffix_length);
    state->suffix_start = 0;
  }
  if (input.size) {
    memcpy(suffix + state->suffix_start + state->suffix_length, input.data,
           input.size);
    state->suffix_length += input.size;
  }
}

static iree_status_t iree_tokenizer_unigram_process(
    iree_tokenizer_unigram_state_t* state, iree_string_view_t input, bool final,
    iree_tokenizer_token_output_t output, iree_host_size_t* count) {
  const iree_tokenizer_unigram_model_t* model =
      iree_tokenizer_unigram_model(state);
  iree_status_t status = iree_ok_status();
  // The next scalar starts before any bytes copied for lookahead.
  iree_host_size_t position = state->base.input_position - state->suffix_length;
  while (*count < output.capacity) {
    iree_host_size_t available = state->suffix_length + input.size;
    status = iree_tokenizer_unigram_publish(state, output, count);
    if (!iree_status_is_ok(status) || *count == output.capacity) {
      break;
    }
    if (final && !available) {
      if (state->unknown_length) {
        iree_tokenizer_unigram_close_unknown(state);
        continue;
      }
      break;
    }
    if (!final && available < model->lookahead) {
      iree_tokenizer_unigram_retain_suffix(state, input);
      break;
    }
    iree_string_view_t first = input;
    iree_string_view_t second = iree_string_view_empty();
    if (state->suffix_length) {
      first = iree_make_string_view(
          (const char*)iree_tokenizer_unigram_suffix(state) +
              state->suffix_start,
          state->suffix_length);
      second = input;
    }
    iree_host_size_t width = 0;
    status =
        iree_tokenizer_unigram_step(state, first, second, /*dense=*/false,
                                    state->frontier_slot, position, &width);
    if (!iree_status_is_ok(status)) {
      break;
    }
    position += width;
    if (state->suffix_length) {
      iree_host_size_t retained = iree_min(width, state->suffix_length);
      state->suffix_length -= retained;
      state->suffix_start =
          state->suffix_length ? state->suffix_start + retained : 0;
      width -= retained;
    }
    if (width) {
      input.data += width;
      input.size -= width;
    }
  }
  // The settled node and copied lookahead own consecutive ranges. Publish
  // their combined extent once when returning the input to the caller.
  state->base.input_position = position + state->suffix_length;
  // At the boundary every edge has settled and released its parent slot.
  // Even an exactly full output can finish when publication catches up.
  if (iree_status_is_ok(status) && final && !input.size &&
      !state->suffix_length && state->root == state->current &&
      !state->unknown_length) {
    state->root = IREE_TOKENIZER_UNIGRAM_NO_NODE;
    state->dirty_edges = 0;
  }
  return status;
}

// The dense table holds one edge per input byte plus the origin. Each
// selected piece emits at most one ID per byte, so the caller's output
// credit guarantees this whole path can borrow the input through delivery.
static iree_status_t iree_tokenizer_unigram_encode_complete(
    iree_tokenizer_unigram_state_t* state, iree_string_view_t input,
    iree_tokenizer_token_output_t output, iree_host_size_t* count) {
  const iree_tokenizer_unigram_model_t* model =
      iree_tokenizer_unigram_model(state);
  iree_tokenizer_unigram_edge_t* edges = state->frontier;
  iree_status_t status = iree_ok_status();
  uint32_t position = 0;
  while (position < input.size && iree_status_is_ok(status)) {
    iree_string_view_t remaining =
        iree_make_string_view(input.data + position, input.size - position);
    iree_host_size_t width = 0;
    status = iree_tokenizer_unigram_step(
        state, remaining, iree_string_view_empty(), /*dense=*/true, position,
        state->base.input_position + position, &width);
    position += (uint32_t)width;
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }

  // Reverse only the winning links to visit pieces in input order. Zero
  // is the origin on the way back and terminates the forward chain.
  uint32_t next = 0;
  while (position) {
    uint32_t parent = edges[position].parent;
    edges[position].parent = next;
    next = position;
    position = parent;
  }
  const iree_host_size_t origin = state->base.input_position;
  while (next) {
    uint32_t end = next;
    int32_t token_id = edges[end].token_id;
    next = edges[end].parent;
    if (token_id == model->unknown_id) {
      if (!iree_any_bit_set(model->flags,
                            IREE_TOKENIZER_UNIGRAM_FLAG_NO_FUSE_UNK)) {
        while (next && edges[next].token_id == model->unknown_id) {
          end = next;
          next = edges[end].parent;
        }
      }
      const uint8_t* spelling = (const uint8_t*)input.data + position;
      iree_host_size_t length = end - position;
      if (iree_tokenizer_unigram_can_expand(model, spelling, length)) {
        token_id = IREE_TOKENIZER_TOKEN_ID_INVALID;
      }
      token_id = iree_tokenizer_unigram_resolve_unknown(model, spelling, length,
                                                        token_id);
      iree_tokenizer_unigram_emit_unknown(model, output, count, spelling,
                                          length, token_id, origin + position,
                                          origin + end);
    } else {
      iree_tokenizer_unigram_emit(output, count, token_id, origin + position,
                                  origin + end);
    }
    position = end;
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_unigram_state_encode(
    iree_tokenizer_model_state_t* base_state,
    iree_const_byte_span_t transform_buffer,
    iree_tokenizer_segment_list_t segments,
    iree_tokenizer_token_output_t output,
    iree_host_size_t* out_segments_consumed,
    iree_host_size_t* out_token_count) {
  iree_tokenizer_unigram_state_t* state =
      (iree_tokenizer_unigram_state_t*)base_state;
  iree_host_size_t consumed = 0;
  iree_host_size_t count = 0;
  iree_status_t status = iree_ok_status();
  while (consumed < segments.count && count < output.capacity &&
         iree_status_is_ok(status)) {
    const iree_tokenizer_segment_t* segment = &segments.values[consumed];
    if (segment->start < segments.buffer_offset ||
        segment->start > segment->end ||
        segment->end - segments.buffer_offset > transform_buffer.data_length) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "Unigram segment is outside the input buffer");
      break;
    }
    bool fresh = state->root == IREE_TOKENIZER_UNIGRAM_NO_NODE;
    if (fresh) {
      state->base.input_position = segment->start;
    } else if (state->base.input_position < segment->start ||
               state->base.input_position > segment->end) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "Unigram continuation omits retained input");
      break;
    }
    bool partial = segments.last_is_partial && consumed + 1 == segments.count;
    const char* data = (const char*)transform_buffer.data;
    iree_string_view_t input = iree_make_string_view(
        data ? data + (state->base.input_position - segments.buffer_offset)
             : NULL,
        segment->end - state->base.input_position);
    const iree_tokenizer_unigram_model_t* model =
        iree_tokenizer_unigram_model(state);
    bool dense = false;
    if (fresh) {
      dense = !partial && input.size < model->dense_capacity &&
              input.size <= output.capacity - count;
      // Dense segments borrow just their own extent. Before streaming again,
      // clear only the borrowed slots that overlap the rolling frontier.
      iree_host_size_t slots =
          dense ? input.size + 1
                : iree_min(state->dirty_edges, model->frontier_capacity);
      memset(state->frontier, 0xFF, slots * sizeof(*state->frontier));
      state->frontier[0].score = 0.0;
      if (dense) {
        state->dirty_edges = iree_max(state->dirty_edges, (uint32_t)slots);
      } else {
        iree_tokenizer_unigram_begin(state, segment->start);
      }
    }
    status = dense ? iree_tokenizer_unigram_encode_complete(state, input,
                                                            output, &count)
                   : iree_tokenizer_unigram_process(state, input, !partial,
                                                    output, &count);
    if (iree_status_is_ok(status) &&
        state->root == IREE_TOKENIZER_UNIGRAM_NO_NODE) {
      ++consumed;
    } else {
      break;
    }
  }
  *out_segments_consumed = consumed;
  *out_token_count = count;
  return status;
}

static iree_status_t iree_tokenizer_unigram_state_finalize(
    iree_tokenizer_model_state_t* base_state,
    iree_tokenizer_token_output_t output, iree_host_size_t* out_token_count) {
  iree_tokenizer_unigram_state_t* state =
      (iree_tokenizer_unigram_state_t*)base_state;
  *out_token_count = 0;
  if (state->root == IREE_TOKENIZER_UNIGRAM_NO_NODE) {
    return iree_ok_status();
  }
  return iree_tokenizer_unigram_process(state, iree_string_view_empty(), true,
                                        output, out_token_count);
}

static bool iree_tokenizer_unigram_state_has_pending(
    const iree_tokenizer_model_state_t* base_state) {
  return ((const iree_tokenizer_unigram_state_t*)base_state)->root !=
         IREE_TOKENIZER_UNIGRAM_NO_NODE;
}

static void iree_tokenizer_unigram_model_destroy(
    iree_tokenizer_model_t* base_model) {
  iree_tokenizer_unigram_model_t* model =
      (iree_tokenizer_unigram_model_t*)base_model;
  iree_tokenizer_vocab_trie_free(model->trie);
  iree_allocator_free(model->allocator, model);
}

iree_status_t iree_tokenizer_unigram_model_allocate(
    const iree_tokenizer_vocab_t* vocab, iree_tokenizer_token_id_t unk_token_id,
    double unk_score, iree_tokenizer_unigram_flags_t flags,
    iree_allocator_t allocator, iree_tokenizer_model_t** out_model) {
  IREE_ASSERT_ARGUMENT(vocab);
  IREE_ASSERT_ARGUMENT(out_model);
  *out_model = NULL;
  const iree_tokenizer_token_t* tokens = iree_tokenizer_vocab_tokens(vocab);
  iree_host_size_t token_count = iree_tokenizer_vocab_capacity(vocab);
  iree_const_byte_span_t strings = iree_tokenizer_vocab_string_table(vocab);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < token_count && iree_status_is_ok(status);
       ++i) {
    if (tokens[i].string_length &&
        !iree_unicode_utf8_validate(iree_make_string_view(
            (const char*)strings.data + tokens[i].string_offset,
            tokens[i].string_length))) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Unigram vocabulary token %" PRIhsz " is not UTF-8", i);
    }
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  iree_host_size_t lookahead =
      iree_max(iree_tokenizer_vocab_max_token_length(vocab),
               (iree_host_size_t)IREE_UNICODE_UTF8_MAX_BYTE_LENGTH);
  iree_host_size_t frontier_capacity = lookahead + 1;
  iree_host_size_t state_size = 0;
  iree_host_size_t nodes_offset = 0;
  iree_host_size_t suffix_offset = 0, unknown_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_tokenizer_unigram_state_t), &state_size,
      IREE_STRUCT_FIELD_FAM(frontier_capacity, iree_tokenizer_unigram_edge_t),
      IREE_STRUCT_FIELD(frontier_capacity, iree_tokenizer_unigram_node_t,
                        &nodes_offset),
      IREE_STRUCT_ARRAY_FIELD(lookahead, 2, uint8_t, &suffix_offset),
      IREE_STRUCT_FIELD(lookahead, uint8_t, &unknown_offset)));
  iree_tokenizer_unigram_model_t* model = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*model), (void**)&model));
  model->allocator = allocator;
  model->vocab = vocab;
  model->unknown_id = unk_token_id;
  model->unknown_score = unk_score;
  model->flags = flags;
  model->lookahead = lookahead;
  model->frontier_capacity = frontier_capacity;
  model->dense_capacity =
      (uint32_t)((suffix_offset -
                  offsetof(iree_tokenizer_unigram_state_t, frontier)) /
                 sizeof(iree_tokenizer_unigram_edge_t));
  model->nodes_offset = nodes_offset;
  model->suffix_offset = suffix_offset;
  model->unknown_offset = unknown_offset;
  if (!iree_any_bit_set(flags, IREE_TOKENIZER_UNIGRAM_FLAG_NO_BYTE_FALLBACK)) {
    iree_tokenizer_vocab_resolve_byte_fallback(vocab, model->byte_to_token);
    model->complete_byte_fallback = true;
    for (unsigned i = 0; i < IREE_ARRAYSIZE(model->byte_to_token); ++i) {
      if (model->byte_to_token[i] == IREE_TOKENIZER_TOKEN_ID_INVALID) {
        model->complete_byte_fallback = false;
        break;
      }
    }
  }
  status = iree_tokenizer_vocab_trie_build(tokens, token_count, strings,
                                           /*byte_level=*/false, allocator,
                                           &model->trie);
  if (iree_status_is_ok(status)) {
    iree_tokenizer_model_initialize(&model->base,
                                    &iree_tokenizer_unigram_model_vtable,
                                    state_size, IREE_SV("Unigram"));
    *out_model = &model->base;
  } else {
    iree_tokenizer_unigram_model_destroy(&model->base);
  }
  return status;
}

static iree_status_t iree_tokenizer_unigram_get_token_string(
    const iree_tokenizer_model_t* base_model,
    iree_tokenizer_token_id_t token_id, iree_string_view_t* out_string) {
  const iree_tokenizer_unigram_model_t* model =
      (const iree_tokenizer_unigram_model_t*)base_model;
  *out_string = iree_tokenizer_vocab_token_text(model->vocab, token_id);
  if (out_string->size == 0 && token_id >= 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "token ID %" PRId32 " not in vocabulary", token_id);
  }
  return iree_ok_status();
}

static const iree_tokenizer_model_vtable_t iree_tokenizer_unigram_model_vtable =
    {
        .destroy = iree_tokenizer_unigram_model_destroy,
        .state_initialize = iree_tokenizer_unigram_state_initialize,
        .state_reset = iree_tokenizer_unigram_state_reset,
        .state_deinitialize = iree_tokenizer_unigram_state_deinitialize,
        .state_encode = iree_tokenizer_unigram_state_encode,
        .state_finalize = iree_tokenizer_unigram_state_finalize,
        .state_has_pending = iree_tokenizer_unigram_state_has_pending,
        .get_token_string = iree_tokenizer_unigram_get_token_string,
};
