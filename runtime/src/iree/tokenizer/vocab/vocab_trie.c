// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Double-array prefix trie.
//
// The Double-Array technique provides O(1) state transitions using:
//   next_state = BASE[current_state] + byte
//   valid = (CHECK[next_state] == current_state)
//
// This is the classic algorithm from Aoe (1989) with modern refinements.
// Base, check, and output share one packed slot when their ranges allow.
//
// Insert spellings into a temporary trie with intrusive sorted child lists.
// Place each group of siblings into free slots in the double array, reusing
// the links to record the assigned positions. Once the last position is
// known, write the lookup arrays directly into one exact-sized allocation.
//
// Insertion is linear in the total spelling length for a fixed alphabet.
// Placement uses a first-fit search bounded by the byte alphabet.

#include "iree/tokenizer/vocab/vocab_trie.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/byte_level_alphabet.h"

#define IREE_TOKENIZER_DAAC_CHILD_CACHE_CAPACITY 512
static_assert((IREE_TOKENIZER_DAAC_CHILD_CACHE_CAPACITY &
               (IREE_TOKENIZER_DAAC_CHILD_CACHE_CAPACITY - 1)) == 0,
              "child cache capacity must be a power of two");

//===----------------------------------------------------------------------===//
// Internal Types
//===----------------------------------------------------------------------===//

// A parent places all its children before any of them places its own
// children. The incoming edge and child list thus have separate lifetimes.
typedef struct iree_tokenizer_daac_build_node_t {
  // Token ID if a word ends here, or -1 otherwise.
  int32_t token_id;
  union {
    // First child node index, or UINT32_MAX for a leaf.
    uint32_t first_child;
    // Transition offset once this node has placed its children.
    int32_t base;
  };
  union {
    // Next sibling in byte order, or UINT32_MAX at the end.
    uint32_t next_sibling;
    // Parent state once placed, or -1 for the root.
    int32_t parent;
  };
  union {
    // Byte labeling the incoming edge.
    uint8_t edge_byte;
    // Double-array slot assigned by the parent.
    int32_t state;
  };
} iree_tokenizer_daac_build_node_t;

// Builder state for constructing DAAC from tokens.
typedef struct iree_tokenizer_daac_builder_t {
  // Allocator for growable arrays and the final immutable trie.
  iree_allocator_t allocator;

  // Temporary trie nodes, independently reallocated to release old copies.
  iree_tokenizer_daac_build_node_t* nodes;
  // Number of initialized nodes.
  iree_host_size_t node_count;
  // Allocated node capacity.
  iree_host_size_t node_capacity;
  union {
    // Direct lookup for the root's frequently traversed byte fanout.
    uint32_t root_children[256];
    // Absolute slot numbers in the placement window, indexed modulo 256.
    uint32_t occupied[256];
  };
  // Packed (parent node index, edge byte) keys for cached edge traversals.
  uint64_t child_cache_keys[IREE_TOKENIZER_DAAC_CHILD_CACHE_CAPACITY];
  // Child node indices corresponding to child_cache_keys.
  uint32_t child_cache_values[IREE_TOKENIZER_DAAC_CHILD_CACHE_CAPACITY];

  // Number of used slots, including gaps.
  iree_host_size_t array_size;
  // Maximum inserted token length in bytes.
  iree_host_size_t max_depth;
} iree_tokenizer_daac_builder_t;

static iree_host_size_t iree_tokenizer_daac_child_cache_index(
    uint32_t parent_index, uint8_t byte) {
  // Multiplicative mixing keeps sequential node indices from aliasing before
  // the edge byte participates in the direct-mapped index.
  return ((parent_index * 0x9E3779B9u) ^ byte) &
         (IREE_TOKENIZER_DAAC_CHILD_CACHE_CAPACITY - 1);
}

//===----------------------------------------------------------------------===//
// Builder - Node Allocation
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_daac_builder_ensure_node_capacity(
    iree_tokenizer_daac_builder_t* builder) {
  if (builder->node_count < builder->node_capacity) {
    return iree_ok_status();
  }
  return iree_allocator_grow_array(
      builder->allocator, /*min_capacity=*/256, sizeof(*builder->nodes),
      &builder->node_capacity, (void**)&builder->nodes);
}

static iree_status_t iree_tokenizer_daac_builder_allocate_node(
    iree_tokenizer_daac_builder_t* builder, uint32_t* out_index) {
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_daac_builder_ensure_node_capacity(builder));

  // Use >= to prevent collision with UINT32_MAX sentinel in find_child.
  if (builder->node_count >= UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "node count %" PRIhsz " exceeds uint32_t limit",
                            builder->node_count);
  }

  uint32_t index = (uint32_t)builder->node_count++;
  iree_tokenizer_daac_build_node_t* node = &builder->nodes[index];
  node->token_id = -1;
  node->first_child = UINT32_MAX;
  node->next_sibling = UINT32_MAX;
  node->edge_byte = 0;

  *out_index = index;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Builder - Child Management
//===----------------------------------------------------------------------===//

// Finds a child with the given byte in the parent's sorted sibling list.
// Returns the child index if found, or UINT32_MAX if absent. out_previous is
// the sibling after which a new child belongs, or UINT32_MAX at the front.
static uint32_t iree_tokenizer_daac_find_child(
    iree_tokenizer_daac_builder_t* builder, uint32_t parent_index, uint8_t byte,
    uint32_t* out_previous) {
  if (parent_index == 0 && builder->root_children[byte] != UINT32_MAX) {
    *out_previous = UINT32_MAX;
    return builder->root_children[byte];
  }
  const uint64_t cache_key = ((uint64_t)parent_index << 8) | byte;
  const iree_host_size_t cache_index =
      iree_tokenizer_daac_child_cache_index(parent_index, byte);
  if (builder->child_cache_keys[cache_index] == cache_key) {
    *out_previous = UINT32_MAX;
    return builder->child_cache_values[cache_index];
  }
  uint32_t previous = UINT32_MAX;
  uint32_t child = builder->nodes[parent_index].first_child;
  while (child != UINT32_MAX) {
    const iree_tokenizer_daac_build_node_t* child_node = &builder->nodes[child];
    if (child_node->edge_byte >= byte) {
      *out_previous = previous;
      if (child_node->edge_byte == byte) {
        builder->child_cache_keys[cache_index] = cache_key;
        builder->child_cache_values[cache_index] = child;
        return child;
      }
      return UINT32_MAX;
    }
    previous = child;
    child = child_node->next_sibling;
  }
  *out_previous = previous;
  return UINT32_MAX;
}

// Adds a child to a node, maintaining sorted order by byte.
// Returns the index of the new child node.
static iree_status_t iree_tokenizer_daac_add_child(
    iree_tokenizer_daac_builder_t* builder, uint32_t parent_index, uint8_t byte,
    uint32_t previous_sibling, uint32_t* out_child_index) {
  // Allocate the new child node first.
  uint32_t child_index = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_daac_builder_allocate_node(builder, &child_index));

  iree_tokenizer_daac_build_node_t* child = &builder->nodes[child_index];
  child->edge_byte = byte;
  if (previous_sibling == UINT32_MAX) {
    iree_tokenizer_daac_build_node_t* parent = &builder->nodes[parent_index];
    child->next_sibling = parent->first_child;
    parent->first_child = child_index;
  } else {
    iree_tokenizer_daac_build_node_t* previous =
        &builder->nodes[previous_sibling];
    child->next_sibling = previous->next_sibling;
    previous->next_sibling = child_index;
  }
  if (parent_index == 0) {
    builder->root_children[byte] = child_index;
  } else {
    const iree_host_size_t cache_index =
        iree_tokenizer_daac_child_cache_index(parent_index, byte);
    builder->child_cache_keys[cache_index] =
        ((uint64_t)parent_index << 8) | byte;
    builder->child_cache_values[cache_index] = child_index;
  }

  *out_child_index = child_index;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Builder - Temporary Trie Construction
//===----------------------------------------------------------------------===//

// Insert one edge per input byte. Literal spellings outside the GPT-2
// alphabet can be added tokens but cannot terminate a ByteLevel match.
static iree_status_t iree_tokenizer_daac_builder_insert(
    iree_tokenizer_daac_builder_t* builder, iree_string_view_t text,
    bool byte_level, int32_t token_id) {
  uint32_t node_index = 0;
  iree_host_size_t depth = 0;
  iree_host_size_t position = 0;
  iree_status_t status = iree_ok_status();
  while (position < text.size) {
    iree_host_size_t next = position;
    const int32_t byte = byte_level ? iree_tokenizer_byte_level_decode_byte(
                                          iree_unicode_utf8_decode(text, &next))
                                    : (uint8_t)text.data[next++];
    if (byte < 0) {
      break;
    }
    uint32_t previous_sibling = UINT32_MAX;
    uint32_t child_index = iree_tokenizer_daac_find_child(
        builder, node_index, (uint8_t)byte, &previous_sibling);
    if (child_index == UINT32_MAX) {
      status = iree_tokenizer_daac_add_child(builder, node_index, (uint8_t)byte,
                                             previous_sibling, &child_index);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    node_index = child_index;
    position = next;
    ++depth;
  }

  if (position == text.size) {
    builder->nodes[node_index].token_id = token_id;
    builder->max_depth = iree_max(builder->max_depth, depth);
  }

  return status;
}

//===----------------------------------------------------------------------===//
// Builder - Double-Array Construction
//===----------------------------------------------------------------------===//

// Each parent was inserted before all of its children. Walking in insertion
// order lets us reuse the sibling links for the assigned states without a
// traversal queue. Siblings are sorted by byte and span at most 256 slots.
//
// Place the first child of each group strictly after the previous group's
// first child. No earlier placement can reach 256 slots ahead of this one.
// Recording absolute slot numbers modulo 256 therefore overwrites only
// positions we will never probe again. Zero reserves the root.
static iree_status_t iree_tokenizer_daac_place_nodes(
    iree_tokenizer_daac_builder_t* builder) {
  iree_tokenizer_daac_build_node_t* nodes = builder->nodes;
  nodes[0].state = 0;
  nodes[0].parent = -1;
  builder->array_size = 1;
  memset(builder->occupied, 0, sizeof(builder->occupied));

  uint32_t next_slot = 1;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < builder->node_count; ++i) {
    const uint32_t first = nodes[i].first_child;
    if (first == UINT32_MAX) {
      nodes[i].base = 0;
      continue;
    }

    // Start at the first eligible slot with a positive base. A collision
    // moves the whole sibling group right by one and restarts the probe.
    const uint32_t first_byte = nodes[first].edge_byte;
    uint32_t base = next_slot > first_byte ? next_slot - first_byte : 1;
    uint32_t last_slot = 0;
    uint32_t child = first;
    while (child != UINT32_MAX) {
      last_slot = base + nodes[child].edge_byte;
      if (builder->occupied[(uint8_t)last_slot] == last_slot) {
        ++base;
        child = first;
      } else {
        child = nodes[child].next_sibling;
      }
    }

    // All previous slot numbers fit in int32_t. Probing beyond the last
    // occupied slot always succeeds, so the unsigned additions above fit.
    if (last_slot > INT32_MAX) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "array state %" PRIu32 " exceeds int32_t limit",
                                last_slot);
      break;
    }
    builder->array_size =
        iree_max(builder->array_size, (iree_host_size_t)last_slot + 1);
    next_slot = base + first_byte + 1;
    nodes[i].base = (int32_t)base;
    child = first;
    while (child != UINT32_MAX) {
      const uint32_t next = nodes[child].next_sibling;
      const uint32_t slot = base + nodes[child].edge_byte;
      builder->occupied[(uint8_t)slot] = slot;
      nodes[child].state = (int32_t)slot;
      nodes[child].parent = nodes[i].state;
      child = next;
    }
  }
  return status;
}

// Reserve the all-ones parent for the root and gaps, and zero in the
// packed token field for nonterminals. If either range exceeds its budget,
// both transition words use all 32 bits and IDs follow in the same slab.
static iree_status_t iree_tokenizer_daac_freeze(
    const iree_tokenizer_daac_build_node_t* nodes, iree_host_size_t node_count,
    iree_host_size_t array_size, iree_host_size_t max_depth,
    iree_host_size_t token_count, iree_allocator_t allocator,
    iree_tokenizer_vocab_trie_t** out_trie) {
  const uint32_t compact_limit = 1u << IREE_TOKENIZER_TRIE_STATE_BITS;
  const bool wide = array_size >= compact_limit ||
                    token_count >= (1u << (2 * IREE_TOKENIZER_TRIE_ID_BITS));
  const uint32_t state_mask = wide ? UINT32_MAX : compact_limit - 1;
  iree_host_size_t total_size = 0;
  iree_host_size_t output_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_tokenizer_vocab_trie_t), &total_size,
      IREE_STRUCT_FIELD_FAM(array_size, iree_tokenizer_trie_slot_t),
      IREE_STRUCT_FIELD(wide ? array_size : 0, int32_t, &output_offset)));

  iree_tokenizer_vocab_trie_t* trie = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      allocator, total_size, (void**)&trie));
  trie->allocator = allocator;
  trie->max_depth = max_depth;
  trie->node_count = node_count;
  trie->array_size = array_size;
  trie->state_mask = state_mask;
  trie->outputs = wide ? (int32_t*)((uint8_t*)trie + output_offset) : NULL;
  memset(trie->slots, 0xFF, array_size * sizeof(*trie->slots));
  for (iree_host_size_t i = 0; i < node_count; ++i) {
    const iree_tokenizer_daac_build_node_t* node = &nodes[i];
    iree_tokenizer_trie_slot_t slot = {
        .base = (uint32_t)node->base,
        .check = (uint32_t)node->parent & state_mask,
    };
    if (wide) {
      trie->outputs[node->state] = node->token_id;
    } else {
      const uint32_t value = (uint32_t)(node->token_id + 1);
      slot.base |= value << IREE_TOKENIZER_TRIE_STATE_BITS;
      slot.check |= (value >> IREE_TOKENIZER_TRIE_ID_BITS)
                    << IREE_TOKENIZER_TRIE_STATE_BITS;
    }
    trie->slots[node->state] = slot;
  }
  *out_trie = trie;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Public API - Build
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_vocab_trie_build(
    const iree_tokenizer_token_t* tokens, iree_host_size_t token_count,
    iree_const_byte_span_t string_table, bool byte_level,
    iree_allocator_t allocator, iree_tokenizer_vocab_trie_t** out_trie) {
  IREE_ASSERT_ARGUMENT(out_trie);
  *out_trie = NULL;

  // Validate token count fits in int32_t (used for token IDs).
  if (token_count > INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "token count %" PRIhsz " exceeds int32_t limit %d",
                            token_count, INT32_MAX);
  }

  if (token_count == 0) {
    const iree_tokenizer_daac_build_node_t root = {
        .token_id = -1, .base = 0, .parent = -1, .state = 0};
    return iree_tokenizer_daac_freeze(&root, 1, 1, 0, 0, allocator, out_trie);
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  // Initialize builder (all pointers start NULL from memset).
  iree_tokenizer_daac_builder_t builder;
  memset(&builder, 0, sizeof(builder));
  builder.allocator = allocator;
  memset(builder.root_children, 0xFF, sizeof(builder.root_children));
  memset(builder.child_cache_keys, 0xFF, sizeof(builder.child_cache_keys));

  // Allocate root node.
  uint32_t root_index = 0;
  iree_status_t status =
      iree_tokenizer_daac_builder_allocate_node(&builder, &root_index);

  // Only model spellings can match a prefix of the transformed input.
  for (iree_host_size_t i = 0; i < token_count && iree_status_is_ok(status);
       ++i) {
    const iree_tokenizer_token_t* token = &tokens[i];
    if (iree_any_bit_set(token->attributes,
                         IREE_TOKENIZER_TOKEN_ATTR_UNUSED |
                             IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY)) {
      continue;
    }
    // Validate string bounds before access.
    iree_host_size_t string_end = 0;
    if (!iree_host_size_checked_add(token->string_offset, token->string_length,
                                    &string_end) ||
        string_end > string_table.data_length) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "token %" PRIhsz " string bounds [%u, %" PRIhsz
                                ") exceed table size %" PRIhsz,
                                i, token->string_offset, string_end,
                                string_table.data_length);
      break;
    }
    const uint8_t* string =
        token->string_length ? string_table.data + token->string_offset : NULL;
    iree_string_view_t text =
        iree_make_string_view((const char*)string, token->string_length);
    status = iree_tokenizer_daac_builder_insert(&builder, text, byte_level,
                                                (int32_t)i);
  }

  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_daac_place_nodes(&builder);
  }
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_daac_freeze(builder.nodes, builder.node_count,
                                        builder.array_size, builder.max_depth,
                                        token_count, allocator, out_trie);
  }
  iree_allocator_free(allocator, builder.nodes);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Public API - Free
//===----------------------------------------------------------------------===//

void iree_tokenizer_vocab_trie_free(iree_tokenizer_vocab_trie_t* trie) {
  if (!trie) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  // Single slab allocation: all arrays are within the trie allocation.
  iree_allocator_free(trie->allocator, trie);
  IREE_TRACE_ZONE_END(z0);
}

// Cursor operations are inline in vocab_trie.h.
