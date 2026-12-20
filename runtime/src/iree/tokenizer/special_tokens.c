// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/special_tokens.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/word.h"

//===----------------------------------------------------------------------===//
// Special Tokens Lifecycle
//===----------------------------------------------------------------------===//

void iree_tokenizer_special_tokens_initialize(
    iree_tokenizer_special_tokens_t* out_special_tokens) {
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_special_tokens, 0, sizeof(*out_special_tokens));
  memset(out_special_tokens->first_byte_to_bucket, UINT8_MAX,
         sizeof(out_special_tokens->first_byte_to_bucket));
  IREE_TRACE_ZONE_END(z0);
}

void iree_tokenizer_special_tokens_deinitialize(
    iree_tokenizer_special_tokens_t* special_tokens) {
  if (!special_tokens) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(special_tokens->allocator, special_tokens->slab);
  memset(special_tokens, 0, sizeof(*special_tokens));
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Builder
//===----------------------------------------------------------------------===//

// Ensures entry array has capacity for at least |min_capacity| entries.
static iree_status_t iree_tokenizer_special_tokens_builder_reserve_entries(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_host_size_t min_capacity) {
  if (builder->entry_capacity >= min_capacity) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_grow_array(
              builder->allocator, iree_max(16, min_capacity),
              sizeof(iree_tokenizer_special_tokens_builder_entry_t),
              &builder->entry_capacity, (void**)&builder->entries));
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// Ensures string table has capacity for at least |min_capacity| bytes.
static iree_status_t iree_tokenizer_special_tokens_builder_reserve_strings(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_host_size_t min_capacity) {
  if (builder->string_capacity >= min_capacity) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_grow_array(builder->allocator, iree_max(256, min_capacity),
                                /*element_size=*/1, &builder->string_capacity,
                                (void**)&builder->string_data));
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_tokenizer_special_tokens_builder_initialize(
    iree_allocator_t allocator,
    iree_tokenizer_special_tokens_builder_t* out_builder) {
  IREE_ASSERT_ARGUMENT(out_builder);
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_builder, 0, sizeof(*out_builder));
  out_builder->allocator = allocator;
  IREE_TRACE_ZONE_END(z0);
}

iree_status_t iree_tokenizer_special_tokens_builder_add(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_string_view_t content, iree_tokenizer_token_id_t token_id,
    iree_tokenizer_special_token_flags_t flags) {
  IREE_ASSERT_ARGUMENT(builder);

  // Validate content.
  if (content.size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "special token content cannot be empty");
  }
  if (content.size > 255) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "special token content exceeds maximum length of 255 bytes");
  }

  // Check for string_size overflow before addition.
  if (builder->string_size > UINT32_MAX - content.size) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "string table overflow");
  }

  // Ensure capacity for one more entry.
  IREE_RETURN_IF_ERROR(iree_tokenizer_special_tokens_builder_reserve_entries(
      builder, builder->entry_count + 1));

  // Ensure capacity for the string content.
  iree_host_size_t min_string_capacity = builder->string_size + content.size;
  IREE_RETURN_IF_ERROR(iree_tokenizer_special_tokens_builder_reserve_strings(
      builder, min_string_capacity));

  // Append string to string table.
  memcpy(builder->string_data + builder->string_size, content.data,
         content.size);

  // Add entry.
  iree_tokenizer_special_tokens_builder_entry_t* entry =
      &builder->entries[builder->entry_count];
  entry->id = token_id;
  entry->string_offset = (uint32_t)builder->string_size;
  entry->string_length = (uint16_t)content.size;
  entry->flags = flags;

  builder->string_size += content.size;
  builder->entry_count++;

  return iree_ok_status();
}

void iree_tokenizer_special_tokens_builder_deinitialize(
    iree_tokenizer_special_tokens_builder_t* builder) {
  if (!builder) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(builder->allocator, builder->entries);
  iree_allocator_free(builder->allocator, builder->string_data);
  memset(builder, 0, sizeof(*builder));
  IREE_TRACE_ZONE_END(z0);
}

// A literal's byte length bounds the depth of the radix tree. Each edge
// borrows its bytes from the longest spelling below it. Terminals and forks
// are the only nodes, even for long paths with no common prefix.
typedef struct iree_tokenizer_special_tokens_branch_t {
  // Preferred spelling if the input ends partway through this edge.
  uint32_t longest;
  // First entry ending here, or UINT32_MAX at a fork with no terminal.
  uint32_t terminal;
  // First such entry without a word constraint, or UINT32_MAX.
  uint32_t unconditional;
  // First edge out of this node, indexed by its distinguishing byte.
  uint32_t first_child;
  // Number of outgoing edges, at most one per byte.
  uint16_t child_count;
  // Spelling bytes from the root through the end of this edge.
  uint8_t length;
  // The first terminal wins unconditionally and has no longer extension.
  bool repeatable;
} iree_tokenizer_special_tokens_branch_t;

// The slab doubles as a breadth-first work queue at construction. Each
// contiguous range of sorted spellings becomes one node in place.
typedef union iree_tokenizer_special_tokens_node_t {
  // Range waiting for construction.
  struct {
    // First entry sharing this edge.
    uint32_t begin;
    // First entry outside this edge.
    uint32_t end;
  } range;
  // Immutable node after construction.
  iree_tokenizer_special_tokens_branch_t branch;
} iree_tokenizer_special_tokens_node_t;

static iree_string_view_t iree_tokenizer_special_tokens_builder_content(
    const iree_tokenizer_special_tokens_builder_t* builder,
    iree_host_size_t index) {
  const iree_tokenizer_special_tokens_builder_entry_t* entry =
      &builder->entries[index];
  return iree_make_string_view(
      (const char*)builder->string_data + entry->string_offset,
      entry->string_length);
}

// Bytewise lexical order puts each spelling before all of its extensions.
// Offsets preserve insertion precedence when multiple entries normalize to
// the same spelling.
static bool iree_tokenizer_special_tokens_less(
    const uint8_t* strings,
    const iree_tokenizer_special_tokens_builder_entry_t* a,
    const iree_tokenizer_special_tokens_builder_entry_t* b) {
  int cmp = memcmp(strings + a->string_offset, strings + b->string_offset,
                   iree_min(a->string_length, b->string_length));
  if (cmp != 0) {
    return cmp < 0;
  }
  if (a->string_length != b->string_length) {
    return a->string_length < b->string_length;
  }
  return a->string_offset < b->string_offset;
}

static void iree_tokenizer_special_tokens_sift_down(
    iree_tokenizer_special_tokens_builder_t* builder, iree_host_size_t index,
    iree_host_size_t count) {
  iree_tokenizer_special_tokens_builder_entry_t* entries = builder->entries;
  iree_tokenizer_special_tokens_builder_entry_t parent = entries[index];
  while (index < count / 2) {
    iree_host_size_t child = index * 2 + 1;
    if (child + 1 < count &&
        iree_tokenizer_special_tokens_less(
            builder->string_data, &entries[child], &entries[child + 1])) {
      ++child;
    }
    if (!iree_tokenizer_special_tokens_less(builder->string_data, &parent,
                                            &entries[child])) {
      break;
    }
    entries[index] = entries[child];
    index = child;
  }
  entries[index] = parent;
}

// In-place heapsort bounds comparisons without a second entry array or a
// global pointer to the builder's string pool.
static void iree_tokenizer_special_tokens_sort_entries(
    iree_tokenizer_special_tokens_builder_t* builder) {
  iree_host_size_t count = builder->entry_count;
  for (iree_host_size_t i = count / 2; i > 0; --i) {
    iree_tokenizer_special_tokens_sift_down(builder, i - 1, count);
  }
  while (count > 1) {
    iree_tokenizer_special_tokens_builder_entry_t last =
        builder->entries[--count];
    builder->entries[count] = builder->entries[0];
    builder->entries[0] = last;
    iree_tokenizer_special_tokens_sift_down(builder, 0, count);
  }
}

static iree_host_size_t iree_tokenizer_special_tokens_common_length(
    iree_string_view_t a, iree_string_view_t b) {
  iree_host_size_t limit = iree_min(a.size, b.size);
  iree_host_size_t i = 0;
  while (i < limit && a.data[i] == b.data[i]) {
    ++i;
  }
  return i;
}

// Insert each new spelling along the previous one's path. Lexical order
// means a closed subtree cannot be revisited. Count the new terminal and,
// if the common prefix ends partway along an edge, the new fork.
static iree_host_size_t iree_tokenizer_special_tokens_count_nodes(
    const iree_tokenizer_special_tokens_builder_t* builder) {
  uint8_t lengths[UINT8_MAX];
  iree_host_size_t depth = 0;
  iree_host_size_t count = 0;
  iree_string_view_t previous = iree_string_view_empty();
  for (iree_host_size_t i = 0; i < builder->entry_count; ++i) {
    iree_string_view_t current =
        iree_tokenizer_special_tokens_builder_content(builder, i);
    iree_host_size_t common =
        iree_tokenizer_special_tokens_common_length(previous, current);
    while (depth > 0 && lengths[depth - 1] > common) {
      --depth;
    }
    if (common && (!depth || lengths[depth - 1] != common)) {
      lengths[depth++] = (uint8_t)common;
      ++count;
    }
    if (current.size > common) {
      lengths[depth++] = (uint8_t)current.size;
      ++count;
    }
    previous = current;
  }
  return count;
}

// Partition a lexical range by the first byte after its shared prefix.
// Entries ending here precede all children. Choose terminal and continuation
// priorities once so even colliding spellings need no scan at match time.
static iree_tokenizer_special_tokens_branch_t
iree_tokenizer_special_tokens_build_branch(
    const iree_tokenizer_special_tokens_builder_t* builder, uint32_t begin,
    uint32_t end, uint8_t length, iree_tokenizer_special_tokens_t* tokens,
    uint32_t* next_node) {
  iree_tokenizer_special_tokens_branch_t branch = {
      .longest = begin,
      .terminal = UINT32_MAX,
      .unconditional = UINT32_MAX,
      .first_child = *next_node,
      .length = length,
  };
  for (uint32_t i = begin; i < end; ++i) {
    const iree_tokenizer_special_tokens_builder_entry_t* entry =
        &builder->entries[i];
    if (entry->string_length == length) {
      if (branch.terminal == UINT32_MAX) {
        branch.terminal = i;
      }
      if (branch.unconditional == UINT32_MAX &&
          !iree_any_bit_set(entry->flags,
                            IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD)) {
        branch.unconditional = i;
      }
      continue;
    }
    if (entry->string_length > builder->entries[branch.longest].string_length) {
      branch.longest = i;
    }
    uint8_t byte = builder->string_data[entry->string_offset + length];
    if (!branch.child_count || tokens->edge_bytes[*next_node - 1] != byte) {
      tokens->edge_bytes[*next_node] = byte;
      tokens->nodes[*next_node].range.begin = i;
      ++*next_node;
      ++branch.child_count;
    }
    tokens->nodes[*next_node - 1].range.end = i + 1;
  }
  branch.repeatable =
      !branch.child_count &&
      builder->entries[begin].flags == IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE;
  return branch;
}

static void iree_tokenizer_special_tokens_build_index(
    const iree_tokenizer_special_tokens_builder_t* builder,
    iree_tokenizer_special_tokens_t* tokens) {
  uint32_t next_node = 0;
  iree_tokenizer_special_tokens_branch_t root =
      iree_tokenizer_special_tokens_build_branch(
          builder, 0, (uint32_t)builder->entry_count, 0, tokens, &next_node);
  tokens->bucket_count = root.child_count;
  tokens->first_byte = tokens->edge_bytes[0];
  for (uint32_t i = 0; i < next_node; ++i) {
    tokens->first_byte_to_bucket[tokens->edge_bytes[i]] = (uint8_t)i;
  }
  // Every child is queued after its parent. In a sorted range the first
  // and last spellings determine the entire common prefix.
  for (uint32_t i = 0; i < next_node; ++i) {
    iree_tokenizer_special_tokens_node_t* node = &tokens->nodes[i];
    uint32_t begin = node->range.begin;
    uint32_t end = node->range.end;
    iree_string_view_t first =
        iree_tokenizer_special_tokens_builder_content(builder, begin);
    iree_string_view_t last =
        iree_tokenizer_special_tokens_builder_content(builder, end - 1);
    uint8_t length =
        (uint8_t)iree_tokenizer_special_tokens_common_length(first, last);
    node->branch = iree_tokenizer_special_tokens_build_branch(
        builder, begin, end, length, tokens, &next_node);
  }
}

iree_status_t iree_tokenizer_special_tokens_builder_build(
    iree_tokenizer_special_tokens_builder_t* builder,
    iree_allocator_t allocator,
    iree_tokenizer_special_tokens_t* out_special_tokens) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_special_tokens);

  // Always initialize output so callers get a valid zeroed struct even when
  // building from an empty builder.
  iree_tokenizer_special_tokens_initialize(out_special_tokens);

  // Empty case: nothing to allocate.
  if (builder->entry_count == 0) {
    return iree_ok_status();
  }

  // Every spelling contributes a length byte and at least one content byte.
  // Bounding the packed bytes also bounds entry and radix indices: every
  // non-root node accounts for at least one distinct spelling prefix.
  if (builder->entry_count > UINT32_MAX - builder->string_size) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "special token spelling table exceeds 32-bit offsets");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_special_tokens_sort_entries(builder);
  iree_host_size_t node_count =
      iree_tokenizer_special_tokens_count_nodes(builder);
  iree_host_size_t data_size = builder->string_size + builder->entry_count;
  iree_host_size_t slab_size = 0;
  iree_host_size_t nodes_offset = 0;
  iree_host_size_t edges_offset = 0;
  iree_host_size_t ids_offset = 0;
  iree_host_size_t flags_offset = 0;
  iree_host_size_t offsets_offset = 0;
  iree_host_size_t data_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          /*base_size=*/0, &slab_size,
          IREE_STRUCT_FIELD(node_count, iree_tokenizer_special_tokens_node_t,
                            &nodes_offset),
          IREE_STRUCT_FIELD(builder->entry_count, iree_tokenizer_token_id_t,
                            &ids_offset),
          IREE_STRUCT_FIELD(builder->entry_count, uint32_t, &offsets_offset),
          IREE_STRUCT_FIELD(builder->entry_count,
                            iree_tokenizer_special_token_flags_t,
                            &flags_offset),
          IREE_STRUCT_FIELD(node_count, uint8_t, &edges_offset),
          IREE_STRUCT_FIELD(data_size, uint8_t, &data_offset)));
  uint8_t* slab = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, slab_size, (void**)&slab));
  out_special_tokens->allocator = allocator;
  out_special_tokens->slab = slab;
  out_special_tokens->count = builder->entry_count;
  out_special_tokens->nodes =
      (iree_tokenizer_special_tokens_node_t*)(slab + nodes_offset);
  out_special_tokens->edge_bytes = slab + edges_offset;
  out_special_tokens->ids = (iree_tokenizer_token_id_t*)(slab + ids_offset);
  out_special_tokens->flags =
      (iree_tokenizer_special_token_flags_t*)(slab + flags_offset);
  out_special_tokens->bstring_offsets = (uint32_t*)(slab + offsets_offset);
  out_special_tokens->data = iree_make_byte_span(slab + data_offset, data_size);

  out_special_tokens->min_length = IREE_HOST_SIZE_MAX;
  uint32_t offset = 0;
  for (iree_host_size_t i = 0; i < builder->entry_count; ++i) {
    const iree_tokenizer_special_tokens_builder_entry_t* entry =
        &builder->entries[i];
    uint8_t length = (uint8_t)entry->string_length;
    out_special_tokens->min_length =
        iree_min(out_special_tokens->min_length, length);
    out_special_tokens->max_length =
        iree_max(out_special_tokens->max_length, length);
    out_special_tokens->combined_flags |= entry->flags;
    out_special_tokens->ids[i] = entry->id;
    out_special_tokens->flags[i] = entry->flags;
    out_special_tokens->bstring_offsets[i] = offset;
    uint8_t* data = out_special_tokens->data.data + offset;
    data[0] = length;
    memcpy(data + 1, builder->string_data + entry->string_offset, length);
    offset += 1 + length;
  }

  iree_tokenizer_special_tokens_build_index(builder, out_special_tokens);
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

typedef enum iree_tokenizer_word_match_e {
  IREE_TOKENIZER_WORD_MATCH,
  IREE_TOKENIZER_WORD_REJECT,
  IREE_TOKENIZER_WORD_INCOMPLETE,
} iree_tokenizer_word_match_t;

// Both neighbors refer to the spelling before any whitespace is stripped.
// The left neighbor may already have left the producer's storage.
static iree_tokenizer_word_match_t iree_tokenizer_match_word(
    iree_tokenizer_special_token_policy_t policy, iree_string_view_t input,
    uint32_t previous, iree_host_size_t start, iree_host_size_t end,
    bool span_complete) {
  iree_tokenizer_word_class_t word_class =
      policy == IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V2
          ? IREE_TOKENIZER_WORD_ADDED_V2
          : IREE_TOKENIZER_WORD_UNICODE_16;
  if (start) {
    previous = iree_tokenizer_previous_scalar(input.data, &start);
  }
  if (iree_tokenizer_is_word(previous, word_class)) {
    return IREE_TOKENIZER_WORD_REJECT;
  }
  if (end == input.size) {
    return span_complete ? IREE_TOKENIZER_WORD_MATCH
                         : IREE_TOKENIZER_WORD_INCOMPLETE;
  }
  if (!span_complete && input.size - end < IREE_UNICODE_UTF8_MAX_BYTE_LENGTH &&
      iree_unicode_utf8_incomplete_tail_length(
          input.data + end, input.size - end) == input.size - end) {
    return IREE_TOKENIZER_WORD_INCOMPLETE;
  }
  return iree_tokenizer_is_word(iree_unicode_utf8_decode(input, &end),
                                word_class)
             ? IREE_TOKENIZER_WORD_REJECT
             : IREE_TOKENIZER_WORD_MATCH;
}

iree_tokenizer_special_token_match_t iree_tokenizer_special_tokens_scan(
    const iree_tokenizer_special_tokens_t* tokens, iree_string_view_t input,
    uint32_t previous, bool span_complete) {
  iree_host_size_t position = 0;
  while (position < input.size) {
    position += iree_tokenizer_special_tokens_safe_prefix_length(
        tokens, iree_string_view_substr(input, position, IREE_HOST_SIZE_MAX));
    if (position == input.size) {
      break;
    }
    const uint8_t* bytes = (const uint8_t*)input.data + position;
    iree_host_size_t remaining = input.size - position;
    uint32_t node = tokens->first_byte_to_bucket[bytes[0]];
    iree_host_size_t known = 1;
    uint32_t best = UINT32_MAX;
    iree_host_size_t rejected = 1;
    for (;;) {
      const iree_tokenizer_special_tokens_branch_t* branch =
          &tokens->nodes[node].branch;
      iree_host_size_t length = iree_min(branch->length, remaining);
      if (length > known) {
        iree_string_view_t spelling =
            iree_tokenizer_special_tokens_content(tokens, branch->longest);
        if (memcmp(bytes + known, spelling.data + known, length - known) != 0) {
          break;
        }
      }
      // A viable extension outranks any earlier terminal until the span
      // closes. The caller can borrow all matched bytes from this entry.
      if (remaining < branch->length ||
          (remaining == branch->length && branch->child_count)) {
        if (!span_complete) {
          return (iree_tokenizer_special_token_match_t){
              .offset = position, .index = branch->longest};
        }
        if (remaining < branch->length) {
          break;
        }
      }
      // Each visited terminal is longer than its predecessor. Distinct
      // entries that normalize to one spelling keep insertion precedence.
      uint32_t terminal = branch->terminal;
      if (branch->repeatable) {
        return (iree_tokenizer_special_token_match_t){.offset = position,
                                                      .index = terminal,
                                                      .complete = true,
                                                      .repeatable = true};
      }
      if (terminal != UINT32_MAX) {
        if (iree_any_bit_set(tokens->flags[terminal],
                             IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD)) {
          iree_tokenizer_word_match_t decision = iree_tokenizer_match_word(
              tokens->policy, input, previous, position, position + length,
              span_complete);
          if (decision == IREE_TOKENIZER_WORD_INCOMPLETE) {
            return (iree_tokenizer_special_token_match_t){.offset = position,
                                                          .index = terminal};
          }
          if (decision == IREE_TOKENIZER_WORD_REJECT) {
            if (tokens->policy == IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_NATIVE) {
              terminal = branch->unconditional;
            } else {
              // JSON vocabularies choose the longest literal before testing
              // its flags. A shorter terminal at this start cannot win.
              best = terminal = UINT32_MAX;
              if (tokens->policy ==
                  IREE_TOKENIZER_SPECIAL_TOKEN_POLICY_HUGGINGFACE_V1) {
                rejected = length;
              }
            }
          }
        }
        if (terminal != UINT32_MAX) {
          best = terminal;
        }
      }
      if (!branch->child_count || remaining == length) {
        break;
      }
      // At most 256 contiguous bytes, independent of dictionary size.
      const uint8_t* next =
          (const uint8_t*)memchr(tokens->edge_bytes + branch->first_child,
                                 bytes[length], branch->child_count);
      if (!next) {
        break;
      }
      node = (uint32_t)(next - tokens->edge_bytes);
      known = length + 1;
    }
    if (best != UINT32_MAX) {
      return (iree_tokenizer_special_token_match_t){
          .offset = position, .index = best, .complete = true};
    }
    position += rejected;
  }
  return (iree_tokenizer_special_token_match_t){.offset = input.size};
}
