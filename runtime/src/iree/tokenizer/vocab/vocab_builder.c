// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/vocab/vocab_builder.h"

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/vocab_hash.h"
#include "iree/tokenizer/vocab/vocab_storage.h"

//===----------------------------------------------------------------------===//
// Limits
//===----------------------------------------------------------------------===//

// Maximum number of unused ID slots allowed in a sparse vocabulary.
// This prevents memory exhaustion attacks where a malicious input specifies
// a small number of tokens with extremely large IDs (e.g., ID 0 and ID 2B
// would attempt to allocate ~40GB for just 2 tokens).
// A gap of 1M allows up to ~16MB of unused token/score storage, which permits
// legitimate sparse vocabs like ConvBERT.
#define IREE_TOKENIZER_MAX_VOCAB_SPARSITY 1000000

//===----------------------------------------------------------------------===//
// Internal Structure
//===----------------------------------------------------------------------===//

// An out-of-order vocabulary needs both insertion order and lookup by ID.
// Each allocated position holds one entry and heads one bucket. Dense ID
// permutations have no collisions, and sparse IDs never drive allocation.
typedef struct iree_tokenizer_vocab_id_entry_t {
  // Requested ID of the token at this insertion position.
  int32_t id;
  // First insertion position in this bucket, or -1 for an empty bucket.
  int32_t first;
  // Next insertion position in the same bucket, or -1 at the end.
  int32_t next;
} iree_tokenizer_vocab_id_entry_t;

struct iree_tokenizer_vocab_builder_t {
  // Allocator owning builder storage until build transfers it to the vocab.
  iree_allocator_t allocator;

  // Owns the growable [tokens][optional scores] slab in insertion order.
  iree_tokenizer_token_t* tokens;
  // Slab score array, or NULL while all supplied scores are positive zero.
  double* scores;
  // Number of initialized token entries.
  iree_host_size_t token_count;
  // Allocated capacity of each present token array.
  iree_host_size_t token_capacity;

  // Optional index of token_capacity entries. Absent while ID == position.
  iree_tokenizer_vocab_id_entry_t* id_index;

  // Growable string table.
  uint8_t* string_data;
  // Number of initialized string bytes.
  iree_host_size_t string_size;
  // Allocated capacity of the string table in bytes.
  iree_host_size_t string_capacity;

  // Special token IDs.
  iree_tokenizer_special_ids_t special_ids;
  // Explicit UNK role, which can name a different ID from the fallback.
  int32_t unknown_role;

  // Growable BPE merge array (NULL if no merges added).
  iree_tokenizer_merge_t* merges;
  // Number of initialized merge entries.
  iree_host_size_t merge_count;
  // Allocated capacity of the merge array.
  iree_host_size_t merge_capacity;

  // Optional explicit rank per merge, materialized at the first ranked rule.
  uint32_t* merge_ranks;
  // Capacity of merge_ranks, independent of merges across allocation failures.
  iree_host_size_t merge_rank_capacity;

  // Maximum token text length seen so far.
  iree_host_size_t max_token_length;

  // Owns the fixed token columns and spelling index once the tokens seal.
  iree_tokenizer_vocab_t* sealed_vocab;
};

//===----------------------------------------------------------------------===//
// Helper Functions
//===----------------------------------------------------------------------===//

// Link the token at |position| into the bucket for its requested ID.
static void iree_tokenizer_vocab_builder_index_id(
    iree_tokenizer_vocab_id_entry_t* index, iree_host_size_t capacity,
    int32_t position) {
  iree_host_size_t bucket = (uint32_t)index[position].id % capacity;
  index[position].next = index[bucket].first;
  index[bucket].first = position;
}

// Rebuild links when the bucket count changes, preserving every requested ID.
static void iree_tokenizer_vocab_builder_reindex_ids(
    iree_tokenizer_vocab_id_entry_t* index, iree_host_size_t count,
    iree_host_size_t capacity) {
  for (iree_host_size_t i = 0; i < capacity; ++i) {
    index[i].first = -1;
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    iree_tokenizer_vocab_builder_index_id(index, capacity, (int32_t)i);
  }
}

// Find an insertion position without depending on the external ID order.
static int32_t iree_tokenizer_vocab_builder_find_id(
    const iree_tokenizer_vocab_builder_t* builder, int32_t token_id) {
  const iree_tokenizer_vocab_id_entry_t* index = builder->id_index;
  if (!index) {
    return (uint32_t)token_id < builder->token_count ? token_id : -1;
  }
  iree_host_size_t bucket = (uint32_t)token_id % builder->token_capacity;
  int32_t position = index[bucket].first;
  while (position >= 0 && index[position].id != token_id) {
    position = index[position].next;
  }
  return position;
}

// Rejects token mutations after their lookup index has been constructed.
static iree_status_t iree_tokenizer_vocab_builder_require_mutable_tokens(
    const iree_tokenizer_vocab_builder_t* builder) {
  if (builder->sealed_vocab) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "vocabulary token set has already been sealed");
  }
  return iree_ok_status();
}

// Ensures token arrays have capacity for at least |min_capacity| tokens.
// Absent scores are implicitly positive zero.
// Tokens and scores are stored in a single slab.
// The optional ID index uses the same capacity as the token slab.
static iree_status_t iree_tokenizer_vocab_builder_reserve_tokens(
    iree_tokenizer_vocab_builder_t* builder, iree_host_size_t min_capacity,
    bool needs_scores) {
  needs_scores |= builder->scores != NULL;
  if (builder->token_capacity >= min_capacity &&
      (!needs_scores || builder->scores)) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  // Grow by 2x or to min_capacity, whichever is larger.
  iree_host_size_t new_capacity = builder->token_capacity;
  if (new_capacity < min_capacity) {
    if (!iree_host_size_checked_mul(new_capacity, 2, &new_capacity)) {
      new_capacity = min_capacity;
    }
    new_capacity = iree_max(16, iree_max(new_capacity, min_capacity));
  }

  // Calculate slab layout: [tokens][scores].
  iree_host_size_t total_size = 0;
  iree_host_size_t scores_offset = 0;
  iree_status_t status = IREE_STRUCT_LAYOUT(
      /*base_size=*/0, &total_size,
      IREE_STRUCT_FIELD(new_capacity, iree_tokenizer_token_t, NULL),
      IREE_STRUCT_FIELD(needs_scores ? new_capacity : 0, double,
                        &scores_offset));
  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  // Allocate new slab.
  void* new_slab = NULL;
  status = iree_allocator_malloc_uninitialized(builder->allocator, total_size,
                                               &new_slab);
  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  // Compute new array pointers.
  uint8_t* base = (uint8_t*)new_slab;
  iree_tokenizer_token_t* new_tokens = (iree_tokenizer_token_t*)base;
  double* new_scores = needs_scores ? (double*)(base + scores_offset) : NULL;

  // Copy existing data from old slab.
  if (builder->token_count > 0) {
    memcpy(new_tokens, builder->tokens,
           builder->token_count * sizeof(iree_tokenizer_token_t));
    if (builder->scores) {
      memcpy(new_scores, builder->scores,
             builder->token_count * sizeof(double));
    } else if (new_scores) {
      // Earlier entries had implicit positive zero scores.
      memset(new_scores, 0, builder->token_count * sizeof(double));
    }
  }

  // Publish the new shared capacity only after all allocations succeed.
  if (builder->id_index && new_capacity > builder->token_capacity) {
    status = iree_allocator_realloc_array(builder->allocator, new_capacity,
                                          sizeof(*builder->id_index),
                                          (void**)&builder->id_index);
    if (!iree_status_is_ok(status)) {
      iree_allocator_free(builder->allocator, new_slab);
      IREE_TRACE_ZONE_END(z0);
      return status;
    }
    iree_tokenizer_vocab_builder_reindex_ids(
        builder->id_index, builder->token_count, new_capacity);
  }

  // Free old slab and commit new pointers.
  iree_allocator_free(builder->allocator, builder->tokens);
  builder->tokens = new_tokens;
  builder->scores = new_scores;
  builder->token_capacity = new_capacity;

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// Ensures string table has capacity for at least |min_capacity| bytes.
static iree_status_t iree_tokenizer_vocab_builder_reserve_strings(
    iree_tokenizer_vocab_builder_t* builder, iree_host_size_t min_capacity) {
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

// Sets a special token ID by type enum.
static iree_status_t iree_tokenizer_vocab_builder_set_special_id(
    iree_tokenizer_special_ids_t* ids, iree_tokenizer_special_token_t type,
    int32_t token_id) {
  switch (type) {
    case IREE_TOKENIZER_SPECIAL_TOKEN_UNK:
      ids->unk = token_id;
      break;
    case IREE_TOKENIZER_SPECIAL_TOKEN_BOS:
      ids->bos = token_id;
      break;
    case IREE_TOKENIZER_SPECIAL_TOKEN_EOS:
      ids->eos = token_id;
      break;
    case IREE_TOKENIZER_SPECIAL_TOKEN_PAD:
      ids->pad = token_id;
      break;
    case IREE_TOKENIZER_SPECIAL_TOKEN_SEP:
      ids->sep = token_id;
      break;
    case IREE_TOKENIZER_SPECIAL_TOKEN_CLS:
      ids->cls = token_id;
      break;
    case IREE_TOKENIZER_SPECIAL_TOKEN_MASK:
      ids->mask = token_id;
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown special token role %d", (int)type);
  }
  return iree_ok_status();
}

// Roles can be set before a token is added or corrected after sealing.
// Resolve them against actual records, including gaps in the ID range.
static iree_status_t iree_tokenizer_vocab_builder_validate_special_ids(
    const iree_tokenizer_special_ids_t* ids,
    const iree_tokenizer_vocab_t* vocab) {
  const int32_t id_array[] = {ids->unk, ids->bos, ids->eos, ids->pad,
                              ids->sep, ids->cls, ids->mask};
  static const char* const names[] = {"unk", "bos", "eos", "pad",
                                      "sep", "cls", "mask"};
  (void)names;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(id_array) && iree_status_is_ok(status); ++i) {
    int32_t id = id_array[i];
    if (id == -1) {
      continue;
    }
    if (id < 0 || id > vocab->max_token_id) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "special token %s ID %d out of range [0, %d]",
                                names[i], id, vocab->max_token_id);
    } else if (iree_any_bit_set(vocab->tokens[id].attributes,
                                IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "special token %s ID %d is unused", names[i], id);
    } else if (i == IREE_TOKENIZER_SPECIAL_TOKEN_UNK &&
               iree_any_bit_set(vocab->tokens[id].attributes,
                                IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unknown ID %d is absent from the model", id);
    }
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Implementation
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_vocab_builder_allocate(
    iree_host_size_t capacity_hint, iree_allocator_t allocator,
    iree_tokenizer_vocab_builder_t** out_builder) {
  IREE_ASSERT_ARGUMENT(out_builder);
  *out_builder = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate builder struct.
  iree_tokenizer_vocab_builder_t* builder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(iree_tokenizer_vocab_builder_t),
                            (void**)&builder));

  // Initialize.
  memset(builder, 0, sizeof(*builder));
  builder->allocator = allocator;
  builder->special_ids = iree_tokenizer_special_ids_none();
  builder->unknown_role = -1;

  // Pre-allocate if hint provided.
  if (capacity_hint > 0) {
    iree_status_t status =
        iree_tokenizer_vocab_builder_reserve_tokens(builder, capacity_hint,
                                                    /*needs_scores=*/false);
    if (!iree_status_is_ok(status)) {
      iree_tokenizer_vocab_builder_free(builder);
      IREE_TRACE_ZONE_END(z0);
      return status;
    }
    // Estimate ~8 bytes per token for strings, with overflow protection.
    iree_host_size_t string_hint = capacity_hint;
    if (string_hint <= IREE_HOST_SIZE_MAX / 8) {
      string_hint *= 8;
    } else {
      string_hint = IREE_HOST_SIZE_MAX;  // Clamp on overflow.
    }
    status = iree_tokenizer_vocab_builder_reserve_strings(builder, string_hint);
    if (!iree_status_is_ok(status)) {
      iree_tokenizer_vocab_builder_free(builder);
      IREE_TRACE_ZONE_END(z0);
      return status;
    }
  }

  *out_builder = builder;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_tokenizer_vocab_builder_add_token(
    iree_tokenizer_vocab_builder_t* builder, iree_string_view_t text,
    double score, iree_tokenizer_token_attr_t attrs) {
  IREE_ASSERT_ARGUMENT(builder);
  return iree_tokenizer_vocab_builder_add_token_with_id(
      builder, (int32_t)builder->token_count, text, score, attrs);
}

iree_status_t iree_tokenizer_vocab_builder_add_token_with_id(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_string_view_t text, double score, iree_tokenizer_token_attr_t attrs) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_vocab_builder_require_mutable_tokens(builder));

  // Validate text.size fits in uint16_t (max token length).
  if (text.size > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "token text too long: %" PRIhsz " > %u", text.size,
                            (unsigned)UINT16_MAX);
  }

  // Check for string_size overflow before addition.
  if (builder->string_size > UINT32_MAX - text.size) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "string table overflow");
  }

  // Ensure token count fits in int32_t (used for positions and token IDs).
  if (builder->token_count >= INT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "vocabulary size limit exceeded");
  }

  // Only positive zero has the same bits as an absent score. An explicit
  // negative zero must survive regardless of where it appears in the input.
  uint64_t score_bits;
  memcpy(&score_bits, &score, sizeof(score_bits));
  IREE_RETURN_IF_ERROR(iree_tokenizer_vocab_builder_reserve_tokens(
      builder, builder->token_count + 1, /*needs_scores=*/score_bits != 0));

  IREE_RETURN_IF_ERROR(iree_tokenizer_vocab_builder_reserve_strings(
      builder, builder->string_size + text.size));

  // An explicit ID equal to its insertion position needs no permutation.
  // Materialize the identity prefix only when an ID first breaks that order.
  if (!builder->id_index && token_id != (int32_t)builder->token_count) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        builder->allocator, builder->token_capacity, sizeof(*builder->id_index),
        (void**)&builder->id_index));
    for (iree_host_size_t i = 0; i < builder->token_count; ++i) {
      builder->id_index[i].id = (int32_t)i;
    }
    iree_tokenizer_vocab_builder_reindex_ids(
        builder->id_index, builder->token_count, builder->token_capacity);
  }

  // Append string to string table.
  if (text.size > 0) {
    memcpy(builder->string_data + builder->string_size, text.data, text.size);
  }

  // Create token entry.
  iree_tokenizer_token_t token = {
      .string_offset = (uint32_t)builder->string_size,
      .string_length = (uint16_t)text.size,
      .attributes = attrs,
  };

  builder->tokens[builder->token_count] = token;
  if (builder->scores) {
    builder->scores[builder->token_count] = score;
  }

  if (builder->id_index) {
    builder->id_index[builder->token_count].id = token_id;
    iree_tokenizer_vocab_builder_index_id(builder->id_index,
                                          builder->token_capacity,
                                          (int32_t)builder->token_count);
  }

  builder->string_size += text.size;
  builder->token_count++;

  // Track maximum token length for buffer sizing.
  if (text.size > builder->max_token_length) {
    builder->max_token_length = text.size;
  }

  return iree_ok_status();
}

// Validate sparse IDs before any allocation sized by the external ID range.
static iree_status_t iree_tokenizer_vocab_builder_validate_ids(
    const iree_tokenizer_vocab_builder_t* builder, int32_t* out_max_token_id) {
  *out_max_token_id = (int32_t)builder->token_count - 1;
  if (!builder->id_index) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  // Find max ID and validate no negative IDs.
  int32_t max_id = -1;
  for (iree_host_size_t i = 0; i < builder->token_count; ++i) {
    int32_t id = builder->id_index[i].id;
    if (id < 0) {
      IREE_RETURN_AND_END_ZONE(z0,
                               iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                                "negative token ID %d", id));
    }
    if (id > max_id) {
      max_id = id;
    }
  }

  // Guard against max_id + 1 overflowing in int32_t domain before casting.
  if (max_id == INT32_MAX) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                             "max token ID at INT32_MAX limit"));
  }
  iree_host_size_t array_size = (iree_host_size_t)(max_id + 1);

  // Validate array_size won't overflow when multiplied by element sizes.
  // Check against iree_tokenizer_token_t (8 bytes) as the largest element
  // type.
  if (array_size > IREE_HOST_SIZE_MAX / sizeof(iree_tokenizer_token_t)) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "sparse ID range too large: max_id=%" PRId32, max_id));
  }

  // Check for excessive sparsity to prevent memory exhaustion DoS.
  // The gap between max_id and token_count represents unused ID slots.
  // Only check when max_id + 1 > token_count (no duplicates); duplicate IDs
  // are caught by the index check below.
  if (array_size > builder->token_count) {
    iree_host_size_t gap = array_size - builder->token_count;
    if (gap > IREE_TOKENIZER_MAX_VOCAB_SPARSITY) {
      IREE_RETURN_AND_END_ZONE(
          z0, iree_make_status(
                  IREE_STATUS_RESOURCE_EXHAUSTED,
                  "vocabulary ID gap too large: %" PRIhsz " unused IDs "
                  "(max_id=%d, token_count=%" PRIhsz "); limit is %" PRIhsz,
                  gap, max_id, builder->token_count,
                  (iree_host_size_t)IREE_TOKENIZER_MAX_VOCAB_SPARSITY));
    }
  }

  // Duplicate IDs shadow an earlier source position in the index.
  for (iree_host_size_t i = 0; i < builder->token_count; ++i) {
    int32_t id = builder->id_index[i].id;
    if (iree_tokenizer_vocab_builder_find_id(builder, id) != (int32_t)i) {
      IREE_RETURN_AND_END_ZONE(z0,
                               iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                                "duplicate token ID %d", id));
    }
  }
  *out_max_token_id = max_id;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// Copy into the final, ID-indexed columns. A dense permutation writes each
// record exactly once. Only a sparse vocabulary needs gap initialization.
static void iree_tokenizer_vocab_builder_copy_tokens(
    const iree_tokenizer_vocab_builder_t* builder, iree_host_size_t id_count,
    iree_tokenizer_token_t* tokens, double* scores) {
  if (!id_count) {
    return;
  }
  if (!builder->id_index) {
    memcpy(tokens, builder->tokens, id_count * sizeof(*tokens));
    if (scores) {
      memcpy(scores, builder->scores, id_count * sizeof(*scores));
    }
    return;
  }

  if (id_count > builder->token_count) {
    for (iree_host_size_t i = 0; i < id_count; ++i) {
      tokens[i] = (iree_tokenizer_token_t){
          .attributes = IREE_TOKENIZER_TOKEN_ATTR_UNUSED};
    }
    if (scores) {
      memset(scores, 0, id_count * sizeof(*scores));
    }
  }
  for (iree_host_size_t i = 0; i < builder->token_count; ++i) {
    int32_t id = builder->id_index[i].id;
    tokens[id] = builder->tokens[i];
    if (scores) {
      scores[id] = builder->scores[i];
    }
  }
}

iree_status_t iree_tokenizer_vocab_builder_set_special_token(
    iree_tokenizer_vocab_builder_t* builder,
    iree_tokenizer_special_token_t type, int32_t token_id) {
  IREE_ASSERT_ARGUMENT(builder);
  return iree_tokenizer_vocab_builder_set_special_id(&builder->special_ids,
                                                     type, token_id);
}

// Finds a token by its target ID and ORs in |attrs|. Returns true if found.
static bool iree_tokenizer_vocab_builder_try_add_token_attrs(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_tokenizer_token_attr_t attrs) {
  int32_t position = iree_tokenizer_vocab_builder_find_id(builder, token_id);
  if (position < 0) {
    return false;
  }
  builder->tokens[position].attributes |= attrs;
  return true;
}

iree_status_t iree_tokenizer_vocab_builder_add_token_attrs(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_tokenizer_token_attr_t attrs) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_vocab_builder_require_mutable_tokens(builder));
  if (!iree_tokenizer_vocab_builder_try_add_token_attrs(builder, token_id,
                                                        attrs)) {
    return iree_status_from_code(IREE_STATUS_NOT_FOUND);
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_vocab_builder_ensure_token(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_string_view_t text, double score, iree_tokenizer_token_attr_t attrs) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_vocab_builder_require_mutable_tokens(builder));

  // Membership and spelling representation belong to the original entry.
  const iree_tokenizer_token_attr_t overlay_attrs =
      attrs & ~(IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY |
                IREE_TOKENIZER_TOKEN_ATTR_PREDECODED);
  if (iree_tokenizer_vocab_builder_try_add_token_attrs(builder, token_id,
                                                       overlay_attrs)) {
    return iree_ok_status();
  }
  // An added spelling is always available for decoding. Only existing
  // entries belong to the original model's vocabulary.
  return iree_tokenizer_vocab_builder_add_token_with_id(
      builder, token_id, text, score,
      attrs | IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY);
}

iree_status_t iree_tokenizer_vocab_builder_seal_tokens(
    iree_tokenizer_vocab_builder_t* builder) {
  IREE_ASSERT_ARGUMENT(builder);
  if (builder->sealed_vocab) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  int32_t max_token_id = -1;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_vocab_builder_validate_ids(builder, &max_token_id));
  const iree_host_size_t id_count = (iree_host_size_t)(max_token_id + 1);

  // Allocate only the initialized columns. The model may live for the
  // entire process, while the builder's growth slack and permutation index
  // are needed only during import.
  iree_host_size_t hash_storage_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_tokenizer_vocab_hash_storage_size(
          builder->token_count, IREE_TOKENIZER_VOCAB_HASH_DEFAULT_LOAD_PERCENT,
          &hash_storage_size));
  iree_host_size_t total_size = 0;
  iree_host_size_t hash_offset = 0;
  iree_host_size_t tokens_offset = 0;
  iree_host_size_t scores_offset = 0;
  iree_host_size_t strings_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          sizeof(iree_tokenizer_vocab_t), &total_size,
          IREE_STRUCT_FIELD_ALIGNED(hash_storage_size, uint8_t, sizeof(void*),
                                    &hash_offset),
          IREE_STRUCT_FIELD(id_count, iree_tokenizer_token_t, &tokens_offset),
          IREE_STRUCT_FIELD_ALIGNED(builder->scores ? id_count : 0, double,
                                    iree_alignof(double), &scores_offset),
          IREE_STRUCT_FIELD(builder->string_size, uint8_t, &strings_offset)));

  // This is the last fallible step. Until it succeeds the mutable builder
  // still owns every spelling, score, and external ID in insertion order.
  uint8_t* storage = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_uninitialized(builder->allocator, total_size,
                                              (void**)&storage));
  iree_tokenizer_token_t* tokens =
      (iree_tokenizer_token_t*)(storage + tokens_offset);
  double* scores = builder->scores ? (double*)(storage + scores_offset) : NULL;
  uint8_t* strings = storage + strings_offset;
  iree_tokenizer_vocab_builder_copy_tokens(builder, id_count, tokens, scores);
  if (builder->string_size) {
    memcpy(strings, builder->string_data, builder->string_size);
  }

  iree_allocator_free(builder->allocator, builder->tokens);
  iree_allocator_free(builder->allocator, builder->id_index);
  iree_allocator_free(builder->allocator, builder->string_data);
  builder->tokens = NULL;
  builder->scores = NULL;
  builder->id_index = NULL;
  builder->string_data = NULL;

  iree_tokenizer_vocab_t* vocab = (iree_tokenizer_vocab_t*)storage;
  *vocab = (iree_tokenizer_vocab_t){
      .allocator = builder->allocator,
      .tokens = tokens,
      .scores = scores,
      .token_count = builder->token_count,
      .max_token_id = max_token_id,
      .string_data = strings,
      .string_size = builder->string_size,
      .hash = iree_tokenizer_vocab_hash_initialize(
          tokens, id_count,
          iree_make_const_byte_span(strings, builder->string_size),
          iree_make_byte_span(storage + hash_offset, hash_storage_size)),
      .max_token_length = builder->max_token_length,
  };
  builder->sealed_vocab = vocab;

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

int32_t iree_tokenizer_vocab_builder_lookup(
    const iree_tokenizer_vocab_builder_t* builder, iree_string_view_t text) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT(builder->sealed_vocab);
  return iree_tokenizer_vocab_lookup(builder->sealed_vocab, text);
}

int32_t iree_tokenizer_vocab_builder_lookup_model_token(
    const iree_tokenizer_vocab_builder_t* builder, iree_string_view_t text) {
  return iree_tokenizer_vocab_lookup_model_token(builder->sealed_vocab, text);
}

iree_string_view_t iree_tokenizer_vocab_builder_model_token_text(
    const iree_tokenizer_vocab_builder_t* builder, int32_t token_id) {
  return iree_tokenizer_vocab_model_token_text(builder->sealed_vocab, token_id);
}

void iree_tokenizer_vocab_builder_set_byte_alphabet(
    iree_tokenizer_vocab_builder_t* builder) {
  builder->sealed_vocab->has_byte_alphabet = true;
}

iree_status_t iree_tokenizer_vocab_builder_bind_role(
    iree_tokenizer_vocab_builder_t* builder,
    iree_tokenizer_special_token_t role, iree_string_view_t spelling) {
  int32_t id = iree_tokenizer_vocab_builder_lookup(builder, spelling);
  if (id < 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "role token '%.*s' is absent from the vocabulary",
                            (int)spelling.size, spelling.data);
  }
  if (role == IREE_TOKENIZER_SPECIAL_TOKEN_UNK) {
    builder->unknown_role = id;
    return iree_ok_status();
  }
  return iree_tokenizer_vocab_builder_set_special_id(&builder->special_ids,
                                                     role, id);
}

// Reserve both columns before committing the new rule. A NULL rank leaves
// ordinary ordered vocabularies in their compact two-ID representation.
static iree_status_t iree_tokenizer_vocab_builder_append_merge(
    iree_tokenizer_vocab_builder_t* builder, uint32_t left_id,
    uint32_t right_id, const uint32_t* rank) {
  iree_host_size_t index = builder->merge_count;
  if (index >= UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many BPE merge rules");
  }
  if (index == builder->merge_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        builder->allocator, iree_max(64, index + 1), sizeof(*builder->merges),
        &builder->merge_capacity, (void**)&builder->merges));
  }
  if (rank || builder->merge_ranks) {
    if (index >= builder->merge_rank_capacity) {
      bool populate_indices = !builder->merge_ranks;
      IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
          builder->allocator, builder->merge_capacity,
          sizeof(*builder->merge_ranks), &builder->merge_rank_capacity,
          (void**)&builder->merge_ranks));
      if (populate_indices) {
        for (iree_host_size_t i = 0; i < index; ++i) {
          builder->merge_ranks[i] = (uint32_t)i;
        }
      }
    }
    builder->merge_ranks[index] = rank ? *rank : (uint32_t)index;
  }
  builder->merges[index] = (iree_tokenizer_merge_t){left_id, right_id};
  ++builder->merge_count;
  return iree_ok_status();
}

iree_status_t iree_tokenizer_vocab_builder_add_merge(
    iree_tokenizer_vocab_builder_t* builder, uint32_t left_id,
    uint32_t right_id) {
  IREE_ASSERT_ARGUMENT(builder);
  return iree_tokenizer_vocab_builder_append_merge(builder, left_id, right_id,
                                                   NULL);
}

iree_status_t iree_tokenizer_vocab_builder_add_merge_with_rank(
    iree_tokenizer_vocab_builder_t* builder, uint32_t left_id,
    uint32_t right_id, uint32_t rank) {
  IREE_ASSERT_ARGUMENT(builder);
  if (rank == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "UINT32_MAX is reserved for absent BPE merges");
  }
  return iree_tokenizer_vocab_builder_append_merge(builder, left_id, right_id,
                                                   &rank);
}

iree_status_t iree_tokenizer_vocab_builder_build(
    iree_tokenizer_vocab_builder_t* builder,
    iree_tokenizer_vocab_t** out_vocab) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_vocab);
  *out_vocab = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_vocab_builder_seal_tokens(builder));
  iree_tokenizer_vocab_t* vocab = builder->sealed_vocab;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_tokenizer_vocab_builder_validate_special_ids(
              &builder->special_ids, vocab));

  // Publish the roles and transfer the merge columns without copying.
  vocab->special_ids = builder->special_ids;
  vocab->model_unknown_id = builder->special_ids.unk;
  if (builder->unknown_role >= 0) {
    vocab->special_ids.unk = builder->unknown_role;
  }
  vocab->merges = builder->merges;
  vocab->merge_ranks = builder->merge_ranks;
  vocab->merge_count = builder->merge_count;
  iree_allocator_free(builder->allocator, builder);

  *out_vocab = vocab;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_tokenizer_vocab_builder_free(
    iree_tokenizer_vocab_builder_t* builder) {
  if (!builder) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t allocator = builder->allocator;

  iree_allocator_free(allocator, builder->tokens);
  iree_allocator_free(allocator, builder->id_index);
  iree_allocator_free(allocator, builder->string_data);
  iree_allocator_free(allocator, builder->merges);
  iree_allocator_free(allocator, builder->merge_ranks);
  iree_allocator_free(allocator, builder->sealed_vocab);
  iree_allocator_free(allocator, builder);
  IREE_TRACE_ZONE_END(z0);
}
