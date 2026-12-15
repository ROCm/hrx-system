// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/storage_identity.h"

#include <string.h>

#include "loom/codegen/low/storage_relation.h"
#include "loom/ir/module.h"
#include "loom/ops/low/capture.h"
#include "loom/ops/op_defs.h"

typedef struct loom_low_storage_identity_builder_t {
  // Function-local value domain defining valid identity ordinals.
  const loom_local_value_domain_t* domain;
  // Domain values plus reserved preparation capacity.
  loom_value_ordinal_t capacity;
  // Function-lifetime arena owning the lazily allocated origin table.
  iree_arena_allocator_t* arena;
  // Union-find parents indexed by function-local value ordinal.
  loom_value_ordinal_t* origins;
} loom_low_storage_identity_builder_t;

static iree_status_t loom_low_storage_identity_require_origins(
    loom_low_storage_identity_builder_t* builder) {
  if (builder->origins != NULL) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      builder->arena, builder->capacity, sizeof(*builder->origins),
      (void**)&builder->origins));
  for (loom_value_ordinal_t i = 0; i < builder->capacity; ++i) {
    builder->origins[i] = i;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_storage_identity_union(
    loom_low_storage_identity_builder_t* builder,
    const loom_low_storage_relation_t* relation) {
  IREE_ASSERT_EQ(relation->destination_unit_offset, 0u);
  IREE_ASSERT_EQ(relation->source_unit_offset, 0u);

  IREE_RETURN_IF_ERROR(loom_low_storage_identity_require_origins(builder));
  const loom_value_ordinal_t destination = loom_low_storage_identity_origin(
      builder->origins, loom_local_value_domain_ordinal(
                            builder->domain, relation->destination_value_id));
  const loom_value_ordinal_t source = loom_low_storage_identity_origin(
      builder->origins, loom_local_value_domain_ordinal(
                            builder->domain, relation->source_value_id));
  if (destination != source) {
    builder->origins[destination] = source;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_storage_identity_visit_region(
    loom_low_storage_identity_builder_t* builder, const loom_region_t* region) {
  const loom_block_t* block = NULL;
  loom_region_for_each_block(region, block) {
    const loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
      if (op->tied_result_count != 0 ||
          loom_traits_have_storage_relation(op->traits)) {
        loom_low_storage_relation_iterator_t iterator;
        loom_low_storage_relation_iterator_initialize(builder->domain->module,
                                                      op, &iterator);
        loom_low_storage_relation_t relation;
        while (loom_low_storage_relation_iterator_next(&iterator, &relation)) {
          if (relation.kind == LOOM_LOW_STORAGE_RELATION_SAME_STORAGE &&
              iree_any_bit_set(relation.flags,
                               LOOM_LOW_STORAGE_RELATION_FLAG_HARD)) {
            IREE_RETURN_IF_ERROR(
                loom_low_storage_identity_union(builder, &relation));
          }
        }
      }
      if (!iree_any_bit_set(builder->domain->flags,
                            LOOM_LOCAL_VALUE_DOMAIN_FLAG_REGION_TREE)) {
        continue;
      }
      loom_region_t* const* regions = loom_op_regions(op);
      for (uint8_t i = 0; i < op->region_count; ++i) {
        if (regions[i] != NULL) {
          IREE_RETURN_IF_ERROR(
              loom_low_storage_identity_visit_region(builder, regions[i]));
        }
      }
    }
  }
  return iree_ok_status();
}

iree_status_t loom_low_storage_identity_build(
    const loom_local_value_domain_t* domain,
    iree_host_size_t additional_value_capacity, iree_arena_allocator_t* arena,
    loom_value_ordinal_t** out_origins) {
  *out_origins = NULL;
  if (additional_value_capacity >
      LOOM_VALUE_ORDINAL_INVALID - domain->value_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "function preparation exceeds value ordinal range");
  }
  const loom_value_ordinal_t capacity =
      domain->value_count + (loom_value_ordinal_t)additional_value_capacity;
  loom_low_storage_identity_builder_t builder = {
      .domain = domain,
      .capacity = capacity,
      .arena = arena,
  };
  IREE_RETURN_IF_ERROR(
      loom_low_storage_identity_visit_region(&builder, domain->region));
  if (builder.origins != NULL) {
    for (loom_value_ordinal_t i = 0; i < domain->value_count; ++i) {
      builder.origins[i] = loom_low_storage_identity_origin(builder.origins, i);
    }
  }
  *out_origins = builder.origins;
  return iree_ok_status();
}

// A required block argument with one incoming value preserves its contents.
// Distinct incoming values can rebind the register without a consuming use.
// Self edges carry the current contents through unchanged.
static loom_value_ordinal_t loom_low_storage_forwarded_input(
    const loom_cfg_graph_t* graph, const loom_value_ordinal_t* storage_origins,
    const loom_value_t* value, loom_value_ordinal_t ordinal) {
  const loom_block_t* block = loom_value_def_block(value);
  const uint16_t index = loom_value_def_index(value);
  if (!loom_block_arg_has_identity(block, index)) {
    // Ordinary incoming edges establish independent ownership, even if a
    // downstream alias or destructive update shares this argument's register.
    return ordinal;
  }
  if (block->parent_region != graph->region) {
    // The retained predecessor index only covers the immediate function CFG.
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  const loom_cfg_edge_index_span_t predecessors =
      loom_cfg_graph_predecessor_edges(graph, block->region_index);
  loom_value_ordinal_t source = ordinal;
  bool required = false;
  bool distinct = false;
  for (iree_host_size_t i = 0; i < predecessors.count; ++i) {
    const loom_cfg_edge_info_t* edge =
        loom_cfg_graph_edge(graph, predecessors.values[i]);
    const loom_value_slice_t args = loom_direct_branch_args(edge->terminator);
    const loom_value_ordinal_t input = loom_module_value_ordinal_scratch_lookup(
        graph->module, args.values[index]);
    if (input == ordinal) {
      continue;
    }
    required |= storage_origins[input] == storage_origins[ordinal];
    distinct |= source != ordinal && source != input;
    source = input;
  }
  // If only self edges require identity, the argument still owns its inputs.
  if (!required) {
    return ordinal;
  }
  return distinct ? LOOM_VALUE_ORDINAL_INVALID : source;
}

iree_status_t loom_low_storage_contents_classify(
    const loom_cfg_graph_t* graph, const loom_value_id_t* value_ids,
    loom_value_ordinal_t value_count,
    const loom_value_ordinal_t* storage_origins, loom_value_ordinal_t* versions,
    iree_arena_allocator_t* arena,
    const loom_low_storage_content_flags_t** out_flags) {
  *out_flags = NULL;
  if (storage_origins == NULL) {
    return iree_ok_status();
  }
  loom_low_storage_content_flags_t* flags = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, value_count, sizeof(*flags), (void**)&flags));
  memset(flags, 0, value_count * sizeof(*flags));

  const iree_arena_checkpoint_t checkpoint = iree_arena_checkpoint_save(arena);
  loom_value_ordinal_t* contents = versions;
  if (!contents) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, value_count, sizeof(*contents), (void**)&contents));
  }
  memset(contents, 0xFF, value_count * sizeof(*contents));
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    const loom_value_ordinal_t storage = storage_origins[i];
    if (storage != i) {
      contents[storage] = storage;
      contents[i] = i;
    }
  }

  // Refine each required component. Destructive results start fresh
  // versions. Nonwriting aliases and unchanged edges observe one version.
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    if (contents[i] == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    const loom_value_t* value = loom_module_value(graph->module, value_ids[i]);
    loom_value_ordinal_t source;
    if (loom_value_is_block_arg(value)) {
      source =
          loom_low_storage_forwarded_input(graph, storage_origins, value, i);
      if (source == LOOM_VALUE_ORDINAL_INVALID) {
        flags[storage_origins[i]] |= LOOM_LOW_STORAGE_REBOUND;
        continue;
      }
    } else {
      const loom_value_id_t input = loom_low_capture_identity_source(value);
      if (input == LOOM_VALUE_ID_INVALID) {
        continue;
      }
      source = loom_module_value_ordinal_scratch_lookup(graph->module, input);
    }
    contents[i] = loom_low_storage_identity_origin(contents, source);
  }

  // Accumulate ownership by content version and rebinding by physical owner.
  // Publish both at every member before releasing the temporary parents.
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    if (contents[i] == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    const loom_value_ordinal_t content =
        loom_low_storage_identity_origin(contents, i);
    const loom_value_t* value = loom_module_value(graph->module, value_ids[i]);
    if (content != i) {
      flags[content] |= LOOM_LOW_STORAGE_CONTENT_SHARED;
      if (loom_value_is_block_arg(value)) {
        flags[content] |= LOOM_LOW_STORAGE_CONTENT_FORWARDED;
      }
    }
    if (loom_value_consuming_use_count(value) != 0) {
      flags[content] |= LOOM_LOW_STORAGE_CONTENT_CONSUMED;
    }
  }
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    if (contents[i] != LOOM_VALUE_ORDINAL_INVALID) {
      flags[i] = flags[contents[i]] |
                 (flags[storage_origins[i]] & LOOM_LOW_STORAGE_REBOUND);
    }
  }
  iree_arena_checkpoint_restore(&checkpoint);
  *out_flags = flags;
  return iree_ok_status();
}
