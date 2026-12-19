// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/vector_memory.h"

#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/transforms/vector/packet_transfer.h"
#include "loom/transforms/vector/shape_legalization.h"
#include "loom/transforms/vector/to_scalar.h"
#include "loom/util/fact_vector_partition.h"

// A full Y store can terminate a narrowing expression. Wider native
// stores consume computed partitions or decomposable arithmetic that
// needs indexed lanes. Leave intact matrix products and copies in CM.
static bool loom_aie_native_store_uses_packets(
    const loom_target_legalization_context_t* context, loom_value_id_t value,
    uint64_t bit_count) {
  if (bit_count <= 1024) {
    return bit_count == 1024;
  }
  if (loom_target_legalization_store_has_deferred_packets(context, value)) {
    return true;
  }
  if (bit_count > context->vector_packet_policy->maximum_indexed_bit_count) {
    const loom_op_t* producer =
        loom_rewriter_value_defining_op(context->rewriter, value);
    if (producer &&
        iree_any_bit_set(loom_op_effective_traits(context->module, producer),
                         LOOM_TRAIT_DECOMPOSABLE)) {
      return true;
    }
  }
  const loom_value_fact_vector_partition_t partition =
      loom_value_fact_table_query_vector_partition(context->fact_table, value);
  return iree_any_bit_set(
      partition.flags, LOOM_VALUE_FACT_VECTOR_PARTITION_FLAG_COMPUTED_PACKETS);
}

iree_status_t loom_aie_legalize_vector_memory(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  const bool store = entry->root_kind == LOOM_OP_VECTOR_STORE;
  const loom_type_t type = loom_module_value_type(
      context->module,
      store ? loom_vector_store_value(op) : loom_vector_load_result(op));
  const loom_scalar_type_t element = loom_type_element_type(type);
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  const int32_t bits = loom_vector_packet_element_bit_count(policy, element);
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_DEFER};
  // A 32-bit address carrier cannot transfer a 64-bit source index or offset.
  if (bits != loom_scalar_type_bitwidth(element)) {
    return iree_ok_status();
  }

  const bool native_store = store && context->contract_query_result->outcome ==
                                         LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  if (native_store) {
    const uint64_t width =
        (uint64_t)loom_type_dim_static_size_at(type, 0) * bits;
    if (!loom_aie_native_store_uses_packets(
            context, loom_vector_store_value(op), width)) {
      return iree_ok_status();
    }
  } else {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT;
    bool packed = false;
    IREE_RETURN_IF_ERROR(loom_vector_packet_widen_transfer(
        context, op, /*word_bytes=*/4, /*required_alignment=*/4, &packed));
    if (packed) {
      out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
      return iree_ok_status();
    }
  }

  // Shared view normalization exposes contiguous lanes before final memory
  // expansion. Packetization can also consume values too wide for any single
  // source carrier.
  const bool shaped = loom_type_rank(type) > 1;
  const bool can_expand =
      (!shaped || context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) &&
      loom_target_legalization_op_has_source_vector_carriers(context, op);
  // Accumulator transfers must be legal over the entire authored extent.
  // Projected memory contracts check this before an invalid address could
  // be split into many independently illegal scalar accesses.
  const bool accumulator =
      can_expand && loom_type_rank(type) == 1 &&
      (uint64_t)loom_type_dim_static_size_at(type, 0) * bits >
          policy->maximum_indexed_bit_count;
  // A decomposable consumer can stream an exclusive input too wide for a
  // source carrier. Keep it intact until the consumer selects its packets.
  if (!store && !shaped && !can_expand &&
      context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
      loom_vector_packet_private_staging_allowed(policy) &&
      !iree_any_bit_set(loom_vector_load_memory_flags(op),
                        LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
    const loom_use_t* use = loom_value_single_use(
        loom_module_value(context->module, loom_vector_load_result(op)));
    if (use && iree_any_bit_set(loom_op_effective_traits(
                                    context->module, loom_use_user_op(*use)),
                                LOOM_TRAIT_DECOMPOSABLE)) {
      out_result->action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
      return iree_ok_status();
    }
  }
  bool rewritten = false;
  if (shaped && can_expand) {
    IREE_RETURN_IF_ERROR(
        loom_vector_static_shape_memory_rewrite_op(context, op, &rewritten));
  }
  if (!rewritten) {
    if (store) {
      IREE_RETURN_IF_ERROR(
          loom_vector_packet_legalize_store(context, op, policy, &rewritten));
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_load(
          context, op, policy, /*require_native_memory=*/accumulator,
          &rewritten));
    }
  }
  if (!rewritten && !native_store && can_expand && !accumulator) {
    if (context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER) {
      out_result->action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
    } else if (store) {
      IREE_RETURN_IF_ERROR(loom_vector_store_captured_to_scalar_rewrite_op(
          context->pass, context->rewriter, op, &rewritten));
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_to_scalar_rewrite_op(
          context->pass, context->rewriter, op, &rewritten));
    }
  }
  if (rewritten) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  }
  return iree_ok_status();
}
