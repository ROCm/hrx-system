// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/x86/legalization.h"

#include "loom/codegen/low/descriptors.h"
#include "loom/ir/module.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/x86/records/target_records.h"
#include "loom/target/arch/x86/vector_insert.h"
#include "loom/transforms/math/legalize.h"
#include "loom/transforms/vector/cast_packet_legalization.h"
#include "loom/transforms/vector/grouped_packet_legalization.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_transfer.h"
#include "loom/transforms/vector/shape_legalization.h"
#include "loom/transforms/vector/target_legalization.h"
#include "loom/transforms/vector/to_scalar.h"

static bool loom_x86_descriptor_features_available(
    const loom_target_legalization_context_t* context,
    const loom_low_descriptor_t* descriptor) {
  const loom_low_descriptor_set_t* descriptor_set = context->descriptor_set;
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  const uint64_t feature_bits = loom_target_legalization_context_bundle(context)
                                    ->config->contract_feature_bits;
  for (uint16_t i = 0; i < layout->feature_mask_word_count; ++i) {
    const uint64_t required_bits =
        descriptor_set->feature_mask_words[layout->feature_mask_word_start + i];
    const uint64_t available_bits = i == 0 ? feature_bits : 0;
    if ((required_bits & ~available_bits) != 0) {
      return false;
    }
  }
  return true;
}

static bool loom_x86_match_vector_float8_extension(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_vector_extf_result(op));
  return loom_scalar_type_set_contains(
      LOOM_SCALAR_TYPE_SET_16BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F32,
      loom_type_element_type(result_type));
}

static bool loom_x86_match_vector_narrow_float_truncation(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_vector_fptrunc_result(op));
  return loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_F8E4M3 |
                                           LOOM_SCALAR_TYPE_SET_F8E5M2 |
                                           LOOM_SCALAR_TYPE_SET_16BIT_FLOAT,
                                       loom_type_element_type(result_type));
}

// Only F32/F64 have direct integer conversion descriptors. Narrow results
// stage through F32 and let each stage choose its own native packet width.
static bool loom_x86_match_vector_integer_to_float(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  return loom_scalar_type_set_contains(
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
      loom_type_element_type(result_type));
}

static iree_status_t loom_x86_legalize_vector_conversion(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };

  // A legal query can retain an unavailable primary descriptor so Low
  // verification reports its precise missing features. Scalarize only that
  // fallback; contracts executable on this target remain native.
  const loom_target_contract_query_result_t* contract_result =
      context->contract_query_result;
  if (contract_result != NULL &&
      contract_result->outcome == LOOM_TARGET_CONTRACT_QUERY_LEGAL &&
      (contract_result->selected_descriptor == NULL ||
       loom_x86_descriptor_features_available(
           context, contract_result->selected_descriptor))) {
    return iree_ok_status();
  }

  // Capture each source lane at the authored conversion. Reconstructing a
  // producer at a later scalar consumer could move a read across an aliasing
  // write and change the converted value.
  bool rewritten = false;
  IREE_RETURN_IF_ERROR(loom_vector_descriptor_to_scalar_rewrite_op(
      context->pass, context->rewriter, op, &rewritten));
  if (rewritten) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  }
  return iree_ok_status();
}

static iree_status_t loom_x86_legalize_vector_divrem(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };

  // Preserve the quotient/remainder tuple while converting unsupported vector
  // carriers to scalar lanes. Each lane can then select the paired native
  // divide instead of the shared fallback splitting the source operation.
  bool rewritten = false;
  IREE_RETURN_IF_ERROR(loom_vector_descriptor_to_scalar_rewrite_op(
      context->pass, context->rewriter, op, &rewritten));
  if (rewritten) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  }
  return iree_ok_status();
}

static iree_status_t loom_x86_legalize_vector_packets(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  bool rewritten = false;
  if (!context->vector_packet_policy) {
    // Raw snapshots can stay in GPRs on the scalar profile, even at odd
    // byte addresses. SIMD profiles retain their native packet selection.
    if (loom_vector_load_isa(op) || loom_vector_store_isa(op)) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_widen_transfer(
          context, op, /*word_bytes=*/8, /*required_alignment=*/1, &rewritten));
      if (rewritten) {
        out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
      }
    }
    return iree_ok_status();
  }
  if (context->source_function_has_unsupported_vector_carrier) {
    return iree_ok_status();
  }

  switch (op->kind) {
    case LOOM_OP_VECTOR_BROADCAST:
    case LOOM_OP_VECTOR_CONCAT:
    case LOOM_OP_VECTOR_SELECT:
    case LOOM_OP_VECTOR_TABLE_LOOKUP: {
      IREE_RETURN_IF_ERROR(
          loom_vector_static_shape_rewrite_op(context, op, &rewritten));
      break;
    }
    case LOOM_OP_VECTOR_LOAD: {
      IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_load(
          context, op, context->vector_packet_policy,
          /*require_native_memory=*/false, &rewritten));
      break;
    }
    case LOOM_OP_VECTOR_STORE: {
      IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_store(
          context, op, context->vector_packet_policy, &rewritten));
      break;
    }
    case LOOM_OP_VECTOR_INSERT: {
      IREE_RETURN_IF_ERROR(
          loom_vector_static_shape_rewrite_op(context, op, &rewritten));
      if (!rewritten) {
        IREE_RETURN_IF_ERROR(
            loom_x86_vector_insert_legalize(context, op, &rewritten));
      }
      break;
    }
    case LOOM_OP_VECTOR_EXTRACT:
    case LOOM_OP_VECTOR_SLICE: {
      IREE_RETURN_IF_ERROR(
          loom_vector_static_shape_rewrite_op(context, op, &rewritten));
      if (!rewritten && loom_vector_slice_isa(op) &&
          loom_vector_slice_offsets(op).count != 0) {
        const loom_vector_packet_consumer_materializer_t materializer =
            loom_vector_predicate_extension_packet_materializer();
        IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_dynamic_slice(
            context, op, context->vector_packet_policy, &materializer,
            &rewritten));
      }
      break;
    }
    default:
      IREE_ASSERT_UNREACHABLE();
  }
  if (rewritten) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  }
  return iree_ok_status();
}

static const loom_target_legalizer_rule_t kX86LegalizerRules[] = {
    LOOM_VECTOR_UNROLL_LANES_RULE(SITOFP, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
                                  loom_vector_match_stored_lane),
    LOOM_VECTOR_UNROLL_LANES_RULE(UITOFP, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
                                  loom_vector_match_stored_lane),
    LOOM_MATH_ENCODED_EXTREMA_RULES(SCALAR, LOOM_SCALAR_TYPE_SET_FLOAT_LE16),
    LOOM_MATH_ENCODED_EXTREMA_RULES(VECTOR, LOOM_SCALAR_TYPE_SET_FLOAT_LE16),
    LOOM_MATH_ENCODED_EXTREMA_REDUCTION_RULE(
        LOOM_SCALAR_TYPE_SET_FLOAT_LE16, loom_math_match_extremum_reduction),
    {
        .root_kind = LOOM_OP_VECTOR_BROADCAST,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_TRANSPOSE,
        .legalize = loom_vector_legalize_packet_transpose,
    },
    {
        .root_kind = LOOM_OP_VECTOR_CONCAT,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SELECT,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_TABLE_LOOKUP,
        .legalize = loom_x86_legalize_vector_packets,
    },
    // Expand literals independently from their patch users so x86 construction
    // selection can retain an immutable vector load before sparse lane updates.
    {
        .root_kind = LOOM_OP_VECTOR_CONSTANTI,
        .legalize = loom_vector_legalize_literal_base_elements,
    },
    {
        .root_kind = LOOM_OP_VECTOR_CONSTANTF,
        .legalize = loom_vector_legalize_literal_base_elements,
    },
    {
        .root_kind = LOOM_OP_VECTOR_LOAD,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        // A native-width store may terminate packets retained from an
        // oversized producer graph without materializing its logical result.
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
        .root_kind = LOOM_OP_VECTOR_STORE,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_EXTRACT,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SLICE,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_INSERT,
        .legalize = loom_x86_legalize_vector_packets,
    },
    {
        .root_kind = LOOM_OP_VECTOR_EXTF,
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_F8E4M3 | LOOM_SCALAR_TYPE_SET_F8E5M2,
        .match = loom_x86_match_vector_float8_extension,
        .legalize = loom_x86_legalize_vector_conversion,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FPTRUNC,
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_16BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F32,
        .match = loom_x86_match_vector_narrow_float_truncation,
        .legalize = loom_x86_legalize_vector_conversion,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
        .root_kind = LOOM_OP_VECTOR_SITOFP,
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_I32 | LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_x86_match_vector_integer_to_float,
        .legalize = loom_x86_legalize_vector_conversion,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
        .root_kind = LOOM_OP_VECTOR_UITOFP,
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_I32 | LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_x86_match_vector_integer_to_float,
        .legalize = loom_x86_legalize_vector_conversion,
    },
    {
        .root_kind = LOOM_OP_VECTOR_DIVREMSI,
        .legalize = loom_x86_legalize_vector_divrem,
    },
    {
        .root_kind = LOOM_OP_VECTOR_DIVREMUI,
        .legalize = loom_x86_legalize_vector_divrem,
    },
};

const loom_target_legalizer_provider_t
    loom_x86_target_legalizer_provider_storage = {
        .name = IREE_SVL("x86"),
        .scope = {.target_stable_id = LOOM_X86_TARGET_STABLE_ID},
        .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
        .rules = kX86LegalizerRules,
        .rule_count = IREE_ARRAYSIZE(kX86LegalizerRules),
};

const loom_target_legalizer_provider_t* loom_x86_target_legalizer_provider(
    void) {
  return &loom_x86_target_legalizer_provider_storage;
}
