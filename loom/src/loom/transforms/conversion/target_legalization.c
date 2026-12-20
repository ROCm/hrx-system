// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/conversion/target_legalization.h"

#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/math_policy.h"
#include "loom/util/fact_table.h"
#include "loom/util/numeric_format.h"

static loom_type_t loom_conversion_retype(loom_type_t type,
                                          loom_scalar_type_t element) {
  type.header =
      loom_type_make_header(loom_type_kind(type), element, loom_type_rank(type),
                            loom_type_flags(type));
  return type;
}

// Staged conversions are attribute-free one-operand, one-result operations.
static iree_status_t loom_conversion_build_stage(
    loom_builder_t* builder, loom_op_kind_t kind, uint8_t flags,
    loom_value_id_t input, loom_type_t result_type, loom_location_id_t location,
    loom_op_t** out_op) {
  IREE_RETURN_IF_ERROR(
      loom_builder_allocate_op(builder, kind, 1, 1, 0, 0, 0, location, out_op));
  (*out_op)->instance_flags = flags;
  loom_op_operands(*out_op)[0] = input;
  IREE_RETURN_IF_ERROR(loom_builder_define_result(
      builder, result_type, &loom_op_results(*out_op)[0]));
  return loom_builder_finalize_op(builder, *out_op);
}

// Builds a shape-preserving conversion chain through the supplied intermediate
// element types. The caller positions the builder before |op| and supplies
// an input for which the chain preserves the original rounding.
static iree_status_t loom_conversion_stage_chain(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_value_id_t input, const loom_scalar_type_t* intermediate_elements,
    iree_host_size_t intermediate_count, const loom_op_kind_t* stage_kinds,
    loom_target_legalizer_result_t* out_result) {
  const loom_type_t input_type = loom_module_value_type(context->module, input);
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_op_results(op)[0]);

  loom_rewriter_t* rewriter = context->rewriter;
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t stage_input = input;
  for (iree_host_size_t stage_index = 0; stage_index <= intermediate_count;
       ++stage_index) {
    loom_type_t stage_result_type = result_type;
    if (stage_index < intermediate_count) {
      stage_result_type = loom_conversion_retype(
          input_type, intermediate_elements[stage_index]);
      IREE_RETURN_IF_ERROR(loom_module_intern_type(
          context->module, stage_result_type, &stage_result_type));
    }
    // Only floating precision casts carry instance flags. Both dialects
    // share FloatConversionFlags. DAZ applies to the authored input, FTZ to
    // the final result. Intermediate rounding stays strict.
    const uint8_t flags =
        op->instance_flags &
        (stage_index == 0 ? LOOM_SCALAR_FLOATCONVERSIONFLAGS_DAZ
         : stage_index == intermediate_count
             ? LOOM_SCALAR_FLOATCONVERSIONFLAGS_FTZ
             : 0);
    loom_op_t* stage = NULL;
    IREE_RETURN_IF_ERROR(loom_conversion_build_stage(
        &rewriter->builder, stage_kinds[stage_index], flags, stage_input,
        stage_result_type, op->location, &stage));
    stage_input = loom_op_results(stage)[0];
  }
  const loom_value_id_t replacement = stage_input;
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}

static iree_status_t loom_conversion_stage_through(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_value_id_t input, loom_scalar_type_t intermediate_element,
    loom_op_kind_t first_kind, loom_op_kind_t second_kind,
    loom_target_legalizer_result_t* out_result) {
  const loom_scalar_type_t intermediate_elements[] = {intermediate_element};
  const loom_op_kind_t stage_kinds[] = {first_kind, second_kind};
  return loom_conversion_stage_chain(context, op, input, intermediate_elements,
                                     IREE_ARRAYSIZE(intermediate_elements),
                                     stage_kinds, out_result);
}

// F16/FP8 finite values fit I32 (or U32 for defined unsigned conversions).
// Keep the intermediate narrow instead of requiring an F32-to-I64 instruction.
static iree_status_t loom_conversion_legalize_narrow_float_to_i64(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  const bool is_signed =
      op->kind == LOOM_OP_SCALAR_FPTOSI || op->kind == LOOM_OP_VECTOR_FPTOSI;
  const bool is_vector = loom_type_is_vector(
      loom_module_value_type(context->module, loom_op_operands(op)[0]));
  const loom_scalar_type_t intermediate_elements[] = {
      LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_I32,
  };
  const loom_op_kind_t stage_kinds[] = {
      is_vector ? LOOM_OP_VECTOR_EXTF : LOOM_OP_SCALAR_EXTF,
      op->kind,
      is_vector ? (is_signed ? LOOM_OP_VECTOR_EXTSI : LOOM_OP_VECTOR_EXTUI)
                : (is_signed ? LOOM_OP_SCALAR_EXTSI : LOOM_OP_SCALAR_EXTUI),
  };
  return loom_conversion_stage_chain(
      context, op, loom_op_operands(op)[0], intermediate_elements,
      IREE_ARRAYSIZE(intermediate_elements), stage_kinds, out_result);
}

static bool loom_conversion_integer_exact_in_f32(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_scalar_type_t input_element) {
  const loom_float_integer_conversion_kind_t kind =
      op->kind == LOOM_OP_SCALAR_SITOFP || op->kind == LOOM_OP_VECTOR_SITOFP
          ? LOOM_FLOAT_INTEGER_CONVERSION_SIGNED
          : LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED;
  const loom_value_facts_t facts = loom_value_fact_table_lookup(
      context->fact_table, loom_op_const_operands(op)[0]);
  return loom_scalar_type_set_contains(
      loom_value_facts_integer_exact_float_types(input_element, kind, facts),
      LOOM_SCALAR_TYPE_F32);
}

static bool loom_conversion_match_integer_to_float(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  const loom_scalar_type_t result_element = loom_type_element_type(
      loom_module_value_type(context->module, loom_op_results(op)[0]));
  // All integers near a finite F16/FP8 rounding boundary are exact in F32.
  // Larger magnitudes overflow IEEE formats or saturate E4M3 identically.
  if (result_element == LOOM_SCALAR_TYPE_F16 ||
      result_element == LOOM_SCALAR_TYPE_F8E4M3 ||
      result_element == LOOM_SCALAR_TYPE_F8E5M2) {
    return true;
  }
  const loom_scalar_type_t input_element = loom_type_element_type(
      loom_module_value_type(context->module, loom_op_operands(op)[0]));
  if (result_element == LOOM_SCALAR_TYPE_BF16) {
    // Subwords are exact in F32. Words can be aligned before conversion.
    // An I64 still needs a proof that the original input is exact in F32.
    return input_element != LOOM_SCALAR_TYPE_I64 ||
           loom_conversion_integer_exact_in_f32(context, op, input_element);
  }
  const bool narrow_input = loom_scalar_type_set_contains(
      LOOM_SCALAR_TYPE_SET_I1 | LOOM_SCALAR_TYPE_SET_I8 |
          LOOM_SCALAR_TYPE_SET_I16,
      input_element);
  return narrow_input && (result_element == LOOM_SCALAR_TYPE_F32 ||
                          result_element == LOOM_SCALAR_TYPE_F64);
}

static iree_status_t loom_conversion_word_constant(loom_builder_t* builder,
                                                   loom_location_id_t location,
                                                   loom_type_t type,
                                                   int32_t value,
                                                   loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  if (loom_type_is_vector(type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_splati_build(builder, value, type, location, &op));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_i64(value), type, location, &op));
  }
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

// Both dialects use the scalar CmpIPredicate schema.
static iree_status_t loom_conversion_integer_select(
    loom_builder_t* builder, loom_location_id_t location, loom_type_t type,
    loom_value_id_t lhs, loom_scalar_cmpi_predicate_t predicate,
    loom_value_id_t rhs, loom_value_id_t true_value,
    loom_value_id_t false_value, loom_value_id_t* out_result) {
  const bool vector = loom_type_is_vector(type);
  loom_op_t* comparison;
  if (vector) {
    IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
        builder, (uint8_t)predicate, lhs, rhs, type,
        loom_conversion_retype(type, LOOM_SCALAR_TYPE_I1), location,
        &comparison));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(builder, predicate, lhs, rhs,
                                                location, &comparison));
  }
  loom_op_t* select;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_select_build : loom_scf_select_build)(
          builder, loom_op_results(comparison)[0], true_value, false_value,
          type, location, &select));
  *out_result = loom_op_results(select)[0];
  return iree_ok_status();
}

// For |x| >= 2^24, every BF16 midpoint is a multiple of 65536. Keep
// multiples of 512 fixed and move each intervening integer to the center
// of its interval. This preserves ties and which side of a tie x is on.
// F32 represents every resulting multiple of 256 exactly across I32/U32.
static iree_status_t loom_conversion_align_bf16_word(
    loom_builder_t* builder, loom_location_id_t location, loom_type_t type,
    bool is_signed, loom_value_id_t input, loom_value_id_t* out_input) {
  const bool vector = loom_type_is_vector(type);
  loom_value_id_t limit, upper_mask, odd_bit;
  IREE_RETURN_IF_ERROR(
      loom_conversion_word_constant(builder, location, type, 1 << 24, &limit));
  IREE_RETURN_IF_ERROR(loom_conversion_word_constant(builder, location, type,
                                                     -256, &upper_mask));
  IREE_RETURN_IF_ERROR(
      loom_conversion_word_constant(builder, location, type, 256, &odd_bit));

  // (x & -256) | (-x & 256) sets bit 8 iff any of the low nine bits
  // were set. The borrow in the modular negation supplies the sticky bit.
  loom_op_t* opposite = NULL;
  loom_op_t* sticky = NULL;
  loom_op_t* upper = NULL;
  loom_op_t* aligned = NULL;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_negi_build : loom_scalar_negi_build)(
          builder, input, type, location, &opposite));
  IREE_RETURN_IF_ERROR((vector ? loom_vector_andi_build
                               : loom_scalar_andi_build)(
      builder, loom_op_results(opposite)[0], odd_bit, type, location, &sticky));
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_andi_build : loom_scalar_andi_build)(
          builder, input, upper_mask, type, location, &upper));
  IREE_RETURN_IF_ERROR((vector ? loom_vector_ori_build : loom_scalar_ori_build)(
      builder, loom_op_results(upper)[0], loom_op_results(sticky)[0], type,
      location, &aligned));

  // Smaller magnitudes are already exact. Signed max(x, -x) also keeps
  // INT32_MIN on this path, which is exact as a power of two.
  loom_value_id_t magnitude = input;
  if (is_signed) {
    loom_op_t* maximum = NULL;
    IREE_RETURN_IF_ERROR(
        (vector ? loom_vector_maxsi_build : loom_scalar_maxsi_build)(
            builder, input, loom_op_results(opposite)[0], type, location,
            &maximum));
    magnitude = loom_op_results(maximum)[0];
  }
  return loom_conversion_integer_select(
      builder, location, type, magnitude,
      is_signed ? LOOM_SCALAR_CMPI_PREDICATE_SLT
                : LOOM_SCALAR_CMPI_PREDICATE_ULT,
      limit, input, loom_op_results(aligned)[0], out_input);
}

static iree_status_t loom_conversion_legalize_integer_to_float(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  const bool is_signed =
      op->kind == LOOM_OP_SCALAR_SITOFP || op->kind == LOOM_OP_VECTOR_SITOFP;
  loom_value_id_t input = loom_op_operands(op)[0];
  const loom_type_t input_type = loom_module_value_type(context->module, input);
  const bool is_vector = loom_type_is_vector(input_type);
  const loom_scalar_type_t result_element = loom_type_element_type(
      loom_module_value_type(context->module, loom_op_results(op)[0]));
  loom_builder_t* builder = &context->rewriter->builder;
  loom_builder_set_before(builder, op);
  if (is_vector && context->vector_packet_policy) {
    // The intermediate may need more registers than either authored edge.
    // Give the packet planner first claim before expanding individual lanes.
    loom_target_legalization_record_component_packet_materialization(context);
  }
  if (result_element == LOOM_SCALAR_TYPE_F32 ||
      result_element == LOOM_SCALAR_TYPE_F64) {
    const loom_op_kind_t extend_kind =
        is_vector ? (is_signed ? LOOM_OP_VECTOR_EXTSI : LOOM_OP_VECTOR_EXTUI)
                  : (is_signed ? LOOM_OP_SCALAR_EXTSI : LOOM_OP_SCALAR_EXTUI);
    return loom_conversion_stage_through(context, op, input,
                                         LOOM_SCALAR_TYPE_I32, extend_kind,
                                         op->kind, out_result);
  }
  if (result_element == LOOM_SCALAR_TYPE_BF16 &&
      loom_type_element_type(input_type) == LOOM_SCALAR_TYPE_I32 &&
      !loom_conversion_integer_exact_in_f32(context, op,
                                            LOOM_SCALAR_TYPE_I32)) {
    IREE_RETURN_IF_ERROR(loom_conversion_align_bf16_word(
        builder, op->location, input_type, is_signed, input, &input));
  }
  return loom_conversion_stage_through(
      context, op, input, LOOM_SCALAR_TYPE_F32, op->kind,
      is_vector ? LOOM_OP_VECTOR_FPTRUNC : LOOM_OP_SCALAR_FPTRUNC, out_result);
}

static iree_status_t loom_conversion_legalize_float_to_integer(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  const loom_scalar_type_t input_element = loom_type_element_type(
      loom_module_value_type(context->module, loom_op_operands(op)[0]));
  const loom_scalar_type_t result_element = loom_type_element_type(
      loom_module_value_type(context->module, loom_op_results(op)[0]));
  loom_builder_set_before(&context->rewriter->builder, op);
  if (result_element == LOOM_SCALAR_TYPE_I64 &&
      loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_F16 |
                                        LOOM_SCALAR_TYPE_SET_F8E4M3 |
                                        LOOM_SCALAR_TYPE_SET_F8E5M2,
                                    input_element)) {
    return loom_conversion_legalize_narrow_float_to_i64(context, op,
                                                        out_result);
  }
  const bool is_vector = loom_type_is_vector(
      loom_module_value_type(context->module, loom_op_operands(op)[0]));
  // Every F16/BF16/FP8 source value widens exactly, so the original toward-zero
  // conversion and its defined integer result domain are unchanged.
  return loom_conversion_stage_through(
      context, op, loom_op_operands(op)[0], LOOM_SCALAR_TYPE_F32,
      is_vector ? LOOM_OP_VECTOR_EXTF : LOOM_OP_SCALAR_EXTF, op->kind,
      out_result);
}

static iree_status_t loom_conversion_widen_fp8(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_type_t input_type, loom_type_t result_type) {
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = op->location;
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_numeric_float_encoding_t source, target;
  loom_numeric_float_encoding(loom_type_element_type(input_type), &source);
  loom_numeric_float_encoding(loom_type_element_type(result_type), &target);
  const int shift = target.mantissa_bit_count - source.mantissa_bit_count;
  const int32_t bias =
      (int32_t)(target.one_magnitude - (source.one_magnitude << shift));
  // The two payload bitcasts can also flatten and restore a ranked
  // vector. Keep splats and arithmetic in one-dimensional registers.
  loom_type_t byte = loom_conversion_retype(input_type, LOOM_SCALAR_TYPE_I8);
  uint64_t lane_count;
  if (loom_type_rank(byte) > 1 && !byte.encoding_id &&
      loom_type_static_element_count(byte, &lane_count) &&
      lane_count <= LOOM_DIM_MAX_STATIC_SIZE) {
    byte = loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I8,
                               loom_dim_pack_static((int64_t)lane_count), 0);
  }
  const loom_type_t carrier = loom_conversion_retype(byte, target.integer_type);
  // Keep a full packet of halfwords when the target can compute on it.
  // Scalar arithmetic uses a register-sized word and truncates once.
  const bool vector = loom_type_is_vector(input_type);
  const loom_scalar_type_t element =
      vector ? loom_target_math_policy_encoding_word(
                   rewriter->math_policy, rewriter->math_target_bundle,
                   target.integer_type)
             : LOOM_SCALAR_TYPE_I32;
  const loom_type_t word = loom_conversion_retype(byte, element);
  const bool ieee =
      source.special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE;

#define LOOM_FP8_VALUE(destination, kind, ...)                              \
  do {                                                                      \
    loom_op_t* value_op;                                                    \
    IREE_RETURN_IF_ERROR(                                                   \
        (vector ? loom_vector_##kind##_build : loom_scalar_##kind##_build)( \
            builder, __VA_ARGS__, location, &value_op));                    \
    (destination) = loom_op_results(value_op)[0];                           \
  } while (0)
#define LOOM_FP8_CONSTANT(name, value)                \
  loom_value_id_t name;                               \
  IREE_RETURN_IF_ERROR(loom_conversion_word_constant( \
      builder, location, word, (int32_t)(value), &(name)))

  loom_value_id_t raw, bits, magnitude;
  LOOM_FP8_VALUE(raw, bitcast, loom_op_operands(op)[0], input_type, byte);
  LOOM_FP8_VALUE(bits, extsi, raw, byte, word);
  LOOM_FP8_CONSTANT(mask, source.magnitude_mask);
  LOOM_FP8_VALUE(magnitude, andi, bits, mask, word);
  LOOM_FP8_CONSTANT(distance, shift);
  LOOM_FP8_CONSTANT(limit, source.special_magnitude);
  loom_value_id_t payload;
  if (!bias) {
    // Equal exponent encodings map subnormals and infinities directly.
    LOOM_FP8_VALUE(payload, shli, 0, bits, distance, word);
  } else {
    // For positive magnitude m and K = 2^fraction_bits, n(j) = 2^j*m - j*K
    // restores j fraction bits and borrows j exponents. The next candidate
    // differs by 2^j*m - K, so the running minimum stops changing once
    // the significand is normalized. Normal inputs keep n(0) throughout.
    loom_value_id_t normalized = magnitude;
    for (int j = 0; j < source.mantissa_bit_count; ++j) {
      loom_value_id_t next;
      LOOM_FP8_VALUE(next, addi, 0, normalized, normalized, word);
      if (j != 1) {
        LOOM_FP8_CONSTANT(correction,
                          (j - 1) * (1 << source.mantissa_bit_count));
        LOOM_FP8_VALUE(next, addi, 0, next, correction, word);
      }
      LOOM_FP8_VALUE(normalized, minsi, normalized, next, word);
    }
    LOOM_FP8_CONSTANT(offset, bias);
    LOOM_FP8_VALUE(payload, shli, 0, normalized, distance, word);
    LOOM_FP8_VALUE(payload, addi, 0, payload, offset, word);
    LOOM_FP8_CONSTANT(zero, 0);
    IREE_RETURN_IF_ERROR(loom_conversion_integer_select(
        builder, location, word, magnitude, LOOM_SCALAR_CMPI_PREDICATE_EQ, zero,
        zero, payload, &payload));
    if (ieee) {
      LOOM_FP8_CONSTANT(infinity, target.special_magnitude);
      IREE_RETURN_IF_ERROR(loom_conversion_integer_select(
          builder, location, word, magnitude, LOOM_SCALAR_CMPI_PREDICATE_EQ,
          limit, infinity, payload, &payload));
    }
    LOOM_FP8_CONSTANT(sign_mask, ~(int32_t)target.magnitude_mask);
    loom_value_id_t sign;
    LOOM_FP8_VALUE(sign, andi, bits, sign_mask, word);
    LOOM_FP8_VALUE(payload, ori, payload, sign, word);
  }
  // Both FP8 sources widen NaNs to a positive quiet NaN.
  LOOM_FP8_CONSTANT(nan_bits, target.special_magnitude | target.quiet_nan_bit);
  IREE_RETURN_IF_ERROR(loom_conversion_integer_select(
      builder, location, word, magnitude,
      ieee ? LOOM_SCALAR_CMPI_PREDICATE_SGT : LOOM_SCALAR_CMPI_PREDICATE_EQ,
      limit, nan_bits, payload, &payload));
  if (target.integer_type != element) {
    LOOM_FP8_VALUE(payload, trunci, payload, word, carrier);
  }
  loom_value_id_t result;
  LOOM_FP8_VALUE(result, bitcast, payload, carrier, result_type);

#undef LOOM_FP8_CONSTANT
#undef LOOM_FP8_VALUE
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &result, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &result, 1);
}

// A singleton can use the scalar recipe without broadcasting constants,
// independent of the number of unit dimensions in the authored shape.
static bool loom_conversion_single_lane(loom_type_t vector_type) {
  for (uint8_t i = 0; i < loom_type_rank(vector_type); ++i) {
    if (loom_type_dim(vector_type, i) != loom_dim_pack_static(1)) {
      return false;
    }
  }
  return true;
}

static bool loom_conversion_match_float_extension(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  const loom_type_t input_type =
      loom_module_value_type(context->module, loom_op_const_operands(op)[0]);
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  const bool vector = loom_type_is_vector(input_type);
  if (vector && loom_conversion_single_lane(input_type)) {
    return false;
  }
  if (loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_F64) {
    // Form an intermediate vector only when the target computes in
    // packets of doubles. Per-thread scalar casts can retire each lane.
    return !vector ||
           (context->math_policy && context->math_policy->f64_recipe_lanes > 1);
  }
  return loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_8BIT_FLOAT,
                                       loom_type_element_type(input_type));
}

static iree_status_t loom_conversion_legalize_float_extension(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  const loom_type_t input_type =
      loom_module_value_type(context->module, loom_op_const_operands(op)[0]);
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  loom_builder_set_before(&context->rewriter->builder, op);
  const loom_scalar_type_t result = loom_type_element_type(result_type);
  const loom_target_math_policy_t* policy = context->math_policy;
  if (result == LOOM_SCALAR_TYPE_F64 ||
      (result == LOOM_SCALAR_TYPE_F32 && policy && policy->table &&
       loom_scalar_type_set_contains(policy->table->f16_extension_types,
                                     loom_type_element_type(input_type)) &&
       loom_target_math_policy_match_features(
           policy, context->rewriter->math_target_bundle,
           policy->f16_extension_feature_class))) {
    return loom_conversion_stage_through(
        context, op, loom_op_const_operands(op)[0],
        result == LOOM_SCALAR_TYPE_F64 ? LOOM_SCALAR_TYPE_F32
                                       : LOOM_SCALAR_TYPE_F16,
        op->kind, op->kind, out_result);
  }
  IREE_RETURN_IF_ERROR(
      loom_conversion_widen_fp8(context, op, input_type, result_type));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

iree_status_t loom_conversion_narrow_vector_through_f32(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  const loom_value_id_t input = loom_vector_fptrunc_input(op);
  if (loom_conversion_single_lane(
          loom_module_value_type(context->module, input))) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT;
    return iree_ok_status();
  }
  loom_builder_set_before(&context->rewriter->builder, op);
  if (context->vector_packet_policy) {
    loom_target_legalization_record_component_packet_materialization(context);
  }
  return loom_conversion_stage_through(context, op, input, LOOM_SCALAR_TYPE_F32,
                                       LOOM_OP_VECTOR_EXTF,
                                       LOOM_OP_VECTOR_FPTRUNC, out_result);
}

static const loom_target_legalizer_rule_t kConversionLegalizerRules[] = {
    {
        .root_kind = LOOM_OP_SCALAR_EXTF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .match = loom_conversion_match_float_extension,
        .legalize = loom_conversion_legalize_float_extension,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_VECTOR_EXTF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .match = loom_conversion_match_float_extension,
        .legalize = loom_conversion_legalize_float_extension,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_SCALAR_SITOFP,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INTEGER,
        .match = loom_conversion_match_integer_to_float,
        .legalize = loom_conversion_legalize_integer_to_float,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_SCALAR_UITOFP,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INTEGER,
        .match = loom_conversion_match_integer_to_float,
        .legalize = loom_conversion_legalize_integer_to_float,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_VECTOR_SITOFP,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INTEGER,
        .match = loom_conversion_match_integer_to_float,
        .legalize = loom_conversion_legalize_integer_to_float,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_VECTOR_UITOFP,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INTEGER,
        .match = loom_conversion_match_integer_to_float,
        .legalize = loom_conversion_legalize_integer_to_float,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_SCALAR_FPTOSI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_16BIT_FLOAT |
                                       LOOM_SCALAR_TYPE_SET_F8E4M3 |
                                       LOOM_SCALAR_TYPE_SET_F8E5M2,
        .legalize = loom_conversion_legalize_float_to_integer,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_SCALAR_FPTOUI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_16BIT_FLOAT |
                                       LOOM_SCALAR_TYPE_SET_F8E4M3 |
                                       LOOM_SCALAR_TYPE_SET_F8E5M2,
        .legalize = loom_conversion_legalize_float_to_integer,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_VECTOR_FPTOSI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_16BIT_FLOAT |
                                       LOOM_SCALAR_TYPE_SET_F8E4M3 |
                                       LOOM_SCALAR_TYPE_SET_F8E5M2,
        .legalize = loom_conversion_legalize_float_to_integer,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_VECTOR_FPTOUI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_16BIT_FLOAT |
                                       LOOM_SCALAR_TYPE_SET_F8E4M3 |
                                       LOOM_SCALAR_TYPE_SET_F8E5M2,
        .legalize = loom_conversion_legalize_float_to_integer,
    },
};

static const loom_target_legalizer_provider_t kConversionLegalizerProvider = {
    .name = IREE_SVL("conversion"),
    .scope = LOOM_LOW_DESCRIPTOR_SCOPE_SHARED,
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE,
    .rules = kConversionLegalizerRules,
    .rule_count = IREE_ARRAYSIZE(kConversionLegalizerRules),
};

const loom_target_legalizer_provider_t*
loom_conversion_target_legalizer_provider(void) {
  return &kConversionLegalizerProvider;
}
