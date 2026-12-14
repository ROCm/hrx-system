// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/vector_decode.h"

#include "loom/ops/encoding/auxiliary.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/util/fact_table.h"

// The widest intermediate is F32. One 1024-bit packet also holds a whole
// number of packed FP4 words, independent of the spacing of scale groups.
enum { LOOM_AIE_MX_LANES = 32 };

static loom_type_t loom_aie_mx_type(loom_scalar_type_t element,
                                    uint32_t lanes) {
  return loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, lanes, 0);
}

// Bind a single SSA result. Each step uses the ordinary typed IR builder.
#define LOOM_MX_VALUE(name, kind, ...)                                  \
  loom_op_t* name##_op;                                                 \
  IREE_RETURN_IF_ERROR(                                                 \
      loom_##kind##_build(builder, __VA_ARGS__, location, &name##_op)); \
  const loom_value_id_t name = loom_##kind##_result(name##_op)

typedef struct loom_aie_mx_scales_t {
  // Packed E8M0 bytes in logical group order.
  loom_value_id_t words;
  // Mask for the F32 exponent after positioning one scale byte.
  loom_value_id_t mask;
  // Number of logical lanes that share one byte.
  uint32_t group_size;
  // Most recently extracted word, reused across four groups.
  loom_value_id_t word;
  // Biased exponent of the current group, reused across packet boundaries.
  loom_value_id_t exponent;
} loom_aie_mx_scales_t;

// Visit complete or partial groups in increasing lane order. Keep the scale
// packed until a group starts, then broadcast K << 23 over its live lanes.
static iree_status_t loom_aie_mx_exponents(loom_builder_t* builder,
                                           loom_location_id_t location,
                                           loom_aie_mx_scales_t* scales,
                                           uint32_t begin, uint32_t count,
                                           loom_value_id_t* out_value) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_value_id_t groups[LOOM_AIE_MX_LANES];
  uint32_t group_count = 0;
  for (uint32_t i = begin; i < begin + count;) {
    const uint32_t group = i / scales->group_size;
    const uint32_t offset = i % scales->group_size;
    if (offset == 0) {
      const uint32_t byte = group % 4;
      if (byte == 0) {
        const int64_t word_index = group / 4;
        LOOM_MX_VALUE(word, vector_extract, scales->words, NULL, 0, &word_index,
                      1, i32);
        scales->word = word;
      }
      // Move bit 8*byte to bit 23. Only the top byte shifts right.
      LOOM_MX_VALUE(shift, scalar_constant,
                    loom_attr_i64(byte == 3 ? 1 : 23 - 8 * byte), i32);
      loom_value_id_t aligned;
      if (byte == 3) {
        LOOM_MX_VALUE(high, scalar_shrui, scales->word, shift, i32);
        aligned = high;
      } else {
        LOOM_MX_VALUE(low, scalar_shli, 0, scales->word, shift, i32);
        aligned = low;
      }
      LOOM_MX_VALUE(exponent, scalar_andi, aligned, scales->mask, i32);
      scales->exponent = exponent;
    }
    const uint32_t length =
        iree_min(begin + count - i, scales->group_size - offset);
    LOOM_MX_VALUE(broadcast, vector_splat, scales->exponent,
                  loom_aie_mx_type(LOOM_SCALAR_TYPE_I32, length));
    groups[group_count++] = broadcast;
    i += length;
  }
  *out_value = groups[0];
  if (group_count > 1) {
    LOOM_MX_VALUE(joined, vector_concat, 0, groups, group_count,
                  loom_aie_mx_type(LOOM_SCALAR_TYPE_I32, count));
    *out_value = joined;
  }
  return iree_ok_status();
}

// An E2M1 nibble s.eef maps to the E5M2 byte s.000ee.f0. This represents
// x * 2^-14 exactly, including the subnormal fraction and both zeros.
// The scale calculation absorbs the bias difference.
static iree_status_t loom_aie_mx_payload(loom_builder_t* builder,
                                         loom_location_id_t location,
                                         loom_value_id_t payload,
                                         uint32_t elements_per_word,
                                         uint32_t count,
                                         loom_value_id_t* out_value) {
  loom_type_t type = loom_module_value_type(builder->module, payload);
  if (elements_per_word > 1) {
    const uint32_t unpacked_count =
        loom_type_dim_static_size_at(type, 0) * elements_per_word;
    const loom_type_t bytes = loom_aie_mx_type(LOOM_SCALAR_TYPE_I8, count);
    LOOM_MX_VALUE(unpacked, vector_bitunpacks, 4, payload,
                  loom_aie_mx_type(LOOM_SCALAR_TYPE_I8, unpacked_count));
    loom_value_id_t codes = unpacked;
    if (unpacked_count != count) {
      const int64_t start = 0;
      LOOM_MX_VALUE(prefix, vector_slice, unpacked, NULL, 0, &start, 1, bytes);
      codes = prefix;
    }
    LOOM_MX_VALUE(doubled, vector_addi, 0, codes, codes, bytes);
    LOOM_MX_VALUE(mask, vector_splati, (int8_t)0x8E, bytes);
    LOOM_MX_VALUE(bits, vector_andi, doubled, mask, bytes);
    type = loom_aie_mx_type(LOOM_SCALAR_TYPE_F8E5M2, count);
    LOOM_MX_VALUE(values, vector_bitcast, bits, bytes, type);
    payload = values;
  }
  LOOM_MX_VALUE(wide, vector_extf, 0, payload, type,
                loom_aie_mx_type(LOOM_SCALAR_TYPE_F32, count));
  *out_value = wide;
  return iree_ok_status();
}

// Scale the exponent without ever multiplying by an F32 subnormal. Let P
// be the magnitude bits and K the scale byte. P + (K << 23) fits unsigned
// i32. Clip before debiasing so upper overflow becomes infinity and lower
// underflow can be detected with a signed maximum.
static iree_status_t loom_aie_mx_apply(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t payload, loom_value_id_t scale, bool fp4, uint32_t count,
    loom_scalar_type_t result_element, loom_value_id_t* out_value) {
  const loom_type_t f32 = loom_aie_mx_type(LOOM_SCALAR_TYPE_F32, count);
  const loom_type_t i32 = loom_aie_mx_type(LOOM_SCALAR_TYPE_I32, count);
  const loom_type_t mask = loom_aie_mx_type(LOOM_SCALAR_TYPE_I1, count);
  const uint32_t bias_bits = (127u - (fp4 ? 14u : 0u)) << 23;
  LOOM_MX_VALUE(raw, vector_bitcast, payload, f32, i32);
  // The reserved scale overrides all payloads, including signed zeros.
  LOOM_MX_VALUE(reserved, vector_splati, 0x7F800000, i32);
  LOOM_MX_VALUE(invalid, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, scale,
                reserved, i32, mask);
  LOOM_MX_VALUE(quiet_nan, vector_splati, 0x7FC00000, i32);
  LOOM_MX_VALUE(bits, vector_select, invalid, quiet_nan, raw, i32);
  LOOM_MX_VALUE(magnitude_mask, vector_splati, 0x7FFFFFFF, i32);
  LOOM_MX_VALUE(magnitude, vector_andi, bits, magnitude_mask, i32);
  LOOM_MX_VALUE(sign, vector_xori, bits, magnitude, i32);
  LOOM_MX_VALUE(lifted, vector_addi, 0, magnitude, scale, i32);
  LOOM_MX_VALUE(limit, vector_splati, (int32_t)(0x7F800000u + bias_bits), i32);
  LOOM_MX_VALUE(clipped, vector_minui, lifted, limit, i32);
  LOOM_MX_VALUE(bias, vector_splati, bias_bits, i32);
  LOOM_MX_VALUE(normal, vector_subi, 0, clipped, bias, i32);

  // Let base = 2 (2^-13 for FP4). Cap the lifted F32 value t at
  // base. Within [base, 2*base] each ULP is base * 2^-23. The bits
  // of base + t minus the bits of base therefore recover 2^23 * t /
  // base, the subnormal significand in units of 2^-149. For a normal
  // result this saturates at the smallest normal. For a subnormal
  // result it dominates the debiased bits, which omit the leading one.
  // For nonzero finite inputs t is normal and t/base is a multiple
  // of 2^-17. Even a native flush-to-zero addition is exact here.
  loom_value_id_t subnormal;
  if (result_element == LOOM_SCALAR_TYPE_F16) {
    // Every F32 subnormal rounds to signed zero in F16.
    LOOM_MX_VALUE(zero, vector_splati, 0, i32);
    subnormal = zero;
  } else {
    LOOM_MX_VALUE(threshold, vector_splati, bias_bits + (1u << 23), i32);
    LOOM_MX_VALUE(tiny_bits, vector_minui, lifted, threshold, i32);
    LOOM_MX_VALUE(tiny, vector_bitcast, tiny_bits, i32, f32);
    LOOM_MX_VALUE(base, vector_bitcast, threshold, i32, f32);
    LOOM_MX_VALUE(sum, vector_addf, LOOM_VECTOR_FASTMATHFLAGS_AFN, tiny, base,
                  f32);
    LOOM_MX_VALUE(sum_bits, vector_bitcast, sum, f32, i32);
    LOOM_MX_VALUE(tiny_value, vector_subi, 0, sum_bits, threshold, i32);
    subnormal = tiny_value;
  }
  LOOM_MX_VALUE(scaled, vector_maxsi, normal, subnormal, i32);

  // Scaling applies only to 0 < magnitude < +infinity. Subtracting
  // one in unsigned lanes implements both bounds with a single compare.
  LOOM_MX_VALUE(unit, vector_splati, 1, i32);
  LOOM_MX_VALUE(preceding, vector_subi, 0, magnitude, unit, i32);
  LOOM_MX_VALUE(last_finite, vector_splati, 0x7F7FFFFF, i32);
  LOOM_MX_VALUE(nonzero_finite, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_ULT,
                preceding, last_finite, i32, mask);
  LOOM_MX_VALUE(absolute, vector_select, nonzero_finite, scaled, magnitude,
                i32);
  LOOM_MX_VALUE(result_bits, vector_ori, absolute, sign, i32);
  LOOM_MX_VALUE(result, vector_bitcast, result_bits, i32, f32);
  *out_value = result;
  if (result_element != LOOM_SCALAR_TYPE_F32) {
    LOOM_MX_VALUE(rounded, vector_fptrunc, 0, result, f32,
                  loom_aie_mx_type(result_element, count));
    *out_value = rounded;
  }
  return iree_ok_status();
}

// The same packed byte expression covers each linear scale topology.
static uint32_t loom_aie_mx_group_size(
    const loom_value_fact_encoded_operand_schema_t* schema, uint32_t count) {
  switch (schema->scale_topology) {
    case LOOM_VALUE_FACT_SCALE_TOPOLOGY_ROW:
    case LOOM_VALUE_FACT_SCALE_TOPOLOGY_TENSOR_GLOBAL:
      return count;
    case LOOM_VALUE_FACT_SCALE_TOPOLOGY_COLUMN:
      return 1;
    case LOOM_VALUE_FACT_SCALE_TOPOLOGY_GROUP_1D:
    case LOOM_VALUE_FACT_SCALE_TOPOLOGY_BLOCK_1D:
      return schema->scale_group.element_count;
    case LOOM_VALUE_FACT_SCALE_TOPOLOGY_BLOCK_2D:
      // A rank-one result occupies just the first row of blocks.
      return schema->scale_group.shape[1];
    default:
      return 0;
  }
}

// FP8 carriers name their own floating format. The other E4M3 and FNUZ
// policies interpret some byte codes differently and cannot use those casts.
static uint32_t loom_aie_mx_elements_per_word(
    const loom_value_fact_encoded_operand_schema_t* schema,
    loom_scalar_type_t type) {
  if (schema->payload_packing == LOOM_VALUE_FACT_PAYLOAD_PACKING_DENSE_LANES) {
    return (schema->element_format ==
                LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3FN &&
            type == LOOM_SCALAR_TYPE_F8E4M3) ||
           (schema->element_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E5M2 &&
            type == LOOM_SCALAR_TYPE_F8E5M2);
  }
  if (schema->payload_packing ==
          LOOM_VALUE_FACT_PAYLOAD_PACKING_LITTLE_ENDIAN_NIBBLES &&
      schema->element_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F4_E2M1 &&
      loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
                                    type)) {
    return (uint32_t)loom_scalar_type_bitwidth(type) / 4;
  }
  return 0;
}

iree_status_t loom_aie_legalize_vector_decode(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  loom_rewriter_t* rewriter = context->rewriter;
  loom_value_fact_encoding_summary_t summary;
  if (!loom_value_facts_query_encoding_summary(
          &context->fact_table->context,
          loom_rewriter_value_facts(rewriter, loom_vector_decode_schema(op)),
          &summary)) {
    return iree_ok_status();
  }
  const loom_value_fact_encoded_operand_schema_t* schema =
      &summary.storage_schema.encoded_operand;
  if (schema->scale_format != LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E8M0 ||
      schema->affine_policy != LOOM_VALUE_FACT_AFFINE_POLICY_SCALE_ONLY ||
      schema->scale_operand_count != 1 ||
      schema->secondary_scale_format != LOOM_VALUE_FACT_NUMERIC_FORMAT_NONE ||
      schema->codebook_policy != LOOM_VALUE_FACT_CODEBOOK_POLICY_NONE ||
      schema->sparsity_policy != LOOM_VALUE_FACT_SPARSITY_POLICY_NONE) {
    return iree_ok_status();
  }

  const loom_value_id_t payload = loom_vector_decode_payload(op);
  const loom_type_t payload_type =
      loom_module_value_type(context->module, payload);
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_vector_decode_result(op));
  const loom_scalar_type_t result_element = loom_type_element_type(result_type);
  const uint32_t elements_per_word = loom_aie_mx_elements_per_word(
      schema, loom_type_element_type(payload_type));
  uint32_t count, payload_count;
  if (!elements_per_word ||
      !loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_16BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F32,
          result_element) ||
      !loom_vector_packet_static_lane_count(result_type, &count) ||
      !loom_vector_packet_static_lane_count(payload_type, &payload_count) ||
      count != schema->payload_element_count ||
      count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT * LOOM_AIE_MX_LANES ||
      payload_count != (count + elements_per_word - 1) / elements_per_word) {
    return iree_ok_status();
  }
  const uint32_t group_size = loom_aie_mx_group_size(schema, count);
  loom_encoding_auxiliary_view_t auxiliary;
  if (!group_size ||
      !loom_encoding_auxiliary_view_resolve(
          context->module, loom_vector_decode_auxiliary(op),
          loom_vector_decode_auxiliary_names(op), &auxiliary, NULL) ||
      auxiliary.values[LOOM_ENCODING_AUXILIARY_KEY_SCALE] ==
          LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  const loom_value_id_t words =
      auxiliary.values[LOOM_ENCODING_AUXILIARY_KEY_SCALE];
  const loom_type_t scale_type = loom_module_value_type(context->module, words);
  uint32_t scale_words;
  if (loom_type_element_type(scale_type) != LOOM_SCALAR_TYPE_I32 ||
      !loom_vector_packet_static_lane_count(scale_type, &scale_words) ||
      (count - 1) / group_size / 4 >= scale_words) {
    return iree_ok_status();
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_location_id_t location = op->location;
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  LOOM_MX_VALUE(mask, scalar_constant, loom_attr_i64(0x7F800000),
                loom_type_scalar(LOOM_SCALAR_TYPE_I32));
  loom_aie_mx_scales_t scales = {
      .words = words, .mask = mask, .group_size = group_size};
  loom_value_id_t packets[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t packet_count = 0;
  for (uint32_t base = 0; base < count; base += LOOM_AIE_MX_LANES) {
    const uint32_t size = iree_min(LOOM_AIE_MX_LANES, count - base);
    loom_value_id_t scale;
    IREE_RETURN_IF_ERROR(
        loom_aie_mx_exponents(builder, location, &scales, base, size, &scale));
    loom_value_id_t codes = payload;
    if (size != count) {
      const int64_t offset = base / elements_per_word;
      const uint32_t length =
          (size + elements_per_word - 1) / elements_per_word;
      LOOM_MX_VALUE(slice, vector_slice, payload, NULL, 0, &offset, 1,
                    loom_vector_packet_type(payload_type, length));
      codes = slice;
    }
    loom_value_id_t value;
    IREE_RETURN_IF_ERROR(loom_aie_mx_payload(builder, location, codes,
                                             elements_per_word, size, &value));
    IREE_RETURN_IF_ERROR(loom_aie_mx_apply(
        builder, location, value, scale, elements_per_word > 1, size,
        result_element, &packets[packet_count++]));
  }

  loom_value_id_t replacement = packets[0];
  if (packet_count > 1) {
    LOOM_MX_VALUE(joined, vector_concat, 0, packets, packet_count, result_type);
    replacement = joined;
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

#undef LOOM_MX_VALUE
