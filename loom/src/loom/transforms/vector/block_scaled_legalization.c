// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/block_scaled_legalization.h"

#include "loom/ops/encoding/auxiliary.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/math_policy.h"
#include "loom/transforms/vector/float8_legalization.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/util/fact_table.h"

// A packet covers one OCP MX scale group or two NVFP4 scale groups.
enum { LOOM_MX_LANES = 32 };

// Only for exact widening products with finite operands and a separately
// determined sign. These permissions never propagate to the consumer.
enum {
  LOOM_MX_WIDEN_FLAGS =
      LOOM_VECTOR_FASTMATHFLAGS_AFN | LOOM_VECTOR_FASTMATHFLAGS_NNAN |
      LOOM_VECTOR_FASTMATHFLAGS_NINF | LOOM_VECTOR_FASTMATHFLAGS_NSZ,
};

static loom_type_t loom_mx_type(loom_scalar_type_t element, uint32_t lanes) {
  return loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, lanes, 0);
}

// Bind a single SSA result. Each step uses the ordinary typed IR builder.
#define LOOM_MX_VALUE(name, kind, ...)                                  \
  loom_op_t* name##_op;                                                 \
  IREE_RETURN_IF_ERROR(                                                 \
      loom_##kind##_build(builder, __VA_ARGS__, location, &name##_op)); \
  const loom_value_id_t name = loom_##kind##_result(name##_op)

typedef enum loom_mx_scale_e {
  LOOM_MX_SCALE_EXPONENT,       // E8M0 in the F32 exponent field.
  LOOM_MX_SCALE_BF16_EXPONENT,  // E8M0 in the BF16 exponent field.
  LOOM_MX_SCALE_POWER,          // E8M0 as an F32 power of two.
  LOOM_MX_SCALE_NVFP4,          // E4M3FN in F32, including the carrier bias.
  LOOM_MX_SCALE_NORMAL,         // Same biased F32 scale, widened by the packet.
  LOOM_MX_SCALE_BF16,           // Unbiased E4M3FN for a widening BF16 product.
  LOOM_MX_SCALE_BYTE,           // E4M3FN in the low byte of an integer.
  LOOM_MX_SCALE_F32,            // One ordinary F32 lane per group.
} loom_mx_scale_t;

typedef struct loom_mx_scales_t {
  // Representation shared by every group in this decode.
  loom_mx_scale_t kind;
  // Packed scale bytes or dense F32 elements in logical group order.
  loom_value_id_t words;
  // Mask for the exponent after positioning one scale byte.
  loom_value_id_t mask;
  // Number of logical lanes that share one scale.
  uint32_t group_size;
  // Number of active scales, excluding padding in the final word.
  uint32_t group_count;
  // Current scalar word or its widened lanes, reused across four groups.
  loom_value_id_t word;
  // Current group's value, reused across packet boundaries.
  loom_value_id_t value;
} loom_mx_scales_t;

// Position a packed scale byte directly in the requested exponent field.
static iree_status_t loom_mx_e8m0_scale(loom_builder_t* builder,
                                        loom_location_id_t location,
                                        loom_mx_scales_t* scales,
                                        uint32_t byte) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const bool narrow = scales->kind == LOOM_MX_SCALE_BF16_EXPONENT;
  const int32_t offset = (narrow ? 7 : 23) - 8 * (int32_t)byte;
  LOOM_MX_VALUE(shift, scalar_constant,
                loom_attr_i64(offset < 0 ? -offset : offset), i32);
  loom_value_id_t aligned;
  if (offset < 0) {
    LOOM_MX_VALUE(high, scalar_shrui, scales->word, shift, i32);
    aligned = high;
  } else {
    LOOM_MX_VALUE(low, scalar_shli, 0, scales->word, shift, i32);
    aligned = low;
  }
  LOOM_MX_VALUE(exponent, scalar_andi, aligned, scales->mask, i32);
  scales->value = exponent;
  if (narrow) {
    LOOM_MX_VALUE(field, scalar_trunci, exponent, i32,
                  loom_type_scalar(LOOM_SCALAR_TYPE_I16));
    scales->value = field;
  } else if (scales->kind == LOOM_MX_SCALE_POWER) {
    // K == 0 represents 2^-127, K == 255 represents quiet NaN.
    // Both encodings set the same significand bit.
    LOOM_MX_VALUE(unit, scalar_constant, loom_attr_i64(1), i32);
    LOOM_MX_VALUE(previous, scalar_subi, 0, exponent, unit, i32);
    LOOM_MX_VALUE(limit, scalar_constant, loom_attr_i64(0x7F7FFFFF), i32);
    LOOM_MX_VALUE(edge, scalar_cmpi, LOOM_SCALAR_CMPI_PREDICATE_UGE, previous,
                  limit);
    LOOM_MX_VALUE(half, scalar_constant, loom_attr_i64(0x00400000), i32);
    LOOM_MX_VALUE(special, scalar_ori, exponent, half, i32);
    LOOM_MX_VALUE(bits, scf_select, edge, special, exponent, i32);
    LOOM_MX_VALUE(factor, scalar_bitcast, bits, i32,
                  loom_type_scalar(LOOM_SCALAR_TYPE_F32));
    scales->value = factor;
  }
  return iree_ok_status();
}

// The E2M1 packet is widened at 2^-14 of its actual magnitude. Apply the
// inverse to the shared E4M3FN scale once. Every nonzero finite scale remains
// normal and exactly representable, even in BF16.
static iree_status_t loom_mx_nvfp4_scale(loom_builder_t* builder,
                                         loom_location_id_t location,
                                         loom_mx_scales_t* scales,
                                         uint32_t byte) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t i8 = loom_type_scalar(LOOM_SCALAR_TYPE_I8);
  const loom_type_t f8 = loom_type_scalar(LOOM_SCALAR_TYPE_F8E4M3);
  const loom_type_t f32 = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  loom_value_id_t low = scales->word;
  if (byte) {
    LOOM_MX_VALUE(shift, scalar_constant, loom_attr_i64(byte * 8), i32);
    LOOM_MX_VALUE(shifted, scalar_shrui, low, shift, i32);
    low = shifted;
  }
  if (scales->kind == LOOM_MX_SCALE_BYTE) {
    scales->value = low;
    return iree_ok_status();
  }
  LOOM_MX_VALUE(code, scalar_trunci, low, i32, i8);
  LOOM_MX_VALUE(payload, scalar_bitcast, code, i8, f8);
  LOOM_MX_VALUE(wide, scalar_extf, 0, payload, f8, f32);
  LOOM_MX_VALUE(bias, scalar_constant, loom_attr_f64(16384.0), f32);
  LOOM_MX_VALUE(factor, scalar_mulf, 0, wide, bias, f32);
  scales->value = factor;
  return iree_ok_status();
}

// Widen the live bytes of a word or a whole packet of per-lane scales
// together. E8M0 bytes position directly in the exponent field.
static iree_status_t loom_mx_widen_scales(loom_builder_t* builder,
                                          loom_location_id_t location,
                                          const loom_mx_scales_t* scales,
                                          int64_t index, uint32_t count,
                                          loom_scalar_type_t element,
                                          loom_value_id_t* out_value) {
  const uint32_t words = (count + 3) / 4;
  const bool exponent =
      element == LOOM_SCALAR_TYPE_I16 || element == LOOM_SCALAR_TYPE_I32;
  const loom_scalar_type_t byte =
      exponent ? LOOM_SCALAR_TYPE_I8 : LOOM_SCALAR_TYPE_F8E4M3;
  const loom_type_t packed = loom_mx_type(LOOM_SCALAR_TYPE_I32, words);
  const loom_type_t bytes = loom_mx_type(byte, count);
  const loom_type_t wide = loom_mx_type(element, count);
  loom_value_id_t source = scales->words;
  if (loom_type_dim_static_size_at(
          loom_module_value_type(builder->module, source), 0) != words) {
    LOOM_MX_VALUE(slice, vector_slice, source, NULL, 0, &index, 1, packed);
    source = slice;
  }
  LOOM_MX_VALUE(codes, vector_bitcast, source, packed,
                loom_mx_type(byte, words * 4));
  source = codes;
  if (count % 4) {
    const int64_t start = 0;
    LOOM_MX_VALUE(prefix, vector_slice, codes, NULL, 0, &start, 1, bytes);
    source = prefix;
  }
  if (exponent) {
    LOOM_MX_VALUE(fields, vector_extui, source, bytes, wide);
    LOOM_MX_VALUE(shift, vector_splati,
                  element == LOOM_SCALAR_TYPE_I16 ? 7 : 23, wide);
    LOOM_MX_VALUE(positioned, vector_shli, 0, fields, shift, wide);
    *out_value = positioned;
    return iree_ok_status();
  }
  LOOM_MX_VALUE(values, vector_extf, 0, source, bytes, wide);
  *out_value = values;
  if (scales->kind == LOOM_MX_SCALE_NORMAL) {
    // The E5M2 carrier is 2^-14 of its actual value.
    LOOM_MX_VALUE(bias, vector_splatf, 16384.0, wide);
    LOOM_MX_VALUE(factors, vector_mulf, LOOM_VECTOR_FASTMATHFLAGS_AFN, values,
                  bias, wide);
    *out_value = factors;
  }
  return iree_ok_status();
}

// Visit complete or partial groups in increasing lane order. Each word and
// each shared scale is read only once, even when groups straddle packets.
static iree_status_t loom_mx_broadcast_scales(loom_builder_t* builder,
                                              loom_location_id_t location,
                                              loom_mx_scales_t* scales,
                                              uint32_t begin, uint32_t count,
                                              loom_value_id_t* out_value) {
  loom_scalar_type_t element = LOOM_SCALAR_TYPE_F32;
  if (scales->kind == LOOM_MX_SCALE_EXPONENT ||
      scales->kind == LOOM_MX_SCALE_BYTE) {
    element = LOOM_SCALAR_TYPE_I32;
  } else if (scales->kind == LOOM_MX_SCALE_BF16_EXPONENT) {
    element = LOOM_SCALAR_TYPE_I16;
  } else if (scales->kind == LOOM_MX_SCALE_BF16) {
    element = LOOM_SCALAR_TYPE_BF16;
  }
  const bool widen_word = scales->kind == LOOM_MX_SCALE_NORMAL ||
                          scales->kind == LOOM_MX_SCALE_BF16;
  if (scales->group_size == 1 &&
      (widen_word || scales->kind == LOOM_MX_SCALE_EXPONENT ||
       scales->kind == LOOM_MX_SCALE_BF16_EXPONENT)) {
    return loom_mx_widen_scales(builder, location, scales, begin / 4, count,
                                element, out_value);
  }
  loom_value_id_t groups[LOOM_MX_LANES];
  uint32_t group_count = 0;
  for (uint32_t i = begin; i < begin + count;) {
    const int64_t group = i / scales->group_size;
    const uint32_t offset = i % scales->group_size;
    if (!offset && scales->kind == LOOM_MX_SCALE_F32) {
      LOOM_MX_VALUE(lane, vector_extract, scales->words, NULL, 0, &group, 1,
                    loom_type_scalar(LOOM_SCALAR_TYPE_F32));
      scales->value = lane;
    } else if (!offset && widen_word) {
      const int64_t byte = group % 4;
      if (byte == 0) {
        const uint32_t live =
            iree_min(4u, scales->group_count - (uint32_t)group);
        IREE_RETURN_IF_ERROR(loom_mx_widen_scales(builder, location, scales,
                                                  group / 4, live, element,
                                                  &scales->word));
      }
      LOOM_MX_VALUE(lane, vector_extract, scales->word, NULL, 0, &byte, 1,
                    loom_type_scalar(element));
      scales->value = lane;
    } else if (!offset) {
      const uint32_t byte = (uint32_t)group % 4;
      if (byte == 0) {
        const int64_t word_index = group / 4;
        LOOM_MX_VALUE(word, vector_extract, scales->words, NULL, 0, &word_index,
                      1, loom_type_scalar(LOOM_SCALAR_TYPE_I32));
        scales->word = word;
      }
      if (scales->kind == LOOM_MX_SCALE_NVFP4 ||
          scales->kind == LOOM_MX_SCALE_BYTE) {
        IREE_RETURN_IF_ERROR(
            loom_mx_nvfp4_scale(builder, location, scales, byte));
      } else {
        IREE_RETURN_IF_ERROR(
            loom_mx_e8m0_scale(builder, location, scales, byte));
      }
    }
    const uint32_t length =
        iree_min(begin + count - i, scales->group_size - offset);
    LOOM_MX_VALUE(broadcast, vector_splat, scales->value,
                  loom_mx_type(element, length));
    groups[group_count++] = broadcast;
    i += length;
  }
  *out_value = groups[0];
  if (group_count > 1) {
    LOOM_MX_VALUE(joined, vector_concat, 0, groups, group_count,
                  loom_mx_type(element, count));
    *out_value = joined;
  }
  return iree_ok_status();
}

typedef struct loom_mx_payload_t {
  // Floating-point interpretation and field width of each code.
  const loom_numeric_format_info_t* format;
  // FP8 carrier of a signed code after unpacking.
  loom_scalar_type_t carrier;
  // Number of bits in a physical payload lane.
  uint8_t word_bits;
  // Difference between carrier and payload exponent biases.
  uint8_t bias;
} loom_mx_payload_t;

// Unpack a single packet so the other groups stay in compact form.
// Packet boundaries are word aligned for every supported storage width.
static iree_status_t loom_mx_unpack(loom_builder_t* builder,
                                    loom_location_id_t location,
                                    loom_value_id_t payload,
                                    const loom_mx_payload_t* packed,
                                    uint32_t count,
                                    loom_value_id_t* out_value) {
  const loom_type_t type = loom_module_value_type(builder->module, payload);
  const uint32_t field_bits = packed->format->storage_bit_count;
  // A whole stream of six-bit fields occupies a multiple of three words.
  // Pad a partial final triplet in registers without widening the load.
  uint32_t words = loom_type_dim_static_size_at(type, 0);
  if (field_bits == 6 && words % 3) {
    const uint32_t tail = 3 - words % 3;
    LOOM_MX_VALUE(padding, vector_splati, 0,
                  loom_vector_packet_type(type, tail));
    words += tail;
    LOOM_MX_VALUE(joined, vector_concat, 0,
                  ((loom_value_id_t[]){payload, padding}), 2,
                  loom_vector_packet_type(type, words));
    payload = joined;
  }
  const uint32_t bits = words * packed->word_bits;
  if (field_bits == 6) {
    // Keep each quartet packed across the storage permutation. All the
    // shifts that separate its codes can then use vector word arithmetic.
    LOOM_MX_VALUE(quartets, vector_bitunpacku, 24, payload,
                  loom_mx_type(LOOM_SCALAR_TYPE_I32, bits / 24));
    *out_value = quartets;
    count = (count + 3) / 4;
  } else {
    LOOM_MX_VALUE(nibbles, vector_bitunpacks, 4, payload,
                  loom_mx_type(LOOM_SCALAR_TYPE_I8, bits / 4));
    *out_value = nibbles;
  }
  const loom_type_t carrier =
      loom_module_value_type(builder->module, *out_value);
  if (loom_type_dim_static_size_at(carrier, 0) != count) {
    const int64_t start = 0;
    LOOM_MX_VALUE(prefix, vector_slice, *out_value, NULL, 0, &start, 1,
                  loom_vector_packet_type(carrier, count));
    *out_value = prefix;
  }
  return iree_ok_status();
}

// Spread each quartet over two halfwords, then open two exponent bits
// below each sign. Within each halfword the lower sign and upper magnitude
// move together: 0000.smmmmm.smmmmm -> s00mmmmm.s00mmmmm.
static iree_status_t loom_mx_expand_fp6(loom_builder_t* builder,
                                        loom_location_id_t location,
                                        loom_value_id_t quartets,
                                        uint32_t count,
                                        loom_value_id_t* out_value) {
  const loom_type_t words = loom_module_value_type(builder->module, quartets);
  LOOM_MX_VALUE(sign_shift, vector_splati, 2, words);
  LOOM_MX_VALUE(pair_shift, vector_splati, 4, words);
  LOOM_MX_VALUE(lower_pair, vector_splati, 0x00000FFF, words);
  LOOM_MX_VALUE(upper_pair, vector_splati, 0x0FFF0000, words);
  LOOM_MX_VALUE(moved, vector_shli, 0, quartets, pair_shift, words);
  LOOM_MX_VALUE(lower, vector_andi, quartets, lower_pair, words);
  LOOM_MX_VALUE(upper, vector_andi, moved, upper_pair, words);
  LOOM_MX_VALUE(pairs, vector_ori, lower, upper, words);
  LOOM_MX_VALUE(low_mask, vector_splati, 0x001F001F, words);
  LOOM_MX_VALUE(middle_mask, vector_splati, 0x1F801F80, words);
  LOOM_MX_VALUE(sign_mask, vector_splati, (int32_t)0x80008000, words);
  LOOM_MX_VALUE(middle, vector_shli, 0, pairs, sign_shift, words);
  LOOM_MX_VALUE(high, vector_shli, 0, pairs, pair_shift, words);
  LOOM_MX_VALUE(even_magnitude, vector_andi, pairs, low_mask, words);
  LOOM_MX_VALUE(middle_bits, vector_andi, middle, middle_mask, words);
  LOOM_MX_VALUE(odd_sign, vector_andi, high, sign_mask, words);
  LOOM_MX_VALUE(unsigned_odd, vector_ori, even_magnitude, middle_bits, words);
  LOOM_MX_VALUE(expanded, vector_ori, unsigned_odd, odd_sign, words);
  LOOM_MX_VALUE(bytes, vector_bitcast, expanded, words,
                loom_mx_type(LOOM_SCALAR_TYPE_I8, iree_host_align(count, 4)));
  *out_value = bytes;
  if (count % 4) {
    const int64_t start = 0;
    LOOM_MX_VALUE(prefix, vector_slice, bytes, NULL, 0, &start, 1,
                  loom_mx_type(LOOM_SCALAR_TYPE_I8, count));
    *out_value = prefix;
  }
  return iree_ok_status();
}

// Leave zeros in the unused exponent bits of each field. The FP8 carrier
// represents x * 2^-bias exactly, including both zeros and all subnormal
// fractions. Only E2M1 needs an extra (zero) significand bit.
//
//   E2M1 -> E5M2    s.000ee.f0    bias 14
//   E3M2 -> E5M2    s.00eee.ff    bias 12
//   E2M3 -> E4M3FN  s.00ee.fff    bias  6
static iree_status_t loom_mx_payload(loom_builder_t* builder,
                                     loom_location_id_t location,
                                     loom_value_id_t codes,
                                     const loom_mx_payload_t* packed,
                                     uint32_t count, loom_type_t widened_type,
                                     loom_value_id_t* out_value) {
  const loom_type_t source = loom_module_value_type(builder->module, codes);
  const uint32_t field_bits = packed->format->storage_bit_count;
  if (field_bits == 8) {
    return loom_vector_decode_float8(builder, location, packed->format, codes,
                                     source, widened_type, out_value);
  }
  IREE_RETURN_IF_ERROR(
      loom_mx_unpack(builder, location, codes, packed, count, &codes));
  const loom_type_t bytes = loom_mx_type(LOOM_SCALAR_TYPE_I8, count);
  if (field_bits == 4) {
    LOOM_MX_VALUE(doubled, vector_addi, 0, codes, codes, bytes);
    LOOM_MX_VALUE(mask, vector_splati, (int8_t)0x8E, bytes);
    LOOM_MX_VALUE(bits, vector_andi, doubled, mask, bytes);
    codes = bits;
  } else {
    IREE_RETURN_IF_ERROR(
        loom_mx_expand_fp6(builder, location, codes, count, &codes));
  }
  const loom_type_t type = loom_mx_type(packed->carrier, count);
  LOOM_MX_VALUE(values, vector_bitcast, codes, bytes, type);
  LOOM_MX_VALUE(wide, vector_extf, 0, values, type, widened_type);
  *out_value = wide;
  return iree_ok_status();
}

// Keep both narrow inputs visible to a widening MAC. Multiplication
// by one is exact. All magnitudes, including the sum, are finite.
static iree_status_t loom_mx_bf16_add(loom_builder_t* builder,
                                      loom_location_id_t location,
                                      loom_value_id_t value,
                                      loom_value_id_t base, uint32_t count,
                                      loom_value_id_t* out_sum) {
  const loom_type_t bf16 = loom_mx_type(LOOM_SCALAR_TYPE_BF16, count);
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
  LOOM_MX_VALUE(one, vector_splatf, 1.0, bf16);
  LOOM_MX_VALUE(lhs, vector_extf, 0, value, bf16, f32);
  LOOM_MX_VALUE(rhs, vector_extf, 0, one, bf16, f32);
  LOOM_MX_VALUE(origin, vector_extf, 0, base, bf16, f32);
  LOOM_MX_VALUE(wide, vector_fmaf, LOOM_MX_WIDEN_FLAGS, lhs, rhs, origin, f32);
  *out_sum = wide;
  return iree_ok_status();
}

// Scaling applies only to 0 < magnitude < +infinity. Subtracting
// one in unsigned lanes implements both bounds with a single compare.
static iree_status_t loom_mx_select_magnitude(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t magnitude, loom_value_id_t scaled, loom_value_id_t special,
    uint32_t infinity, uint32_t count, loom_value_id_t* out_value) {
  const loom_type_t integer =
      loom_module_value_type(builder->module, magnitude);
  LOOM_MX_VALUE(unit, vector_splati, 1, integer);
  LOOM_MX_VALUE(preceding, vector_subi, 0, magnitude, unit, integer);
  LOOM_MX_VALUE(last_finite, vector_splati, infinity - 1, integer);
  LOOM_MX_VALUE(nonzero_finite, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_ULT,
                preceding, last_finite, integer,
                loom_mx_type(LOOM_SCALAR_TYPE_I1, count));
  LOOM_MX_VALUE(absolute, vector_select, nonzero_finite, scaled, special,
                integer);
  *out_value = absolute;
  return iree_ok_status();
}

// Convert a clipped magnitude with seven fraction bits to F16.
// Removing the bias and moving the fraction up three bits suffices
// for normal values. For subnormals, the ULP of 0.5 in F32 is
// 2^-24. Lift that power by the same bias as the magnitude.
static iree_status_t loom_mx_round_f16(loom_builder_t* builder,
                                       loom_location_id_t location,
                                       loom_value_id_t adjusted, uint32_t bias,
                                       uint32_t count,
                                       loom_value_id_t* out_value) {
  const loom_type_t bf16 = loom_mx_type(LOOM_SCALAR_TYPE_BF16, count);
  const loom_type_t integer = loom_mx_type(LOOM_SCALAR_TYPE_I16, count);
  LOOM_MX_VALUE(origin, vector_splati, bias << 7, integer);
  LOOM_MX_VALUE(debiased, vector_subi, 0, adjusted, origin, integer);
  LOOM_MX_VALUE(zero, vector_splati, 0, integer);
  LOOM_MX_VALUE(positive, vector_maxsi, debiased, zero, integer);
  LOOM_MX_VALUE(shift, vector_splati, 3, integer);
  LOOM_MX_VALUE(normal, vector_shli, 0, positive, shift, integer);

  // Cap at the smallest F16 normal. The low halfword of the F32
  // sum counts 0..1024 rounded subnormal units, including ties.
  LOOM_MX_VALUE(threshold, vector_splati, (bias + 1u) << 7, integer);
  LOOM_MX_VALUE(tiny_bits, vector_minui, adjusted, threshold, integer);
  LOOM_MX_VALUE(tiny, vector_bitcast, tiny_bits, integer, bf16);
  LOOM_MX_VALUE(base_bits, vector_splati, (bias + 14u) << 7, integer);
  LOOM_MX_VALUE(base, vector_bitcast, base_bits, integer, bf16);
  loom_value_id_t sum;
  IREE_RETURN_IF_ERROR(
      loom_mx_bf16_add(builder, location, tiny, base, count, &sum));
  const loom_type_t wide = loom_mx_type(LOOM_SCALAR_TYPE_I32, count);
  LOOM_MX_VALUE(sum_bits, vector_bitcast, sum,
                loom_mx_type(LOOM_SCALAR_TYPE_F32, count), wide);
  LOOM_MX_VALUE(units, vector_trunci, sum_bits, wide, integer);
  LOOM_MX_VALUE(result, vector_maxsi, normal, units, integer);
  *out_value = result;
  return iree_ok_status();
}

// The general coefficient may include either infinity or NaN. Align
// those encodings with the clipped finite products before rounding.
static iree_status_t loom_mx_f16_magnitude(loom_builder_t* builder,
                                           loom_location_id_t location,
                                           loom_value_id_t magnitude,
                                           loom_value_id_t lifted,
                                           uint8_t payload_bias, uint32_t count,
                                           loom_value_id_t* out_value) {
  const loom_type_t integer = loom_mx_type(LOOM_SCALAR_TYPE_I16, count);
  const uint32_t bias = 127u + 127u - 15u - payload_bias;
  const uint32_t overflow = bias + 31u;
  LOOM_MX_VALUE(limit, vector_splati, (int16_t)(overflow << 7), integer);
  LOOM_MX_VALUE(clipped, vector_minui, lifted, limit, integer);
  // Align the BF16 special exponent with the F16 overflow binade.
  // This maps infinity and quiet NaNs, and leaves zero far below
  // half the smallest F16 subnormal.
  LOOM_MX_VALUE(offset, vector_splati, (overflow - 255u) << 7, integer);
  LOOM_MX_VALUE(special, vector_addi, 0, magnitude, offset, integer);
  loom_value_id_t adjusted;
  IREE_RETURN_IF_ERROR(loom_mx_select_magnitude(builder, location, magnitude,
                                                clipped, special, 0x7F80, count,
                                                &adjusted));
  return loom_mx_round_f16(builder, location, adjusted, bias, count, out_value);
}

// Scale in the payload's IEEE exponent field. BF16 and F32 both have
// eight exponent bits. The magnitude plus the positioned scale fits an
// unsigned lane. Clip before debiasing so overflow becomes infinity and
// gradual underflow can be handled with a signed maximum.
static iree_status_t loom_mx_apply_exponent(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t payload, loom_value_id_t scale, uint8_t payload_bias,
    uint32_t count, loom_scalar_type_t result_element,
    loom_value_id_t* out_value) {
  const loom_type_t type = loom_module_value_type(builder->module, payload);
  const loom_type_t integer = loom_module_value_type(builder->module, scale);
  const loom_type_t mask = loom_mx_type(LOOM_SCALAR_TYPE_I1, count);
  const bool narrow = loom_type_element_type(type) == LOOM_SCALAR_TYPE_BF16;
  const uint32_t exponent_unit = 1u << (narrow ? 7 : 23);
  const uint32_t infinity = 255u * exponent_unit;
  const uint32_t bias_bits = (127u - payload_bias) * exponent_unit;
  LOOM_MX_VALUE(raw, vector_bitcast, payload, type, integer);
  // The reserved scale overrides all payloads, including signed zeros.
  LOOM_MX_VALUE(reserved, vector_splati, infinity, integer);
  LOOM_MX_VALUE(invalid, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, scale,
                reserved, integer, mask);
  LOOM_MX_VALUE(quiet_nan, vector_splati, infinity + exponent_unit / 2,
                integer);
  LOOM_MX_VALUE(bits, vector_select, invalid, quiet_nan, raw, integer);
  LOOM_MX_VALUE(magnitude_mask, vector_splati, narrow ? INT16_MAX : INT32_MAX,
                integer);
  LOOM_MX_VALUE(magnitude, vector_andi, bits, magnitude_mask, integer);
  LOOM_MX_VALUE(sign, vector_xori, bits, magnitude, integer);
  LOOM_MX_VALUE(lifted, vector_addi, 0, magnitude, scale, integer);
  if (narrow && result_element == LOOM_SCALAR_TYPE_F16) {
    loom_value_id_t absolute;
    IREE_RETURN_IF_ERROR(loom_mx_f16_magnitude(
        builder, location, magnitude, lifted, payload_bias, count, &absolute));
    LOOM_MX_VALUE(half_bits, vector_ori, absolute, sign, integer);
    LOOM_MX_VALUE(half, vector_bitcast, half_bits, integer,
                  loom_mx_type(LOOM_SCALAR_TYPE_F16, count));
    *out_value = half;
    return iree_ok_status();
  }
  const uint32_t overflow = infinity + bias_bits;
  LOOM_MX_VALUE(limit, vector_splati,
                narrow ? (int16_t)overflow : (int32_t)overflow, integer);
  LOOM_MX_VALUE(clipped, vector_minui, lifted, limit, integer);
  LOOM_MX_VALUE(bias, vector_splati, bias_bits, integer);
  LOOM_MX_VALUE(normal, vector_subi, 0, clipped, bias, integer);

  // Let base = 2^(1 - payload_bias) and t be the lifted magnitude
  // capped at base. The bits of base + t minus the bits of base count
  // ULPs in [base, 2*base]. This is the rounded subnormal significand,
  // saturated at the smallest normal. It dominates the debiased bits
  // only where those bits omit the leading one.
  loom_value_id_t subnormal;
  if (result_element == LOOM_SCALAR_TYPE_F16) {
    // Every F32 subnormal rounds to signed zero in F16.
    LOOM_MX_VALUE(zero, vector_splati, 0, integer);
    subnormal = zero;
  } else {
    LOOM_MX_VALUE(threshold, vector_splati, bias_bits + exponent_unit, integer);
    LOOM_MX_VALUE(tiny_bits, vector_minui, lifted, threshold, integer);
    LOOM_MX_VALUE(tiny, vector_bitcast, tiny_bits, integer, type);
    LOOM_MX_VALUE(base, vector_bitcast, threshold, integer, type);
    // For nonzero finite coefficients t is normal and t/base is a
    // multiple of 2^-18. The sum is exact in F32. A widening BF16 MAC
    // by one followed by RNE implements the same count in halfwords.
    loom_value_id_t sum;
    if (narrow) {
      const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
      loom_value_id_t wide;
      IREE_RETURN_IF_ERROR(
          loom_mx_bf16_add(builder, location, tiny, base, count, &wide));
      LOOM_MX_VALUE(rounded, vector_fptrunc, 0, wide, f32, type);
      sum = rounded;
    } else {
      LOOM_MX_VALUE(wide, vector_addf, LOOM_VECTOR_FASTMATHFLAGS_AFN, tiny,
                    base, type);
      sum = wide;
    }
    LOOM_MX_VALUE(sum_bits, vector_bitcast, sum, type, integer);
    LOOM_MX_VALUE(tiny_value, vector_subi, 0, sum_bits, threshold, integer);
    subnormal = tiny_value;
  }
  LOOM_MX_VALUE(scaled, vector_maxsi, normal, subnormal, integer);

  loom_value_id_t absolute;
  IREE_RETURN_IF_ERROR(loom_mx_select_magnitude(builder, location, magnitude,
                                                scaled, magnitude, infinity,
                                                count, &absolute));
  LOOM_MX_VALUE(result_bits, vector_ori, absolute, sign, integer);
  LOOM_MX_VALUE(result, vector_bitcast, result_bits, integer, type);
  *out_value = result;
  return iree_ok_status();
}

// Position the eight E2M1 magnitudes directly in the consumer's
// halfword. Without an E8M0 exponent, emit BF16 coefficients for
// a widening multiply. Code 1 (0.5) needs half a unit less bias
// than the normal codes. Code 0 retains just the sign.
static iree_status_t loom_mx_e2m1_halfword(
    loom_builder_t* builder, loom_location_id_t location, loom_value_id_t codes,
    loom_value_id_t exponent, loom_scalar_type_t element, uint32_t count,
    loom_value_id_t* out_value) {
  const loom_type_t i16 = loom_mx_type(LOOM_SCALAR_TYPE_I16, count);
  const loom_type_t i8 = loom_mx_type(LOOM_SCALAR_TYPE_I8, count);
  const loom_type_t mask = loom_mx_type(LOOM_SCALAR_TYPE_I1, count);
  LOOM_MX_VALUE(signed_codes, vector_extsi, codes, i8, i16);
  LOOM_MX_VALUE(shift, vector_splati, 6, i16);
  LOOM_MX_VALUE(aligned, vector_shli, 0, signed_codes, shift, i16);
  LOOM_MX_VALUE(magnitude_mask, vector_splati, 7 << 6, i16);
  LOOM_MX_VALUE(magnitude, vector_andi, aligned, magnitude_mask, i16);
  LOOM_MX_VALUE(unit, vector_splati, 1 << 7, i16);
  LOOM_MX_VALUE(adjustment, vector_minui, magnitude, unit, i16);
  LOOM_MX_VALUE(zero, vector_splati, 0, i16);
  LOOM_MX_VALUE(is_zero, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, magnitude,
                zero, i16, mask);
  if (exponent == LOOM_VALUE_ID_INVALID) {
    LOOM_MX_VALUE(field, vector_splati, INT16_MIN + (7 << 6), i16);
    LOOM_MX_VALUE(bits, vector_andi, aligned, field, i16);
    LOOM_MX_VALUE(bias, vector_splati, 125 << 7, i16);
    LOOM_MX_VALUE(base, vector_addi, 0, bits, bias, i16);
    LOOM_MX_VALUE(normal, vector_addi, 0, base, adjustment, i16);
    LOOM_MX_VALUE(result, vector_select, is_zero, bits, normal, i16);
    *out_value = result;
    return iree_ok_status();
  }

  // E8M0 already includes the BF16 bias. Remove two exponent
  // units to account for the E2M1 bias and adjustment above.
  // F16 needs another 127 - 15 units before moving the fraction.
  const bool is_f16 = element == LOOM_SCALAR_TYPE_F16;
  const uint32_t bias = is_f16 ? 2u + 127u - 15u : 2u;
  const uint32_t overflow = bias + (is_f16 ? 31u : 255u);
  LOOM_MX_VALUE(sign_mask, vector_splati, INT16_MIN, i16);
  LOOM_MX_VALUE(sign, vector_andi, signed_codes, sign_mask, i16);
  LOOM_MX_VALUE(coefficient, vector_addi, 0, magnitude, adjustment, i16);
  LOOM_MX_VALUE(lifted, vector_addi, 0, coefficient, exponent, i16);
  LOOM_MX_VALUE(limit, vector_splati, (int16_t)(overflow << 7), i16);
  LOOM_MX_VALUE(clipped, vector_minui, lifted, limit, i16);
  loom_value_id_t nonzero;
  if (is_f16) {
    IREE_RETURN_IF_ERROR(
        loom_mx_round_f16(builder, location, clipped, bias, count, &nonzero));
  } else {
    LOOM_MX_VALUE(origin, vector_splati, bias << 7, i16);
    LOOM_MX_VALUE(normal, vector_subi, 0, clipped, origin, i16);

    // At scale byte 0, codes 1..3 give 32, 64 and 96 subnormal units.
    // At byte 1 only code 1 is subnormal (64 units). For every normal
    // product the exponent calculation above is at least this bound.
    LOOM_MX_VALUE(subnormal_shift, vector_splati, 1, i16);
    LOOM_MX_VALUE(at_minimum, vector_shrui, magnitude, subnormal_shift, i16);
    LOOM_MX_VALUE(step, vector_splati, 32, i16);
    LOOM_MX_VALUE(increment, vector_minui, exponent, step, i16);
    LOOM_MX_VALUE(tiny, vector_addi, 0, at_minimum, increment, i16);
    LOOM_MX_VALUE(scaled, vector_maxsi, normal, tiny, i16);
    nonzero = scaled;
  }
  LOOM_MX_VALUE(absolute, vector_select, is_zero, zero, nonzero, i16);
  LOOM_MX_VALUE(number, vector_ori, absolute, sign, i16);
  LOOM_MX_VALUE(reserved, vector_splati, 0x7F80, i16);
  LOOM_MX_VALUE(invalid, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, exponent,
                reserved, i16, mask);
  LOOM_MX_VALUE(quiet_nan, vector_splati, is_f16 ? 0x7E00 : 0x7FC0, i16);
  LOOM_MX_VALUE(result, vector_select, invalid, quiet_nan, number, i16);
  *out_value = result;
  return iree_ok_status();
}

// E2M1 times E4M3FN needs at most six significant bits. Every finite
// nonzero product is normal in BF16. Keep both BF16 origins visible
// to native widening multiplication. Exclude NaNs from that operation
// and restore the exact sign (including -0) and NaN afterwards.
static iree_status_t loom_mx_bf16_product(loom_builder_t* builder,
                                          loom_location_id_t location,
                                          loom_value_id_t codes,
                                          loom_value_id_t scale, uint32_t count,
                                          loom_value_id_t* out_value) {
  const loom_type_t bf16 = loom_mx_type(LOOM_SCALAR_TYPE_BF16, count);
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
  const loom_type_t i16 = loom_mx_type(LOOM_SCALAR_TYPE_I16, count);
  const loom_type_t mask = loom_mx_type(LOOM_SCALAR_TYPE_I1, count);
  loom_value_id_t payload_bits;
  IREE_RETURN_IF_ERROR(
      loom_mx_e2m1_halfword(builder, location, codes, LOOM_VALUE_ID_INVALID,
                            LOOM_SCALAR_TYPE_BF16, count, &payload_bits));
  LOOM_MX_VALUE(payload, vector_bitcast, payload_bits, i16, bf16);
  LOOM_MX_VALUE(scale_bits, vector_bitcast, scale, bf16, i16);
  LOOM_MX_VALUE(magnitude_mask, vector_splati, INT16_MAX, i16);
  LOOM_MX_VALUE(absolute_scale, vector_andi, scale_bits, magnitude_mask, i16);
  LOOM_MX_VALUE(infinity, vector_splati, 0x7F80, i16);
  LOOM_MX_VALUE(invalid, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_UGT,
                absolute_scale, infinity, i16, mask);
  LOOM_MX_VALUE(zero, vector_splati, 0, i16);
  LOOM_MX_VALUE(finite_bits, vector_select, invalid, zero, scale_bits, i16);
  LOOM_MX_VALUE(finite, vector_bitcast, finite_bits, i16, bf16);
  LOOM_MX_VALUE(lhs, vector_extf, 0, payload, bf16, f32);
  LOOM_MX_VALUE(rhs, vector_extf, 0, finite, bf16, f32);
  LOOM_MX_VALUE(product, vector_mulf, LOOM_MX_WIDEN_FLAGS, lhs, rhs, f32);
  LOOM_MX_VALUE(narrow, vector_fptrunc, 0, product, f32, bf16);
  LOOM_MX_VALUE(raw, vector_bitcast, narrow, bf16, i16);
  LOOM_MX_VALUE(magnitude, vector_andi, raw, magnitude_mask, i16);
  LOOM_MX_VALUE(signs, vector_xori, payload_bits, scale_bits, i16);
  LOOM_MX_VALUE(sign_mask, vector_splati, INT16_MIN, i16);
  LOOM_MX_VALUE(sign, vector_andi, signs, sign_mask, i16);
  LOOM_MX_VALUE(sign_or_nan, vector_select, invalid, scale_bits, sign, i16);
  LOOM_MX_VALUE(bits, vector_ori, magnitude, sign_or_nan, i16);
  LOOM_MX_VALUE(result, vector_bitcast, bits, i16, bf16);
  *out_value = result;
  return iree_ok_status();
}

// All finite E2M1 times E4M3FN products are integer multiples of 2^-10.
// The largest magnitude in those units is 2688 << 10, so conversion to
// F32 is exact. Assemble signs and NaNs after the conversion, independent
// of any floating-point execution modes on the target.
static iree_status_t loom_mx_nvfp4_fixed_product(
    loom_builder_t* builder, loom_location_id_t location, loom_value_id_t codes,
    loom_value_id_t scale, uint32_t count, loom_scalar_type_t element,
    loom_value_id_t* out_value) {
  const loom_type_t i32 = loom_mx_type(LOOM_SCALAR_TYPE_I32, count);
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
  // E4M3FN in units of 2^-9. Exponent zero omits the leading one.
  LOOM_MX_VALUE(magnitude_mask, vector_splati, 127, i32);
  LOOM_MX_VALUE(magnitude, vector_andi, scale, magnitude_mask, i32);
  LOOM_MX_VALUE(fraction_mask, vector_splati, 7, i32);
  LOOM_MX_VALUE(fraction, vector_andi, magnitude, fraction_mask, i32);
  LOOM_MX_VALUE(hidden, vector_splati, 8, i32);
  LOOM_MX_VALUE(normal, vector_ori, fraction, hidden, i32);
  LOOM_MX_VALUE(significand, vector_minui, magnitude, normal, i32);
  LOOM_MX_VALUE(fraction_bits, vector_splati, 3, i32);
  LOOM_MX_VALUE(exponent, vector_shrui, magnitude, fraction_bits, i32);
  LOOM_MX_VALUE(one, vector_splati, 1, i32);
  LOOM_MX_VALUE(previous, vector_subi, 0, exponent, one, i32);
  LOOM_MX_VALUE(zero, vector_splati, 0, i32);
  LOOM_MX_VALUE(shift, vector_maxsi, previous, zero, i32);
  LOOM_MX_VALUE(factor, vector_shli, 0, significand, shift, i32);

  // E2M1 in half units fits in one literal with nibbles 0,1,2,3,4,6,8,12.
  LOOM_MX_VALUE(payload, vector_extui, codes,
                loom_mx_type(LOOM_SCALAR_TYPE_I8, count), i32);
  LOOM_MX_VALUE(index, vector_andi, payload, fraction_mask, i32);
  LOOM_MX_VALUE(stride, vector_splati, 2, i32);
  LOOM_MX_VALUE(position, vector_shli, 0, index, stride, i32);
  LOOM_MX_VALUE(table, vector_splati, (int32_t)0xC8643210, i32);
  LOOM_MX_VALUE(entry, vector_shrui, table, position, i32);
  LOOM_MX_VALUE(nibble, vector_splati, 15, i32);
  LOOM_MX_VALUE(weight, vector_andi, entry, nibble, i32);
  LOOM_MX_VALUE(units, vector_muli, 0, factor, weight, i32);
  LOOM_MX_VALUE(converted, vector_uitofp, units, i32, f32);
  LOOM_MX_VALUE(raw, vector_bitcast, converted, f32, i32);

  // The smallest nonzero product is normal even in F16. At most six
  // significant bits survive the product, so no narrowing needs rounding.
  const bool half = element == LOOM_SCALAR_TYPE_F16;
  const bool narrow = element != LOOM_SCALAR_TYPE_F32;
  LOOM_MX_VALUE(bias, vector_splati, (10 + (half ? 112 : 0)) << 23, i32);
  LOOM_MX_VALUE(adjusted, vector_subi, 0, raw, bias, i32);
  LOOM_MX_VALUE(nonnegative, vector_maxsi, adjusted, zero, i32);
  loom_value_id_t absolute = nonnegative;
  if (narrow) {
    LOOM_MX_VALUE(discard, vector_splati, half ? 13 : 16, i32);
    LOOM_MX_VALUE(high, vector_shrui, nonnegative, discard, i32);
    absolute = high;
  }
  // Signed nibble unpacking and the scale both put the sign in bit 7.
  LOOM_MX_VALUE(signs, vector_xori, payload, scale, i32);
  LOOM_MX_VALUE(sign_mask, vector_splati, 128, i32);
  LOOM_MX_VALUE(negative, vector_andi, signs, sign_mask, i32);
  LOOM_MX_VALUE(distance, vector_splati, narrow ? 8 : 24, i32);
  LOOM_MX_VALUE(sign, vector_shli, 0, negative, distance, i32);
  LOOM_MX_VALUE(number, vector_ori, absolute, sign, i32);
  LOOM_MX_VALUE(invalid, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, magnitude,
                magnitude_mask, i32, loom_mx_type(LOOM_SCALAR_TYPE_I1, count));
  LOOM_MX_VALUE(quiet, vector_splati,
                half     ? 0x7E00
                : narrow ? 0x7FC0
                         : 0x7FC00000,
                i32);
  LOOM_MX_VALUE(encoded, vector_select, invalid, quiet, number, i32);
  loom_type_t carrier = i32;
  loom_value_id_t bits = encoded;
  if (narrow) {
    carrier = loom_mx_type(LOOM_SCALAR_TYPE_I16, count);
    LOOM_MX_VALUE(low, vector_trunci, bits, i32, carrier);
    bits = low;
  }
  LOOM_MX_VALUE(result, vector_bitcast, bits, carrier,
                loom_mx_type(element, count));
  *out_value = result;
  return iree_ok_status();
}

// The same packed byte expression covers each linear scale topology.
static uint32_t loom_mx_group_size(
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

// A packed stream establishes bit order. A target fragment can describe the
// same number of bits without establishing the same order.
static bool loom_mx_match_payload(
    const loom_value_fact_encoded_operand_schema_t* schema,
    loom_scalar_type_t type, loom_mx_payload_t* packed) {
  if (!loom_numeric_format_info(schema->element_format, &packed->format)) {
    return false;
  }
  packed->word_bits = loom_scalar_type_bitwidth(type);
  if (schema->payload_packing == LOOM_VALUE_FACT_PAYLOAD_PACKING_DENSE_LANES) {
    return loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_8BIT_FLOAT,
                                         type) &&
           packed->format->direct_scalar_type == type;
  }
  if (!loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
                                     type)) {
    return false;
  }
  const bool stream = schema->payload_packing ==
                      LOOM_VALUE_FACT_PAYLOAD_PACKING_BITFIELD_STREAM;
  switch (schema->element_format) {
    case LOOM_VALUE_FACT_NUMERIC_FORMAT_F4_E2M1:
      packed->carrier = LOOM_SCALAR_TYPE_F8E5M2;
      packed->bias = 14;
      return stream ||
             schema->payload_packing ==
                 LOOM_VALUE_FACT_PAYLOAD_PACKING_LITTLE_ENDIAN_NIBBLES;
    case LOOM_VALUE_FACT_NUMERIC_FORMAT_F6_E3M2:
      packed->carrier = LOOM_SCALAR_TYPE_F8E5M2;
      packed->bias = 12;
      return stream;
    case LOOM_VALUE_FACT_NUMERIC_FORMAT_F6_E2M3:
      packed->carrier = LOOM_SCALAR_TYPE_F8E4M3;
      packed->bias = 6;
      return stream;
    default:
      return false;
  }
}

static uint32_t loom_mx_word_count(const loom_mx_payload_t* packed,
                                   uint32_t count) {
  return (count * packed->format->storage_bit_count + packed->word_bits - 1) /
         packed->word_bits;
}

static iree_status_t loom_mx_product(
    loom_builder_t* builder, loom_location_id_t location,
    const loom_mx_scales_t* scales, uint8_t bias, loom_value_id_t value,
    loom_value_id_t scale, loom_scalar_type_t result_element, uint32_t count,
    loom_value_id_t* out_value) {
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
  if (scales->kind == LOOM_MX_SCALE_EXPONENT ||
      scales->kind == LOOM_MX_SCALE_BF16_EXPONENT) {
    return loom_mx_apply_exponent(builder, location, value, scale, bias, count,
                                  result_element, out_value);
  }
  if (scales->kind == LOOM_MX_SCALE_POWER && bias) {
    // An E8M0 scale can already be 2^127. Correct the smaller operand
    // before multiplying to avoid turning a finite scale into infinity.
    LOOM_MX_VALUE(correction, vector_splatf, 1u << bias, f32);
    LOOM_MX_VALUE(corrected, vector_mulf, 0, value, correction, f32);
    value = corrected;
  }
  // Only E2M1 times E4M3FN has a proven normal nonzero range here.
  // Its largest finite magnitude is 2688 and the smallest is 2^-10.
  const uint8_t flags =
      scales->kind == LOOM_MX_SCALE_NORMAL ? LOOM_VECTOR_FASTMATHFLAGS_AFN : 0;
  LOOM_MX_VALUE(product, vector_mulf, flags, value, scale, f32);
  *out_value = product;
  return iree_ok_status();
}

// A multiplier that flushes F32 subnormals is sufficient when the
// product is known normal or the consumer rounds it to F16.
static iree_status_t loom_mx_normal_product(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t payload, loom_value_id_t scale, uint8_t bias,
    loom_scalar_type_t element, uint32_t count, loom_value_id_t* out_value) {
  const loom_type_t words = loom_mx_type(LOOM_SCALAR_TYPE_I32, count);
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
  loom_value_id_t bits = scale;
  if (bias) {
    LOOM_MX_VALUE(adjustment, vector_splati, (uint32_t)bias << 23, words);
    LOOM_MX_VALUE(biased, vector_addi, 0, scale, adjustment, words);
    bits = biased;
  }
  if (element == LOOM_SCALAR_TYPE_F16) {
    // Keep the factor normal even for K=0 or K+bias >= 255.
    // At either clipped edge all finite nonzero coefficients round
    // to zero or overflow in F16. Both zero signs and infinities
    // survive multiplication by the clipped, finite power.
    if (bias) {
      LOOM_MX_VALUE(ceiling, vector_splati, 254u << 23, words);
      LOOM_MX_VALUE(capped, vector_minui, bits, ceiling, words);
      bits = capped;
    } else {
      LOOM_MX_VALUE(floor, vector_splati, 1u << 23, words);
      LOOM_MX_VALUE(raised, vector_maxsi, bits, floor, words);
      bits = raised;
    }
    LOOM_MX_VALUE(reserved, vector_splati, 255u << 23, words);
    LOOM_MX_VALUE(invalid, vector_cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, scale,
                  reserved, words, loom_mx_type(LOOM_SCALAR_TYPE_I1, count));
    LOOM_MX_VALUE(quiet_nan, vector_splati, 0x7FC00000, words);
    LOOM_MX_VALUE(selected, vector_select, invalid, quiet_nan, bits, words);
    bits = selected;
  }
  LOOM_MX_VALUE(factor, vector_bitcast, bits, words, f32);
  LOOM_MX_VALUE(product, vector_mulf, LOOM_VECTOR_FASTMATHFLAGS_AFN, payload,
                factor, f32);
  loom_value_id_t value = product;
  if (element != LOOM_SCALAR_TYPE_F32) {
    LOOM_MX_VALUE(rounded, vector_fptrunc, LOOM_VECTOR_FLOATCONVERSIONFLAGS_DAZ,
                  value, f32, loom_mx_type(element, count));
    value = rounded;
  }
  *out_value = value;
  return iree_ok_status();
}

// A full packet sharing one E8M0 scale can test the exponent once,
// after unpacking and widening the coefficients. For all MX formats
// 2^-17 <= |x| < 2^16 whenever x is finite and nonzero. Thus for
// 18 <= K <= 239 both x * 2^(K-127) and the power adjusted for the
// carrier bias are normal. Zero and nonfinite inputs retain their class.
static iree_status_t loom_mx_scale_group(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t payload, loom_value_id_t scale, loom_value_id_t exponent,
    uint8_t bias, loom_scalar_type_t element, loom_value_id_t* out_value) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, LOOM_MX_LANES);
  const loom_type_t result = loom_mx_type(element, LOOM_MX_LANES);
  LOOM_MX_VALUE(first, scalar_constant, loom_attr_i64(18u << 23), i32);
  LOOM_MX_VALUE(span, scalar_constant, loom_attr_i64((240u - 18u) << 23), i32);
  LOOM_MX_VALUE(offset, scalar_subi, 0, exponent, first, i32);
  LOOM_MX_VALUE(normal, scalar_cmpi, LOOM_SCALAR_CMPI_PREDICATE_ULT, offset,
                span);
  loom_op_t* guard;
  IREE_RETURN_IF_ERROR(
      loom_scf_if_build(builder, LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION, normal,
                        &result, 1, NULL, 0, location, &guard));
  loom_builder_ip_t saved =
      loom_builder_enter_region(builder, guard, loom_scf_if_then_region(guard));
  loom_value_id_t value;
  IREE_RETURN_IF_ERROR(loom_mx_normal_product(
      builder, location, payload, scale, bias, element, LOOM_MX_LANES, &value));
  loom_op_t* yield;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, &value, 1, location, &yield));
  loom_builder_restore(builder, saved);

  saved =
      loom_builder_enter_region(builder, guard, loom_scf_if_else_region(guard));
  IREE_RETURN_IF_ERROR(loom_mx_apply_exponent(
      builder, location, payload, scale, bias, LOOM_MX_LANES, element, &value));
  if (element == LOOM_SCALAR_TYPE_BF16) {
    LOOM_MX_VALUE(rounded, vector_fptrunc, 0, value, f32, result);
    value = rounded;
  }
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, &value, 1, location, &yield));
  loom_builder_restore(builder, saved);
  *out_value = loom_scf_if_results(guard).values[0];
  return iree_ok_status();
}

// A packet either constructs the requested bits or converts its exact
// intermediate once at the consumer width.
static iree_status_t loom_mx_decode_packet(
    loom_builder_t* builder, loom_location_id_t location,
    const loom_mx_payload_t* packed, const loom_mx_scales_t* scales,
    loom_value_id_t codes, loom_value_id_t scale, uint32_t count,
    bool normal_product, loom_scalar_type_t element,
    loom_value_id_t* out_value) {
  const loom_type_t f32 = loom_mx_type(LOOM_SCALAR_TYPE_F32, count);
  loom_value_id_t value;
  const bool direct_mxfp4 = scales->kind == LOOM_MX_SCALE_BF16_EXPONENT &&
                            packed->format->storage_bit_count == 4;
  if (scales->kind == LOOM_MX_SCALE_BYTE ||
      scales->kind == LOOM_MX_SCALE_BF16 || direct_mxfp4) {
    IREE_RETURN_IF_ERROR(
        loom_mx_unpack(builder, location, codes, packed, count, &codes));
    if (scales->kind == LOOM_MX_SCALE_BYTE) {
      return loom_mx_nvfp4_fixed_product(builder, location, codes, scale, count,
                                         element, out_value);
    }
    // Every finite F32 result is exact in BF16. MXFP4 to F16 can
    // apply the exponent directly in that format's rounding range.
    const loom_scalar_type_t narrow =
        direct_mxfp4 && element == LOOM_SCALAR_TYPE_F16 ? LOOM_SCALAR_TYPE_F16
                                                        : LOOM_SCALAR_TYPE_BF16;
    if (direct_mxfp4) {
      loom_value_id_t bits;
      IREE_RETURN_IF_ERROR(loom_mx_e2m1_halfword(builder, location, codes,
                                                 scale, narrow, count, &bits));
      LOOM_MX_VALUE(decoded, vector_bitcast, bits,
                    loom_mx_type(LOOM_SCALAR_TYPE_I16, count),
                    loom_mx_type(narrow, count));
      value = decoded;
    } else {
      IREE_RETURN_IF_ERROR(
          loom_mx_bf16_product(builder, location, codes, scale, count, &value));
    }
    if (element == narrow) {
      *out_value = value;
      return iree_ok_status();
    }
    LOOM_MX_VALUE(wide, vector_extf, 0, value, loom_mx_type(narrow, count),
                  f32);
    value = wide;
  } else {
    const loom_type_t type = scales->kind == LOOM_MX_SCALE_BF16_EXPONENT
                                 ? loom_mx_type(LOOM_SCALAR_TYPE_BF16, count)
                                 : f32;
    IREE_RETURN_IF_ERROR(
        loom_mx_payload(builder, location, codes, packed, count, type, &value));
    if (normal_product) {
      if (element == LOOM_SCALAR_TYPE_F16) {
        return loom_mx_normal_product(builder, location, value, scale,
                                      packed->bias, element, count, out_value);
      }
      if (count == LOOM_MX_LANES) {
        return loom_mx_scale_group(builder, location, value, scale,
                                   scales->value, packed->bias, element,
                                   out_value);
      }
    }
    IREE_RETURN_IF_ERROR(loom_mx_product(builder, location, scales,
                                         packed->bias, value, scale, element,
                                         count, &value));
    if (scales->kind == LOOM_MX_SCALE_BF16_EXPONENT &&
        element == LOOM_SCALAR_TYPE_F32) {
      LOOM_MX_VALUE(wide, vector_extf, 0, value, type, f32);
      value = wide;
    }
  }
  if (element != LOOM_SCALAR_TYPE_F32 &&
      scales->kind != LOOM_MX_SCALE_BF16_EXPONENT) {
    LOOM_MX_VALUE(rounded, vector_fptrunc, 0, value, f32,
                  loom_mx_type(element, count));
    value = rounded;
  }
  *out_value = value;
  return iree_ok_status();
}

iree_status_t loom_vector_legalize_block_scaled_decode(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  if (op->operand_count != 3) {
    return iree_ok_status();
  }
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
  if (schema->affine_policy != LOOM_VALUE_FACT_AFFINE_POLICY_SCALE_ONLY ||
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
  loom_mx_payload_t packed = {0};
  uint32_t count, payload_count;
  if (!loom_mx_match_payload(schema, loom_type_element_type(payload_type),
                             &packed) ||
      !loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_16BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F32,
          result_element) ||
      !loom_vector_packet_static_lane_count(result_type, &count) ||
      !loom_vector_packet_static_lane_count(payload_type, &payload_count) ||
      count != schema->payload_element_count ||
      count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT * LOOM_MX_LANES ||
      payload_count != loom_mx_word_count(&packed, count)) {
    return iree_ok_status();
  }

  const loom_target_math_policy_t* policy = context->math_policy;
  const loom_target_math_scale_product_t product =
      policy ? policy->scale_product : LOOM_TARGET_MATH_SCALE_PRODUCT_F32;
  loom_mx_scales_t scales = {
      .group_size = loom_mx_group_size(schema, count),
  };
  if (schema->scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E8M0) {
    // FP4 and FP6 values are multiples of 2^-4. Even with scale
    // 2^-127 their subnormals fit in BF16. Four significant bits
    // also give identical overflow boundaries in BF16 and F32.
    // FP8 products can reach 2^-144 and require F32 there.
    if (product == LOOM_TARGET_MATH_SCALE_PRODUCT_WIDEN_BF16 &&
        (result_element != LOOM_SCALAR_TYPE_F32 ||
         packed.format->storage_bit_count < 8)) {
      scales.kind = LOOM_MX_SCALE_BF16_EXPONENT;
    } else if (product != LOOM_TARGET_MATH_SCALE_PRODUCT_F32 ||
               (policy && policy->may_flush_subnormals)) {
      scales.kind = LOOM_MX_SCALE_EXPONENT;
    } else {
      scales.kind = LOOM_MX_SCALE_POWER;
    }
  } else if (schema->scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3FN &&
             schema->element_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F4_E2M1) {
    switch (product) {
      case LOOM_TARGET_MATH_SCALE_PRODUCT_WIDEN_BF16:
        scales.kind = LOOM_MX_SCALE_BF16;
        break;
      case LOOM_TARGET_MATH_SCALE_PRODUCT_NORMAL_F32:
        scales.kind = LOOM_MX_SCALE_NORMAL;
        break;
      case LOOM_TARGET_MATH_SCALE_PRODUCT_FIXED_POINT:
        scales.kind = LOOM_MX_SCALE_BYTE;
        break;
      case LOOM_TARGET_MATH_SCALE_PRODUCT_F32:
        scales.kind = LOOM_MX_SCALE_NVFP4;
        break;
    }
  } else if (schema->scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F32 &&
             packed.format->storage_bit_count == 8 &&
             result_element == LOOM_SCALAR_TYPE_F32) {
    scales.kind = LOOM_MX_SCALE_F32;
  } else {
    return iree_ok_status();
  }
  loom_encoding_auxiliary_view_t auxiliary;
  if (!scales.group_size ||
      !loom_encoding_auxiliary_view_resolve(
          context->module, loom_vector_decode_auxiliary(op),
          loom_vector_decode_auxiliary_names(op), &auxiliary, NULL) ||
      auxiliary.values[LOOM_ENCODING_AUXILIARY_KEY_SCALE] ==
          LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  scales.words = auxiliary.values[LOOM_ENCODING_AUXILIARY_KEY_SCALE];
  const loom_type_t scale_type =
      loom_module_value_type(context->module, scales.words);
  const bool dense = scales.kind == LOOM_MX_SCALE_F32;
  scales.group_count = 1 + (count - 1) / scales.group_size;
  uint32_t scale_words;
  if (loom_type_element_type(scale_type) !=
          (dense ? LOOM_SCALAR_TYPE_F32 : LOOM_SCALAR_TYPE_I32) ||
      !loom_vector_packet_static_lane_count(scale_type, &scale_words) ||
      (scales.group_count - 1) / (dense ? 1 : 4) >= scale_words) {
    return iree_ok_status();
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_location_id_t location = op->location;
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  // Per-lane exponent packets widen bytes directly. Only scalar byte
  // extraction needs an exponent mask.
  if (schema->scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E8M0 &&
      (scales.group_size != 1 || scales.kind == LOOM_MX_SCALE_POWER)) {
    const uint32_t field =
        scales.kind == LOOM_MX_SCALE_BF16_EXPONENT ? 0x7F80 : 0x7F800000;
    LOOM_MX_VALUE(mask, scalar_constant, loom_attr_i64(field),
                  loom_type_scalar(LOOM_SCALAR_TYPE_I32));
    scales.mask = mask;
  }
  // A guarded decode keeps earlier results live across each subsequent
  // join. Limit it to four packets (one OCP MX scale word). Wider
  // decodes use straight-line arithmetic so stores can interleave.
  const bool normal_product =
      product == LOOM_TARGET_MATH_SCALE_PRODUCT_NORMAL_F32 &&
      scales.kind == LOOM_MX_SCALE_EXPONENT &&
      (result_element == LOOM_SCALAR_TYPE_F16 ||
       (count <= 4 * LOOM_MX_LANES && scales.group_size % LOOM_MX_LANES == 0));
  loom_value_id_t packets[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t packet_count = 0;
  for (uint32_t base = 0; base < count; base += LOOM_MX_LANES) {
    const uint32_t size = iree_min(LOOM_MX_LANES, count - base);
    loom_value_id_t scale;
    IREE_RETURN_IF_ERROR(loom_mx_broadcast_scales(builder, location, &scales,
                                                  base, size, &scale));
    loom_value_id_t codes = payload;
    if (size != count) {
      const int64_t offset = loom_mx_word_count(&packed, base);
      const uint32_t length = loom_mx_word_count(&packed, size);
      LOOM_MX_VALUE(slice, vector_slice, payload, NULL, 0, &offset, 1,
                    loom_vector_packet_type(payload_type, length));
      codes = slice;
    }
    IREE_RETURN_IF_ERROR(loom_mx_decode_packet(
        builder, location, &packed, &scales, codes, scale, size, normal_product,
        result_element, &packets[packet_count]));
    ++packet_count;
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
