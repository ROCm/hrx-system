// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_INSTRUCTION_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_INSTRUCTION_H_

#include "iree/base/internal/math.h"
#include "loom/codegen/low/descriptors.h"

// A nonzero Low field ID holds a width and a destination bit in one physical
// instruction. Generation proves the ranges are disjoint and cover every
// variable bit. Register adapters can return class bits above the field width.
static inline uint64_t loom_aie_instruction_bits(uint16_t placement,
                                                 uint64_t value) {
  const uint8_t bit_count = (uint8_t)(placement >> 8);
  const uint8_t target_bit = (uint8_t)placement;
  return (value & (UINT64_MAX >> (64u - bit_count))) << target_bit;
}

// The verified value is an exact multiple of its power-of-two step. The
// mapped low bits of the quotient are the same for signed and unsigned shifts.
// Split immediates name the source offset of each independently placed range.
static inline uint64_t loom_aie_instruction_immediate_bits(
    const loom_low_descriptor_set_t* set, const loom_low_immediate_t* immediate,
    int64_t value) {
  const int shift = iree_math_count_trailing_zeros_u64(immediate->value_step);
  const uint64_t scaled = (uint64_t)value >> shift;
  if (immediate->encoding_field_id) {
    return loom_aie_instruction_bits(immediate->encoding_field_id, scaled);
  }
  uint64_t bits = 0;
  for (uint16_t i = 0; i < immediate->encoding_slice_count; ++i) {
    const loom_low_immediate_encoding_slice_t* slice =
        &set->immediate_encoding_slices[immediate->encoding_slice_start + i];
    bits |= loom_aie_instruction_bits(slice->encoding_field_id,
                                      scaled >> slice->source_bit_offset);
  }
  return bits;
}

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_INSTRUCTION_H_
