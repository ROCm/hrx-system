// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/registers.h"

typedef struct loom_xdna_register_dimension_t {
  // Dimension name in the shared string table.
  uint16_t name_offset;
  // Exclusive upper bound of the dimension index.
  uint16_t count;
  // Byte stride between consecutive indices.
  uint32_t stride;
} loom_xdna_register_dimension_t;

typedef struct loom_xdna_register_pattern_t {
  // Tile-relative address of the first register in the pattern.
  uint32_t base_offset;
  // Independent sources supporting this register pattern.
  loom_xdna_provenance_bits_t provenance_bits;
  // Address dimensions in declaration order.
  loom_xdna_register_dimension_t dimensions[2];
  // Register module owning this pattern.
  uint8_t module;
  // Number of populated address dimensions.
  uint8_t dimension_count;
} loom_xdna_register_pattern_t;

typedef enum loom_xdna_register_field_flag_bits_e {
  LOOM_XDNA_REGISTER_FIELD_ACCESS_MASK = 0x3u,
  LOOM_XDNA_REGISTER_FIELD_FLAG_SIGNED = 1u << 7,
} loom_xdna_register_field_flag_bits_t;

typedef struct loom_xdna_register_field_t {
  // Stable field key in the shared string table.
  uint16_t name_offset;
  // Index of the owning register pattern.
  uint8_t pattern_id;
  // Least-significant field bit in the 32-bit register.
  uint8_t least_significant_bit;
  // Encoded field width.
  uint8_t bit_width;
  // Access enum in the low two bits and signedness in the high bit.
  uint8_t access_and_flags;
} loom_xdna_register_field_t;

#include "loom/target/arch/amd/xdna/array_register_tables.inl"

loom_xdna_register_field_info_t loom_xdna_register_field_info(
    loom_xdna_register_field_id_t field_id) {
  const loom_xdna_register_field_t* field = &kLoomXdnaRegisterFields[field_id];
  const loom_xdna_register_pattern_t* pattern =
      &kLoomXdnaRegisterPatterns[field->pattern_id];
  return (loom_xdna_register_field_info_t){
      .key =
          iree_make_cstring_view(kLoomXdnaRegisterStrings + field->name_offset),
      .module = (loom_xdna_register_module_t)pattern->module,
      .access =
          (loom_xdna_register_access_t)(field->access_and_flags &
                                        LOOM_XDNA_REGISTER_FIELD_ACCESS_MASK),
      .least_significant_bit = field->least_significant_bit,
      .bit_width = field->bit_width,
      .is_signed =
          (field->access_and_flags & LOOM_XDNA_REGISTER_FIELD_FLAG_SIGNED) != 0,
      .dimension_count = pattern->dimension_count,
      .provenance_bits = pattern->provenance_bits,
  };
}

loom_xdna_register_dimension_info_t loom_xdna_register_field_dimension(
    loom_xdna_register_field_id_t field_id, iree_host_size_t ordinal) {
  const loom_xdna_register_field_t* field = &kLoomXdnaRegisterFields[field_id];
  const loom_xdna_register_pattern_t* pattern =
      &kLoomXdnaRegisterPatterns[field->pattern_id];
  const loom_xdna_register_dimension_t* dimension =
      &pattern->dimensions[ordinal];
  return (loom_xdna_register_dimension_info_t){
      .name = iree_make_cstring_view(kLoomXdnaRegisterStrings +
                                     dimension->name_offset),
      .count = dimension->count,
      .stride = dimension->stride,
  };
}

loom_xdna_register_field_id_t loom_xdna_shim_dma_mux_field(
    const loom_xdna_array_family_t* family, loom_xdna_dma_direction_t direction,
    uint8_t south_channel) {
  if (family == NULL || family->shim_dma_mux_fields == NULL ||
      family->shim_dma_mux_channel_count == 0 ||
      (direction != LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM &&
       direction != LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY) ||
      south_channel >= family->shim_dma_mux_channel_count) {
    return LOOM_XDNA_REGISTER_FIELD_INVALID;
  }
  return (loom_xdna_register_field_id_t)family->shim_dma_mux_fields
      [(direction - 1) * family->shim_dma_mux_channel_count + south_channel];
}

uint32_t loom_xdna_register_field_encode(loom_xdna_register_field_id_t field_id,
                                         int64_t value) {
  const loom_xdna_register_field_t* field = &kLoomXdnaRegisterFields[field_id];
  const uint32_t value_mask = field->bit_width == 32
                                  ? UINT32_MAX
                                  : (UINT32_C(1) << field->bit_width) - 1;
  return ((uint32_t)value & value_mask) << field->least_significant_bit;
}

int64_t loom_xdna_register_field_decode(loom_xdna_register_field_id_t field_id,
                                        uint32_t bits) {
  const loom_xdna_register_field_t* field = &kLoomXdnaRegisterFields[field_id];
  const uint32_t value_mask = field->bit_width == 32
                                  ? UINT32_MAX
                                  : (UINT32_C(1) << field->bit_width) - 1;
  const uint32_t raw = (bits >> field->least_significant_bit) & value_mask;
  if ((field->access_and_flags & LOOM_XDNA_REGISTER_FIELD_FLAG_SIGNED) == 0) {
    return (int64_t)raw;
  }
  if (field->bit_width == 32) {
    return (int64_t)(int32_t)raw;
  }
  const uint32_t sign_bit = UINT32_C(1) << (field->bit_width - 1);
  return (raw & sign_bit) ? (int64_t)(int32_t)(raw | ~value_mask)
                          : (int64_t)raw;
}

uint32_t loom_xdna_register_field_offset(loom_xdna_register_field_id_t field_id,
                                         const uint16_t* indices) {
  const loom_xdna_register_field_t* field = &kLoomXdnaRegisterFields[field_id];
  const loom_xdna_register_pattern_t* pattern =
      &kLoomXdnaRegisterPatterns[field->pattern_id];
  uint32_t register_offset = pattern->base_offset;
  for (uint8_t i = 0; i < pattern->dimension_count; ++i) {
    register_offset += indices[i] * pattern->dimensions[i].stride;
  }
  return register_offset;
}

uint64_t loom_xdna_register_field_address(
    const loom_xdna_array_family_t* family,
    loom_xdna_register_field_id_t field_id,
    loom_xdna_tile_coordinate_t coordinate, const uint16_t* indices) {
  return loom_xdna_array_tile_address(
      family, coordinate, loom_xdna_register_field_offset(field_id, indices));
}
