// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/descriptors/encoding.h"

#include "iree/base/internal/math.h"
#include "loom/target/arch/amd/xdna/aie/instruction.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"

// Register-part projections and disjoint register-field encodings are
// resolved from the owned machine tables at generation time.
#include "loom/target/arch/amd/xdna/aie2/descriptors/register_tables.inl"

static_assert(sizeof(loom_aie2_split_register_range_t) == 3,
              "AIE2 split register ranges must remain compact");
static_assert(sizeof(loom_aie2_split_register_encoding_t) == 6,
              "AIE2 split register encodings must remain compact");

uint32_t loom_aie2_descriptor_register_part_units(uint16_t register_part_id) {
  return register_part_id == LOOM_LOW_REGISTER_PART_NONE
             ? UINT32_MAX
             : kRegisterPartAtomicUnitMasks[register_part_id];
}

static const loom_aie2_split_register_encoding_t*
loom_aie2_descriptor_split_register_encoding(uint32_t descriptor_ordinal,
                                             uint16_t operand_index) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kSplitRegisterEncodings);
       ++i) {
    const loom_aie2_split_register_encoding_t* encoding =
        &kSplitRegisterEncodings[i];
    if (encoding->descriptor_ordinal == descriptor_ordinal &&
        encoding->operand_index == operand_index) {
      return encoding;
    }
  }
  return NULL;
}

static uint64_t loom_aie2_descriptor_scatter_split_register(
    const loom_aie2_split_register_encoding_t* encoding, uint16_t value) {
  uint64_t bits = 0;
  for (uint8_t i = 0; i < encoding->range_count; ++i) {
    const loom_aie2_split_register_range_t* range =
        &kSplitRegisterRanges[encoding->range_offset + i];
    const uint64_t mask = UINT64_MAX >> (64u - range->bit_count);
    bits |= ((uint64_t)(value >> range->value_bit) & mask) << range->target_bit;
  }
  return bits;
}

loom_aie2_encoded_slot_t loom_aie2_descriptor_encode(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_ordinal,
    const loom_low_allocation_assignment_t* const* operand_assignments,
    const int64_t* immediate_values) {
  const loom_low_descriptor_t* descriptor =
      &descriptor_set->descriptors[descriptor_ordinal];

  loom_aie2_encoded_slot_t slot =
      loom_aie2_encoding_instruction_base(descriptor->encoding_id);
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  for (uint16_t i = 0; i < descriptor_layout->encoding_field_value_count; ++i) {
    const loom_low_encoding_field_value_t* field =
        &descriptor_set->encoding_field_values
             [descriptor_layout->encoding_field_value_start + i];
    slot.value |=
        loom_aie_instruction_bits(field->encoding_field_id, field->value);
  }

  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, i);
    if (operand->encoding_field_id == 0) {
      continue;
    }
    const loom_low_allocation_assignment_t* assignment = operand_assignments[i];
    const uint16_t encoded_register =
        loom_aie2_machine_encode_allocated_register(
            operand->encoding_adapter_id,
            (loom_aie2_physical_register_id_t)assignment->location_base);
    const loom_aie2_split_register_encoding_t* split =
        loom_aie2_descriptor_split_register_encoding(descriptor_ordinal, i);
    if (split != NULL) {
      slot.value |=
          loom_aie2_descriptor_scatter_split_register(split, encoded_register);
      continue;
    }
    slot.value |=
        loom_aie_instruction_bits(operand->encoding_field_id, encoded_register);
  }

  for (uint16_t i = 0; i < descriptor_layout->immediate_count; ++i) {
    const loom_low_immediate_t* immediate =
        &descriptor_set->immediates[descriptor_layout->immediate_start + i];
    slot.value |= loom_aie_instruction_immediate_bits(descriptor_set, immediate,
                                                      immediate_values[i]);
  }

  return slot;
}
