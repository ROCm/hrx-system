// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/call_abi.h"

#include "iree/base/internal/math.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/registers.h"

typedef struct loom_aie4_clobber_range_t {
  // First atomic register in the hardware register file.
  loom_aie4_register_unit_t first_unit;
  // Its physical ID or bank-local linear location in the Low allocator.
  loom_aie4_register_unit_t first_location;
  // Canonical register class for this run of adjacent atomic registers.
  loom_aie4_register_unit_t bank;
  // Number of consecutive units in both coordinate systems.
  loom_aie4_register_unit_t count;
} loom_aie4_clobber_range_t;

#include "loom/target/arch/amd/xdna/aie4/core_call_registers.inl"

static void loom_aie4_write_unit(loom_aie4_register_set_t* units,
                                 uint16_t unit) {
  units->words[unit / 64] |= UINT64_C(1) << (unit % 64);
}

static bool loom_aie4_unit_written(const loom_aie4_register_set_t* units,
                                   uint16_t unit) {
  return ((units->words[unit / 64] >> (unit % 64)) & 1) != 0;
}

// Arguments and results are parallel transfers. Assign each tuple contiguous
// aligned units, accounting for register classes that alias the same storage.
bool loom_aie4_call_bind_values(const loom_module_t* module,
                                const loom_value_id_t* values, uint16_t count,
                                bool saves_link,
                                loom_low_allocation_abi_location_t* locations,
                                loom_aie4_register_set_t* writes) {
  const loom_low_descriptor_set_t* set = loom_aie4_core_descriptor_set();
  loom_aie4_register_set_t occupied = {0};
  // A nonleaf can address its saved link before entry and after exit copies.
  loom_aie4_write_unit(&occupied, LOOM_AIE4_LINK_REGISTER);
  if (saves_link) {
    loom_aie4_write_unit(&occupied, LOOM_AIE4_LINK_POINTER);
  }
  for (uint16_t i = 0; i < count; ++i) {
    const loom_type_t type = loom_module_value_type(module, values[i]);
    if (!loom_low_type_is_register(type)) {
      return false;
    }
    const uint16_t bank = loom_low_register_type_class_id(type);
    const uint32_t units = loom_low_register_type_unit_count(type);
    const loom_low_reg_class_t* reg_class = &set->reg_classes[bank];
    const uint16_t first = kBankFirstRegisters[bank];
    const uint32_t alignment =
        loom_low_reg_class_unit_alignment(reg_class, units);
    uint32_t candidate = 0;
    for (; candidate + units <= reg_class->allocatable_count;
         candidate += alignment) {
      uint32_t j = 0;
      while (j < units &&
             !loom_aie4_unit_written(&occupied, first + candidate + j)) {
        ++j;
      }
      if (j == units) {
        break;
      }
    }
    if (candidate + units > reg_class->allocatable_count) {
      return false;
    }
    for (uint32_t j = 0; j < units; ++j) {
      loom_aie4_write_unit(&occupied, first + candidate + j);
      loom_aie4_write_unit(writes, first + candidate + j);
    }
    locations[i] = (loom_low_allocation_abi_location_t){
        .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
        .descriptor_reg_class_id = bank,
        // Every AIE4 bank allocates in contiguous class-local ordinals.
        .location_base = candidate,
    };
  }
  return true;
}

void loom_aie4_call_record_writes(const loom_low_descriptor_set_t* set,
                                  uint32_t mask, const uint16_t* registers,
                                  loom_aie4_register_set_t* writes) {
  while (mask) {
    const uint32_t operand = iree_math_count_trailing_zeros_u32(mask);
    uint16_t count = 0;
    const uint16_t* units =
        loom_low_descriptor_set_physical_register_atomic_units(
            set, registers[operand], &count);
    for (uint16_t i = 0; i < count; ++i) {
      loom_aie4_write_unit(writes, units[i]);
    }
    mask &= mask - 1;
  }
}

iree_status_t loom_aie4_call_clobbers(
    const loom_aie4_register_set_t* writes, iree_arena_allocator_t* arena,
    loom_low_call_clobber_list_t* out_clobbers) {
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(writes->words); ++i) {
    count += iree_math_count_ones_u64(writes->words[i]);
  }
  loom_low_call_clobber_t* rows = NULL;
  if (count) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, count, sizeof(*rows), (void**)&rows));
    iree_host_size_t index = 0;
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kClobberRanges); ++i) {
      const loom_aie4_clobber_range_t range = kClobberRanges[i];
      for (uint16_t j = 0; j < range.count; ++j) {
        if (loom_aie4_unit_written(writes, range.first_unit + j)) {
          rows[index++] =
              (loom_low_call_clobber_t){.register_class = range.bank,
                                        .location = range.first_location + j,
                                        .count = 1};
        }
      }
    }
  }
  *out_clobbers =
      (loom_low_call_clobber_list_t){.values = rows, .count = count};
  return iree_ok_status();
}
