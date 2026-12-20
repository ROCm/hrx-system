// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU byte-permutation packet selection and emission.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_BYTE_PERMUTE_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_BYTE_PERMUTE_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amdgpu/lower/kinds.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uint8_t loom_amdgpu_byte_permute_kind_t;
enum loom_amdgpu_byte_permute_kind_e {
  LOOM_AMDGPU_BYTE_PERMUTE_KIND_NONE = 0,
  LOOM_AMDGPU_BYTE_PERMUTE_KIND_LITERAL_SELECTOR = 1,
  LOOM_AMDGPU_BYTE_PERMUTE_KIND_REGISTER_SELECTOR = 2,
};

typedef struct loom_amdgpu_byte_permute_plan_t {
  // Representation selected for V_PERM_B32 byte selector operands.
  loom_amdgpu_byte_permute_kind_t kind;
  // Descriptor selected for each byte permutation packet.
  loom_amdgpu_descriptor_ref_t descriptor_ref;
} loom_amdgpu_byte_permute_plan_t;
static_assert(sizeof(loom_amdgpu_byte_permute_plan_t) == 4,
              "AMDGPU byte permutation plans must stay cache dense");

typedef struct loom_amdgpu_byte_permute_selector_cache_entry_t {
  // Byte selector payload represented by this cache entry.
  uint32_t immediate;
  // Register materialized for the selector payload.
  loom_value_id_t register_value;
} loom_amdgpu_byte_permute_selector_cache_entry_t;

typedef struct loom_amdgpu_byte_permute_emitter_t {
  // Packet form selected from the active target descriptor set.
  loom_amdgpu_byte_permute_plan_t plan;
  // Resolved descriptor used by every emitted permutation.
  loom_low_lower_resolved_descriptor_t descriptor;
  // Register selector bank. Defaults to SGPR. Emitters reading scalar data
  // can set this to a VGPR type before materializing the first selector.
  loom_type_t selector_type;
  // Most recently used selectors cached by immediate payload.
  loom_amdgpu_byte_permute_selector_cache_entry_t
      selector_cache[LOOM_AMDGPU_MAX_PACKED_32BIT_REGISTERS];
  // Number of populated entries in |selector_cache|.
  uint32_t selector_count;
} loom_amdgpu_byte_permute_emitter_t;

// Selects the best available full-register byte permutation packet.
void loom_amdgpu_select_byte_permute_plan(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_byte_permute_plan_t* out_plan);

// Resolves the selected packet form and initializes selector interning state.
iree_status_t loom_amdgpu_byte_permute_emitter_initialize(
    loom_low_lower_context_t* context,
    const loom_amdgpu_byte_permute_plan_t* plan,
    loom_amdgpu_byte_permute_emitter_t* out_emitter);

// Emits one byte permutation, reusing recent register selectors when required.
iree_status_t loom_amdgpu_byte_permute_emitter_emit(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_byte_permute_emitter_t* emitter, loom_value_id_t source0,
    loom_value_id_t source1, uint32_t selector, loom_type_t result_type,
    loom_value_id_t* out_value);

// Gathers one word from up to four source words. Each selector is a byte
// ordinal in the concatenation of |sources|. Identity maps alias their input;
// other maps need at most three V_PERM_B32 packets.
iree_status_t loom_amdgpu_byte_permute_emitter_gather(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_byte_permute_emitter_t* emitter,
    const loom_value_id_t sources[4], uint32_t source_count,
    const uint8_t selectors[4], loom_type_t result_type,
    loom_value_id_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_BYTE_PERMUTE_H_
