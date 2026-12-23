// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native entry/exit stack adjustments for one allocated AIE2 function.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_FUNCTION_ENVELOPE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_FUNCTION_ENVELOPE_H_

#include "loom/codegen/low/descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/encoding.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie2_envelope_instruction_t {
  // Encoded instruction and descriptor provenance.
  loom_aie2_encoded_slot_t encoded_slot;
  // Descriptor ordinal used for physical issue admission.
  uint32_t descriptor_ordinal;
} loom_aie2_envelope_instruction_t;

typedef struct loom_aie2_function_envelope_sequence_t {
  // Stack adjustment instructions before argument transport or return.
  loom_aie2_envelope_instruction_t instructions[1];
  // Number of instructions in semantic execution order.
  uint8_t count;
} loom_aie2_function_envelope_sequence_t;

typedef struct loom_aie2_function_envelope_t {
  // Executed once before entry argument transport and the body CFG.
  loom_aie2_function_envelope_sequence_t entry;
  // Executed on every return after result transport and before the terminator.
  loom_aie2_function_envelope_sequence_t exit;
} loom_aie2_function_envelope_t;

// Encodes stack adjustments for |frame_byte_length|. Frame length must already
// satisfy the 32-byte alignment and PADDA_sp_imm displacement contract.
void loom_aie2_function_envelope_build(
    const loom_low_descriptor_set_t* descriptor_set, uint64_t frame_byte_length,
    loom_aie2_function_envelope_t* out_envelope);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_FUNCTION_ENVELOPE_H_
