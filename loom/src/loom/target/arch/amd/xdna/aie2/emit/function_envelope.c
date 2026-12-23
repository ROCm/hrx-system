// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/function_envelope.h"

#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"

static void loom_aie2_function_envelope_append_adjust(
    const loom_low_descriptor_set_t* descriptor_set, int64_t displacement,
    loom_aie2_function_envelope_sequence_t* sequence) {
  const uint32_t ordinal = AIE2_CORE_DESCRIPTOR_REF_PADDA_SP_IMM;
  const int64_t immediate_values[] = {displacement};
  sequence->instructions[sequence->count++] =
      (loom_aie2_envelope_instruction_t){
          .encoded_slot = loom_aie2_descriptor_encode(
              descriptor_set, ordinal, /*operand_assignments=*/NULL,
              immediate_values),
          .descriptor_ordinal = ordinal,
      };
}

void loom_aie2_function_envelope_build(
    const loom_low_descriptor_set_t* descriptor_set, uint64_t frame_byte_length,
    loom_aie2_function_envelope_t* out_envelope) {
  *out_envelope = (loom_aie2_function_envelope_t){0};
  if (frame_byte_length == 0) {
    return;
  }
  loom_aie2_function_envelope_append_adjust(
      descriptor_set, (int64_t)frame_byte_length, &out_envelope->entry);
  loom_aie2_function_envelope_append_adjust(
      descriptor_set, -(int64_t)frame_byte_length, &out_envelope->exit);
}
