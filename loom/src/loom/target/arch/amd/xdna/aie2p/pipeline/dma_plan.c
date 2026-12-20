// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/pipeline/dma_plan.h"

#include "loom/target/arch/amd/xdna/array/binding.h"

const loom_aie2p_native_memory_layout_t loom_aie2p_compute_memory = {
    .descriptor_base =
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BUFFER_LENGTH,
    .descriptor_word_count = 6,
    .address_word = 0,
    .address =
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BASE_ADDRESS,
    .iteration_word = 4,
    .iteration =
        {
            .step =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD4_ITERATION_STEP_SIZE,
            .wrap =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD4_ITERATION_WRAP,
            .current =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD4_ITERATION_CURRENT,
        },
    .lock_word = 5,
    .packet =
        {
            .word = 1,
            .id =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD1_PACKET_ID,
            .enable =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD1_ENABLE_PACKET,
        },
    .chain =
        {
            .word = 5,
            .next =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_NEXT_BD,
            .enable =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_USE_NEXT_BD,
        },
    .locks =
        {
            .acquire_id =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_ID,
            .acquire_value =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_VALUE,
            .acquire_enable =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_ENABLE,
            .release_id =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_RELEASE_ID,
            .release_value =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_RELEASE_VALUE,
            .valid =
                LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_VALID_BD,
        },
    .lock_value = LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_LOCK_VALUE_VALUE,
    .directions =
        {
            {
                .reset =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_CONTROL_RESET,
                .controller =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_CONTROL_CONTROLLER_ID,
                .start =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_START_QUEUE_START_BD_ID,
                .repeat =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_START_QUEUE_REPEAT_COUNT,
                .token =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_START_QUEUE_ENABLE_TOKEN_ISSUE,
                .status =
                    {
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_TASK_QUEUE_SIZE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_ACQUIRE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_RELEASE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_STREAM_BACKPRESSURE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_COMPLETION_TOKEN,
                    },
            },
            {
                .reset =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_CONTROL_RESET,
                .controller =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_CONTROL_CONTROLLER_ID,
                .start =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_START_QUEUE_START_BD_ID,
                .repeat =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_START_QUEUE_REPEAT_COUNT,
                .token =
                    LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_START_QUEUE_ENABLE_TOKEN_ISSUE,
                .status =
                    {
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_TASK_QUEUE_SIZE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_ACQUIRE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_RELEASE,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_STREAM_STARVATION,
                        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_TOKEN_OR_COUNT_FIFO,
                    },
            },
        },
};

const loom_aie2p_native_memory_layout_t loom_aie2p_sram_memory = {
    .descriptor_base =
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD0_BUFFER_LENGTH,
    .descriptor_word_count = 8,
    .address_word = 1,
    .address = LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD1_BASE_ADDRESS,
    .iteration_word = 6,
    .iteration =
        {
            .step =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD6_ITERATION_STEP_SIZE,
            .wrap =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD6_ITERATION_WRAP,
            .current =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD6_ITERATION_CURRENT,
        },
    .lock_word = 7,
    .packet =
        {
            .word = 0,
            .id = LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD0_PACKET_ID,
            .enable =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD0_ENABLE_PACKET,
        },
    .chain =
        {
            .word = 1,
            .next = LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD1_NEXT_BD,
            .enable =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD1_USE_NEXT_BD,
        },
    .locks =
        {
            .acquire_id =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_LOCK_ACQUIRE_ID,
            .acquire_value =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_LOCK_ACQUIRE_VALUE,
            .acquire_enable =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_LOCK_ACQUIRE_ENABLE,
            .release_id =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_LOCK_RELEASE_ID,
            .release_value =
                LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_LOCK_RELEASE_VALUE,
            .valid = LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_VALID_BD,
        },
    .lock_value = LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_LOCK_VALUE_VALUE,
    .local_address_base = 0x80000,
    .local_lock_base = 64,
    .directions =
        {
            {
                .reset =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_CONTROL_RESET,
                .controller =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_CONTROL_CONTROLLER_ID,
                .start =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_START_QUEUE_START_BD_ID,
                .repeat =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_START_QUEUE_REPEAT_COUNT,
                .token =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_START_QUEUE_ENABLE_TOKEN_ISSUE,
                .status =
                    {
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_STATUS_TASK_QUEUE_SIZE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_ACQUIRE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_RELEASE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_STATUS_STALLED_STREAM_BACKPRESSURE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_MM2S_STATUS_STALLED_COMPLETION_TOKEN,
                    },
            },
            {
                .reset =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_CONTROL_RESET,
                .controller =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_CONTROL_CONTROLLER_ID,
                .start =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_START_QUEUE_START_BD_ID,
                .repeat =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_START_QUEUE_REPEAT_COUNT,
                .token =
                    LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_START_QUEUE_ENABLE_TOKEN_ISSUE,
                .status =
                    {
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_STATUS_TASK_QUEUE_SIZE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_ACQUIRE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_RELEASE,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_STATUS_STALLED_STREAM_STARVATION,
                        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_CHANNEL_S2MM_STATUS_STALLED_TOKEN_OR_COUNT_FIFO,
                    },
            },
        },
};

loom_aie2p_native_queue_status_t loom_aie2p_native_queue_status(
    const loom_aie2p_native_memory_layout_t* layout, uint16_t engine,
    loom_xdna_dma_direction_t direction) {
  const loom_xdna_register_field_id_t* fields =
      layout ? layout->directions[direction - 1].status : NULL;
  static const loom_xdna_register_field_id_t shim_status[2][6] = {
      {LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_TASK_QUEUE_SIZE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_ACQUIRE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_RELEASE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_STREAM_BACKPRESSURE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_COMPLETION_TOKEN},
      {LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_TASK_QUEUE_SIZE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_ACQUIRE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_RELEASE,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_STREAM_STARVATION,
       LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_TOKEN_OR_COUNT_FIFO},
  };
  if (!fields) {
    fields = shim_status[direction - 1];
  }
  uint32_t mask = loom_xdna_register_field_encode(fields[0], 7);
  for (iree_host_size_t i = 1; i < 6; ++i) {
    mask |= loom_xdna_register_field_encode(fields[i], 1);
  }
  return (loom_aie2p_native_queue_status_t){
      .offset = loom_xdna_register_field_offset(fields[0], &engine),
      .pending_mask = mask,
  };
}

void loom_aie2p_native_encode_linear_descriptor(
    const loom_xdna_dma_facts_t* dma, loom_xdna_tile_kind_t kind,
    uint32_t byte_length, uint32_t words[8]) {
  words[0] = byte_length / dma->transfer_length_granularity -
             dma->transfer_length_offset;
  if (kind == LOOM_XDNA_TILE_KIND_SHIM_NOC) {
    words[4] = loom_xdna_register_field_encode(
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_BURST_LENGTH, 3);
    words[5] = loom_xdna_register_field_encode(
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD5_AXI_CACHE, 2);
    words[7] = loom_xdna_register_field_encode(
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD7_VALID_BD, 1);
  } else if (kind == LOOM_XDNA_TILE_KIND_MEMORY) {
    words[7] = loom_xdna_register_field_encode(
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD7_VALID_BD, 1);
  } else {
    words[5] = loom_xdna_register_field_encode(
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_VALID_BD, 1);
  }
}

bool loom_aie2p_native_encode_descriptor(
    const loom_xdna_array_family_t* family,
    const loom_storage_geometry_t* geometry, const loom_xdna_dma_facts_t* dma,
    uint32_t record_bytes, uint32_t record_count, loom_xdna_tile_kind_t kind,
    uint32_t* words, iree_string_view_t* reason) {
  loom_xdna_array_binding_transfer_t layout = {0};
  if (!loom_xdna_array_resolve_binding_transfer(
          geometry, geometry->rank, family, 0, false, 0, record_bytes,
          record_count, dma, &layout, reason)) {
    return false;
  }
  loom_aie2p_native_encode_linear_descriptor(dma, kind, layout.byte_length,
                                             words);
  if (kind == LOOM_XDNA_TILE_KIND_SHIM_NOC) {
    const loom_xdna_register_field_id_t step[] = {
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD3_D0_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_D1_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD5_D2_STEP_SIZE};
    const loom_xdna_register_field_id_t wrap[] = {
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD3_D0_WRAP,
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_D1_WRAP};
    for (uint8_t i = 0; i < layout.dimension_count; ++i) {
      words[3 + i] |= loom_xdna_register_field_encode(
          step[i], layout.dimensions[i].step_size - 1);
      if (i + 1 < layout.dimension_count) {
        words[3 + i] |=
            loom_xdna_register_field_encode(wrap[i], layout.dimensions[i].wrap);
      }
    }
  } else if (kind == LOOM_XDNA_TILE_KIND_MEMORY) {
    const loom_xdna_register_field_id_t step[] = {
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD2_D0_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD3_D1_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD4_D2_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD5_D3_STEP_SIZE};
    const loom_xdna_register_field_id_t wrap[] = {
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD2_D0_WRAP,
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD3_D1_WRAP,
        LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_DMA_BD_WORD4_D2_WRAP};
    for (uint8_t i = 0; i < layout.dimension_count; ++i) {
      words[2 + i] |= loom_xdna_register_field_encode(
          step[i], layout.dimensions[i].step_size - 1);
      if (i + 1 < layout.dimension_count) {
        words[2 + i] |=
            loom_xdna_register_field_encode(wrap[i], layout.dimensions[i].wrap);
      }
    }
  } else {
    const loom_xdna_register_field_id_t step[] = {
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD2_D0_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD2_D1_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD3_D2_STEP_SIZE};
    const loom_xdna_register_field_id_t wrap[] = {
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD3_D0_WRAP,
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD3_D1_WRAP};
    for (uint8_t i = 0; i < layout.dimension_count; ++i) {
      words[i < 2 ? 2 : 3] |= loom_xdna_register_field_encode(
          step[i], layout.dimensions[i].step_size - 1);
      if (i + 1 < layout.dimension_count) {
        words[3] |=
            loom_xdna_register_field_encode(wrap[i], layout.dimensions[i].wrap);
      }
    }
  }
  return true;
}

bool loom_aie2p_native_prepend_records(loom_storage_geometry_t* sequence,
                                       uint32_t count, uint32_t byte_stride) {
  const uint64_t stride_bits = (uint64_t)byte_stride * 8;
  if (sequence->rank == LOOM_TYPE_MAX_RANK ||
      stride_bits % sequence->element_bit_count) {
    return false;
  }
  memmove(sequence->axes + 1, sequence->axes,
          sequence->rank * sizeof(*sequence->axes));
  sequence->axes[0] = (loom_storage_geometry_axis_t){
      .extent = count,
      .element_stride = stride_bits / sequence->element_bit_count};
  sequence->rank++;
  sequence->layout_kind = LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED;
  return true;
}

uint32_t loom_aie2p_native_shim_iterator(uint32_t period,
                                         uint32_t word_stride) {
  if (!word_stride) {
    return 0;
  }
  return loom_xdna_register_field_encode(
             LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD6_ITERATION_WRAP,
             period - 1) |
         loom_xdna_register_field_encode(
             LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD6_ITERATION_STEP_SIZE,
             word_stride - 1);
}

bool loom_aie2p_native_encode_shim_sequence(
    const loom_xdna_array_family_t* family,
    const loom_storage_geometry_t* record, const loom_xdna_dma_facts_t* dma,
    uint32_t record_bytes, uint32_t byte_stride, uint32_t record_count,
    uint32_t period, uint32_t words[8], uint32_t* out_repetitions) {
  iree_string_view_t reason;
  if (byte_stride) {
    // Local descriptor lengths and FIFO credits delimit records independently
    // of the shim's transfer boundaries. Preserve the complete sequence shape
    // in one external descriptor when its native address fields can express it.
    loom_storage_geometry_t sequence = *record;
    const bool representable =
        (record->layout_kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE &&
         byte_stride == record_bytes) ||
        loom_aie2p_native_prepend_records(&sequence, period, byte_stride);
    if (representable && loom_aie2p_native_encode_descriptor(
                             family, &sequence, dma, record_bytes, period,
                             LOOM_XDNA_TILE_KIND_SHIM_NOC, words, &reason)) {
      *out_repetitions = period == record_count ? 1 : record_count / period;
      return true;
    }
    // A short stream can retain all native dimensions for each record and use
    // the independent descriptor iterator for its sequence axis.
    const uint64_t step = byte_stride / dma->transfer_length_granularity;
    if (period > (UINT64_C(1) << dma->iteration_bits) ||
        step > (UINT64_C(1) << dma->step_size_bits)) {
      return false;
    }
    words[6] = loom_aie2p_native_shim_iterator(period, (uint32_t)step);
  }
  // A task chain duplicates descriptor-local iterator state. Repeated periods
  // must restart in the transfer dimensions or retain a single fixed address.
  if (period != record_count && period != 1) {
    return false;
  }
  if (!loom_aie2p_native_encode_descriptor(family, record, dma, record_bytes, 1,
                                           LOOM_XDNA_TILE_KIND_SHIM_NOC, words,
                                           &reason)) {
    return false;
  }
  *out_repetitions = record_count;
  return true;
}

// Separate tasks delimit the ownership lifetime without repeating its lock
// actions. Whole first/last ring turns leave every address iterator at its
// origin, so the intervening lock-free program needs no cursor repair.
static iree_status_t loom_aie2p_native_build_lifetime(
    const loom_xdna_dma_facts_t* dma,
    const loom_aie2p_native_memory_layout_t* layout, uint16_t first_descriptor,
    uint16_t available_descriptors, loom_xdna_dma_direction_t direction,
    uint32_t repetitions, uint32_t capacity, uint32_t byte_offset,
    uint32_t byte_stride, const uint32_t template_words[8],
    iree_arena_allocator_t* arena,
    loom_aie2p_native_dma_sequence_t* out_sequence,
    iree_string_view_t* out_reason, bool* out_valid) {
  const uint32_t middle_repetitions = repetitions - 2 * capacity;
  if (dma->task_queue_depth < 2 + (middle_repetitions != 0)) {
    *out_reason =
        IREE_SV("task space for the first and last retained ring turns");
    return iree_ok_status();
  }
  if (available_descriptors < 2 * capacity + (middle_repetitions != 0)) {
    *out_reason =
        IREE_SV("descriptor space for the first and last retained ring turns");
    return iree_ok_status();
  }
  const uint32_t acquire_mask =
      loom_xdna_register_field_encode(layout->locks.acquire_enable, 1);
  const uint32_t release_mask =
      loom_xdna_register_field_encode(layout->locks.release_value, -1);
  uint32_t words[8];
  memcpy(words, template_words, sizeof(words));
  words[layout->lock_word] &= ~release_mask;
  loom_aie2p_native_dma_sequence_t parts[3] = {0};
  bool valid = false;
  // Each boundary is one ring turn in an exactly sized descriptor range.
  IREE_RETURN_IF_ERROR(loom_aie2p_native_build_sequence(
      dma, layout, first_descriptor, capacity, direction, capacity, capacity,
      byte_offset, byte_stride, capacity, words, arena, &parts[0], out_reason,
      &valid));
  if (middle_repetitions) {
    loom_xdna_dma_facts_t middle_dma = *dma;
    middle_dma.task_queue_depth -= 2;
    words[layout->lock_word] &= ~acquire_mask;
    IREE_RETURN_IF_ERROR(loom_aie2p_native_build_sequence(
        &middle_dma, layout, first_descriptor + capacity,
        available_descriptors - 2 * capacity, direction, middle_repetitions,
        capacity, byte_offset, byte_stride, 1, words, arena, &parts[1],
        out_reason, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  memcpy(words, template_words, sizeof(words));
  words[layout->lock_word] &= ~acquire_mask;
  IREE_RETURN_IF_ERROR(loom_aie2p_native_build_sequence(
      dma, layout, first_descriptor + capacity + parts[1].descriptor_count,
      capacity, direction, capacity, capacity, byte_offset, byte_stride,
      capacity, words, arena, &parts[2], out_reason, &valid));
  *out_sequence = (loom_aie2p_native_dma_sequence_t){
      .descriptor = first_descriptor,
      .descriptor_count = (uint16_t)(2 * capacity + parts[1].descriptor_count),
      .task_count = (uint8_t)(2 + parts[1].task_count),
      .terminal_slot = repetitions % capacity,
  };
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena,
      out_sequence->descriptor_count * sizeof(*out_sequence->words) +
          out_sequence->task_count * sizeof(*out_sequence->tasks),
      (void**)&out_sequence->words));
  out_sequence->tasks =
      (uint32_t*)(out_sequence->words + out_sequence->descriptor_count);
  uint32_t descriptor_offset = 0, task_offset = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(parts); ++i) {
    if (!parts[i].descriptor_count) {
      continue;
    }
    memcpy(out_sequence->words + descriptor_offset, parts[i].words,
           parts[i].descriptor_count * sizeof(*out_sequence->words));
    memcpy(out_sequence->tasks + task_offset, parts[i].tasks,
           parts[i].task_count * sizeof(*out_sequence->tasks));
    descriptor_offset += parts[i].descriptor_count;
    task_offset += parts[i].task_count;
  }
  *out_valid = true;
  return iree_ok_status();
}

uint32_t loom_aie2p_native_repeat_tasks(
    const loom_aie2p_native_memory_layout_t* layout,
    loom_xdna_dma_direction_t direction, uint32_t repeat_limit,
    uint32_t descriptor, uint32_t cycles, uint32_t* tasks) {
  const bool sender = direction == LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM;
  const loom_xdna_register_field_id_t start =
      layout
          ? layout->directions[direction - 1].start
          : (sender
                 ? LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_TASK_QUEUE_START_BD_ID
                 : LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_TASK_QUEUE_START_BD_ID);
  const loom_xdna_register_field_id_t repeat =
      layout
          ? layout->directions[direction - 1].repeat
          : (sender
                 ? LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_TASK_QUEUE_REPEAT_COUNT
                 : LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_TASK_QUEUE_REPEAT_COUNT);
  uint32_t task = 0;
  while (cycles) {
    const uint32_t count = iree_min(cycles, repeat_limit);
    tasks[task++] = loom_xdna_register_field_encode(start, descriptor) |
                    loom_xdna_register_field_encode(repeat, count - 1);
    cycles -= count;
  }
  return task;
}

// A finite DMA sequence fits all its tasks in the hardware queue before any
// completion wait. Fixed-slot chains cover whole ring rotations. Queued tasks
// can repeat the complete chain or an aligned suffix. A separate final prefix
// covers a partial rotation.
iree_status_t loom_aie2p_native_build_sequence(
    const loom_xdna_dma_facts_t* dma,
    const loom_aie2p_native_memory_layout_t* layout, uint16_t first_descriptor,
    uint16_t available_descriptors, loom_xdna_dma_direction_t direction,
    uint32_t repetitions, uint32_t capacity, uint32_t byte_offset,
    uint32_t byte_stride, uint32_t credit_interval,
    const uint32_t template_words[8], iree_arena_allocator_t* arena,
    loom_aie2p_native_dma_sequence_t* out_sequence,
    iree_string_view_t* out_reason, bool* out_valid) {
  *out_valid = false;
  if (credit_interval == repetitions && credit_interval > capacity) {
    return loom_aie2p_native_build_lifetime(
        dma, layout, first_descriptor, available_descriptors, direction,
        repetitions, capacity, byte_offset, byte_stride, template_words, arena,
        out_sequence, out_reason, out_valid);
  }
  if (!available_descriptors) {
    *out_reason = IREE_SV("an available descriptor in the DMA channel's bank");
    return iree_ok_status();
  }
  // Refilling from the sequential configuration engine can deadlock another
  // stream whose records are needed to release this stream's FIFO credits.
  const uint32_t repeat_limit = dma->maximum_task_repeat_count;
  const uint32_t queue_depth = dma->task_queue_depth;
  uint32_t chain_length = 1;
  uint32_t tail_length = 0;
  uint32_t tail_descriptor = 0;
  uint32_t cycles = repetitions;
  uint32_t suffix_length = 0;
  uint32_t suffix_cycles = 0;
  uint32_t required_descriptors = 1;
  uint32_t task_count =
      (uint32_t)iree_host_size_ceil_div(repetitions, repeat_limit);
  if (task_count > queue_depth || credit_interval > 1) {
    required_descriptors = 0;
    for (uint32_t span = capacity; span <= available_descriptors;
         span += capacity) {
      const uint32_t candidate_tail = repetitions % capacity;
      const uint32_t candidate_descriptors = span + candidate_tail;
      const uint32_t candidate_task_limit = queue_depth - (candidate_tail != 0);
      const uint32_t aligned_repetitions = repetitions - candidate_tail;
      if (candidate_descriptors > available_descriptors ||
          (uint64_t)aligned_repetitions >
              (uint64_t)candidate_task_limit * repeat_limit * span) {
        continue;
      }
      const uint32_t maximum_full_cycles = aligned_repetitions / span;
      for (uint32_t candidate_cycles = maximum_full_cycles;;
           --candidate_cycles) {
        const uint32_t candidate_remainder =
            aligned_repetitions - candidate_cycles * span;
        const uint32_t full_tasks =
            (uint32_t)iree_host_size_ceil_div(candidate_cycles, repeat_limit);
        uint32_t candidate_suffix_length = 0;
        uint32_t candidate_suffix_cycles = 0;
        if (full_tasks <= candidate_task_limit && candidate_remainder) {
          for (uint32_t length = span;; length -= capacity) {
            if (!(candidate_remainder % length) &&
                candidate_remainder / length <= repeat_limit) {
              candidate_suffix_length = length;
              candidate_suffix_cycles = candidate_remainder / length;
              break;
            }
            if (length == capacity) {
              break;
            }
          }
        }
        const uint32_t candidate_tasks =
            full_tasks + (candidate_suffix_length != 0) + (candidate_tail != 0);
        if (candidate_tasks <= queue_depth &&
            (!candidate_remainder || candidate_suffix_length)) {
          chain_length = span;
          tail_length = candidate_tail;
          tail_descriptor = span;
          cycles = candidate_cycles;
          suffix_length = candidate_suffix_length;
          suffix_cycles = candidate_suffix_cycles;
          required_descriptors = candidate_descriptors;
          task_count = candidate_tasks;
          break;
        }
        if (!candidate_cycles) {
          break;
        }
      }
      if (required_descriptors) {
        break;
      }
    }
    if (!required_descriptors) {
      *out_reason = IREE_SV(
          "a finite record stream within DMA descriptor and task-queue "
          "capacity");
      return iree_ok_status();
    }
  }
  *out_sequence = (loom_aie2p_native_dma_sequence_t){
      .descriptor = first_descriptor,
      .descriptor_count = (uint16_t)required_descriptors,
      .task_count = (uint8_t)task_count,
      .terminal_slot = repetitions % capacity,
      .rewind_iteration = layout && chain_length == 1 && repetitions % capacity,
  };
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena,
                          required_descriptors * sizeof(*out_sequence->words) +
                              task_count * sizeof(*out_sequence->tasks),
                          (void**)&out_sequence->words));
  out_sequence->tasks = (uint32_t*)(out_sequence->words + required_descriptors);
  const uint8_t chain_word = layout ? layout->chain.word : 7;
  const loom_xdna_register_field_id_t chain_next =
      layout ? layout->chain.next
             : LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD7_NEXT_BD;
  const loom_xdna_register_field_id_t chain_enable =
      layout ? layout->chain.enable
             : LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD7_USE_NEXT_BD;
  for (uint32_t i = 0; i < required_descriptors; ++i) {
    uint32_t* words = out_sequence->words[i];
    memcpy(words, template_words, sizeof(*out_sequence->words));
    const uint32_t ordinal = i < chain_length ? i : i - chain_length;
    const uint32_t slot = chain_length == 1 ? 0 : ordinal % capacity;
    if (layout) {
      words[layout->address_word] |= loom_xdna_register_field_encode(
          layout->address,
          (layout->local_address_base + byte_offset + slot * byte_stride) >>
              dma->address_encoding_shift);
      if (chain_length == 1 && capacity > 1) {
        const uint32_t step_units =
            byte_stride / dma->transfer_length_granularity;
        words[layout->iteration_word] =
            loom_xdna_register_field_encode(layout->iteration.wrap,
                                            capacity - 1) |
            loom_xdna_register_field_encode(layout->iteration.step,
                                            step_units ? step_units - 1 : 0);
      }
    }
    if (credit_interval > 1) {
      if (ordinal % credit_interval) {
        words[layout->lock_word] &=
            ~loom_xdna_register_field_encode(layout->locks.acquire_enable, 1);
      }
      if ((ordinal + 1) % credit_interval) {
        words[layout->lock_word] &=
            ~loom_xdna_register_field_encode(layout->locks.release_value, -1);
      }
    }
    const uint32_t chain_end =
        i < chain_length ? chain_length : required_descriptors;
    if (i + 1 < chain_end) {
      words[chain_word] |= loom_xdna_register_field_encode(
                               chain_next, out_sequence->descriptor + i + 1) |
                           loom_xdna_register_field_encode(chain_enable, 1);
    }
  }
  uint32_t task = loom_aie2p_native_repeat_tasks(layout, direction,
                                                 repeat_limit, first_descriptor,
                                                 cycles, out_sequence->tasks);
  if (suffix_length) {
    task += loom_aie2p_native_repeat_tasks(
        layout, direction, repeat_limit,
        first_descriptor + chain_length - suffix_length, suffix_cycles,
        &out_sequence->tasks[task]);
  }
  if (tail_length) {
    loom_aie2p_native_repeat_tasks(layout, direction, repeat_limit,
                                   first_descriptor + tail_descriptor, 1,
                                   &out_sequence->tasks[task]);
  }
  *out_valid = true;
  return iree_ok_status();
}
