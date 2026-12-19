// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/shim.h"

#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"

static bool loom_aie4_attr_matches(const loom_module_t* module,
                                   const loom_low_descriptor_set_t* set,
                                   const loom_low_immediate_t* field,
                                   loom_string_id_t name) {
  return iree_string_view_equal(
      loom_string_table_get(&module->strings, name),
      loom_low_descriptor_set_string(set, field->field_name_string_ref));
}

// One outer dimension extends an inner address walk by a wrap count and
// a step in words. The length supplies the final, unwrapped count.
iree_string_view_t loom_aie4_plan_shim(
    const loom_module_t* module, const loom_op_t* op,
    const loom_xdna_dma_facts_t* shim, uint64_t external, uint32_t length,
    uint32_t period, uint32_t stride, uint64_t records,
    loom_aie4_shim_task_t* task, loom_aie4_replay_t* out_replay) {
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
  const loom_low_descriptor_layout_t* fields = loom_low_descriptor_layout(
      set, &set->descriptors[loom_low_op_descriptor(op)]);
  const uint32_t dimensions =
      fields->immediate_count - 2 * LOOM_AIE4_SHIM_OUTER_AXES;
  const loom_low_immediate_t* immediates =
      &set->immediates[fields->immediate_start];
  uint32_t first = records ? dimensions - LOOM_AIE4_WINDOW_FIELDS : dimensions;
  uint64_t windows = 1, visits = 1, window_stride = 0;
  if (records && attributes.count > first &&
      !loom_aie4_attr_matches(module, set, &immediates[dimensions],
                              attributes.entries[first].name_id)) {
    // The sorted optional dictionary begins with three window fields or
    // directly with word_d0_wrap. Window fields must be present together.
    if (attributes.count < dimensions ||
        !loom_aie4_attr_matches(module, set, &immediates[dimensions - 1],
                                attributes.entries[dimensions - 1].name_id)) {
      return IREE_SV("window_count, window_periods and window_stride together");
    }
    windows = (uint64_t)attributes.entries[first].value.i64;
    visits = (uint64_t)attributes.entries[first + 1].value.i64;
    window_stride = (uint64_t)attributes.entries[first + 2].value.i64;
    const uint64_t periods = records / period;
    if (windows < 2 || !visits || !window_stride || (window_stride & 3) ||
        periods % visits || (periods / visits) % windows) {
      return IREE_SV("complete FIFO traversals over word-aligned windows");
    }
    if (!stride) {
      visits *= period;
    }
    first = dimensions;
  }
  const uint32_t count = (uint32_t)attributes.count - first;
  if (count) {
    // The verified dictionary has unique, sorted keys. The word pairs
    // trail the optional window in both dictionary and declaration order.
    // The last key proves the entire dimension prefix is present.
    if ((count & 1) || !loom_aie4_attr_matches(
                           module, set, &immediates[dimensions + count - 1],
                           attributes.entries[attributes.count - 1].name_id)) {
      return IREE_SV(
          "consecutive word dimension pairs starting with "
          "word_d0_wrap and word_d1_step");
    }
  }
  const uint32_t axes = count / 2;
  uint32_t extent = length / 4;
  uint32_t step = 1;
  uint64_t last_word = 0;
  *task = (loom_aie4_shim_task_t){0};
  for (uint32_t i = 0; i < axes; ++i) {
    const uint32_t wrap = (uint32_t)attributes.entries[first + 2 * i].value.i64;
    const uint32_t next_step =
        (uint32_t)attributes.entries[first + 2 * i + 1].value.i64;
    if (!wrap || wrap >= (1u << shim->wrap_bits) || !next_step ||
        next_step >= (1u << shim->step_size_bits) || !extent || extent % wrap) {
      return IREE_SV(
          "complete word dimensions with nonzero shim wraps and steps");
    }
    task->wraps[i] = wrap;
    task->steps[i] = next_step;
    last_word += (uint64_t)(wrap - 1) * step;
    extent /= wrap;
    step = next_step;
  }
  const uint64_t record_span =
      axes ? 4 * (last_word + (uint64_t)(extent - 1) * step + 1) : length;
  uint64_t advance = 0;
  if (!iree_checked_mul_u64(windows - 1, window_stride, &advance) ||
      !iree_checked_add_u64(advance, (uint64_t)(period - 1) * stride,
                            &advance) ||
      advance > shim->address_maximum ||
      external + record_span > shim->address_maximum - advance) {
    return IREE_SV("a complete traversal in the shim address domain");
  }
  task->span = record_span + advance;
  if (out_replay) {
    // The memory tile owns repeated reads. The shim supplies each
    // distinct window once per traversal.
    *out_replay = (loom_aie4_replay_t){.windows = windows, .visits = visits};
    visits = 1;
  }
  if (!loom_aie4_shim_traversal(shim, length / 4, axes, extent, step,
                                stride ? period : 1, stride / 4, visits,
                                windows, window_stride / 4, task)) {
    return IREE_SV("a shim dimension or iterator for the binding traversal");
  }
  return iree_string_view_empty();
}

// For W live words in R rows, D0 visits 4096/R contiguous words. D1
// repeats that step W/4096 times before D2 advances by the row pitch.
// Since W is a multiple of 4096, its bits already encode D1.wrap and
// a zero D2.wrap. The controller can use the same word for both fields
// and the transfer length, without arithmetic or a task per row.
static iree_string_view_t loom_aie4_plan_selected_rows(
    const loom_xdna_dma_facts_t* shim, uint32_t length, uint32_t period,
    uint64_t rows, uint64_t pitch, loom_aie4_shim_task_t* task) {
  const uint64_t unit = UINT64_C(1) << LOOM_AIE4_SHIM_WRAP_BITS;
  const uint64_t words = (uint64_t)(length / 4) * period;
  if (rows < 2 || unit % rows || period % rows || words >= unit * unit ||
      !pitch || (pitch & 3u) ||
      pitch / 4 >= (UINT64_C(1) << shim->step_size_bits)) {
    return IREE_SV("equal pitched rows fitting the selected shim wraps");
  }
  const uint32_t chunk = (uint32_t)(unit / rows);
  // A prefix contains whole FIFO records and whole D0 runs.
  const uint64_t minimum =
      (uint64_t)length * (chunk / iree_math_gcd_u64(chunk, length / 4));
  if (minimum > words * 4 / rows || (rows - 1) * pitch + minimum > task->span) {
    return IREE_SV("a binding extent admitting one complete pitched selection");
  }
  task->wraps[0] = chunk;
  task->steps[0] = chunk;
  task->steps[1] = (uint32_t)(pitch / 4);
  return iree_string_view_empty();
}

iree_string_view_t loom_aie4_plan_index(
    const loom_module_t* module, const loom_xdna_array_family_t* family,
    const loom_op_t* op, const loom_xdna_dma_facts_t* shim, uint64_t external,
    uint32_t length, uint32_t period, uint32_t stride, uint64_t records,
    loom_aie4_index_kind_t kind, loom_aie4_shim_task_t* task,
    loom_aie4_shim_index_t* index) {
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
#define VALUE(name)                                                           \
  ((uint32_t)loom_aie4_array_array_fifo_load_indexed_value_##name(attributes) \
       .i64)
  const uint32_t column = VALUE(column);
  const uint32_t row = VALUE(row);
  const uint32_t offset = VALUE(offset);
#undef VALUE
  if (column >= family->column_count || !row || row >= family->row_count) {
    return IREE_SV("an offset word on an admitted SRAM tile");
  }
  const loom_xdna_tile_coordinate_t coord = {(uint16_t)column, (uint16_t)row};
  const loom_xdna_tile_memory_facts_t* memory =
      &loom_xdna_array_tile_facts(family, coord)->memory;
  // Controller reads address the data window in the tile's configuration
  // aperture. The memory tile has a nonzero prefix before its first byte.
  const uint32_t base = loom_xdna_array_tile_address(
      family, coord, memory->data_configuration_offset);
  const uint32_t limit = memory->local_capacity;
  uint64_t count = 1;
  *index = (loom_aie4_shim_index_t){0};
  if (kind != LOOM_AIE4_INDEX_ORIGIN) {
    const uint64_t span = (uint64_t)length * period;
    if ((period != 1 && stride != length) ||
        span / 4 > shim->maximum_encoded_transfer_length ||
        external > shim->address_maximum - span) {
      return IREE_SV("contiguous segments in one shim descriptor pool");
    }
    *task = (loom_aie4_shim_task_t){
        .span = (uint64_t)loom_aie4_array_array_fifo_load_segments_value_extent(
                    attributes)
                    .i64,
        .records_per_issue = period};
    const bool list = kind == LOOM_AIE4_INDEX_SEGMENTS;
    if (list) {
      index->offset_stride =
          (uint32_t)loom_aie4_array_array_fifo_load_segments_value_stride(
              attributes)
              .i64;
    }
    // In dictionary order the optional window pair precedes the word
    // selectors. A window always has a live count. Without a window
    // the only optional suffix starts at words_offset.
    const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
    const loom_low_descriptor_layout_t* fields = loom_low_descriptor_layout(
        set, &set->descriptors[loom_low_op_descriptor(op)]);
    const uint32_t selectors = list ? 2 : 1;
    const uint32_t required = fields->immediate_count - 2 - selectors;
    const bool pitched = attributes.count == fields->immediate_count;
    const uint32_t first = required + (pitched ? 2u : 0u);
    const bool variable = attributes.count == first + selectors;
    if (attributes.count != required &&
        (!variable ||
         !loom_aie4_attr_matches(
             module, set, &set->immediates[fields->immediate_start + required],
             attributes.entries[first].name_id))) {
      return IREE_SV("complete length selectors and an optional window pair");
    }
    if (list && variable) {
      index->words_stride = (uint32_t)attributes.entries[first + 1].value.i64;
    }
    if (index->offset_stride || index->words_stride) {
      count = records / period;
      if (count > LOOM_AIE4_SHIM_POOL_SLOTS) {
        return IREE_SV("contiguous segments in one shim descriptor pool");
      }
    }
    index->segments = (uint8_t)count;
    if (variable) {
      const uint32_t words = (uint32_t)attributes.entries[first].value.i64;
      if (((words | index->words_stride) & 3u) ||
          words + (count - 1) * index->words_stride >= limit) {
        return IREE_SV("aligned length words in tile SRAM");
      }
      index->words_address = base + words;
    }
    if (task->span < (index->words_address ? length : span)) {
      return IREE_SV("a binding extent admitting one complete segment");
    }
    if (pitched) {
      const iree_string_view_t error = loom_aie4_plan_selected_rows(
          shim, length, period,
          (uint64_t)attributes.entries[required].value.i64,
          (uint64_t)attributes.entries[required + 1].value.i64, task);
      if (!iree_string_view_is_empty(error)) {
        return error;
      }
    }
  } else {
    task->span +=
        (uint32_t)loom_aie4_array_array_fifo_load_indexed_value_maximum(
            attributes)
            .i64;
  }
  if (((offset | index->offset_stride) & 3u) ||
      offset + (count - 1) * index->offset_stride >= limit ||
      task->span > shim->address_maximum - external) {
    return IREE_SV("aligned displacement words and a bounded shim traversal");
  }
  index->offset_address = base + offset;
  return iree_string_view_empty();
}
