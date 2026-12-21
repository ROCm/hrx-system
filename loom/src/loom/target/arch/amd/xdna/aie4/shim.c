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

// The length supplies the final axis count. Only that open axis can be
// continued by the next record without spending another shim dimension.
typedef struct loom_aie4_record_t {
  // Physical byte distance through the last word, including holes.
  uint64_t span;
  // Number of closed dimensions in the descriptor.
  uint32_t axes;
  // Count on the open axis.
  uint32_t extent;
  // Distance between successive elements of the open axis in words.
  uint32_t step;
} loom_aie4_record_t;

static iree_string_view_t loom_aie4_plan_record(
    const loom_module_t* module, const loom_xdna_dma_facts_t* shim,
    const loom_low_immediate_t* dimensions, const loom_named_attr_t* pairs,
    uint32_t count, uint32_t length, loom_aie4_shim_task_t* task,
    loom_aie4_record_t* record) {
  const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
  // The verified dictionary contains unique, sorted keys. Bounding both
  // ends of the slice proves it contains the complete dimension prefix.
  if (count &&
      ((count & 1) || count > 2 * LOOM_AIE4_SHIM_OUTER_AXES ||
       !loom_aie4_attr_matches(module, set, dimensions, pairs[0].name_id) ||
       !loom_aie4_attr_matches(module, set, &dimensions[count - 1],
                               pairs[count - 1].name_id))) {
    return IREE_SV(
        "consecutive word dimension pairs starting with "
        "word_d0_wrap and word_d1_step");
  }
  uint32_t extent = length / 4;
  uint32_t step = 1;
  uint64_t last_word = 0;
  for (uint32_t i = 0; i < count / 2; ++i) {
    const uint32_t wrap = (uint32_t)pairs[2 * i].value.i64;
    const uint32_t next_step = (uint32_t)pairs[2 * i + 1].value.i64;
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
  *record = (loom_aie4_record_t){
      .span =
          count ? 4 * (last_word + (uint64_t)(extent - 1) * step + 1) : length,
      .axes = count / 2,
      .extent = extent,
      .step = step};
  return iree_string_view_empty();
}

iree_string_view_t loom_aie4_plan_shim(
    const loom_module_t* module, const loom_op_t* op,
    const loom_xdna_dma_facts_t* shim, uint64_t external, uint32_t length,
    uint32_t period, uint32_t stride, uint64_t records, bool single_record,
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
  *task = (loom_aie4_shim_task_t){0};
  loom_aie4_record_t record;
  const iree_string_view_t reason = loom_aie4_plan_record(
      module, shim, &immediates[dimensions], attributes.entries + first,
      (uint32_t)attributes.count - first, length, task, &record);
  if (!iree_string_view_is_empty(reason)) {
    return reason;
  }
  uint64_t advance = 0;
  if (!iree_checked_mul_u64(windows - 1, window_stride, &advance) ||
      !iree_checked_add_u64(advance, (uint64_t)(period - 1) * stride,
                            &advance) ||
      advance > shim->address_maximum ||
      external + record.span > shim->address_maximum - advance) {
    return IREE_SV("a complete traversal in the shim address domain");
  }
  task->span = record.span + advance;
  if (single_record) {
    if (windows != 1) {
      return IREE_SV("one complete address period per limited traversal");
    }
    // A live prefix can end after any record. A compound slot must
    // receive all of its pieces before the next record starts.
    task->records_per_issue = 1;
    if (period > 1 && stride &&
        !loom_aie4_shim_iterator(shim, period, stride / 4, task)) {
      return IREE_SV("a shim iterator for each piece of a FIFO record");
    }
    return iree_string_view_empty();
  }
  if (out_replay) {
    // The memory tile owns repeated reads. The shim supplies each
    // distinct window once per traversal.
    *out_replay = (loom_aie4_replay_t){.windows = windows, .visits = visits};
    visits = 1;
  }
  if (!loom_aie4_shim_traversal(shim, length / 4, record.axes, record.extent,
                                record.step, stride ? period : 1, stride / 4,
                                visits, windows, window_stride / 4, true,
                                task)) {
    return IREE_SV("a shim dimension or iterator for the binding traversal");
  }
  return iree_string_view_empty();
}

iree_string_view_t loom_aie4_plan_segment(
    const loom_module_t* module, const loom_op_t* op,
    const loom_xdna_dma_facts_t* shim, uint64_t external, uint32_t length,
    uint32_t period, uint32_t stride, loom_aie4_index_kind_t kind,
    loom_aie4_shim_task_t* task, loom_aie4_segment_t* segment) {
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  const bool queued = kind == LOOM_AIE4_INDEX_LIST;
  const uint64_t span =
      queued ? (uint64_t)loom_aie4_array_array_fifo_load_list_value_extent(
                   attributes)
                   .i64
             : (uint64_t)loom_aie4_array_array_fifo_load_segments_value_extent(
                   attributes)
                   .i64;
  if ((period > 1 && !stride) ||
      (uint64_t)period * (length / 4) > shim->maximum_encoded_transfer_length ||
      span > shim->address_maximum - external) {
    return IREE_SV("a selected segment fitting one shim descriptor");
  }
  *task = (loom_aie4_shim_task_t){.span = span, .records_per_issue = period};
  *segment = (loom_aie4_segment_t){.rows = 1, .group = 1};
  const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
  const loom_low_descriptor_layout_t* fields = loom_low_descriptor_layout(
      set, &set->descriptors[loom_low_op_descriptor(op)]);
  const loom_low_immediate_t* dimensions =
      &set->immediates[fields->immediate_start + fields->immediate_count -
                       2 * LOOM_AIE4_SHIM_OUTER_AXES];
  const uint32_t window = queued ? 3 : 2;
  const uint32_t counts = queued ? 0 : kind == LOOM_AIE4_INDEX_COLUMN ? 1 : 2;
  const uint32_t required =
      fields->immediate_count - 2 * LOOM_AIE4_SHIM_OUTER_AXES - window - counts;
  const loom_named_attr_t* optional = attributes.entries + required;
  uint32_t count = (uint32_t)attributes.count - required;
  // The dictionary orders window_*, word_d* and words_* in that order.
  // Direct count selectors, when present, are the complete final suffix.
  if (counts && count) {
    const loom_low_immediate_t* selectors = dimensions - window - counts;
    if (count >= counts &&
        loom_aie4_attr_matches(module, set, selectors,
                               optional[count - counts].name_id)) {
      count -= counts;
      segment->words = &optional[count];
    } else if (counts == 2 &&
               (loom_aie4_attr_matches(module, set, selectors,
                                       optional[count - 1].name_id) ||
                loom_aie4_attr_matches(module, set, selectors + 1,
                                       optional[count - 1].name_id))) {
      return IREE_SV("words_offset and words_stride together");
    }
  }
  const bool live =
      queued
          ? loom_aie4_array_array_fifo_load_list_value_unit(attributes).i64 != 0
          : segment->words != NULL;
  if (count && loom_aie4_attr_matches(module, set, dimensions - window,
                                      optional[0].name_id)) {
    if (!live || count != window ||
        !loom_aie4_attr_matches(module, set, dimensions - 1,
                                optional[window - 1].name_id) ||
        (period > 1 && stride != length)) {
      return IREE_SV("a complete window of contiguous live row prefixes");
    }
    const uint64_t rows = (uint64_t)optional[0].value.i64;
    const uint64_t pitch = (uint64_t)optional[window - 1].value.i64;
    const uint32_t group = queued ? (uint32_t)optional[1].value.i64 : 0;
    if (queued && !group) {
      return IREE_SV("a live length selecting whole FIFO groups in each row");
    }
    segment->rows = (uint32_t)rows;
    segment->group = group;
    return loom_aie4_plan_selected_rows(shim, length, period, rows, pitch,
                                        group, task);
  }
  loom_aie4_record_t record;
  const iree_string_view_t reason = loom_aie4_plan_record(
      module, shim, dimensions, optional, count, length, task, &record);
  if (!iree_string_view_is_empty(reason)) {
    return reason;
  }
  // A live selection can end after its first record. Each later record
  // starts at the same physical stride regardless of the selected count.
  const uint64_t advance = live ? 0 : (uint64_t)(period - 1) * stride;
  if (advance > span || record.span > span - advance) {
    return IREE_SV("a binding extent covering the selected record layout");
  }
  if (!loom_aie4_shim_traversal(shim, length / 4, record.axes, record.extent,
                                record.step, period, stride / 4, 1, 1, 0, false,
                                task)) {
    return IREE_SV("a complete segment in the shim address dimensions");
  }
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
    loom_aie4_segment_t segment;
    const iree_string_view_t reason =
        loom_aie4_plan_segment(module, op, shim, external, length, period,
                               stride, kind, task, &segment);
    if (!iree_string_view_is_empty(reason)) {
      return reason;
    }
    index->live_wrap = segment.rows > 1;
    if (kind == LOOM_AIE4_INDEX_SEGMENTS) {
      index->offset_stride =
          (uint32_t)loom_aie4_array_array_fifo_load_segments_value_stride(
              attributes)
              .i64;
      if (segment.words) {
        index->words_stride = (uint32_t)segment.words[1].value.i64;
      }
    }
    if (index->offset_stride || index->words_stride) {
      count = records / period;
      if (count > LOOM_AIE4_SHIM_POOL_SLOTS) {
        return IREE_SV("selected segments in one shim descriptor pool");
      }
    }
    index->segments = (uint8_t)count;
    if (segment.words) {
      const uint32_t words = (uint32_t)segment.words[0].value.i64;
      if (((words | index->words_stride) & 3u) ||
          words + (count - 1) * index->words_stride >= limit) {
        return IREE_SV("aligned length words in tile SRAM");
      }
      index->words_address = base + words;
    }
  } else {
    task->span +=
        (uint32_t)loom_aie4_array_array_fifo_load_indexed_value_maximum(
            attributes)
            .i64;
    if (task->span > shim->address_maximum - external) {
      return IREE_SV("a bounded shim traversal at the largest displacement");
    }
  }
  if (((offset | index->offset_stride) & 3u) ||
      offset + (count - 1) * index->offset_stride >= limit) {
    return IREE_SV("aligned displacement words in tile SRAM");
  }
  index->offset_address = base + offset;
  return iree_string_view_empty();
}
