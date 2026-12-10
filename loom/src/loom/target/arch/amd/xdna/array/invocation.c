// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/invocation.h"

#include "loom/codegen/low/launch_config_program.h"
#include "loom/util/fact_extensions.h"

iree_status_t loom_xdna_array_capture_launch(loom_pass_t* pass,
                                             const loom_module_t* module,
                                             loom_symbol_ref_t symbol) {
  loom_kernel_launch_config_program_t* program =
      loom_kernel_launch_config_program_from_pass(pass);
  if (!program) {
    return iree_ok_status();
  }
  const loom_kernel_launch_config_t config = {
      .workgroup_count = {1, 1, 1},
      .workgroup_size = {1, 1, 1},
      .workgroup_cluster_size = {1, 1, 1},
      .subgroup_size = 1};
  const iree_string_view_t name = loom_string_table_get(
      &module->strings, module->symbols.entries[symbol.symbol_id].name_id);
  return loom_kernel_launch_config_program_capture_static(program, name,
                                                          &config);
}

iree_status_t loom_xdna_array_inventory(
    const loom_xdna_array_family_t* family, iree_arena_allocator_t* arena,
    loom_pipeline_realization_inventory_t* inventory) {
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(family);
  loom_pipeline_resource_pool_t* pools;
  loom_pipeline_resource_memory_t* memories;
  uint64_t* coordinates;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count, sizeof(*pools), (void**)&pools));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count, sizeof(*memories), (void**)&memories));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count, 2 * sizeof(*coordinates), (void**)&coordinates));
  uint32_t count = 0;
  for (uint16_t column = 0; column < family->column_count; ++column) {
    for (uint16_t row = 0; row < family->row_count; ++row) {
      const loom_xdna_tile_facts_t* facts = loom_xdna_array_tile_facts(
          family, (loom_xdna_tile_coordinate_t){column, row});
      if (!facts->memory.local_capacity) {
        continue;
      }
      const uint32_t index = count++;
      pools[index] = (loom_pipeline_resource_pool_t){
          .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
          .byte_capacity = facts->memory.local_capacity};
      IREE_RETURN_IF_ERROR(loom_source_storage_packing_allocate(
          (loom_source_storage_packing_interference_callback_t){0}, NULL, 0,
          arena, &pools[index].packing));
      coordinates[2 * index] = column;
      coordinates[2 * index + 1] = row;
      memories[index] = (loom_pipeline_resource_memory_t){
          .coordinates = &coordinates[2 * index],
          .rank = 2,
          .pool_index = index};
    }
  }
  *inventory = (loom_pipeline_realization_inventory_t){.pools = pools,
                                                       .pool_count = count,
                                                       .memories = memories,
                                                       .memory_count = count};
  return iree_ok_status();
}

bool loom_xdna_channel_storage(
    const loom_pipeline_invocation_channel_t* channel,
    loom_xdna_channel_storage_t* storage) {
  const loom_pipeline_storage_allocation_t* allocation = channel->allocation;
  const loom_pipeline_resource_channel_t* source = channel->source;
  const loom_pipeline_channel_geometry_t* geometry = source->geometry;
  uint64_t extent;
  int64_t offset;
  if (!allocation || !geometry ||
      !loom_value_facts_as_exact_i64(source->storage.base_byte_offset,
                                     &offset) ||
      offset < 0 || geometry->slot_bit_stride % 8 ||
      geometry->record_bit_span % 8 ||
      !iree_checked_mul_u64(source->capacity - 1, geometry->slot_bit_stride / 8,
                            &extent) ||
      !iree_checked_add_u64(extent, geometry->record_bit_span / 8, &extent) ||
      (uint64_t)offset > allocation->source->byte_length ||
      extent > allocation->source->byte_length - (uint64_t)offset ||
      geometry->slot_bit_stride / 8 > UINT32_MAX) {
    return false;
  }
  // The invocation allocator has already bounded each allocation by a
  // tile's 32-bit capacity. A single slot's unused stride can be larger.
  *storage = (loom_xdna_channel_storage_t){
      .pool = allocation->source->pool_index,
      .offset = (uint32_t)(allocation->byte_offset + (uint64_t)offset),
      .stride = (uint32_t)(geometry->slot_bit_stride / 8),
      .length = (uint32_t)(geometry->record_bit_span / 8)};
  return true;
}
