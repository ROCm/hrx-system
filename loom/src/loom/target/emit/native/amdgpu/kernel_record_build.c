// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/native/amdgpu/kernel_record_build.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/packet.h"
#include "loom/ops/low/kernel.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amdgpu/facts.h"
#include "loom/target/artifact_diagnostics.h"
#include "loom/target/emit/native/amdgpu/kernel_entry.h"
#include "loom/target/emit/native/amdgpu/preflight.h"
#include "loom/target/emit/native/amdgpu/storage_layout.h"
#include "loom/target/emit/native/amdgpu/symbol_name.h"
#include "loom/target/launch.h"

static bool loom_amdgpu_kernel_record_has_abi_source(
    const loom_amdgpu_hal_kernel_abi_verify_result_t* abi_verify,
    loom_amdgpu_hal_kernel_abi_source_kind_t source_kind) {
  return ((abi_verify->live_in_source_bits >> source_kind) & 1u) != 0;
}

static iree_status_t loom_amdgpu_kernel_record_concat3(
    iree_string_view_t a, iree_string_view_t b, iree_string_view_t c,
    iree_arena_allocator_t* arena, iree_string_view_t* out_value) {
  *out_value = iree_string_view_empty();
  iree_host_size_t prefix_length = 0;
  iree_host_size_t length = 0;
  if (!iree_host_size_checked_add(a.size, b.size, &prefix_length) ||
      !iree_host_size_checked_add(prefix_length, c.size, &length)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AMDGPU kernel record string length overflows");
  }
  char* data = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, length, (void**)&data));
  char* cursor = data;
  if (!iree_string_view_is_empty(a)) {
    memcpy(cursor, a.data, a.size);
    cursor += a.size;
  }
  if (!iree_string_view_is_empty(b)) {
    memcpy(cursor, b.data, b.size);
    cursor += b.size;
  }
  if (!iree_string_view_is_empty(c)) {
    memcpy(cursor, c.data, c.size);
  }
  *out_value = iree_make_string_view(data, length);
  return iree_ok_status();
}

static iree_string_view_t loom_amdgpu_kernel_record_export_symbol(
    const loom_low_resolved_target_t* target, const loom_module_t* module,
    const loom_op_t* function_op) {
  const loom_target_bundle_t* bundle = loom_low_resolved_target_bundle(target);
  if (!iree_string_view_is_empty(bundle->export_plan->export_symbol)) {
    return bundle->export_plan->export_symbol;
  }
  const loom_symbol_ref_t symbol_ref = loom_low_function_callee(function_op);
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  return loom_string_table_get(&module->strings, symbol->name_id);
}

static loom_amdgpu_kernel_descriptor_flags_t
loom_amdgpu_kernel_record_collect_descriptor_flags(
    const loom_low_schedule_table_t* schedule,
    const loom_amdgpu_hal_kernel_abi_verify_result_t* abi_verify,
    bool target_has_cluster_launch_state) {
  loom_amdgpu_kernel_descriptor_flags_t flags = 0;
  if (loom_amdgpu_kernel_record_has_abi_source(
          abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_DISPATCH_PTR)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_DISPATCH_PTR;
  }
  if (loom_amdgpu_kernel_record_has_abi_source(
          abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_KERNARG_SEGMENT_PTR)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_KERNARG_SEGMENT_PTR;
  }
  if (loom_amdgpu_kernel_record_has_abi_source(
          abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_DISPATCH_ID)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_DISPATCH_ID;
  }

  const loom_amdgpu_hal_kernel_abi_launch_workgroup_id_flags_t launch_flags =
      abi_verify->launch_workgroup_id_flags;
  if (loom_amdgpu_kernel_record_has_abi_source(
          abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKGROUP_ID_X) ||
      iree_any_bit_set(launch_flags,
                       LOOM_AMDGPU_HAL_KERNEL_ABI_LAUNCH_WORKGROUP_ID_X)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_WORKGROUP_ID_X;
  }
  if (loom_amdgpu_kernel_record_has_abi_source(
          abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKGROUP_ID_Y) ||
      iree_any_bit_set(launch_flags,
                       LOOM_AMDGPU_HAL_KERNEL_ABI_LAUNCH_WORKGROUP_ID_Y)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_WORKGROUP_ID_Y;
  }
  if (loom_amdgpu_kernel_record_has_abi_source(
          abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKGROUP_ID_Z) ||
      iree_any_bit_set(launch_flags,
                       LOOM_AMDGPU_HAL_KERNEL_ABI_LAUNCH_WORKGROUP_ID_Z)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_WORKGROUP_ID_Z;
  }

  if (target_has_cluster_launch_state) {
    loom_target_workgroup_cluster_size_t cluster_size = {0};
    if (loom_low_kernel_def_static_workgroup_cluster_size(schedule->function_op,
                                                          &cluster_size)) {
      // A clustered dispatch requires the x enable bit even when the kernel
      // does not consume a coordinate. This is the launch-state enable for
      // TTMP6/TTMP7/TTMP9 on gfx1250.
      flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_WORKGROUP_ID_X;
    }
  }

  const bool has_packed_xy = loom_amdgpu_kernel_record_has_abi_source(
      abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKITEM_ID_PACKED_XY);
  const bool has_packed_xyz = loom_amdgpu_kernel_record_has_abi_source(
      abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKITEM_ID_PACKED_XYZ);
  if (has_packed_xy || has_packed_xyz) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_X |
             LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Y;
    if (has_packed_xyz) {
      flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Z;
    }
  } else {
    const bool has_workitem_x = loom_amdgpu_kernel_record_has_abi_source(
        abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKITEM_ID_X);
    const bool has_workitem_y = loom_amdgpu_kernel_record_has_abi_source(
        abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKITEM_ID_Y);
    const bool has_workitem_z = loom_amdgpu_kernel_record_has_abi_source(
        abi_verify, LOOM_AMDGPU_HAL_KERNEL_ABI_SOURCE_WORKITEM_ID_Z);
    if (has_workitem_x) {
      flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_X;
    }
    if (has_workitem_y) {
      flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Y;
    }
    if (has_workitem_z) {
      flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Z;
    }
  }
  if (iree_any_bit_set(
          flags, LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Z)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_X |
             LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Y;
  } else if (iree_any_bit_set(
                 flags,
                 LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_Y)) {
    flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_SYSTEM_VGPR_WORKITEM_ID_X;
  }
  return flags;
}

static iree_status_t loom_amdgpu_kernel_record_build_metadata_arguments(
    const loom_amdgpu_hal_kernel_abi_layout_t* abi_layout,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    bool* out_accepted, const loom_amdgpu_metadata_argument_t** out_arguments,
    iree_host_size_t* out_argument_count) {
  *out_accepted = false;
  *out_arguments = NULL;
  const iree_host_size_t argument_count =
      (iree_host_size_t)abi_layout->parameter_count +
      iree_math_count_ones_u32(abi_layout->geometry_args);
  *out_argument_count = argument_count;
  if (argument_count == 0) {
    *out_accepted = true;
    return iree_ok_status();
  }
  loom_amdgpu_metadata_argument_t* arguments = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, argument_count, sizeof(*arguments), (void**)&arguments));
  for (iree_host_size_t i = 0; i < abi_layout->resource_count; ++i) {
    const loom_amdgpu_hal_kernarg_resource_t* resource =
        &abi_layout->resources[i];
    IREE_ASSERT_LT(resource->parameter_index, argument_count);
    arguments[resource->parameter_index] = (loom_amdgpu_metadata_argument_t){
        .name = resource->name,
        .offset = resource->kernarg_offset,
        .size = resource->kernarg_size,
        .alignment = resource->kernarg_alignment,
        .kind = LOOM_AMDGPU_METADATA_ARGUMENT_GLOBAL_BUFFER,
        .address_space = IREE_SV("global"),
    };
  }
  for (iree_host_size_t i = 0; i < abi_layout->direct_arg_count; ++i) {
    const loom_amdgpu_hal_kernarg_direct_arg_t* direct_arg =
        &abi_layout->direct_args[i];
    if (direct_arg->name.size > UINT32_MAX) {
      return loom_target_artifact_emit_limit(
          emitter, abi_layout->function_op, IREE_SV("AMDGPU metadata"),
          IREE_SV("argument name byte length"), direct_arg->name.size,
          UINT32_MAX);
    }
    IREE_ASSERT_LT(direct_arg->parameter_index, argument_count);
    arguments[direct_arg->parameter_index] = (loom_amdgpu_metadata_argument_t){
        .name = direct_arg->name,
        .offset = direct_arg->kernarg_offset,
        .size = direct_arg->payload_size,
        .alignment = direct_arg->kernarg_alignment,
        .kind = LOOM_AMDGPU_METADATA_ARGUMENT_BY_VALUE,
    };
  }
  iree_host_size_t ordinal = abi_layout->parameter_count;
  for (uint32_t fields = abi_layout->geometry_args; fields;
       fields &= fields - 1) {
    const uint32_t field = iree_math_count_trailing_zeros_u32(fields);
    const uint32_t kind =
        LOOM_AMDGPU_METADATA_ARGUMENT_HIDDEN_BLOCK_COUNT_X + field;
    arguments[ordinal++] = (loom_amdgpu_metadata_argument_t){
        .offset = abi_layout->explicit_kernarg_size +
                  loom_amdgpu_hal_geometry_arg_offset(field),
        .size = loom_amdgpu_hal_geometry_arg_size(field),
        .kind = (loom_amdgpu_metadata_argument_kind_t)kind,
    };
  }
  *out_arguments = arguments;
  *out_accepted = true;
  return iree_ok_status();
}

static uint32_t loom_amdgpu_kernel_record_max_flat_workgroup_size(
    const loom_target_snapshot_t* snapshot,
    const loom_target_hal_kernel_abi_t* hal_kernel) {
  const loom_target_workgroup_size_t* required =
      &hal_kernel->required_workgroup_size;
  if (loom_target_workgroup_size_is_concrete(required)) {
    uint32_t flat_workgroup_size = 0;
    const bool has_flat_workgroup_size =
        loom_target_workgroup_size_flat_product_u32(required,
                                                    &flat_workgroup_size);
    IREE_ASSERT(has_flat_workgroup_size,
                "validated HAL kernel workgroup size fits uint32_t");
    (void)has_flat_workgroup_size;
    return flat_workgroup_size;
  }
  return hal_kernel->flat_workgroup_size_max != 0
             ? hal_kernel->flat_workgroup_size_max
             : snapshot->max_flat_workgroup_size;
}

iree_status_t loom_amdgpu_kernel_record_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_storage_layout_t* storage_layout,
    const loom_amdgpu_kernel_record_options_t* options,
    iree_arena_allocator_t* scratch_arena, iree_diagnostic_emitter_t emitter,
    bool* out_accepted, loom_amdgpu_kernel_record_t* out_record) {
  *out_accepted = false;
  *out_record = (loom_amdgpu_kernel_record_t){0};
  const loom_amdgpu_native_preflight_t* preflight = options->preflight;
  const loom_target_bundle_t* bundle =
      loom_low_resolved_target_bundle(&schedule->target);
  if (bundle->export_plan->linkage != LOOM_TARGET_LINKAGE_DEFAULT) {
    return loom_target_artifact_emit_requirement(
        emitter, schedule->function_op, IREE_SV("AMDGPU HSACO"),
        IREE_SV("default kernel linkage"));
  }

  const loom_amdgpu_hal_kernel_abi_verify_result_t* abi_verify =
      options->abi_verify;

  const iree_string_view_t symbol = loom_amdgpu_kernel_record_export_symbol(
      &schedule->target, schedule->module, schedule->function_op);
  // The descriptor appends ".kd" and the ELF string table appends a NUL.
  // Both ELF name offsets and MessagePack string lengths are unsigned u32.
  if (symbol.size > UINT32_MAX - 4u) {
    return loom_target_artifact_emit_limit(
        emitter, schedule->function_op, IREE_SV("AMDGPU HSACO"),
        IREE_SV("kernel name byte length"), symbol.size, UINT32_MAX - 4u);
  }
  if (!loom_amdgpu_symbol_name_is_valid(symbol)) {
    return loom_target_artifact_emit_symbol_requirement(
        emitter, schedule->function_op, IREE_SV("AMDGPU HSACO"), symbol,
        IREE_SV("a symbol beginning with a letter, '_' or '$' and containing "
                "only letters, digits, '_', '$' or '.'"));
  }

  const loom_amdgpu_hal_kernel_abi_layout_t* abi_layout = &abi_verify->layout;

  const loom_target_hal_kernel_abi_t* hal_kernel =
      &bundle->export_plan->hal_kernel;
  const loom_amdgpu_target_facts_t* target_facts =
      loom_amdgpu_target_facts_cast(schedule->target.target_facts);
  const loom_amdgpu_processor_info_t* processor =
      loom_amdgpu_target_info_target_processor(target_facts->identity.target);
  IREE_ASSERT(processor != NULL);
  const uint32_t wavefront_size = bundle->snapshot->subgroup_size;
  IREE_ASSERT(loom_amdgpu_processor_properties_support_wavefront_size(
      &processor->properties, wavefront_size));

  const uint32_t user_sgpr_count = abi_verify->user_sgpr_count;
  loom_amdgpu_kernel_descriptor_flags_t descriptor_flags =
      loom_amdgpu_kernel_record_collect_descriptor_flags(
          schedule, abi_verify,
          loom_amdgpu_processor_properties_have_flags(
              &processor->properties,
              LOOM_AMDGPU_PROCESSOR_INFO_FLAG_CLUSTER_LAUNCH_STATE));
  const uint32_t system_vgpr_workitem_id =
      loom_amdgpu_kernel_descriptor_workitem_id_mode_from_flags(
          descriptor_flags);

  const uint32_t private_segment_size =
      (uint32_t)storage_layout->segment_sizes.private_segment_fixed_size;
  if (private_segment_size != 0) {
    descriptor_flags |= LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_PRIVATE_SEGMENT;
  }
  const loom_amdgpu_kernel_entry_envelope_t* entry_envelope = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_kernel_entry_envelope_build(
      &processor->properties, abi_verify, private_segment_size, scratch_arena,
      &entry_envelope));
  if (private_segment_size != 0 &&
      loom_amdgpu_processor_properties_kernel_descriptor_has_flags(
          &processor->properties,
          LOOM_AMDGPU_KERNEL_DESCRIPTOR_ABI_FLAG_USER_FLAT_SCRATCH_INIT)) {
    descriptor_flags |=
        LOOM_AMDGPU_KERNEL_DESCRIPTOR_ENABLE_SGPR_FLAT_SCRATCH_INIT;
  }
  uint32_t next_free_sgpr = preflight->next_free_sgpr > user_sgpr_count
                                ? preflight->next_free_sgpr
                                : user_sgpr_count;
  if (entry_envelope->minimum_sgpr_count > next_free_sgpr) {
    next_free_sgpr = entry_envelope->minimum_sgpr_count;
  }
  if (options->minimum_sgpr_count > next_free_sgpr) {
    next_free_sgpr = options->minimum_sgpr_count;
  }
  uint32_t next_free_vgpr = preflight->next_free_vgpr;
  if (entry_envelope->minimum_vgpr_count > next_free_vgpr) {
    next_free_vgpr = entry_envelope->minimum_vgpr_count;
  }
  if (options->minimum_vgpr_count > next_free_vgpr) {
    next_free_vgpr = options->minimum_vgpr_count;
  }
  const bool has_accumulators =
      loom_amdgpu_processor_properties_kernel_descriptor_has_flags(
          &processor->properties,
          LOOM_AMDGPU_KERNEL_DESCRIPTOR_ABI_FLAG_ACCUM_OFFSET);
  // Both native writers consume this partition after every architectural
  // register requirement has been included. AGPRs occupy a separate bank
  // within the same hardware allocation as the architectural VGPRs.
  const uint32_t accum_offset =
      has_accumulators && next_free_vgpr != 0 ? (next_free_vgpr - 1u) / 4u : 0;
  const uint32_t next_free_agpr =
      preflight->next_free_agpr > options->minimum_agpr_count
          ? preflight->next_free_agpr
          : options->minimum_agpr_count;
  const uint32_t total_vgpr_count =
      next_free_agpr != 0
          ? ((next_free_vgpr + 3u) & ~UINT32_C(3)) + next_free_agpr
          : next_free_vgpr;

  iree_string_view_t descriptor_symbol = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_amdgpu_kernel_record_concat3(
      symbol, IREE_SV(".kd"), iree_string_view_empty(), scratch_arena,
      &descriptor_symbol));

  const loom_amdgpu_metadata_argument_t* arguments = NULL;
  iree_host_size_t argument_count = 0;
  bool arguments_accepted = false;
  IREE_RETURN_IF_ERROR(loom_amdgpu_kernel_record_build_metadata_arguments(
      abi_layout, scratch_arena, emitter, &arguments_accepted, &arguments,
      &argument_count));
  if (!arguments_accepted) {
    return iree_ok_status();
  }
  const bool has_required_workgroup_size =
      loom_target_workgroup_size_is_concrete(
          &hal_kernel->required_workgroup_size);
  loom_target_workgroup_cluster_size_t workgroup_cluster_size = {0};
  const bool has_workgroup_cluster_size =
      loom_low_kernel_def_static_workgroup_cluster_size(
          schedule->function_op, &workgroup_cluster_size);
  const uint32_t max_flat_workgroup_size =
      loom_amdgpu_kernel_record_max_flat_workgroup_size(bundle->snapshot,
                                                        hal_kernel);

  *out_record = (loom_amdgpu_kernel_record_t){
      .symbol = symbol,
      .descriptor_symbol = descriptor_symbol,
      .target_identity = target_facts->identity,
      .processor = processor,
      .entry_envelope = entry_envelope,
      .storage_layout = *storage_layout,
      .metadata =
          {
              .name = symbol,
              .descriptor_symbol = descriptor_symbol,
              .kernarg_segment_size = abi_layout->explicit_kernarg_size +
                                      loom_amdgpu_hal_geometry_byte_length(
                                          abi_layout->geometry_args),
              .kernarg_segment_alignment =
                  abi_layout->kernarg_segment_alignment,
              .wavefront_size = wavefront_size,
              .group_segment_fixed_size =
                  (uint32_t)
                      storage_layout->segment_sizes.group_segment_fixed_size,
              .private_segment_fixed_size =
                  (uint32_t)
                      storage_layout->segment_sizes.private_segment_fixed_size,
              .sgpr_count = next_free_sgpr,
              .vgpr_count = total_vgpr_count,
              .agpr_count = next_free_agpr,
              .max_flat_workgroup_size = max_flat_workgroup_size,
              .required_workgroup_size = hal_kernel->required_workgroup_size,
              .has_required_workgroup_size = has_required_workgroup_size,
              .has_agpr_count = has_accumulators,
              .workgroup_processor_mode =
                  loom_amdgpu_kernel_descriptor_uses_wgp_mode(
                      processor->properties.kernel_descriptor.profile),
              .workgroup_cluster_size = workgroup_cluster_size,
              .has_workgroup_cluster_size = has_workgroup_cluster_size,
              .target_extensions =
                  target_facts->properties.kernel_metadata_extensions,
              .arguments = arguments,
              .argument_count = argument_count,
          },
      .descriptor_flags = descriptor_flags,
      .system_vgpr_workitem_id = system_vgpr_workitem_id,
      .user_sgpr_count = user_sgpr_count,
      .architectural_vgpr_count = next_free_vgpr,
      .accum_offset = accum_offset,
  };
  *out_accepted = true;
  return iree_ok_status();
}
