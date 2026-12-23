// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared target payload types.
//
// This header intentionally contains only target-neutral data shapes. It must
// not include target-family descriptors, generated target records, feature
// catalogs, scheduling tables, or emitter-specific helpers. Those live under
// opt-in target packages so AOT and JIT builds can exclude every target family
// they do not use.

#ifndef LOOM_TARGET_TYPES_H_
#define LOOM_TARGET_TYPES_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_target_profile_t loom_target_profile_t;
typedef struct loom_target_facts_t loom_target_facts_t;
typedef struct loom_target_fact_type_t loom_target_fact_type_t;

typedef uint8_t loom_target_codegen_format_t;
typedef enum loom_target_codegen_format_e {
  LOOM_TARGET_CODEGEN_FORMAT_UNKNOWN = 0,
  LOOM_TARGET_CODEGEN_FORMAT_SPIRV = 2,
  LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE = 4,
  LOOM_TARGET_CODEGEN_FORMAT_WASM = 5,
  LOOM_TARGET_CODEGEN_FORMAT_VM = 6,
} loom_target_codegen_format_e;

typedef uint8_t loom_target_artifact_format_t;
typedef enum loom_target_artifact_format_e {
  LOOM_TARGET_ARTIFACT_FORMAT_UNKNOWN = 0,
  LOOM_TARGET_ARTIFACT_FORMAT_ELF = 1,
  LOOM_TARGET_ARTIFACT_FORMAT_COFF = 2,
  LOOM_TARGET_ARTIFACT_FORMAT_MACHO = 3,
  LOOM_TARGET_ARTIFACT_FORMAT_SPIRV_BINARY = 4,
  LOOM_TARGET_ARTIFACT_FORMAT_WASM_BINARY = 6,
  LOOM_TARGET_ARTIFACT_FORMAT_VM_BINARY = 9,
  LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION = 10,
} loom_target_artifact_format_e;

typedef uint8_t loom_target_abi_kind_t;
typedef enum loom_target_abi_kind_e {
  LOOM_TARGET_ABI_UNKNOWN = 0,
  LOOM_TARGET_ABI_OBJECT_FUNCTION = 1,
  LOOM_TARGET_ABI_HAL_KERNEL = 2,
  LOOM_TARGET_ABI_SHADER_ENTRY_POINT = 4,
  LOOM_TARGET_ABI_WASM_FUNCTION = 5,
  LOOM_TARGET_ABI_COMMAND_PROGRAM = 6,
  LOOM_TARGET_ABI_VM_FUNCTION = 7,
  LOOM_TARGET_ABI_ARRAY_PROGRAM = 8,
} loom_target_abi_kind_e;

typedef uint8_t loom_target_linkage_t;
typedef enum loom_target_linkage_e {
  LOOM_TARGET_LINKAGE_DEFAULT = 0,
  LOOM_TARGET_LINKAGE_DSO_LOCAL = 1,
} loom_target_linkage_e;

// Returns the assembly spelling for |format| used in diagnostics.
static inline iree_string_view_t loom_target_codegen_format_name(
    loom_target_codegen_format_t format) {
  switch (format) {
    case LOOM_TARGET_CODEGEN_FORMAT_SPIRV:
      return IREE_SV("spirv");
    case LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE:
      return IREE_SV("low_native");
    case LOOM_TARGET_CODEGEN_FORMAT_WASM:
      return IREE_SV("wasm");
    case LOOM_TARGET_CODEGEN_FORMAT_VM:
      return IREE_SV("vm");
    case LOOM_TARGET_CODEGEN_FORMAT_UNKNOWN:
      return IREE_SV("unknown");
  }
  return IREE_SV("unknown");
}

// Returns the assembly spelling for |format| used in diagnostics.
static inline iree_string_view_t loom_target_artifact_format_name(
    loom_target_artifact_format_t format) {
  switch (format) {
    case LOOM_TARGET_ARTIFACT_FORMAT_ELF:
      return IREE_SV("elf");
    case LOOM_TARGET_ARTIFACT_FORMAT_COFF:
      return IREE_SV("coff");
    case LOOM_TARGET_ARTIFACT_FORMAT_MACHO:
      return IREE_SV("macho");
    case LOOM_TARGET_ARTIFACT_FORMAT_SPIRV_BINARY:
      return IREE_SV("spirv_binary");
    case LOOM_TARGET_ARTIFACT_FORMAT_WASM_BINARY:
      return IREE_SV("wasm_binary");
    case LOOM_TARGET_ARTIFACT_FORMAT_VM_BINARY:
      return IREE_SV("vm_binary");
    case LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION:
      return IREE_SV("xdna_transaction");
    case LOOM_TARGET_ARTIFACT_FORMAT_UNKNOWN:
      return IREE_SV("unknown");
  }
  return IREE_SV("unknown");
}

// Returns the assembly spelling for |abi_kind| used in diagnostics.
static inline iree_string_view_t loom_target_abi_kind_name(
    loom_target_abi_kind_t abi_kind) {
  switch (abi_kind) {
    case LOOM_TARGET_ABI_OBJECT_FUNCTION:
      return IREE_SV("object_function");
    case LOOM_TARGET_ABI_HAL_KERNEL:
      return IREE_SV("hal_kernel");
    case LOOM_TARGET_ABI_SHADER_ENTRY_POINT:
      return IREE_SV("shader_entry_point");
    case LOOM_TARGET_ABI_WASM_FUNCTION:
      return IREE_SV("wasm_function");
    case LOOM_TARGET_ABI_COMMAND_PROGRAM:
      return IREE_SV("command_program");
    case LOOM_TARGET_ABI_VM_FUNCTION:
      return IREE_SV("vm_function");
    case LOOM_TARGET_ABI_ARRAY_PROGRAM:
      return IREE_SV("array_program");
    case LOOM_TARGET_ABI_UNKNOWN:
      return IREE_SV("unknown");
  }
  return IREE_SV("unknown");
}

// Returns the assembly spelling for |linkage| used in diagnostics.
static inline iree_string_view_t loom_target_linkage_name(
    loom_target_linkage_t linkage) {
  switch (linkage) {
    case LOOM_TARGET_LINKAGE_DSO_LOCAL:
      return IREE_SV("dso_local");
    case LOOM_TARGET_LINKAGE_DEFAULT:
      return IREE_SV("default");
  }
  return IREE_SV("unknown");
}

typedef struct loom_target_memory_space_map_t {
  // Generic/default pointer address space.
  uint32_t generic;
  // Device or process global memory address space.
  uint32_t global;
  // Workgroup/shared memory address space.
  uint32_t workgroup;
  // Constant memory address space.
  uint32_t constant;
  // Per-invocation/private memory address space.
  uint32_t private_memory;
  // Host-visible memory address space, or UINT32_MAX when unavailable.
  uint32_t host;
  // Descriptor/resource identity address space, or UINT32_MAX when unavailable.
  uint32_t descriptor;
} loom_target_memory_space_map_t;

typedef struct loom_target_workgroup_size_t {
  // Workgroup size along the x dimension.
  uint32_t x;
  // Workgroup size along the y dimension.
  uint32_t y;
  // Workgroup size along the z dimension.
  uint32_t z;
} loom_target_workgroup_size_t;

typedef struct loom_target_workgroup_cluster_size_t {
  // Number of workgroups in a cluster along the x dimension.
  uint32_t x;
  // Number of workgroups in a cluster along the y dimension.
  uint32_t y;
  // Number of workgroups in a cluster along the z dimension.
  uint32_t z;
} loom_target_workgroup_cluster_size_t;

typedef struct loom_target_grid_size_t {
  // Maximum dispatched grid size along the x dimension.
  uint32_t x;
  // Maximum dispatched grid size along the y dimension.
  uint32_t y;
  // Maximum dispatched grid size along the z dimension.
  uint32_t z;
} loom_target_grid_size_t;

typedef struct loom_target_workgroup_count_limit_t {
  // Maximum dispatch workgroup count along the x dimension.
  uint32_t x;
  // Maximum dispatch workgroup count along the y dimension.
  uint32_t y;
  // Maximum dispatch workgroup count along the z dimension.
  uint32_t z;
} loom_target_workgroup_count_limit_t;

typedef struct loom_target_dispatch_workgroup_count_t {
  // Dispatch workgroup count along the x dimension.
  uint32_t x;
  // Dispatch workgroup count along the y dimension.
  uint32_t y;
  // Dispatch workgroup count along the z dimension.
  uint32_t z;
} loom_target_dispatch_workgroup_count_t;

// Guarantees about partitioning a workgroup into subgroups, ordered from
// weakest to strongest. Only LINEAR specifies the workitem-to-lane mapping.
typedef uint8_t loom_target_subgroup_partition_t;
typedef enum loom_target_subgroup_partition_e {
  // Subgroups may be partially populated with nonconsecutive active lanes.
  LOOM_TARGET_SUBGROUP_PARTITION_UNSPECIFIED = 0,
  // HAL kernels have full subgroups when workgroup X is divisible by the
  // fixed subgroup width. Other shapes retain an unspecified partition.
  LOOM_TARGET_SUBGROUP_PARTITION_WORKGROUP_X_ALIGNED = 1,
  // Invocations fill successive subgroups with consecutive lane IDs from zero,
  // leaving at most one partial subgroup, for every workgroup shape.
  LOOM_TARGET_SUBGROUP_PARTITION_DENSE = 2,
  // Dense subgroups in flattened workitem order: x + size_x * (y + size_y * z)
  // equals subgroup_id * subgroup_size + lane_id.
  LOOM_TARGET_SUBGROUP_PARTITION_LINEAR = 3,
} loom_target_subgroup_partition_e;

typedef struct loom_target_snapshot_t {
  // Stable snapshot name for diagnostics and tests.
  iree_string_view_t name;
  // Primary emitter family for this snapshot.
  loom_target_codegen_format_t codegen_format;
  // Linkable or loadable artifact format produced for this snapshot.
  loom_target_artifact_format_t artifact_format;
  // Execution guarantee used with launch facts to bound subgroup coordinates.
  loom_target_subgroup_partition_t subgroup_partition;
  // Maximum carrier bit width available to producer-established index values.
  // Zero means |index_bitwidth|. A wider value lets lowering preserve computed
  // coordinates outside the native signed domain, including joins with native
  // coordinates, without changing ordinary native index representation.
  uint8_t maximum_index_bitwidth;
  // Default pointer bit width for target-independent layout decisions.
  uint32_t default_pointer_bitwidth;
  // Physical width of one opaque ref/ptr storage cell. Zero leaves reference
  // storage unrepresented. This is a target ABI property, not a source cast.
  uint32_t reference_storage_bitwidth;
  // Native index bit width chosen for unconstrained inputs and ordinary
  // lowered index values.
  uint32_t index_bitwidth;
  // Offset bit width chosen for lowered byte offsets.
  uint32_t offset_bitwidth;
  // Maximum API/hardware local workgroup size per dimension. Zero dimensions
  // mean the target has not supplied a tighter limit.
  loom_target_workgroup_size_t max_workgroup_size;
  // Maximum flat local workgroup size. Zero means the target has not supplied a
  // tighter total-workitem limit across the workgroup dimensions.
  uint32_t max_flat_workgroup_size;
  // Maximum bytes a single function may reserve in workgroup storage. Zero
  // means the target has not supplied a tighter function-local storage limit.
  uint64_t max_workgroup_storage_bytes;
  // Fixed subgroup size in invocations. Zero means the target has not supplied
  // a target-wide fixed subgroup size.
  uint32_t subgroup_size;
  // Available execution units in the deployment scope (for example CU, SM,
  // or CPU worker). Zero means unknown. This is capacity, not kernel residency
  // or a guarantee of equivalent throughput between targets.
  uint32_t execution_unit_count;
  // Maximum API/hardware dispatched grid size per dimension, in workitems.
  // Zero dimensions mean the target has not supplied a tighter limit.
  loom_target_grid_size_t max_grid_size;
  // Maximum flat dispatched grid size, in workitems. Zero means the target has
  // not supplied a tighter total-workitem limit across the grid dimensions.
  uint64_t max_flat_grid_size;
  // Maximum API/hardware dispatch workgroup count per dimension. Zero
  // dimensions mean the target has not supplied a tighter limit.
  loom_target_workgroup_count_limit_t max_workgroup_count;
  // Address space assignments used by target-specific ABI lowering.
  loom_target_memory_space_map_t memory_spaces;
} loom_target_snapshot_t;

// Returns the maximum carrier width available for computed index values.
static inline uint32_t loom_target_snapshot_maximum_index_bitwidth(
    const loom_target_snapshot_t* snapshot) {
  return snapshot->maximum_index_bitwidth != 0
             ? snapshot->maximum_index_bitwidth
             : snapshot->index_bitwidth;
}

typedef struct loom_target_hal_kernel_abi_t {
  // Function-selected fixed workgroup size for a kernel entry point. A zero
  // dimension means the function has not selected a fixed size yet.
  loom_target_workgroup_size_t required_workgroup_size;
  // Optimization lower flat workgroup size advertised to the backend.
  uint32_t flat_workgroup_size_min;
  // Optimization upper flat workgroup size advertised to the backend.
  uint32_t flat_workgroup_size_max;
} loom_target_hal_kernel_abi_t;

typedef struct loom_target_export_plan_t {
  // Stable export plan name for diagnostics and tests.
  iree_string_view_t name;
  // Output symbol exposed by this export, or empty to preserve the source name.
  iree_string_view_t export_symbol;
  // Platform calling convention for ordinary native functions. A target's
  // default is inherited by its functions and may be overridden through the
  // function ABI contract. Empty means this ABI has no platform-convention
  // dimension; convention attributes are then rejected at the contract
  // boundary.
  iree_string_view_t calling_convention;
  // Callable/package ABI used for this export.
  loom_target_abi_kind_t abi_kind;
  // ABI-required linkage for exported object functions or entry points.
  loom_target_linkage_t linkage;
  // Whether a VM function may suspend before completing its call.
  bool may_yield;
  // HAL kernel ABI facts when abi_kind is LOOM_TARGET_ABI_HAL_KERNEL.
  loom_target_hal_kernel_abi_t hal_kernel;
} loom_target_export_plan_t;

typedef struct loom_target_contract_set_t {
  // Stable descriptor-set identity used for matching, lookup, and policy
  // selection. Zero means this config cannot bind a Low contract.
  uint64_t stable_id;
  // Human-readable spelling retained for diagnostics and exact target-op
  // materialization. Internal target dispatch does not use this string.
  iree_string_view_t spelling;
} loom_target_contract_set_t;

typedef struct loom_target_config_t {
  // Stable config name for diagnostics and tests.
  iree_string_view_t name;
  // Exact schedule-model catalog identity selected for concrete Low
  // compilation. Target-family facts establish or rebind this before Low
  // binding; Low never substitutes a model. NONE is valid only for configs
  // that cannot bind Low.
  uint64_t schedule_model_stable_id;
  // Exact target-contract descriptor set selected for compilation.
  loom_target_contract_set_t contract_set;
  // Provider-defined target-contract feature bitset, or zero for default
  // policy.
  uint64_t contract_feature_bits;
} loom_target_config_t;

typedef struct loom_target_bundle_t {
  // Stable bundle name for diagnostics and tests.
  iree_string_view_t name;
  // Frozen codegen target snapshot selected for this bundle.
  const loom_target_snapshot_t* snapshot;
  // Export and ABI plan selected for this bundle.
  const loom_target_export_plan_t* export_plan;
  // Legalization and target-contract config selected for this bundle.
  const loom_target_config_t* config;
} loom_target_bundle_t;

typedef uint8_t loom_target_binding_source_t;
enum {
  // No target binding source is known.
  LOOM_TARGET_BINDING_SOURCE_UNKNOWN = 0,
  // The source function authored its target record explicitly.
  LOOM_TARGET_BINDING_SOURCE_AUTHORED = 1,
  // The source function was bound by an invocation specialization request.
  LOOM_TARGET_BINDING_SOURCE_SPECIALIZATION = 2,
};

// Returns the stable report spelling for |source|.
static inline iree_string_view_t loom_target_binding_source_name(
    loom_target_binding_source_t source) {
  switch (source) {
    case LOOM_TARGET_BINDING_SOURCE_AUTHORED:
      return IREE_SV("authored");
    case LOOM_TARGET_BINDING_SOURCE_SPECIALIZATION:
      return IREE_SV("specialization");
    case LOOM_TARGET_BINDING_SOURCE_UNKNOWN:
    default:
      return IREE_SV("unknown");
  }
}

typedef struct loom_target_bundle_table_t {
  // Selector-indexed target row pointers. Entry zero is normally NULL because
  // generated enums reserve zero for absent/unknown cases.
  const loom_target_bundle_t* const* values;
  // Number of entries in |values|.
  uint8_t count;
} loom_target_bundle_table_t;

// Resolves |selector| to a populated bundle row, or returns NULL when the
// selector is outside the table or names an unavailable row.
static inline const loom_target_bundle_t* loom_target_bundle_table_lookup(
    const loom_target_bundle_table_t* table, uint32_t selector) {
  return selector < table->count ? table->values[selector] : NULL;
}

typedef struct loom_target_bundle_storage_t {
  // Materialized target snapshot owned by this storage object.
  loom_target_snapshot_t snapshot;
  // Materialized function ABI/export contract owned by this storage object.
  loom_target_export_plan_t export_plan;
  // Materialized target configuration owned by this storage object.
  loom_target_config_t config;
  // Bundle view pointing at snapshot, export_plan, and config above.
  loom_target_bundle_t bundle;
} loom_target_bundle_storage_t;

// Rebinds |storage->bundle| to the payloads embedded in |storage|. Call this
// after copying a storage object by value; the embedded bundle is a view and
// its pointers must refer to the same enclosing storage object.
static inline void loom_target_bundle_storage_rebind(
    loom_target_bundle_storage_t* storage) {
  storage->bundle.snapshot = &storage->snapshot;
  storage->bundle.export_plan = &storage->export_plan;
  storage->bundle.config = &storage->config;
}

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TARGET_TYPES_H_
