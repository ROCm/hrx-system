// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_EXECUTABLE_H_
#define IREE_HAL_EXECUTABLE_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/queue.h"
#include "iree/hal/resource.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_executable_target_t iree_hal_executable_target_t;
typedef struct iree_hal_buffer_t iree_hal_buffer_t;

//===----------------------------------------------------------------------===//
// Executable loading
//===----------------------------------------------------------------------===//

// Controls native executable loading behavior.
typedef uint32_t iree_hal_executable_load_flags_t;
typedef enum iree_hal_executable_load_flag_bits_e {
  // No optional executable loading behavior is enabled.
  IREE_HAL_EXECUTABLE_LOAD_FLAG_NONE = 0u,
  // Allows expensive load-time optimization intended to improve execution.
  IREE_HAL_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION = 1u << 0,
  // Retains debugging information and enables debugging hooks when supported.
  IREE_HAL_EXECUTABLE_LOAD_FLAG_ENABLE_DEBUGGING = 1u << 1,
  // Disables executable verification for diagnostic and recovery tooling.
  // Production callers should leave verification enabled.
  IREE_HAL_EXECUTABLE_LOAD_FLAG_DISABLE_VERIFICATION = 1u << 2,
} iree_hal_executable_load_flag_bits_t;

// Native executable artifact and load-time specialization parameters.
//
// All referenced storage is borrowed only for the duration of the load call.
// Executable implementations must finish consuming or copy any retained data
// before returning from iree_hal_executable_load.
typedef struct iree_hal_executable_load_params_t {
  // Optional executable loading behavior.
  iree_hal_executable_load_flags_t flags;
  // Bounded native executable artifact bytes.
  iree_const_byte_span_t executable_data;
  // Number of executable-level specialization constants.
  iree_host_size_t constant_count;
  // Executable-level specialization constants in compiler-defined order.
  const uint32_t* constants;
} iree_hal_executable_load_params_t;

// Initializes |out_params| for normal executable loading.
IREE_API_EXPORT void iree_hal_executable_load_params_initialize(
    iree_hal_executable_load_params_t* out_params);

//===----------------------------------------------------------------------===//
// iree_hal_executable_t
//===----------------------------------------------------------------------===//

// Dispatchable function resolved within an executable.
//
// Function values are only meaningful with the executable that returned them.
// They are not stable across executable loads, drivers, process runs, or
// replacement artifacts. Stable cross-artifact identity is the function name.
typedef struct iree_hal_executable_function_t {
  // Executable-local function token.
  uint64_t value;
} iree_hal_executable_function_t;

#define IREE_HAL_EXECUTABLE_FUNCTION_INVALID_VALUE UINT64_MAX

// Returns an invalid executable function value.
static inline iree_hal_executable_function_t
iree_hal_executable_function_invalid(void) {
  return (iree_hal_executable_function_t){
      IREE_HAL_EXECUTABLE_FUNCTION_INVALID_VALUE};
}

// Returns a function value for the given executable-local table index.
static inline iree_hal_executable_function_t
iree_hal_executable_function_from_index(uint32_t index) {
  return (iree_hal_executable_function_t){index};
}

// Returns a function value for a raw executable-local token.
static inline iree_hal_executable_function_t
iree_hal_executable_function_from_value(uint64_t value) {
  return (iree_hal_executable_function_t){value};
}

// Returns true if |function| contains a valid executable-local token.
static inline bool iree_hal_executable_function_is_valid(
    iree_hal_executable_function_t function) {
  return function.value != IREE_HAL_EXECUTABLE_FUNCTION_INVALID_VALUE;
}

// Checks whether |function| is a dense table index into |function_count|.
// This is intended for current executable implementations that use the function
// value as an array index. Implementations with richer token encodings should
// decode the token with their own executable-local rules instead.
static inline bool iree_hal_executable_function_is_index_in_range(
    iree_hal_executable_function_t function, iree_host_size_t function_count) {
  return function.value <= UINT32_MAX && function.value < function_count;
}

// Returns |function| as a dense table index.
// The caller must have checked iree_hal_executable_function_is_index_in_range.
static inline uint32_t iree_hal_executable_function_index(
    iree_hal_executable_function_t function) {
  IREE_ASSERT(function.value <= UINT32_MAX);
  return (uint32_t)function.value;
}

// Executable global resolved within an executable.
//
// Global values are only meaningful with the executable that returned them.
// They are not stable across executable loads, drivers, process runs, or
// replacement artifacts. Stable cross-artifact identity is the global name.
typedef struct iree_hal_executable_global_t {
  // Executable-local global token.
  uint64_t value;
} iree_hal_executable_global_t;

#define IREE_HAL_EXECUTABLE_GLOBAL_INVALID_VALUE UINT64_MAX

// Returns an invalid executable global value.
static inline iree_hal_executable_global_t iree_hal_executable_global_invalid(
    void) {
  return (iree_hal_executable_global_t){
      IREE_HAL_EXECUTABLE_GLOBAL_INVALID_VALUE};
}

// Returns a global value for a raw executable-local token.
static inline iree_hal_executable_global_t
iree_hal_executable_global_from_value(uint64_t value) {
  return (iree_hal_executable_global_t){value};
}

// Returns true if |global| contains a valid executable-local token.
static inline bool iree_hal_executable_global_is_valid(
    iree_hal_executable_global_t global) {
  return global.value != IREE_HAL_EXECUTABLE_GLOBAL_INVALID_VALUE;
}

// Flags defining executable function behavior.
enum iree_hal_executable_function_flag_bits_e {
  IREE_HAL_EXECUTABLE_FUNCTION_FLAG_NONE = 0ull,
  // Contiguous workgroups in workgroup space process data sequentially.
  // Dispatch performance can benefit from scheduling multiple contiguous
  // workgroups on execution units that share caches.
  IREE_HAL_EXECUTABLE_FUNCTION_FLAG_SEQUENTIAL = 1ull << 0,
  // Workgroup size is dynamic at dispatch time.
  // The workgroup size specified on the function info is the minimum size and
  // granularity and any dynamic workgroup size chosen must be a multiple.
  IREE_HAL_EXECUTABLE_FUNCTION_FLAG_WORKGROUP_SIZE_DYNAMIC = 1ull << 1,
  // Every dispatched workgroup must have the selected workgroup size. Dispatch
  // dimensions that would produce a partial final workgroup are invalid.
  IREE_HAL_EXECUTABLE_FUNCTION_FLAG_REQUIRES_UNIFORM_WORKGROUPS = 1ull << 2,
};
typedef uint64_t iree_hal_executable_function_flags_t;

// Flags indicating which executable function resource fields are available.
typedef enum iree_hal_executable_function_resource_flag_bits_e {
  // No function resource fields are available.
  IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_NONE = 0u,
  // Fixed workgroup-local memory use is available.
  IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_WORKGROUP_LOCAL_MEMORY = 1u << 0,
  // Fixed private memory use is available.
  IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_PRIVATE_MEMORY = 1u << 1,
  // Per-invocation register use is available.
  IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_INVOCATION_REGISTERS = 1u << 2,
  // All currently defined function resource fields.
  IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_ALL =
      IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_WORKGROUP_LOCAL_MEMORY |
      IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_PRIVATE_MEMORY |
      IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_INVOCATION_REGISTERS,
} iree_hal_executable_function_resource_flag_bits_t;
typedef uint32_t iree_hal_executable_function_resource_flags_t;

// Immutable resource usage reported for one loaded executable function.
//
// Resource usage describes the exact loaded function image. Fields are valid
// only when their corresponding bit is present in |provided_flags|. A provided
// field may be zero; fields that are not provided are initialized to zero.
typedef struct iree_hal_executable_function_resource_usage_t {
  // Resource fields populated by the executable implementation.
  iree_hal_executable_function_resource_flags_t provided_flags;
  // Fixed workgroup-local memory required per workgroup, in bytes.
  uint32_t fixed_workgroup_local_memory_size;
  // Fixed private memory required per invocation, in bytes.
  uint32_t fixed_private_memory_size;
  // Number of 32-bit register units used per invocation.
  uint32_t invocation_register_count;
} iree_hal_executable_function_resource_usage_t;

// Reflected information about an executable function.
typedef struct iree_hal_executable_function_info_t {
  // Optional C-style name, if the function had one.
  // May not be present if reflection information was stripped.
  iree_string_view_t name;
  // Flags defining the function behavior.
  iree_hal_executable_function_flags_t flags;
  // Size in bytes of the dense HAL constants table.
  uint32_t constant_byte_length;
  // Number of buffer references in the dense HAL binding list.
  uint16_t binding_count;
  // Total number of logical parameters.
  uint16_t parameter_count;
  // Maximum number of invocations accepted in one workgroup.
  // Zero indicates no additional function-specific limit beyond the device
  // launch specification.
  uint32_t maximum_workgroup_invocations;
  // Static or minimum workgroup size of the function.
  // If IREE_HAL_EXECUTABLE_FUNCTION_FLAG_WORKGROUP_SIZE_DYNAMIC is set then
  // any dynamic workgroup size must be a multiple of this value.
  uint32_t workgroup_size[3];
  // Immutable resource usage for the loaded function image.
  iree_hal_executable_function_resource_usage_t resource_usage;
} iree_hal_executable_function_info_t;

// Specifies the type of a parameter.
enum iree_hal_executable_function_parameter_type_e {
  // Parameter is a constant uniform value.
  // Passed to the dispatch in the constants table. The offset indicates the
  // byte offset from the start of the constants table. The size is the total
  // bytes the constant occupies in the constants table without padding.
  IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT = 0,
  // Parameter is a buffer binding.
  // In the dense layout |offset| selects a binding that supplies the buffer
  // and its length. If a native pointer slot is reflected, |size| is the
  // width of that slot.
  IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING = 1,
  // Parameter is a raw buffer pointer.
  // Passed to the dispatch in the constants table and the length is
  // unavailable. The offset indicates the byte offset from the start of the
  // constants table. The size is the width in bytes of the pointer (always the
  // machine pointer width).
  IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BUFFER_PTR = 2,
};
typedef uint8_t iree_hal_executable_function_parameter_type_t;

// Defines parameter handling behavior.
enum iree_hal_executable_function_parameter_flag_bits_e {
  IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NONE = 0,
  // Parameter has a target ABI byte offset distinct from its HAL dispatch
  // table offset or binding ordinal.
  IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET = 1u << 0,
};
typedef uint16_t iree_hal_executable_function_parameter_flags_t;

// Declares properties of a parameter to a function.
typedef struct iree_hal_executable_function_parameter_t {
  // Type of the parameter.
  iree_hal_executable_function_parameter_type_t type;
  // Flags indicating parameter behavior.
  iree_hal_executable_function_parameter_flags_t flags;
  // Size of the parameter in bytes. Does not contain padding and can represent
  // large by-value argument records emitted by user toolchains.
  uint16_t size;
  // HAL dispatch offset in bytes or binding ordinal, depending on type.
  // CONSTANT and BUFFER_PTR parameters use byte offsets in the constants
  // table. BINDING parameters use binding-list ordinals.
  uint16_t offset;
  // Target ABI byte offset when
  // IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET is set.
  // Native entry points may keep padding or pointer slots that are not present
  // in the dense HAL constants table.
  uint16_t native_abi_offset;
  // Parameter name if available, otherwise empty.
  iree_string_view_t name;
} iree_hal_executable_function_parameter_t;

// Declares properties of an executable global variable.
typedef struct iree_hal_executable_global_info_t {
  // Executable-local global name if available, otherwise empty.
  iree_string_view_t name;
  // Total byte length of the global variable storage.
  iree_device_size_t byte_length;
} iree_hal_executable_global_info_t;

// Handle to a loaded executable.
//
// Executables provide one or more functions that can be dispatched via
// iree_hal_command_buffer_dispatch. Some functions may represent the same
// computation but specialized in different ways such that the runtime can
// switch strategies and choose between them per-dispatch.
//
//
// Maps (roughly) to vkShaderModule + VkPipeline[].
typedef struct iree_hal_executable_t iree_hal_executable_t;

// Loads a native executable artifact for |target| on |queue_family|.
//
// |target| must be an exact borrowed row from the family owner's device spec.
// |target| must support every physical device serviced by |queue_family|.
// The returned executable may only be used with command buffers and direct
// dispatches targeting |queue_family|.
//
// The executable data and constants are borrowed only for the duration of the
// call. Implementations must finish consuming or copy any retained data before
// returning. Implementations may parse, verify, link, or optimize the native
// artifact before returning. Applications may load executables throughout
// normal operation while previously loaded executables are executing.
//
// On success, |out_executable| is assigned one owning reference. It is
// unchanged on failure. The family owner must outlive the executable.
IREE_API_EXPORT iree_status_t
iree_hal_executable_load(const iree_hal_queue_family_t* queue_family,
                         const iree_hal_executable_target_t* target,
                         const iree_hal_executable_load_params_t* params,
                         iree_hal_executable_t** out_executable);

// Retains the given |executable| for the caller.
IREE_API_EXPORT void iree_hal_executable_retain(
    iree_hal_executable_t* executable);

// Releases the given |executable| from the caller.
IREE_API_EXPORT void iree_hal_executable_release(
    iree_hal_executable_t* executable);

// Returns the queue family the executable was loaded for.
//
// The returned family is borrowed from the parent device. The parent device
// must outlive the executable. The executable may only be dispatched on queues
// and command buffers belonging to this exact family.
IREE_API_EXPORT const iree_hal_queue_family_t* iree_hal_executable_queue_family(
    const iree_hal_executable_t* executable);

// Returns the total number of dispatchable functions in the |executable|.
IREE_API_EXPORT iree_host_size_t
iree_hal_executable_function_count(iree_hal_executable_t* executable);

// Returns immutable information about the given |function|.
//
// Returned string storage is owned by the executable and remains valid while
// the executable remains live.
//
// |out_info| is unchanged on failure.
IREE_API_EXPORT iree_status_t iree_hal_executable_function_info(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t* out_info);

// Populates the |out_parameters| array with up to |capacity| parameters.
// Callers should allocate the parameter array based on the parameter_count in
// the function info.
IREE_API_EXPORT iree_status_t iree_hal_executable_function_parameters(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_host_size_t capacity,
    iree_hal_executable_function_parameter_t* out_parameters);

// Finds the function with the given |name|.
IREE_API_EXPORT iree_status_t iree_hal_executable_lookup_function_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name,
    iree_hal_executable_function_t* out_function);

// Finds the executable global variable with the given |name|.
//
// The returned global is an executable-local handle. It remains valid while the
// executable remains live and must only be used with the executable that
// returned it. Returns OK with |out_found| false when no such global variable
// exists.
IREE_API_EXPORT iree_status_t iree_hal_executable_try_lookup_global_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name, bool* out_found,
    iree_hal_executable_global_t* out_global);

// Finds the executable global variable with the given |name|.
//
// The returned global follows the same lifetime rules as
// iree_hal_executable_try_lookup_global_by_name. Returns IREE_STATUS_NOT_FOUND
// when no such global variable exists.
IREE_API_EXPORT iree_status_t iree_hal_executable_lookup_global_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name,
    iree_hal_executable_global_t* out_global);

// Returns information about the given |global|.
//
// Returned string storage is owned by the executable and remains valid while
// the executable remains live.
IREE_API_EXPORT iree_status_t iree_hal_executable_global_info(
    iree_hal_executable_t* executable, iree_hal_executable_global_t global,
    iree_hal_executable_global_info_t* out_info);

// Returns a device buffer aliasing |global| storage.
//
// The returned buffer is owned by the executable and is borrowed by the
// caller. Callers must ensure the executable outlives all uses of the returned
// buffer.
IREE_API_EXPORT iree_status_t iree_hal_executable_global_buffer(
    iree_hal_executable_t* executable, iree_hal_executable_global_t global,
    iree_hal_buffer_t** out_buffer);

// Layout of a native indirect dispatch arguments block for one function.
typedef struct iree_hal_executable_indirect_arguments_layout_t {
  // Byte length of the native argument block required by |function|.
  // Zero when the function takes no indirect arguments.
  uint32_t byte_length;
  // Minimum power-of-two byte alignment required for the argument block.
  uint32_t alignment;
} iree_hal_executable_indirect_arguments_layout_t;

// Queries the native indirect-arguments layout required to dispatch |function|
// with IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS or
// IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS.
//
// Returns IREE_STATUS_UNIMPLEMENTED when the executable backend does not
// support host packing of indirect dispatch arguments for |function|.
IREE_API_EXPORT iree_status_t
iree_hal_executable_query_indirect_arguments_layout(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_executable_indirect_arguments_layout_t* out_layout);

// Packs native dispatch arguments for |function| into |out_buffer| for use with
// IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS or
// IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS.
//
// |flags| must specify IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS and must
// not combine indirect-argument, indirect-parameter, or cooperative flags.
// |out_buffer| must cover the byte length reported by
// iree_hal_executable_query_indirect_arguments_layout.
IREE_API_EXPORT iree_status_t iree_hal_executable_pack_indirect_arguments(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_dispatch_flags_t flags, iree_byte_span_t out_buffer);

//===----------------------------------------------------------------------===//
// iree_hal_executable_t implementation details
//===----------------------------------------------------------------------===//

typedef struct iree_hal_executable_vtable_t {
  void(IREE_API_PTR* destroy)(iree_hal_executable_t* executable);

  iree_host_size_t(IREE_API_PTR* function_count)(
      iree_hal_executable_t* executable);

  iree_status_t(IREE_API_PTR* function_info)(
      iree_hal_executable_t* executable,
      iree_hal_executable_function_t function,
      iree_hal_executable_function_info_t* out_info);

  iree_status_t(IREE_API_PTR* function_parameters)(
      iree_hal_executable_t* executable,
      iree_hal_executable_function_t function, iree_host_size_t capacity,
      iree_hal_executable_function_parameter_t* out_parameters);

  iree_status_t(IREE_API_PTR* lookup_function_by_name)(
      iree_hal_executable_t* executable, iree_string_view_t name,
      iree_hal_executable_function_t* out_function);

  iree_status_t(IREE_API_PTR* try_lookup_global_by_name)(
      iree_hal_executable_t* executable, iree_string_view_t name,
      bool* out_found, iree_hal_executable_global_t* out_global);

  iree_status_t(IREE_API_PTR* global_info)(
      iree_hal_executable_t* executable, iree_hal_executable_global_t global,
      iree_hal_executable_global_info_t* out_info);

  iree_status_t(IREE_API_PTR* global_buffer)(
      iree_hal_executable_t* executable, iree_hal_executable_global_t global,
      iree_hal_buffer_t** out_buffer);

  // Optional; NULL when the backend does not support host indirect-argument
  // packing.
  iree_status_t(IREE_API_PTR* query_indirect_arguments_layout)(
      iree_hal_executable_t* executable,
      iree_hal_executable_function_t function,
      iree_hal_executable_indirect_arguments_layout_t* out_layout);

  // Optional; NULL when the backend does not support host indirect-argument
  // packing.
  iree_status_t(IREE_API_PTR* pack_indirect_arguments)(
      iree_hal_executable_t* executable,
      iree_hal_executable_function_t function,
      iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
      iree_hal_dispatch_flags_t flags, iree_byte_span_t out_buffer);
} iree_hal_executable_vtable_t;
IREE_HAL_ASSERT_VTABLE_LAYOUT(iree_hal_executable_vtable_t);

// Common executable state embedded at offset zero in every implementation.
struct iree_hal_executable_t {
  // Base HAL resource state. Must be at offset zero.
  iree_hal_resource_t resource;

  // Queue family the executable was loaded for. Borrowed from the parent
  // device, which must outlive the executable.
  const iree_hal_queue_family_t* queue_family;
};

// Initializes |out_executable| with one owning reference.
IREE_API_EXPORT void iree_hal_executable_initialize(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_executable_vtable_t* vtable,
    iree_hal_executable_t* out_executable);

IREE_API_EXPORT void iree_hal_executable_destroy(
    iree_hal_executable_t* executable);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_EXECUTABLE_H_
