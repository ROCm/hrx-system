// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HRX_BINDING_COMMON_MODULE_H_
#define HRX_BINDING_COMMON_MODULE_H_

#include "common/function_attributes.h"
#include "common/memory.h"
#include "common/registry.h"
#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"
#include "iree_hal_compat.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// Module types
//===----------------------------------------------------------------------===//

// Process-wide backing for a statically registered managed variable. The
// registration and every context-specific module import retain one reference.
typedef struct iree_hal_streaming_managed_storage_t {
  // Reference count shared by the registration and module imports.
  iree_atomic_ref_count_t ref_count;
  // Allocator used for this object and its aligned data allocation.
  iree_allocator_t host_allocator;
  // Host/device-visible variable contents.
  void* data;
} iree_hal_streaming_managed_storage_t;

// Retains/releases shared managed-variable backing. Release accepts NULL.
void iree_hal_streaming_managed_storage_retain(
    iree_hal_streaming_managed_storage_t* storage);
void iree_hal_streaming_managed_storage_release(
    iree_hal_streaming_managed_storage_t* storage);

// Symbol metadata structure.
typedef struct iree_hal_streaming_symbol_t {
  // Parent module borrowed for the lifetime of this symbol.
  iree_hal_streaming_module_t* module;
  // Symbol name borrowed from the executable metadata snapshot.
  iree_string_view_t name;
  // Compatibility-visible kind of symbol.
  iree_hal_streaming_symbol_type_t type;
  // Executable borrowed through |module|.
  hrx_executable_t executable;
  // Export ordinal within |executable| for function symbols.
  uint32_t export_ordinal;

  // Immutable export metadata borrowed from |executable|'s load snapshot.
  const hrx_executable_export_info_t* export_info;
  // Native argument image extent derived once for compatibility launches.
  uint32_t native_argument_byte_length;
  // Cached generic facts and mutable compatibility limits for functions.
  iree_hal_streaming_function_attributes_t function_attributes;
  // Preferred workgroup-local memory carveout percentage, or -1 when unset.
  iree_atomic_int32_t preferred_shared_memory_carveout;

  // Global/data attributes (only valid for GLOBAL/DATA types).
  // Cached streaming wrapper around the executable-owned global buffer.
  iree_hal_streaming_buffer_t* global_buffer;
  // Runtime-owned host/device-visible storage for a managed global pointer
  // slot, or NULL when this global is not managed or has not been resolved.
  iree_hal_streaming_buffer_t* managed_buffer;
  // Shared backing retained while |managed_buffer| imports a static managed
  // registration, or NULL for module-owned managed allocations.
  iree_hal_streaming_managed_storage_t* managed_storage;
  // HIP-visible device pointer for the global storage.
  iree_hal_streaming_deviceptr_t device_address;
  // Byte length of the global storage.
  iree_device_size_t size_bytes;
} iree_hal_streaming_symbol_t;

// One executable staged between loading and canonical module construction.
typedef struct iree_hal_streaming_loaded_executable_t {
  // Owned executable reference transferred to the module on success.
  hrx_executable_t executable;
  // Immutable export count queried once immediately after loading.
  iree_host_size_t export_count;
} iree_hal_streaming_loaded_executable_t;

// Module containing compiled kernels.
typedef struct iree_hal_streaming_module_t {
  // Reference counting.
  iree_atomic_ref_count_t ref_count;

  // Owned trailing table of loaded executables.
  hrx_executable_t* executables;
  // Actual nonzero number of entries in |executables|.
  iree_host_size_t executable_count;

  // Trailing function-symbol table, or NULL when empty.
  iree_hal_streaming_symbol_t* symbols;
  // Number of entries in |symbols|.
  iree_host_size_t symbol_count;

  // Synchronizes lazy executable global resolution and cache access.
  iree_slim_mutex_t global_mutex;
  // Cached executable global symbols keyed by name.
  iree_hal_streaming_symbol_t** globals;
  // Number of cached executable global symbols.
  iree_host_size_t global_count;
  // Capacity of the cached executable global symbols array.
  iree_host_size_t global_capacity;

  // Context that loaded this module.
  iree_hal_streaming_context_t* context;
  // True when this module owns a reference to |context|. Modules cached inside
  // a context borrow it because the cache cannot outlive its containing
  // context.
  bool retains_context;

  // Host allocator.
  iree_allocator_t host_allocator;
} iree_hal_streaming_module_t;

//===----------------------------------------------------------------------===//
// Module management
//===----------------------------------------------------------------------===//

// Constructs the canonical module representation from loaded executables and
// their already-queried export counts. On success the module consumes every
// executable reference and clears the corresponding input field. On failure
// the input rows remain untouched. Synchronization: none.
iree_status_t iree_hal_streaming_module_create_from_loaded_executables(
    iree_hal_streaming_context_t* context, bool retain_context,
    iree_host_size_t executable_count,
    iree_hal_streaming_loaded_executable_t* loaded_executables,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module);

// Loads module from a binary image in memory.
// Synchronization: none (creates new module).
iree_status_t iree_hal_streaming_module_create_from_memory(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_const_byte_span_t image,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module);

// Loads a module owned by a cache embedded in |context|. The returned module
// borrows |context|; the caller must release the module before context
// teardown. Synchronization: none (creates new module).
iree_status_t iree_hal_streaming_module_create_from_memory_borrowing_context(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_const_byte_span_t image,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module);

// Loads module from a file at the given path.
// Synchronization: none (creates new module).
iree_status_t iree_hal_streaming_module_create_from_file(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_string_view_t path,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module);

void iree_hal_streaming_module_retain(iree_hal_streaming_module_t* module);
void iree_hal_streaming_module_release(iree_hal_streaming_module_t* module);

// Synchronization: none (queries symbol metadata).
iree_status_t iree_hal_streaming_module_symbol(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_symbol_type_t expected_type,
    iree_hal_streaming_symbol_t** out_symbol);

// Synchronization: none (queries function metadata).
iree_status_t iree_hal_streaming_module_function(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_symbol_t** out_function);

// Tries to resolve a global symbol by name, lazily querying HRX executable
// globals. Returned storage is owned by |module| and remains valid while it is
// live.
// Synchronization: module (global cache).
iree_status_t iree_hal_streaming_module_try_lookup_global_symbol(
    iree_hal_streaming_module_t* module, const char* name, bool* out_found,
    iree_hal_streaming_symbol_t** out_global);

// Resolves a required global symbol by name, lazily querying HRX executable
// globals. Returned storage is owned by |module| and remains valid while it is
// live.
// Synchronization: module (global cache).
iree_status_t iree_hal_streaming_module_global_symbol(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_symbol_t** out_global);

// Synchronization: module (global cache).
iree_status_t iree_hal_streaming_module_global(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_deviceptr_t* out_device_ptr,
    iree_device_size_t* out_size);

// Resolves a managed global represented by a pointer slot and initializer
// storage in the same executable. The module owns the managed allocation until
// it is destroyed. This also supports executable formats that cannot enumerate
// globals during module load by initializing the pair on first query.
iree_status_t iree_hal_streaming_module_try_initialize_managed_global(
    iree_hal_streaming_module_t* module, const char* pointer_name,
    const char* initializer_name, bool* out_found, void** out_host_pointer,
    iree_device_size_t* out_size);

// Imports process-owned host storage for a statically registered managed
// global and writes its context-specific device address into the executable's
// pointer slot. The module owns the resulting context import.
iree_status_t iree_hal_streaming_module_bind_registered_managed_global(
    iree_hal_streaming_module_t* module, const char* pointer_name,
    iree_hal_streaming_managed_storage_t* managed_storage,
    iree_device_size_t size, iree_hal_streaming_symbol_t** out_symbol);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // HRX_BINDING_COMMON_MODULE_H_
