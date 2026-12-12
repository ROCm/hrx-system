// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HRX_BINDING_COMMON_KERNEL_ARGUMENTS_H_
#define HRX_BINDING_COMMON_KERNEL_ARGUMENTS_H_

#include "common/module.h"
#include "common/stream.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Validates a caller-supplied native kernarg byte image before it is copied or
// dispatched. When complete native offsets are reflected, the known parameter
// extent must be present. The declared span length remains authoritative, and
// reflection-unavailable images remain valid opaque native arguments.
iree_status_t iree_hal_streaming_validate_prepacked_kernel_arguments(
    const iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params);

// Validates a pointer-array launch parameter list without copying it. This is
// used when callers must reject malformed arguments before mutating stream or
// event state.
iree_status_t iree_hal_streaming_validate_raw_argument_list(
    const iree_hal_streaming_symbol_t* symbol, void** parameter_list);

// Unpacks a tightly packed, source-order parameter buffer into the export's
// dense constants and binding layouts. The immutable HRX snapshot owns all
// offsets and widths. Callers provide storage sized from |symbol->export_info|.
// Synchronization: none (data packing utility).
iree_status_t iree_hal_streaming_unpack_parameters(
    iree_hal_streaming_context_t* context,
    const iree_hal_streaming_symbol_t* symbol, const void* parameter_buffer,
    iree_host_size_t binding_count, void* out_constants,
    hrx_buffer_ref_t* out_bindings);

// Packs a pointer-array launch parameter list into one initialized native ABI
// image in source order. Each list element points at the bytes of the matching
// argument value; no host alignment or effective pointer type is required.
// |out_constants_size| receives the reflected minimum native extent.
// Synchronization: none (data packing utility).
iree_status_t iree_hal_streaming_pack_raw_argument_list(
    const iree_hal_streaming_symbol_t* symbol, void** parameter_list,
    void* out_constants, iree_host_size_t* out_constants_size);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // HRX_BINDING_COMMON_KERNEL_ARGUMENTS_H_
