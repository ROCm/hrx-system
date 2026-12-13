// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LIBHRX_SRC_BINDING_HIP_DEVICE_PROPERTIES_H_
#define LIBHRX_SRC_BINDING_HIP_DEVICE_PROPERTIES_H_

#include <stdbool.h>

#include "iree/hal/device_spec.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Parses the numeric architecture from a gfx target identifier. Feature
// suffixes beginning with ':' are accepted. Returns false without modifying
// |out_architecture| when the identifier is malformed or out of range.
bool iree_hip_parse_gcn_arch_name(const char* name, int* out_architecture);

// Writes a physical device's UUID in HIP's 16-byte representation. AMD stores
// its 64-bit identifier in the first eight HAL bytes, most significant first.
// HIP uses the 16 lowercase ASCII hex digits. Other providers retain their
// opaque UUID bytes. An absent UUID is represented by 16 binary zeros.
void iree_hip_format_device_uuid(
    iree_string_view_t driver_id,
    const iree_hal_physical_device_identity_t* identity, uint8_t out_bytes[16]);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LIBHRX_SRC_BINDING_HIP_DEVICE_PROPERTIES_H_
