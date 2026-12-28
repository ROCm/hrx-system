// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Neutral AIE2P partial device image loaded before PDI-managed programs.

#ifndef IREE_HAL_DRIVER_AMD_XDNA_IMAGE_AIE2P_EMPTY_PDI_H_
#define IREE_HAL_DRIVER_AMD_XDNA_IMAGE_AIE2P_EMPTY_PDI_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Returns the immutable 368-byte unsigned partial PDI whose single CDO
// partition holds three no-op commands. Loading it changes no array state; its
// distinct firmware address only forces the following application PDI to load.
// The bytes have static storage duration.
iree_const_byte_span_t iree_hal_amd_xdna_aie2p_empty_pdi(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_XDNA_IMAGE_AIE2P_EMPTY_PDI_H_
