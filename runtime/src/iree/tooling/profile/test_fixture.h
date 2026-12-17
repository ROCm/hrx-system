// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOOLING_PROFILE_TEST_FIXTURE_H_
#define IREE_TOOLING_PROFILE_TEST_FIXTURE_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Writes a deterministic .ireeprof bundle using the HAL file sink. The byte
// length of |session_name| determines where subsequent records begin.
iree_status_t iree_profile_write_test_fixture(iree_string_view_t path,
                                              iree_string_view_t session_name,
                                              bool include_dispatch_events,
                                              bool unaligned_device_clock,
                                              bool duplicate_local_ids);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_TOOLING_PROFILE_TEST_FIXTURE_H_
