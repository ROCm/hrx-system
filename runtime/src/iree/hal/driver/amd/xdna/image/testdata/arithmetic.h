// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TESTDATA_ARITHMETIC_H_
#define IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TESTDATA_ARITHMETIC_H_

#include <algorithm>
#include <span>
#include <vector>

#include "iree/hal/api.h"
#include "iree/hal/driver/amd/xdna/image/testdata/add_i32.h"
#include "iree/hal/driver/amd/xdna/image/testdata/mul_i32.h"

namespace iree::hal::amd::xdna::testing {

struct Program {
  // Entry point shared by all images.
  iree_string_view_t name;
  // Complete images with distinct execution requirements.
  std::span<const iree_file_toc_t> images;
};

inline Program MultiplyI32() {
  return {IREE_SV("mul_i32"),
          {iree_hal_amd_xdna_test_mul_i32_create(),
           iree_hal_amd_xdna_test_mul_i32_size()}};
}

inline Program AddI32() {
  return {IREE_SV("add_i32"),
          {iree_hal_amd_xdna_test_add_i32_create(),
           iree_hal_amd_xdna_test_add_i32_size()}};
}

// Ask the live queue family to admit an intact image. Poison each borrowed
// source as soon as loading returns to exercise the HAL ownership boundary.
inline iree_status_t LoadProgram(const iree_hal_queue_family_t* family,
                                 const iree_hal_executable_target_t* target,
                                 Program program,
                                 iree_hal_executable_t** out_executable,
                                 iree_hal_executable_function_t* out_function) {
  *out_executable = nullptr;
  iree_status_t status = iree_ok_status();
  for (const auto& file : program.images) {
    iree_status_free(status);
    std::vector<uint8_t> bytes(file.data, file.data + file.size);
    iree_hal_executable_load_params_t params;
    iree_hal_executable_load_params_initialize(&params);
    params.executable_data =
        iree_make_const_byte_span(bytes.data(), bytes.size());
    status = iree_hal_executable_load(family, target, &params, out_executable);
    std::fill(bytes.begin(), bytes.end(), 0xCC);
    if (!iree_status_is_failed_precondition(status)) {
      break;
    }
  }
  IREE_RETURN_IF_ERROR(status);
  return iree_hal_executable_lookup_function_by_name(
      *out_executable, program.name, out_function);
}

}  // namespace iree::hal::amd::xdna::testing

#endif  // IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TESTDATA_ARITHMETIC_H_
