// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_CTS_XDNA_UTIL_CONTROLLER_PROGRAM_H_
#define AMDF_CTS_XDNA_UTIL_CONTROLLER_PROGRAM_H_

#include <cstdint>
#include <span>
#include <vector>

// Each finite program is one AIEBU controller page with one job. Every DMA
// uses the XDNA_DMA address provided by the caller and completes within
// that job. These programs require no prior core or array state.
std::vector<uint8_t> MakeNoOpController();
std::vector<uint8_t> MakeControllerSample(uint32_t id, uint32_t value);

inline constexpr uint32_t kControllerWriteWords = 32;

// A different pattern at each destination identifies the final writer when
// addresses overlap or alias the same physical pages.
inline uint32_t ControllerPayloadWord(uint32_t tag, uint32_t word) {
  return (tag + 1) * 0x01010101u ^ word * 0x9e3779b9u;
}

// Writes one inline payload at each of up to three addresses, in order.
std::vector<uint8_t> MakeControllerWrites(
    std::span<const uint64_t> destinations, uint32_t first_tag);

#endif  // AMDF_CTS_XDNA_UTIL_CONTROLLER_PROGRAM_H_
