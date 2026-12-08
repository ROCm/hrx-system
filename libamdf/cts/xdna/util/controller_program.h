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

// Each finite program is one AIEBU controller page with one job. External
// transfers use caller-provided XDNA_DMA addresses and complete within the
// job. The programs establish their own state in an idle placement.
std::vector<uint8_t> MakeNoOpController();
std::vector<uint8_t> MakeControllerSample(uint32_t id, uint32_t value);

// Runs a compute tile on 16 pairs of words. Addresses in lhs, rhs, output
// order designate word-aligned, 64-byte regions in the 57-bit shim aperture.
std::vector<uint8_t> MakeControllerMultiply(
    std::span<const uint64_t, 3> addresses);

inline constexpr uint32_t kControllerWriteWords = 32;

// A different pattern at each destination identifies the final writer when
// addresses overlap or alias the same physical pages.
inline uint32_t ControllerPayloadWord(uint32_t tag, uint32_t word) {
  return (tag + 1) * 0x01010101u ^ word * 0x9e3779b9u;
}

// Writes a tagged inline payload to an external address.
std::vector<uint8_t> MakeControllerWrite(uint64_t destination, uint32_t tag);

#endif  // AMDF_CTS_XDNA_UTIL_CONTROLLER_PROGRAM_H_
