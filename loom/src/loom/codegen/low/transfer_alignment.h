// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Evidence shared by vector legalization and source-to-Low memory plans.

#ifndef LOOM_CODEGEN_LOW_TRANSFER_ALIGNMENT_H_
#define LOOM_CODEGEN_LOW_TRANSFER_ALIGNMENT_H_

#include "iree/base/api.h"
#include "loom/ir/types.h"

// Address coordinate at which a stronger guarantee could reach a transfer.
typedef uint8_t loom_low_alignment_source_t;
enum loom_low_alignment_source_e {
  // Displacements from this buffer preserve the required alignment.
  LOOM_LOW_ALIGNMENT_BUFFER,
  // Displacements from this view preserve the required alignment.
  LOOM_LOW_ALIGNMENT_VIEW,
  // An aligned base alone does not prove the indexed address aligned.
  LOOM_LOW_ALIGNMENT_INDEX,
  // A fixed byte residue contradicts the required alignment.
  LOOM_LOW_ALIGNMENT_LAYOUT,
};

// Effective address and transfer width at a vector alignment boundary.
typedef struct loom_low_transfer_alignment_t {
  // Proven byte alignment of the effective address.
  uint16_t proven_bytes;
  // Required byte alignment, or zero when no transfer was limited.
  uint16_t required_bytes;
  // Lane count of the eligible rule or the selected scalar transfer.
  uint32_t lane_count;
  // Module-local SSA identity of the buffer or view.
  loom_value_id_t value_id;
  // Entry argument ordinal when the address is an argument, or UINT16_MAX.
  uint16_t argument_index;
  // Address or displacement that limits the transfer.
  loom_low_alignment_source_t source;
  // Bytes per source lane for a scalar plan, or zero for an eligible rule.
  uint8_t scalar_element_bytes;
} loom_low_transfer_alignment_t;

// Named transfer site retained by a detailed compile report.
typedef struct loom_low_transfer_site_t {
  // Address coordinate and width of the transfer.
  loom_low_transfer_alignment_t alignment;
  // Original address name, when retained.
  iree_string_view_t address_name;
  // Source file of the transfer, when a single file location is available.
  iree_string_view_t filename;
  // One-based source line, or zero when unavailable.
  uint32_t line;
  // One-based source column, or zero when unavailable.
  uint32_t column;
} loom_low_transfer_site_t;

#endif  // LOOM_CODEGEN_LOW_TRANSFER_ALIGNMENT_H_
