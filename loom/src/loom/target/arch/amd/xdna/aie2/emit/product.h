// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native AIE2 core program assembly and transaction-product serialization.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_PRODUCT_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_PRODUCT_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/target/arch/amd/xdna/aie2/array/plan.h"
#include "loom/target/arch/amd/xdna/aie2/emit/leaf_compile.h"

#ifdef __cplusplus
extern "C" {
#endif

// Structured rejection returned by core-program assembly or product emission.
typedef enum loom_aie2_product_issue_kind_e {
  LOOM_AIE2_PRODUCT_ISSUE_NONE = 0,
  // The plan does not target the AIE2/Phoenix array family.
  LOOM_AIE2_PRODUCT_ISSUE_FAMILY = 1,
  // Requested required partition columns are outside the family.
  LOOM_AIE2_PRODUCT_ISSUE_COLUMN_COUNT = 2,
  // Requested transaction-header column byte is not 4 or 5.
  LOOM_AIE2_PRODUCT_ISSUE_HEADER_COLUMN_COUNT = 3,
  // Requested maximum invocation chain size is outside 1..32.
  LOOM_AIE2_PRODUCT_ISSUE_CHAIN_LIMIT = 4,
  // Entry export name is empty or exceeds the image ABI limit.
  LOOM_AIE2_PRODUCT_ISSUE_ENTRY_NAME = 5,
  // A binding row has fields the transaction product cannot represent.
  LOOM_AIE2_PRODUCT_ISSUE_BINDING = 6,
  // A planned program entry has no assembled native image.
  LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_UNRESOLVED = 7,
  // A planned program entry is not a defined AIE2 core Low function.
  LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY = 8,
  // Leaf compilation rejected a planned core program.
  LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_COMPILE = 9,
  // A direct call fixup is unresolved, cyclic, or cannot be patched.
  LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP = 10,
  // Native code does not fit the destination core program memory.
  LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CODE = 11,
  // A planned register update conflicts with an earlier update at the same
  // address.
  LOOM_AIE2_PRODUCT_ISSUE_REGISTER_CONFLICT = 12,
  // A planned DMA descriptor or route cannot be encoded as a transaction.
  LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION = 13,
  // A transaction product table exceeds the 16-bit ABI record limit.
  LOOM_AIE2_PRODUCT_ISSUE_TABLE_COUNT = 14,
  // Transaction image sizing or serialization rejected the description.
  LOOM_AIE2_PRODUCT_ISSUE_SERIALIZE = 15,
} loom_aie2_product_issue_kind_t;

// Structured rejection details. |ordinal| names the relevant plan program,
// binding, or route row, or UINT32_MAX when not applicable.
typedef struct loom_aie2_product_issue_t {
  loom_aie2_product_issue_kind_t kind;
  uint32_t ordinal;
  uint64_t actual;
  uint64_t minimum;
  uint64_t maximum;
} loom_aie2_product_issue_t;

// One assembled resident core program image.
typedef struct loom_aie2_program_image_t {
  // Core Low entry symbol from the array plan.
  loom_symbol_ref_t entry;
  // Diagnostic/resident program name.
  iree_string_view_t name;
  // Arena-owned encoded core program bytes (unaligned length in |code_length|).
  const uint8_t* code;
  // Exact encoded program byte length without block padding.
  uint32_t code_length;
  // Aligned frame acquired on entry and released on return.
  uint64_t stack_frame_byte_length;
  // Complete stack-storage footprint owned by the entry program.
  uint64_t stack_storage_byte_length;
  // Minimum placement alignment of owned stack storage.
  uint64_t stack_storage_minimum_alignment;
  // Physical issue cycles emitted by the core compiler.
  uint64_t issue_cycle_count;
} loom_aie2_program_image_t;

// Unique assembled program images referenced by an AIE2 array plan.
typedef struct loom_aie2_program_set_t {
  const loom_aie2_program_image_t* programs;
  uint32_t program_count;
} loom_aie2_program_set_t;

// Compiles every unique core program entry referenced by |plan|.
//
// |options| supplies shared leaf compilation facts such as call contracts,
// allocation locations, and diagnostics; NULL uses the standalone core profile
// defaults. is_entry/is_helper are set for resident entry compilation. The
// result and its code contents live in |arena|.
//
// Semantic rejection returns OK with |out_assembled| false and |out_issue|
// populated. Infrastructure failures return a status.
iree_status_t loom_aie2_program_assemble(
    loom_module_t* module, const loom_aie2_array_plan_t* plan,
    const loom_aie2_leaf_compile_options_t* options,
    iree_arena_allocator_t* arena, bool* out_assembled,
    loom_aie2_program_set_t* out_programs,
    loom_aie2_product_issue_t* out_issue);

// Transaction product emission options.
typedef struct loom_aie2_transaction_product_options_t {
  // Export name stored in the product entry table. Required nonempty.
  iree_string_view_t entry_name;
  // Required partition width in usable columns (1..4); zero uses the full
  // planned array family width.
  uint16_t column_count;
  // Canonical transaction-header column byte, 4 or 5; zero emits the verified
  // raw-metadata value 5.
  uint8_t header_column_count;
  // Maximum commands per invocation chain (1..32); zero uses the driver limit.
  uint32_t max_chain_commands;
} loom_aie2_transaction_product_options_t;

// One independently dispatched entry in a multi-entry transaction product.
typedef struct loom_aie2_transaction_product_entry_t {
  // Planned array program whose commands implement this entry.
  const loom_aie2_array_plan_t* plan;
  // Assembled core programs referenced by |plan|.
  const loom_aie2_program_set_t* programs;
  // Export name stored in this entry's transaction entry row.
  iree_string_view_t entry_name;
} loom_aie2_transaction_product_entry_t;

// Serialized AIE2 transaction product and exact layout metrics.
typedef struct loom_aie2_transaction_product_t {
  // Arena-owned complete serialized transaction image bytes.
  iree_byte_span_t image;
  uint32_t command_count;
  uint32_t invocation_count;
  uint32_t binding_count;
  uint32_t relocation_count;
} loom_aie2_transaction_product_t;

// Serializes one planned array program and its assembled core programs into
// the AIE2 transaction product (transaction format 0.1, device generation 3).
//
// Groups become ordered transaction commands; commands are partitioned into
// invocations with at most max_chain_commands commands each. Semantic rejection
// returns OK with |out_emitted| false and |out_issue| populated. Infrastructure
// failures return a status.
iree_status_t loom_aie2_transaction_product_emit(
    const loom_aie2_array_plan_t* plan, const loom_aie2_program_set_t* programs,
    const loom_aie2_transaction_product_options_t* options,
    iree_arena_allocator_t* arena, bool* out_emitted,
    loom_aie2_transaction_product_t* out_product,
    loom_aie2_product_issue_t* out_issue);

// Serializes multiple independently dispatched planned array programs into
// one AIE2 transaction product. Each entry keeps its own binding, relocation,
// command, and invocation ranges while sharing the command allocation.
iree_status_t loom_aie2_transaction_product_emit_entries(
    const loom_aie2_transaction_product_entry_t* entries, uint32_t entry_count,
    const loom_aie2_transaction_product_options_t* options,
    iree_arena_allocator_t* arena, bool* out_emitted,
    loom_aie2_transaction_product_t* out_product,
    loom_aie2_product_issue_t* out_issue);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_PRODUCT_H_
