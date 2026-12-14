// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target carrier queries for index and offset source facts.

#ifndef LOOM_OPS_INDEX_CARRIER_H_
#define LOOM_OPS_INDEX_CARRIER_H_

#include <stdbool.h>
#include <stdint.h>

#include "loom/ir/facts.h"
#include "loom/ir/ir.h"
#include "loom/ir/scalar_type.h"

#ifdef __cplusplus
extern "C" {
#endif

// Number of leading operands to consider when joining index carriers in
// arithmetic and selects. A shift count has its own range and never widens
// the shifted value.
uint16_t loom_index_carrier_operand_count(const loom_op_t* op);

// Returns the selected target carrier width for |scalar_type|. Zero indicates
// a targetless fact context and -1 indicates an invalid target carrier.
int32_t loom_index_target_carrier_bitwidth(const loom_fact_context_t* context,
                                           loom_scalar_type_t scalar_type);

// Returns the complete integer domain represented by |scalar_type| in the
// selected target carrier. Fixed-width integers use their declared domain;
// index and offset use their signed and unsigned target-selected carriers.
// Targetless or invalid target carriers use the widest source domain.
loom_value_facts_t loom_index_integer_carrier_domain_facts(
    const loom_fact_context_t* context, loom_scalar_type_t scalar_type);

// Maps mathematical offset facts into the selected unsigned carrier. A
// targetless context uses the widest source carrier; an invalid carrier
// produces the complete representable offset envelope.
loom_value_facts_t loom_index_wrap_offset_facts(
    const loom_fact_context_t* context, loom_value_facts_t mathematical_facts);

// Returns true when |facts| fit the signed target carrier for |scalar_type|.
// Targetless facts retain their mathematical source view.
bool loom_index_value_facts_fit_signed_target_carrier(
    const loom_fact_context_t* context, loom_scalar_type_t scalar_type,
    loom_value_facts_t facts);

// Returns true when |facts| fit the unsigned target carrier for |scalar_type|.
// Targetless facts retain their mathematical source view.
bool loom_index_value_facts_fit_unsigned_target_carrier(
    const loom_fact_context_t* context, loom_scalar_type_t scalar_type,
    loom_value_facts_t facts);

// Selects the signed index carrier required by a computed range. The native
// and maximum widths describe the target's available carriers. Below a native
// 64-bit width, a full unknown range returns zero: it cannot establish a width,
// even when other facts such as divisibility remain known. Single-carrier
// targets also preserve native nonnegative raw bit patterns. Returns -1 for an
// unrepresentable range. This is a numeric proof, not an admission requirement:
// dynamic arithmetic may overflow the target's carriers at runtime.
int32_t loom_index_facts_carrier_bitwidth(loom_value_facts_t facts,
                                          uint32_t native_bitwidth,
                                          uint32_t maximum_bitwidth);

// Returns the carrier width established for one source SSA value. Defined
// index values use a wider proof carrier when their bounded facts extend beyond
// the target-native signed domain and the target advertises that carrier. Raw
// fact summaries retain the target-native carrier. An entry argument seeded by
// the enclosing analysis has a complete incoming domain, including an unbounded
// wide domain. Unseeded arguments receive their native domain from the entry
// owner. Computed envelopes that cannot distinguish a native value from a wide
// value with imprecise facts leave the carrier unresolved; representation
// planning retains that producer information. Offset values always use their
// target-selected carrier. Zero indicates an unresolved carrier or targetless
// context; -1 indicates an invalid or unsupported carrier.
int32_t loom_index_value_fact_carrier_bitwidth(
    const loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t value_id, loom_scalar_type_t scalar_type,
    loom_value_facts_t facts);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_INDEX_CARRIER_H_
