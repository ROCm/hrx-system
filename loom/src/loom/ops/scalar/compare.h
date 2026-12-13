// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared proof helpers for scalar.cmpi and scalar.cmpf.
//
// These helpers centralize comparison facts used by fact inference and
// structural canonicalization. Integer facts use signed intervals. Unsigned
// proofs preserve ordering on each side of zero and use the full unsigned
// envelope when a signed interval crosses zero.

#ifndef LOOM_OPS_SCALAR_COMPARE_H_
#define LOOM_OPS_SCALAR_COMPARE_H_

#include <stdbool.h>
#include <stdint.h>

#include "loom/ir/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Proves the result of comparing one integer SSA value to itself.
bool loom_scalar_cmpi_same_value_result(uint8_t predicate, bool* out_result);

// Returns the equivalent integer predicate after swapping lhs and rhs.
uint8_t loom_scalar_cmpi_swapped_predicate(uint8_t predicate);

// Maps an integer predicate to the ordering used by range facts. Logical i1
// facts use zero/one, so their signed ordering is the reverse of their stored
// range ordering. Other integer facts already use signed values.
uint8_t loom_scalar_cmpi_range_predicate(loom_scalar_type_t type,
                                         uint8_t predicate);

// Expresses an i1 comparison as EQ, NE, ULT, or ULE on zero/one bits.
// Exchanges the operands for descending relations in that domain.
uint8_t loom_scalar_cmpi_normalize_boolean(uint8_t predicate,
                                           loom_value_id_t* lhs,
                                           loom_value_id_t* rhs);

// Proves an integer comparison result from the operand fact summaries.
bool loom_scalar_cmpi_result_from_facts(loom_scalar_type_t type,
                                        uint8_t predicate,
                                        const loom_value_facts_t* lhs_facts,
                                        const loom_value_facts_t* rhs_facts,
                                        bool* out_result);

// Proves a constant float comparison from operand identity and fastmath flags.
// NaN-sensitive identities and ord/uno require the comparison's nnan promise.
bool loom_scalar_cmpf_constant_result(uint8_t predicate, loom_value_id_t lhs,
                                      loom_value_id_t rhs, uint8_t fastmath,
                                      bool* out_result);

// Proves a floating-point predicate when every possible ordering of the
// operands has the same result. Includes unordered operands and native
// flushing of subnormals.
bool loom_scalar_cmpf_result_from_facts(loom_scalar_type_t type,
                                        uint8_t predicate,
                                        const loom_value_facts_t* lhs,
                                        const loom_value_facts_t* rhs,
                                        bool* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_SCALAR_COMPARE_H_
