// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_SCF_UNROLL_H_
#define LOOM_OPS_SCF_UNROLL_H_

#include "loom/ir/module.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scf/ops.h"

// A schedule always accompanies bare unroll or an SSA factor.
static inline bool loom_scf_for_has_unroll(const loom_op_t* op) {
  return loom_scf_for_has_unroll_policy(op) ||
         loom_scf_for_unroll_factor_is_present(op);
}

// A literal zero is the resolved policy carried to structured targets. Other
// SSA factors may still require specialization before expansion.
static inline bool loom_scf_for_unroll_disabled(const loom_module_t* module,
                                                const loom_op_t* op) {
  const loom_value_id_t factor = loom_scf_for_unroll_factor(op);
  if (factor == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, factor);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  return def && loom_index_constant_isa(def) &&
         loom_attr_as_i64(loom_index_constant_value(def)) == 0;
}

#endif  // LOOM_OPS_SCF_UNROLL_H_
