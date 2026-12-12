// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/source_functions.h"

#include "loom/pass/symbol_references.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/execution_scope.h"
#include "loom/target/math_source.h"
#include "loom/target/pass_environment.h"
#include "loom/transforms/math/legalize.h"

static const loom_pass_info_t kPassInfo = {
    .name = IREE_SVL("materialize-math-functions"),
    .description = IREE_SVL(
        "Publish private math functions in their selected execution scopes."),
    .kind = LOOM_PASS_MODULE,
};

const loom_pass_info_t* loom_materialize_math_functions_pass_info(void) {
  return &kPassInfo;
}

iree_status_t loom_materialize_math_functions_run(loom_pass_t* pass,
                                                  loom_module_t* module) {
  const loom_target_math_policy_registry_t* policies =
      loom_target_math_pass_capability_policy_registry(
          loom_target_math_pass_capability_from_pass(pass));
  if (!policies) {
    return iree_ok_status();
  }
  const loom_symbol_reference_table_t* references;
  IREE_RETURN_IF_ERROR(loom_pass_symbol_references_acquire(
      pass->symbol_references, module, &references));
  if (!pass->symbol_references->site_count) {
    return iree_ok_status();
  }

  loom_target_function_version_snapshot_t versions;
  IREE_RETURN_IF_ERROR(loom_target_function_version_snapshot_build(
      module,
      loom_target_pass_capability_function_versions(
          loom_target_pass_capability_from_pass(pass)),
      pass->arena, &versions));
  loom_symbol_fact_table_t facts;
  loom_symbol_fact_table_initialize(&facts, pass->arena);
  loom_target_execution_scope_table_t workers = {0};
  loom_target_math_source_cache_t functions = {0};
  for (size_t i = 0; i < IREE_ARRAYSIZE(functions.scalars); ++i) {
    functions.scalars[i] = loom_symbol_ref_null();
  }
  loom_ordinal_map_initialize(pass->arena, &functions.vectors);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < pass->symbol_references->site_count && iree_status_is_ok(status);
       ++i) {
    const loom_pass_source_function_site_t site =
        pass->symbol_references->sites[i];
    loom_target_execution_scope_t target;
    status = loom_target_execution_scope_resolve_site(
        &workers, references, &module->symbols.entries[site.symbol],
        site.execution_scope, &versions, &facts, pass->arena, &target);
    if (iree_status_is_ok(status) && target.facts) {
      loom_target_math_source_id_t definition;
      uint16_t projection;
      const loom_target_math_source_function_t* library =
          loom_math_source_function_query(module, site.op,
                                          &target.facts->storage.bundle,
                                          policies, &definition, &projection);
      if (library) {
        status = library->materialize(pass, &rewriter, &functions,
                                      (loom_op_t*)site.op, definition,
                                      library->bytecode, projection);
      }
    }
  }
  if (rewriter.flags & LOOM_REWRITER_FLAG_CHANGED) {
    loom_pass_mark_changed(pass);
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}
