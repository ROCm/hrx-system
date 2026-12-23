// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/ops/target.h"

#include "loom/error/parameter.h"
#include "loom/ir/module.h"
#include "loom/ops/target/ops.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/ops/ops.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/arch/amd/xdna/aie2/records/target_records.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

static void loom_aie2_target_facts_project(
    const loom_target_record_view_t* record, loom_target_facts_t* base_facts) {
  loom_aie2_target_facts_t* facts = (loom_aie2_target_facts_t*)base_facts;
  const loom_attribute_t profile_attr =
      loom_aie2_target_device_profile_from_record(record);
  if (!loom_attr_is_absent(profile_attr)) {
    facts->deployment = loom_aie2_deployment(
        loom_target_record_view_string(record, profile_attr));
  }
}

const loom_target_fact_projector_t loom_aie2_target_fact_projector = {
    .project = loom_aie2_target_facts_project,
};

iree_status_t loom_aie2_target_materialize_definition(
    loom_builder_t* builder, const loom_resolved_target_t* resolved_target,
    loom_symbol_ref_t symbol, loom_location_id_t location) {
  const loom_aie2_target_facts_t* facts =
      (const loom_aie2_target_facts_t*)resolved_target->facts;
  loom_aie2_target_build_flags_t flags = 0;
  loom_string_id_t key = LOOM_STRING_ID_INVALID;
  if (facts->deployment) {
    flags |= LOOM_AIE2_TARGET_BUILD_FLAG_HAS_DEVICE_PROFILE;
    IREE_RETURN_IF_ERROR(
        loom_builder_intern_string(builder, facts->deployment->key, &key));
  }
  loom_op_t* target = NULL;
  return loom_aie2_target_build(builder, flags,
                                (loom_aie2_target_kind_t)facts->base.selector,
                                symbol, key, location, &target);
}

iree_status_t loom_aie2_target_record_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  IREE_RETURN_IF_ERROR(loom_target_record_verify(module, op, emitter));
  if (!loom_aie2_target_has_device_profile(op)) {
    return iree_ok_status();
  }
  const iree_string_view_t key = loom_string_table_get(
      &module->strings, loom_aie2_target_device_profile(op));
  if (loom_aie2_deployment(key)) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_with_field_ref(
          loom_param_string(key),
          loom_aie2_target_device_profile_diagnostic_ref()),
  };
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_062,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(emitter, &emission);
}
