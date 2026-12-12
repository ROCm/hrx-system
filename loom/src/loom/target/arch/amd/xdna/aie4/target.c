// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/target.h"

#include "loom/error/parameter.h"
#include "loom/ir/module.h"
#include "loom/ops/target/facts.h"
#include "loom/ops/target/ops.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/ops.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/aie4/provider.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

iree_status_t loom_aie4_register_context(loom_context_t* context) {
  iree_host_size_t count = 0;
  const loom_op_vtable_t* const* vtables = loom_aie4_dialect_vtables(&count);
  IREE_RETURN_IF_ERROR(loom_context_register_dialect(context, LOOM_DIALECT_AIE4,
                                                     vtables, (uint16_t)count));
  const loom_op_semantics_t* semantics = loom_aie4_dialect_op_semantics(&count);
  return loom_context_register_dialect_semantics(context, LOOM_DIALECT_AIE4,
                                                 semantics, (uint16_t)count);
}

iree_status_t loom_aie4_target_record_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  IREE_RETURN_IF_ERROR(loom_target_record_verify(module, op, emitter));
  if (!loom_aie4_target_has_device_profile(op)) {
    return iree_ok_status();
  }
  const iree_string_view_t key = loom_string_table_get(
      &module->strings, loom_aie4_target_device_profile(op));
  if (loom_aie4_deployment(key)) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_with_field_ref(
          loom_param_string(key),
          loom_aie4_target_device_profile_diagnostic_ref()),
  };
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_062,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(emitter, &emission);
}

static void loom_aie4_target_facts_project(
    const loom_target_record_view_t* record, loom_target_facts_t* base) {
  const loom_attribute_t attribute =
      loom_aie4_target_device_profile_from_record(record);
  if (!loom_attr_is_absent(attribute)) {
    ((loom_aie4_target_facts_t*)base)->deployment =
        loom_aie4_deployment(loom_target_record_view_string(record, attribute));
  }
}

const loom_target_fact_projector_t loom_aie4_target_fact_projector = {
    .project = loom_aie4_target_facts_project,
};

iree_status_t loom_aie4_materialize_definition(
    loom_builder_t* builder, const loom_resolved_target_t* resolved_target,
    loom_symbol_ref_t symbol, loom_location_id_t location) {
  const loom_aie4_target_facts_t* facts =
      (const loom_aie4_target_facts_t*)resolved_target->facts;
  loom_aie4_target_build_flags_t flags = 0;
  loom_string_id_t key = LOOM_STRING_ID_INVALID;
  if (facts->deployment) {
    flags |= LOOM_AIE4_TARGET_BUILD_FLAG_HAS_DEVICE_PROFILE;
    IREE_RETURN_IF_ERROR(
        loom_builder_intern_string(builder, facts->deployment->key, &key));
  }
  loom_op_t* target = NULL;
  return loom_aie4_target_build(builder, flags,
                                (loom_aie4_target_kind_t)facts->base.selector,
                                symbol, key, location, &target);
}

void loom_aie4_initialize_descriptors(
    loom_target_low_descriptor_registry_t* out_registry) {
  static const loom_low_descriptor_set_provider_t kSets[] = {
      loom_aie4_core_descriptor_set, loom_aie4_array_descriptor_set};
  loom_target_low_descriptor_registry_initialize_from_tables(
      kSets, IREE_ARRAYSIZE(kSets), out_registry);
}

const loom_target_provider_t loom_aie4_ir_target_provider = {
    .register_context = loom_aie4_register_context,
    .initialize_low_descriptor_registry = loom_aie4_initialize_descriptors,
    .target_fact_type = &loom_aie4_target_fact_type,
};
