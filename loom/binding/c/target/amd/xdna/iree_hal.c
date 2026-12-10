// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/target/amd/xdna/iree_hal.h"

#include "diagnostic.h"
#include "loom/target/emit/native/xdna/elf_compiler_provider.h"
#include "loomc/iree.h"
#include "result.h"
#include "target.h"

static loomc_status_t loomc_xdna_iree_hal_fail_status(loomc_result_t* result,
                                                      loomc_status_t status) {
  return loomc_result_fail_status_diagnostic_consume(
      result, NULL, LOOMC_DIAGNOSTIC_SEVERITY_ERROR,
      loomc_make_cstring_view("XDNA/IREE_HAL"), status);
}

static loomc_status_t loomc_xdna_iree_hal_fail_cstring(loomc_result_t* result,
                                                       loomc_status_code_t code,
                                                       const char* message) {
  return loomc_xdna_iree_hal_fail_status(result,
                                         loomc_make_status(code, message));
}

static loomc_status_t loomc_xdna_iree_hal_provider_select_target(
    void* user_data, loomc_target_environment_t* target_environment,
    const loomc_iree_hal_target_options_t* options, loomc_allocator_t allocator,
    bool* out_supported, loomc_iree_hal_target_selection_t* out_selection,
    loomc_result_t** out_result) {
  (void)user_data;
  *out_supported = false;
  *out_selection = (loomc_iree_hal_target_selection_t){0};
  *out_result = NULL;
  const loom_target_profile_t* required = NULL;
  iree_string_view_t required_key = iree_string_view_empty();
  if (options->target_profile) {
    required =
        loomc_target_profile_loom_target_profile(options->target_profile);
    required_key = loom_xdna_deployment_key(required);
    if (iree_string_view_is_empty(required_key)) {
      return loomc_ok_status();
    }
    LOOMC_RETURN_IF_ERROR(loomc_target_profile_validate_environment(
        options->target_profile, target_environment));
  }

  // Filter by the compiler constraint before ranking HAL targets. One
  // endpoint can name multiple live partitions with different affinities.
  const iree_hal_device_spec_t* spec = iree_hal_device_spec(options->device);
  const iree_hal_device_executable_spec_t* executables =
      spec ? iree_hal_device_spec_executables(spec) : NULL;
  const iree_hal_executable_target_t* first = NULL;
  const iree_hal_executable_target_t* selected = NULL;
  const loom_target_profile_t* profile = NULL;
  bool ambiguous = false;
  for (iree_host_size_t i = 0; executables && i < executables->target_count;
       ++i) {
    const iree_hal_executable_target_t* candidate = &executables->targets[i];
    if (candidate->kind != IREE_HAL_EXECUTABLE_TARGET_KIND_EXACT ||
        !iree_string_view_equal(candidate->family, IREE_SV("xdna")) ||
        !iree_all_bits_set(candidate->physical_device_affinity,
                           options->physical_device_affinity)) {
      continue;
    }
    if (!first) {
      first = candidate;
    }
    const loom_target_profile_t* match =
        loom_xdna_match_partition(candidate->target_key, required);
    if (!match) {
      continue;
    }
    if (!selected || candidate->priority > selected->priority) {
      selected = candidate;
      profile = match;
      ambiguous = false;
    } else if (candidate->priority == selected->priority) {
      ambiguous = true;
    }
  }
  if (!first && !required) {
    return loomc_ok_status();
  }
  *out_supported = true;

  loomc_result_t* result = NULL;
  LOOMC_RETURN_IF_ERROR(loomc_result_create(
      LOOMC_STATUS_OK, LOOMC_SOURCE_RETENTION_EXACT, allocator, &result));
  loomc_target_profile_t* target_profile = NULL;
  loomc_status_t status = loomc_ok_status();
  if (!first) {
    status = loomc_xdna_iree_hal_fail_cstring(
        result, LOOMC_STATUS_UNAVAILABLE,
        "IREE HAL device has no exact XDNA target for the selected affinity");
  } else if (!selected) {
    if (!required) {
      required_key = IREE_SV("a supported XDNA partition");
    }
    status = loomc_xdna_iree_hal_fail_status(
        result,
        loomc_status_from_iree(iree_make_status(
            IREE_STATUS_UNAVAILABLE,
            "no exact XDNA placement matches %.*s (first device target '%.*s')",
            (int)required_key.size, required_key.data,
            (int)first->target_key.size, first->target_key.data)));
  } else if (ambiguous) {
    status = loomc_xdna_iree_hal_fail_cstring(
        result, LOOMC_STATUS_FAILED_PRECONDITION,
        "multiple XDNA placements match. Select a physical device or an "
        "exact partition");
  } else if (profile == required) {
    loomc_target_profile_retain(options->target_profile);
    target_profile = options->target_profile;
  } else {
    const loomc_string_view_t identifier =
        loomc_string_view_is_empty(options->identifier)
            ? loomc_string_view_from_iree(selected->target_key)
            : options->identifier;
    status = loomc_target_profile_create(target_environment, identifier,
                                         (loom_target_profile_t*)profile, NULL,
                                         allocator, &target_profile);
  }

  if (loomc_status_is_ok(status)) {
    if (loomc_result_succeeded(result)) {
      *out_selection = (loomc_iree_hal_target_selection_t){
          .target_profile = target_profile,
          .executable_target = selected,
      };
      target_profile = NULL;
    }
    *out_result = result;
    result = NULL;
  }
  loomc_target_profile_release(target_profile);
  loomc_result_release(result);
  return status;
}

const loomc_iree_hal_target_provider_t* loomc_xdna_iree_hal_target_provider(
    void) {
  static const loomc_iree_hal_target_provider_t provider = {
      .name = {"amd.xdna.iree_hal", 17},
      .user_data = NULL,
      .select_target = loomc_xdna_iree_hal_provider_select_target,
  };
  return &provider;
}
