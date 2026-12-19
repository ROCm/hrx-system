// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/cli/sanitizer_flags.h"

#include "iree/base/tooling/flags.h"
#include "loom/tooling/cli/loomc_options.h"

IREE_FLAG(string, sanitizer, "none",
          "Kernel checks to insert in the default target pipeline. Use "
          "'none', 'all', or a '|' separated set of access (asan), value, "
          "operation, and race (tsan). 'ubsan' selects value and operation.");
IREE_FLAG_NAMED(string, sanitizer_reporting, "sanitizer-reporting", "default",
                "Failure behavior for authored and inserted kernel checks. "
                "Use 'default', 'trap', or 'report-only'.");

iree_status_t loom_tooling_cli_sanitizer_options_from_flags(
    loom_sanitizer_options_t* out_options) {
  IREE_RETURN_IF_ERROR(loom_sanitizer_options_parse_checks(
      iree_make_cstring_view(FLAG_sanitizer), IREE_SV("--sanitizer"),
      out_options));
  return loom_sanitizer_reporting_mode_parse(
      iree_make_cstring_view(FLAG_sanitizer_reporting),
      IREE_SV("--sanitizer-reporting"), &out_options->reporting_mode);
}

iree_status_t loom_tooling_cli_loomc_sanitizer_options_from_flags(
    loomc_sanitizer_options_t* storage,
    const loomc_sanitizer_options_t** out_options) {
  *out_options = NULL;
  loom_sanitizer_options_t options;
  IREE_RETURN_IF_ERROR(loom_tooling_cli_sanitizer_options_from_flags(&options));
  *out_options =
      loom_tooling_cli_make_loomc_sanitizer_options(&options, storage);
  return iree_ok_status();
}
