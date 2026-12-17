// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdio.h>
#include <stdlib.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/tooling/profile/test_fixture.h"

IREE_FLAG(string, output, "", "Output .ireeprof file path.");
IREE_FLAG(bool, omit_dispatch_events, false,
          "Omits device dispatch events from the generated profile.");
IREE_FLAG(bool, unaligned_device_clock, false,
          "Marks device clock samples as unaligned with the host clock.");
IREE_FLAG(bool, duplicate_local_ids, false,
          "Emits a second session reusing every producer-local identifier.");

static const char kUsage[] =
    "Generates deterministic profile fixtures for iree-profile tests.\n"
    "\n"
    "$ test_fixture_generator --output=smoke.ireeprof [options]\n";

int main(int argc, char** argv) {
  iree_flags_set_usage("test_fixture_generator", kUsage);
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_status_t status = iree_ok_status();
  if (argc != 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "expected no positional arguments");
  } else if (!FLAG_output[0]) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "--output is required");
  }

  if (iree_status_is_ok(status)) {
    status = iree_profile_write_test_fixture(
        iree_make_cstring_view(FLAG_output), IREE_SV("cli-smoke"),
        !FLAG_omit_dispatch_events, FLAG_unaligned_device_clock,
        FLAG_duplicate_local_ids);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
