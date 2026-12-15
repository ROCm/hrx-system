// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_COMMAND_DEPENDENCY_H_
#define LOOM_RUNTIME_COMMAND_DEPENDENCY_H_

#include <stdint.h>

// Dependency domains specify both the execution stage and its memory accesses.
enum loom_cmd_program_domain_bits_e {
  // Shader reads and writes.
  LOOM_CMD_PROGRAM_DOMAIN_DISPATCH = 1u << 0,
  // Copy, fill, and clock sample delivery.
  LOOM_CMD_PROGRAM_DOMAIN_TRANSFER = 1u << 1,
  // Command processing reads, including workgroup counts.
  LOOM_CMD_PROGRAM_DOMAIN_INDIRECT = 1u << 2,
  LOOM_CMD_PROGRAM_DOMAIN_ALL = LOOM_CMD_PROGRAM_DOMAIN_DISPATCH |
                                LOOM_CMD_PROGRAM_DOMAIN_TRANSFER |
                                LOOM_CMD_PROGRAM_DOMAIN_INDIRECT,
};
typedef uint8_t loom_cmd_program_domain_t;

// A dependency orders earlier source operations before later target
// operations. Both fields are zero within a wave or nonzero at its start.
typedef struct loom_cmd_program_dependency_t {
  // Domains whose earlier accesses must be complete and writes available.
  loom_cmd_program_domain_t source;
  // Domains whose later accesses must observe the preceding writes.
  loom_cmd_program_domain_t target;
} loom_cmd_program_dependency_t;

#endif  // LOOM_RUNTIME_COMMAND_DEPENDENCY_H_
