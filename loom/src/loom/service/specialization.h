// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_SPECIALIZATION_H_
#define LOOM_SERVICE_SPECIALIZATION_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_service_specialization_flag_bits_e {
  LOOM_SERVICE_SPECIALIZATION_FLAG_NONE = 0u,
  // Withdraws unstarted work and joins accepted producers. The caller keeps
  // cancellation asserted on every subsequent owner turn until completion.
  LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL = 1u << 0,
} loom_service_specialization_flag_bits_t;
typedef uint32_t loom_service_specialization_flags_t;

// Outcome of one nonblocking specialization owner turn. Function status is
// reserved for shared owner failure and leaves rejection OK.
typedef struct loom_service_specialization_result_t {
  // True when the captured specialization is ready, rejected, or cancelled.
  // False means an accepted producer owes a wake or shared owner activity must
  // make progress before another turn.
  bool complete;
  // Owned cohort diagnostic when specialization failed without invalidating
  // shared model state. Non-OK implies complete; the caller must free it.
  iree_status_t rejection;
  // Static explanation suitable for every participant in a rejected cohort.
  // The diagnostic above can contain compiler input or operator settings.
  const char* rejection_summary;
} loom_service_specialization_result_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_SPECIALIZATION_H_
