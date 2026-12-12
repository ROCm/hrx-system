// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_TEXT_SCHEDULE_H_
#define LOOM_SERVICE_TEXT_SCHEDULE_H_

#ifdef __cplusplus
extern "C" {
#endif

// The text publication record has this many token IDs per request. A queued
// continuation shares the same record and consumes the remaining credit.
enum { LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS = 16 };

typedef enum loom_service_text_schedule_mode_e {
  // One shared weight traversal for all admitted prompt and decode spans.
  LOOM_SERVICE_TEXT_SCHEDULE_PACKED = 0,
  // Same ready-span partition, executed with ordinary isolated model stages.
  LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED,
  // Isolated prefill math even for decode, for a same-math packed control.
  LOOM_SERVICE_TEXT_SCHEDULE_MATCHED,
} loom_service_text_schedule_mode_t;

typedef enum loom_service_text_packing_mode_e {
  // Fill one epoch with all ready prompt and decode spans.
  LOOM_SERVICE_TEXT_PACKING_MIXED = 0,
  // Pack only the first ready row's phase, using the same rotating priority.
  LOOM_SERVICE_TEXT_PACKING_SEPARATE,
} loom_service_text_packing_mode_t;

// Service-owned scheduling state that produced one immutable publication.
typedef enum loom_service_text_scheduling_quantum_state_e {
  // The deployment target is zero; exact wide scheduling is selected.
  LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_DISABLED = 0,
  // No decode-versus-prefill contention exists; exact wide scheduling is
  // selected without discarding a learned contended limit.
  LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_WIDE,
  // The first contended publication is establishing a desired token limit.
  LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH,
  // A learned desired token limit is active for this publication.
  LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_TRACK,
  // An indivisible semantic minimum raised the desired token limit.
  LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_FLOOR,
} loom_service_text_scheduling_quantum_state_t;

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVICE_TEXT_SCHEDULE_H_
