// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_IMAGE_STATISTICS_H_
#define LOOM_SERVICE_IMAGE_STATISTICS_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Host-observed work for one image, copied only after the CPU borrower releases
// it. Each member's latency includes the shared cohort phases in full.
// Durations measure host time, including time spent waiting for the device.
typedef struct loom_service_image_work_t {
  // Receipt through cohort selection, excluding this request's CPU preparation.
  uint64_t queue_ns;
  // CPU source-input preparation plus shared cohort capture time.
  uint64_t prepare_ns;
  // Source specialization and executable resolution before admission.
  uint64_t specialization_ns;
  // Time awaiting parameter admission after specialization.
  uint64_t admission_ns;
  // Host device-submission time, summed across command parts.
  uint64_t submit_ns;
  // Submission return through readiness collection, summed across parts.
  uint64_t execution_ns;
  // CPU PNG encoding time.
  uint64_t png_ns;
  // Response-storage growth and PNG-to-base64 conversion time.
  uint64_t base64_ns;
  // Receipt through completed PNG encoding, including scheduler gaps.
  uint64_t image_ready_ns;
  // Receipt through completed base64 payload encoding.
  uint64_t service_ns;
  // Complete HTTP/JSON serialization time, including base64_ns.
  uint64_t json_ns;
  // Encoded PNG bytes, excluding JSON/base64 and HTTP overhead.
  uint64_t png_bytes;
} loom_service_image_work_t;

typedef struct loom_service_image_totals_t {
  // Successful model completions, including results for disconnected peers.
  uint64_t generated_images;
  // Pixels in successfully completed model output, not bytes or tokens.
  uint64_t generated_pixels;
  // Completed work; shared cohort preparation/admission/device time counts
  // once. Queue and direct wall times sum per-request latency, and encoding
  // counts each result once.
  loom_service_image_work_t work;
} loom_service_image_totals_t;

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVICE_IMAGE_STATISTICS_H_
