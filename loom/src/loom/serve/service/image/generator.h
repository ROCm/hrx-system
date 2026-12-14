// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_IMAGE_GENERATOR_H_
#define LOOM_SERVE_SERVICE_IMAGE_GENERATOR_H_

#include "iree/tokenizer/tokenizer.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/parameter/activity.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/serve/service/image/request.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/image/preparation.h"
#include "loom/service/prepared_request.h"
#include "loom/service/specialization.h"

#ifdef __cplusplus
extern "C" {
#endif

enum loom_serve_image_submit_flag_bits_e {
  // At a retired part boundary, release invocation resources without issuing
  // more model work. The returned terminal frontier still requires retirement.
  LOOM_SERVE_IMAGE_SUBMIT_FLAG_CANCEL = 1u << 0,
};
typedef uint32_t loom_serve_image_submit_flags_t;

// Finite-image invocation with explicit CPU and device phases. The scheduler
// owns admission, submission and successful completion; prepare runs as a CPU
// task with exclusive model access. None of these functions waits for device
// or I/O completion. Source input rejection precedes residency acquisition;
// other failure is terminal and preserves accepted model ownership until
// outer-thread model destruction. One invocation is active at a time.
typedef struct loom_serve_image_generator_t {
  // Borrowed model owner, outliving the service and every accepted task/wait.
  void* self;
  // Negotiated image source ABI revision (1 or 2; 0 implies v1 legacy).
  uint32_t abi_version;
  // Source-declared image-edit capabilities (max_images == 0 if T2I only).
  loom_serve_image_media_capabilities_t media;
  // Positive source-declared work limit for one cohort.
  uint64_t batch_limit;
  // CPU source preparation, with no shared admission-policy mutation. Source
  // rejection returns OK and transfers an owned diagnostic through
  // out_rejection with no retained payload; a non-OK function result is
  // terminal. Success transfers opaque bytes to the request owner and resolved
  // positive output dimensions in *out_width / *out_height (positive
  // *out_width * *out_height * 4 must fit in iree_host_size_t); this does
  // not capture executables, parameters, or an invocation.
  iree_status_t (*prepare)(void* self,
                           const loom_serve_image_request_t* request,
                           loom_service_prepared_request_t* out_prepared,
                           uint32_t* out_width, uint32_t* out_height,
                           iree_status_t* out_rejection);
  // Captures one cohort from compatible requests in stable client order.
  // Optional |inputs| borrows const cohort request handles so ABI v2 can
  // decode compressed media planes into device upload packets; the service
  // caller releases compressed buffers after |prepare_batch| succeeds, whereas
  // per-item rejections return in |out_item_rejections| while decoded packets
  // are discarded and surviving requests retain compressed inputs to re-decode
  // on retry.
  // Output lengths are the resolved RGBA8 extents in that order. The source
  // packs uploads and command. Source rejection returns OK and transfers an
  // owned diagnostic through out_rejection; terminal failure returns through
  // the function result. Neither retains an invocation.
  iree_status_t (*prepare_batch)(
      void* self, iree_host_size_t count,
      const loom_service_prepared_request_t* requests,
      const loom_serve_image_request_t* const* inputs,
      const iree_host_size_t* output_lengths,
      loom_service_image_prepared_t* out_prepared,
      uint64_t* out_media_decode_ns, iree_status_t* out_item_rejections,
      iree_status_t* out_rejection);
  // Installs the serialized owner's nonblocking wake before preparation. The
  // owner detaches it only after every accepted compilation has retired.
  void (*set_observer)(void* self, loom_runtime_wake_callback_t observer);
  // Resolves prepared code before residency admission. A miss progresses
  // asynchronously; cancellation joins accepted producers before completion.
  iree_status_t (*advance_batch)(
      void* self, loom_service_specialization_flags_t flags,
      loom_service_specialization_result_t* out_result);
  // Releases prepared CPU payload and withdraws any unsubmitted admission
  // interest. Runs on the owner, never concurrently with other services.
  void (*discard_batch)(void* self);
  // New-work admission on the shared owner; policy deferral differs from
  // physical denial. ACQUIRED pins and enqueues parameter activation.
  iree_status_t (*try_admit)(void* self,
                             loom_runtime_residency_admission_t* out_admission);
  // Enqueues one source-controlled part, returning borrowed completion handles.
  // The first call follows admission; each subsequent call follows successful
  // retirement of both previous frontiers. A terminal part authorizes complete
  // only after its frontiers retire. CANCEL is valid between submitted parts.
  iree_status_t (*submit)(void* self, loom_serve_image_submit_flags_t flags,
                          loom_runtime_execution_frontier_t* out_frontier,
                          bool* out_complete);
  // Consumes successful completion and releases model pins. Borrowed row-major
  // RGBA8 remains live until the next invocation or model destruction.
  iree_const_byte_span_t (*complete)(void* self);
  // Optional owner-side cumulative parameter activity. This query reads only
  // activation-owner data, even while CPU preparation borrows the invocation.
  // NULL means the generator does not expose weight activity, not zero work.
  loom_runtime_parameter_activity_t (*parameter_activity)(void* self);
  // Optional owner-side collection of idle checkpoint retirement. A failure
  // preserves native ownership for outer model teardown, never silent retry.
  iree_status_t (*query_status)(void* self);
  // Optional accepted retirement still owning asynchronous callbacks. Fully
  // retired resources with a native cleanup failure do not imply pending work.
  bool (*is_pending)(void* self);
  // Optional independent execution compiler over retained preparation/state.
  // Selection affects subsequent preparations. An active request pins its
  // generation through all parts; CPU preparation serializes with selection.
  loom_service_execution_update_t execution_update;
  // Optional immutable input tokenizer, live through the model lifetime. Raw
  // HTTP utilities borrow it independently of the serialized invocation.
  const iree_tokenizer_t* tokenizer;
} loom_serve_image_generator_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_GENERATOR_H_
