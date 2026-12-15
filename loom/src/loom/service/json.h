// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_JSON_H_
#define LOOM_SERVICE_JSON_H_

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// Validates one complete document without allocating request storage. Even
// RESOURCE_EXHAUSTED here describes the input (excessive nesting). |out_object|
// borrows from |body| and is only valid on success.
static inline iree_status_t loom_service_json_read_object(
    iree_string_view_t body, const char* kind, iree_string_view_t* out_object) {
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&body, out_object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&body));
  if (body.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "trailing %s JSON",
                            kind);
  }
  return iree_ok_status();
}

// Consumes a document validation error before any field decoding.
static inline loom_service_preparation_result_t loom_service_json_decline(
    iree_status_t status) {
  loom_service_preparation_result_t result;
  result.work = LOOM_SERVICE_WORK_DECLINED;
  result.status = status;
  return result;
}

// Consumes a field decoder's result. The document scan has already bounded
// nesting. Decoders reject invalid or out-of-range fields and reserve storage
// for decoded strings and records before writing them. A storage failure here
// belongs to the request even if its diagnostic matches a document error.
static inline loom_service_preparation_result_t loom_service_json_decode_result(
    iree_status_t status) {
  loom_service_preparation_result_t result;
  if (iree_status_is_ok(status)) {
    result.work = LOOM_SERVICE_WORK_COMPLETED;
  } else if (iree_status_is_invalid_argument(status) ||
             iree_status_is_out_of_range(status)) {
    result.work = LOOM_SERVICE_WORK_DECLINED;
  } else {
    result.work = LOOM_SERVICE_WORK_FAILED;
  }
  result.status = status;
  return result;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_JSON_H_
