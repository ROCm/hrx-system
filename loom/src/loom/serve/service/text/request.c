// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/request.h"

void loom_serve_text_preparation_join(
    loom_serve_text_preparation_result_t* result,
    loom_service_work_result_t work, iree_status_t status) {
  if (result->work == LOOM_SERVICE_WORK_DECLINED &&
      work == LOOM_SERVICE_WORK_FAILED) {
    result->work = work;
    result->status = iree_status_join(status, result->status);
  } else {
    if (result->work == LOOM_SERVICE_WORK_COMPLETED) {
      result->work = work;
    }
    result->status = iree_status_join(result->status, status);
  }
}

iree_status_t loom_serve_text_preparation_source_result(
    iree_status_t status, loom_serve_text_preparation_result_t* out_result) {
  // Authored validation and nested VM calls share one status channel. Keep
  // that policy local to input preparation. Explicit capacity decisions and
  // host allocations use their own producer's result.
  if (iree_status_is_invalid_argument(status) ||
      iree_status_is_out_of_range(status) ||
      iree_status_is_unimplemented(status) ||
      iree_status_is_resource_exhausted(status)) {
    loom_serve_text_preparation_join(out_result, LOOM_SERVICE_WORK_DECLINED,
                                     status);
    return iree_ok_status();
  }
  return status;
}

static void loom_serve_text_request_release_body(void* user_data,
                                                 iree_byte_span_t storage) {
  iree_byte_sequence_release((iree_byte_sequence_t*)user_data);
}

iree_status_t loom_serve_text_request_take_body(
    iree_byte_sequence_t** inout_body, iree_allocator_t host_allocator,
    iree_vm_buffer_t** out_buffer) {
  iree_const_byte_span_t span;
  const bool contiguous =
      iree_byte_sequence_try_get_contiguous_span(*inout_body, &span);
  IREE_ASSERT(contiguous);
  const iree_vm_buffer_release_callback_t release = {
      .function = loom_serve_text_request_release_body,
      .user_data = *inout_body,
  };
  IREE_RETURN_IF_ERROR(iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)span.data, span.data_length), release,
      host_allocator, out_buffer));
  *inout_body = NULL;
  return iree_ok_status();
}
