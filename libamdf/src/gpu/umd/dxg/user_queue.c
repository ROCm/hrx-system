// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/dxg/api.h"

amdf_status_t amdf_gpu_dxg_user_queue_query_scratch(
    amdf_gpu_umd_user_queue_t* queue,
    amdf_gpu_aql_scratch_request_t* out_request) {
  (void)queue;
  (void)out_request;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_resume_scratch(
    amdf_gpu_umd_user_queue_t* queue,
    const amdf_gpu_umd_queue_scratch_t* scratch) {
  (void)queue;
  (void)scratch;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_trim_scratch(
    amdf_gpu_umd_user_queue_t* queue) {
  (void)queue;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_set_dispatch_timestamps(
    amdf_gpu_umd_user_queue_t* queue, bool enabled) {
  (void)queue;
  (void)enabled;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

// This leaf exposes no user queue family while every operation is unsupported.
amdf_status_t amdf_gpu_dxg_user_queue_create(
    amdf_gpu_umd_device_t* device,
    const amdf_gpu_umd_user_queue_create_info_t* create_info,
    amdf_gpu_umd_user_queue_t** out_queue,
    amdf_gpu_umd_user_queue_result_t* out_info,
    amdf_gpu_user_queue_create_result_t* out_result) {
  (void)device;
  (void)create_info;
  (void)out_queue;
  (void)out_info;
  *out_result = (amdf_gpu_user_queue_create_result_t){
      .failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_VALIDATE,
  };
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_map(
    amdf_gpu_umd_user_queue_t* queue, amdf_gpu_umd_device_t* producer_device,
    amdf_gpu_umd_user_queue_mapping_t** out_mapping,
    amdf_gpu_umd_user_queue_mapping_result_t* out_result) {
  (void)queue;
  (void)producer_device;
  (void)out_mapping;
  (void)out_result;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_mapping_destroy(
    amdf_gpu_umd_user_queue_mapping_t* mapping) {
  (void)mapping;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_mapping_flush(
    amdf_gpu_umd_user_queue_mapping_t* mapping) {
  (void)mapping;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_query_status(
    amdf_gpu_umd_user_queue_t* queue, amdf_user_queue_status_t* out_status) {
  (void)queue;
  (void)out_status;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_wait_consumed(
    amdf_gpu_umd_user_queue_t* queue, uint64_t published_index,
    const amdf_wait_deadline_t* deadline) {
  (void)queue;
  (void)published_index;
  (void)deadline;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_destroy(
    amdf_gpu_umd_user_queue_t* queue) {
  (void)queue;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_gpu_dxg_user_queue_inactivate(
    amdf_gpu_umd_user_queue_t* queue) {
  (void)queue;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}
