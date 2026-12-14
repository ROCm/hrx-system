// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/request.h"

#include <string.h>

void loom_serve_image_request_release_media(
    loom_serve_image_request_t* request) {
  if (!request || !request->media_inputs) {
    return;
  }
  const iree_host_size_t plane_count =
      (iree_host_size_t)request->image_count + (request->has_mask ? 1u : 0u);
  for (iree_host_size_t i = 0; i < plane_count; ++i) {
    loom_serve_media_image_input_release_data(&request->media_inputs[i]);
  }
  iree_allocator_free(request->host_allocator, request->media_inputs);
  request->media_inputs = NULL;
}

void loom_serve_image_request_deinitialize(
    loom_serve_image_request_t* request) {
  loom_serve_image_request_release_media(request);
  iree_string_builder_deinitialize(&request->prompt);
  iree_string_builder_deinitialize(&request->loras);
  iree_string_builder_deinitialize(&request->options_json);
  memset(request, 0, sizeof(*request));
}
