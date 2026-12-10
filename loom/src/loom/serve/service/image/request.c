// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/request.h"

#include <string.h>

void loom_serve_image_request_deinitialize(
    loom_serve_image_request_t* request) {
  iree_string_builder_deinitialize(&request->prompt);
  iree_string_builder_deinitialize(&request->loras);
  memset(request, 0, sizeof(*request));
}
