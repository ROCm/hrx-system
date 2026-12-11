// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_HTTP_MODEL_H_
#define LOOM_SERVE_SERVER_HTTP_MODEL_H_

#include "loom/serve/server/registry.h"

#ifdef __cplusplus
extern "C" {
#endif

// Formats the precondition token for this registration and its current
// admission gate. The returned view borrows storage.
iree_string_view_t loom_serve_http_model_admission_revision(
    const loom_serve_registered_model_t* model, char storage[36]);

// Appends one discovery record on the registry owner. With include_status,
// snapshots the live service and its counters on the same owner turn.
iree_status_t loom_serve_http_model_write_json(
    const loom_serve_registered_model_t* model, bool include_status,
    iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVER_HTTP_MODEL_H_
