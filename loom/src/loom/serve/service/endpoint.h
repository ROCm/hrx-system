// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_ENDPOINT_H_
#define LOOM_SERVE_SERVICE_ENDPOINT_H_

#include "iree/base/api.h"
#include "loom/service/kind.h"

#ifdef __cplusplus
extern "C" {
#endif

// Canonical primary HTTP inference endpoint for a valid semantic role, or NULL
// for native-only inference. Management and modality controls are separate
// routes.
const char* loom_serve_service_endpoint(loom_service_kind_t kind);

// Whether |path| is a canonical inference or input counting endpoint that
// requires a JSON body. Custom endpoints validate their own body formats.
bool loom_serve_service_path_requires_json(iree_string_view_t path);

// Whether a POST to |path| performs inference or parameter-backed model
// preparation for |kind|. This static protocol fact is available before a
// service instance exists and excludes CPU-only utilities and management
// routes.
bool loom_serve_service_path_demands_parameters(loom_service_kind_t kind,
                                                iree_string_view_t path);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_ENDPOINT_H_
