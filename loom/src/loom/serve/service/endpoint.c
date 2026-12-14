// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/endpoint.h"

static const iree_string_view_t loom_serve_service_endpoints[] = {
    [LOOM_SERVICE_KIND_TEXT] = IREE_SVL("/v1/chat/completions"),
    [LOOM_SERVICE_KIND_IMAGE] = IREE_SVL("/v1/images/generations"),
    [LOOM_SERVICE_KIND_EMBEDDING] = IREE_SVL("/v1/embeddings"),
    [LOOM_SERVICE_KIND_DECISION] = IREE_SVL("/v1/systemone"),
    [LOOM_SERVICE_KIND_SPEECH] = IREE_SVL("/v1/audio/speech"),
    [LOOM_SERVICE_KIND_RECOGNITION] = IREE_SVL("/v1/audio/transcriptions"),
    [LOOM_SERVICE_KIND_ACTIVITY] = {0},
    [LOOM_SERVICE_KIND_SEQUENCE] = IREE_SVL("/v1/sequences"),
};

static const iree_string_view_t loom_serve_completion_endpoint =
    IREE_SVL("/v1/completions");

const char* loom_serve_service_endpoint(loom_service_kind_t kind) {
  return loom_serve_service_endpoints[kind].data;
}

bool loom_serve_service_path_requires_json(iree_string_view_t path) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(loom_serve_service_endpoints);
       ++i) {
    const iree_string_view_t primary = loom_serve_service_endpoints[i];
    if (primary.size && iree_string_view_equal(path, primary)) {
      return i != LOOM_SERVICE_KIND_RECOGNITION;
    }
  }
  return iree_string_view_equal(path, loom_serve_completion_endpoint) ||
         iree_string_view_equal(path,
                                IREE_SV("/v1/chat/completions/input_tokens"));
}

bool loom_serve_service_path_demands_parameters(loom_service_kind_t kind,
                                                iree_string_view_t path) {
  const iree_string_view_t primary = loom_serve_service_endpoints[kind];
  if (primary.size && iree_string_view_equal(path, primary)) {
    return true;
  }
  switch (kind) {
    case LOOM_SERVICE_KIND_TEXT:
      return iree_string_view_equal(path, loom_serve_completion_endpoint);
    case LOOM_SERVICE_KIND_SPEECH:
      return iree_string_view_equal(path, IREE_SV("/v1/audio/voices"));
    default:
      return false;
  }
}
