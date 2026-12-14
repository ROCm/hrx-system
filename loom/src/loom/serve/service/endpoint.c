// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/endpoint.h"

const char* loom_serve_service_endpoint(loom_service_kind_t kind) {
  static const char* const endpoints[] = {
      [LOOM_SERVICE_KIND_TEXT] = "/v1/chat/completions",
      [LOOM_SERVICE_KIND_IMAGE] = "/v1/images/generations",
      [LOOM_SERVICE_KIND_EMBEDDING] = "/v1/embeddings",
      [LOOM_SERVICE_KIND_DECISION] = "/v1/systemone",
      [LOOM_SERVICE_KIND_SPEECH] = "/v1/audio/speech",
      [LOOM_SERVICE_KIND_RECOGNITION] = "/v1/audio/transcriptions",
      [LOOM_SERVICE_KIND_ACTIVITY] = NULL,
      [LOOM_SERVICE_KIND_SEQUENCE] = "/v1/sequences",
  };
  return endpoints[kind];
}

bool loom_serve_service_path_demands_parameters(loom_service_kind_t kind,
                                                iree_string_view_t path) {
  const char* primary = loom_serve_service_endpoint(kind);
  if (primary &&
      iree_string_view_equal(path, iree_make_cstring_view(primary))) {
    return true;
  }
  switch (kind) {
    case LOOM_SERVICE_KIND_TEXT:
      return iree_string_view_equal(path, IREE_SV("/v1/completions"));
    case LOOM_SERVICE_KIND_IMAGE:
      return iree_string_view_equal(path, IREE_SV("/v1/images/edits"));
    case LOOM_SERVICE_KIND_SPEECH:
      return iree_string_view_equal(path, IREE_SV("/v1/audio/voices"));
    default:
      return false;
  }
}
