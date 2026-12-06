// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/endpoint.h"

#include "iree/base/tooling/flags.h"

IREE_FLAG(bool, raw_completions, false,
          "Serve raw /v1/completions without chat framing; ignore_eos selects "
          "fixed-length decoding.");

bool loom_serve_service_raw_completions(void) { return FLAG_raw_completions; }

const char* loom_serve_service_text_input_tokens_endpoint(void) {
  return loom_serve_service_raw_completions()
             ? "/v1/completions/input_tokens"
             : "/v1/chat/completions/input_tokens";
}

const char* loom_serve_service_endpoint(loom_service_kind_t kind) {
  if (kind == LOOM_SERVICE_KIND_TEXT && loom_serve_service_raw_completions()) {
    return "/v1/completions";
  }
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
