// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TESTING_SPEECH_RESPONSE_H_
#define LOOM_SERVE_TESTING_SPEECH_RESPONSE_H_

#include <string>

#include "iree/base/api.h"

namespace loom_serve::testing {

struct SpeechHttpResponse {
  // Initial HTTP response headers without their terminal CRLF pair.
  std::string headers;
  // Decoded PCM payload from every complete chunk present in the response.
  std::string audio;
  // JSON value of the terminal Loom-Request-Metrics trailer.
  std::string metrics;
  // Whether the zero chunk and complete metrics trailer were present.
  bool complete = false;
};

// Decodes complete speech chunks and the one declared terminal trailer.
// |allow_open| accepts a response ending at a chunk boundary before its zero
// chunk; malformed or partially received framing still fails.
iree_status_t ParseSpeechHttpResponse(const std::string& response,
                                      bool allow_open,
                                      SpeechHttpResponse* out_response);

}  // namespace loom_serve::testing

#endif  // LOOM_SERVE_TESTING_SPEECH_RESPONSE_H_
