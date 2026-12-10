// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/testing/speech_response.h"

#include <limits>

namespace loom_serve::testing {

iree_status_t ParseSpeechHttpResponse(const std::string& response,
                                      bool allow_open,
                                      SpeechHttpResponse* out_response) {
  *out_response = SpeechHttpResponse{};
  const size_t header_end = response.find("\r\n\r\n");
  if (header_end == std::string::npos) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "speech response headers are incomplete");
  }
  out_response->headers = response.substr(0, header_end);
  size_t position = header_end + 4;
  while (position < response.size()) {
    const size_t size_end = response.find("\r\n", position);
    if (size_end == std::string::npos) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "speech chunk size is incomplete");
    }
    if (size_end == position) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "speech chunk size is empty");
    }
    size_t chunk_size = 0;
    for (size_t i = position; i < size_end; ++i) {
      const char c = response[i];
      const unsigned digit =
          c >= '0' && c <= '9'   ? static_cast<unsigned>(c - '0')
          : c >= 'a' && c <= 'f' ? static_cast<unsigned>(c - 'a' + 10)
          : c >= 'A' && c <= 'F' ? static_cast<unsigned>(c - 'A' + 10)
                                 : 16;
      if (digit == 16 ||
          chunk_size > (std::numeric_limits<size_t>::max() - digit) / 16) {
        return iree_make_status(IREE_STATUS_DATA_LOSS,
                                "speech chunk size is malformed");
      }
      chunk_size = chunk_size * 16 + digit;
    }
    position = size_end + 2;
    if (!chunk_size) {
      const size_t trailer_end = response.find("\r\n\r\n", position);
      if (trailer_end == std::string::npos) {
        return iree_make_status(IREE_STATUS_UNAVAILABLE,
                                "speech response trailer is incomplete");
      }
      static constexpr char kPrefix[] = "Loom-Request-Metrics: ";
      const std::string trailers =
          response.substr(position, trailer_end - position);
      if (trailers.rfind(kPrefix, 0) != 0 ||
          trailers.find("\r\n") != std::string::npos) {
        return iree_make_status(IREE_STATUS_DATA_LOSS,
                                "speech response metrics trailer is invalid");
      }
      out_response->metrics = trailers.substr(sizeof(kPrefix) - 1);
      out_response->complete = true;
      position = trailer_end + 4;
      if (position != response.size()) {
        return iree_make_status(IREE_STATUS_DATA_LOSS,
                                "speech response has bytes after its trailer");
      }
      return iree_ok_status();
    }
    if (chunk_size > response.size() - position ||
        response.size() - position - chunk_size < 2) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "speech chunk payload is incomplete");
    }
    out_response->audio.append(response, position, chunk_size);
    position += chunk_size;
    if (response.compare(position, 2, "\r\n") != 0) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "speech chunk is missing its terminal CRLF");
    }
    position += 2;
  }
  if (!allow_open) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "speech response has no terminal chunk");
  }
  return iree_ok_status();
}

}  // namespace loom_serve::testing
