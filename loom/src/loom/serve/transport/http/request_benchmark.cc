// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <string>

#include "benchmark/benchmark.h"
#include "loom/serve/transport/http/request.h"

namespace {

constexpr iree_host_size_t kFallbackReceiveSize = 16 * 1024;

struct RequestParserDeleter {
  void operator()(loom_serve_http_request_parser_t* parser) const {
    loom_serve_http_request_parser_free(parser);
  }
};
using RequestParserPtr =
    std::unique_ptr<loom_serve_http_request_parser_t, RequestParserDeleter>;

struct MultipartRequest {
  explicit MultipartRequest(iree_host_size_t payload_length)
      : body(
            "--benchmark\r\n"
            "Content-Disposition: form-data; name=\"file\"; "
            "filename=\"payload.bin\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n") {
    body.append(payload_length, static_cast<char>(0xA5));
    body.append("\r\n--benchmark--\r\n");
    wire =
        "POST /upload HTTP/1.1\r\n"
        "Host: local\r\n"
        "Content-Type: multipart/form-data; boundary=benchmark\r\n"
        "Content-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
  }

  loom_serve_http_request_limits_t limits() const {
    return {
        .header_byte_capacity = 4096,
        .body_byte_capacity = body.size(),
        .header_capacity = 16,
        .multipart_header_byte_capacity = 4096,
        .multipart_part_capacity = 4,
    };
  }

  std::string body;
  std::string wire;
};

RequestParserPtr AllocateParser(const MultipartRequest& input) {
  loom_serve_http_request_parser_t* parser = nullptr;
  IREE_CHECK_OK(loom_serve_http_request_parser_allocate(
      input.limits(), iree_allocator_system(), &parser));
  return RequestParserPtr(parser);
}

iree_status_t CheckCompletedRequest(const loom_serve_http_request_t* request,
                                    iree_host_size_t expected_body_length) {
  if (!request) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "benchmark request did not complete");
  }
  if (!request->multipart) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "benchmark multipart body was not parsed");
  }
  const uint64_t observed_body_length =
      loom_serve_http_request_body_length(request);
  if (observed_body_length != expected_body_length) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "benchmark body length mismatch");
  }
  if (loom_serve_http_multipart_parts(request->multipart).count != 1u) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "benchmark multipart part count mismatch");
  }
  benchmark::DoNotOptimize(observed_body_length);
  return iree_ok_status();
}

// Models a carrier without PROVIDED_RX: the native receive first fills its
// fixed 16 KiB lease and the parser then copies body bytes into its vec stream.
void ParseWithFallbackReceive(const MultipartRequest& input) {
  RequestParserPtr parser = AllocateParser(input);
  std::array<uint8_t, kFallbackReceiveSize> receive_buffer;
  const loom_serve_http_request_t* request = nullptr;
  iree_host_size_t offset = 0;
  while (offset < input.wire.size()) {
    const iree_host_size_t length =
        std::min(input.wire.size() - offset, receive_buffer.size());
    memcpy(receive_buffer.data(), input.wire.data() + offset, length);
    IREE_CHECK_OK(loom_serve_http_request_parser_feed(
        parser.get(), iree_make_const_byte_span(receive_buffer.data(), length),
        &request, nullptr));
    offset += length;
  }
  IREE_CHECK_OK(CheckCompletedRequest(request, input.body.size()));
}

// Models PROVIDED_RX: the native receive fills the parser's current scratch or
// vec-stream tail and the parser publishes body segments without another copy.
void ParseWithDirectReceive(const MultipartRequest& input) {
  RequestParserPtr parser = AllocateParser(input);
  IREE_CHECK_OK(loom_serve_http_request_parser_prepare_receive(parser.get()));
  const loom_serve_http_request_t* request = nullptr;
  iree_host_size_t offset = 0;
  while (offset < input.wire.size()) {
    const iree_byte_span_t receive_buffer =
        loom_serve_http_request_parser_receive_buffer(parser.get());
    const iree_host_size_t length =
        std::min(input.wire.size() - offset, receive_buffer.data_length);
    memcpy(receive_buffer.data, input.wire.data() + offset, length);
    IREE_CHECK_OK(loom_serve_http_request_parser_consume_receive(
        parser.get(), length, &request, nullptr));
    offset += length;
  }
  IREE_CHECK_OK(CheckCompletedRequest(request, input.body.size()));
}

void BM_FallbackReceive(benchmark::State& state) {
  const MultipartRequest input(state.range(0));
  for (auto _ : state) {
    ParseWithFallbackReceive(input);
  }
  state.SetBytesProcessed(state.iterations() * input.body.size());
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_FallbackReceive)
    ->Arg(64 * 1024)
    ->Arg(1024 * 1024)
    ->Arg(9 * 1024 * 1024);

void BM_DirectReceive(benchmark::State& state) {
  const MultipartRequest input(state.range(0));
  for (auto _ : state) {
    ParseWithDirectReceive(input);
  }
  state.SetBytesProcessed(state.iterations() * input.body.size());
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_DirectReceive)
    ->Arg(64 * 1024)
    ->Arg(1024 * 1024)
    ->Arg(9 * 1024 * 1024);

}  // namespace
