// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/http/package.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

std::string Part(const std::string& name, const std::string& filename,
                 const std::string& bytes) {
  return "--b\r\nContent-Disposition: form-data; name=\"" + name +
         "\"; filename=\"" + filename + "\"\r\n\r\n" + bytes + "\r\n";
}

struct ExactAllocationCounter {
  iree_allocator_t delegate = iree_allocator_system();
  iree_host_size_t target_length = 0;
  iree_host_size_t allocation_count = 0;
  iree_host_size_t free_count = 0;
  std::vector<void*> target_pointers;

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* parameters, void** inout_pointer) {
    auto* counter = static_cast<ExactAllocationCounter*>(self);
    void* const old_pointer = inout_pointer ? *inout_pointer : nullptr;
    iree_status_t status = counter->delegate.ctl(
        counter->delegate.self, command, parameters, inout_pointer);
    if (!iree_status_is_ok(status)) {
      return status;
    }
    const bool is_allocation = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                               command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                               command == IREE_ALLOCATOR_COMMAND_REALLOC;
    if (is_allocation &&
        static_cast<const iree_allocator_alloc_params_t*>(parameters)
                ->byte_length == counter->target_length) {
      ++counter->allocation_count;
      counter->target_pointers.push_back(*inout_pointer);
    } else if (command == IREE_ALLOCATOR_COMMAND_FREE &&
               std::find(counter->target_pointers.begin(),
                         counter->target_pointers.end(),
                         old_pointer) != counter->target_pointers.end()) {
      ++counter->free_count;
    }
    return iree_ok_status();
  }

  iree_allocator_t value() { return {.self = this, .ctl = Control}; }
};

class HttpPackageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &json_storage_);
  }
  void TearDown() override {
    ReleaseRequest();
    iree_string_builder_deinitialize(&json_storage_);
  }

  void ReleaseRequest() {
    loom_serve_http_request_parser_free(parser_);
    parser_ = nullptr;
  }

  iree_status_t Parse(const std::string& body, iree_allocator_t host_allocator,
                      iree_string_view_t* json,
                      loom_runtime_package_t** package) {
    ReleaseRequest();
    *json = iree_string_view_empty();
    *package = nullptr;
    const loom_serve_http_request_limits_t limits = {
        .header_byte_capacity = 16384,
        .body_byte_capacity = 8 * 1024 * 1024,
        .header_capacity = 64,
        .multipart_header_byte_capacity = 64 * 1024,
        .multipart_part_capacity = 1024,
    };
    IREE_RETURN_IF_ERROR(loom_serve_http_request_parser_allocate(
        limits, host_allocator, &parser_));
    const std::string wire =
        "POST /v1/models/register HTTP/1.1\r\nHost: local\r\n"
        "Content-Type: multipart/form-data; boundary=b\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    const loom_serve_http_request_t* request = nullptr;
    IREE_RETURN_IF_ERROR(loom_serve_http_request_parser_feed(
        parser_, iree_make_const_byte_span(wire.data(), wire.size()), &request,
        nullptr));
    IREE_RETURN_IF_ERROR(
        loom_serve_http_request_parser_finalize(parser_, &request));
    return loom_serve_http_package_parse(request, host_allocator,
                                         &json_storage_, json, package);
  }

  // Parsed request owns retained metadata through package creation.
  loom_serve_http_request_parser_t* parser_ = nullptr;
  // Gathered multipart request JSON retained through caller parsing.
  iree_string_builder_t json_storage_ = {};
};

TEST_F(HttpPackageTest, ArbitraryPartOrderAndOwnedBinaryPayload) {
  const std::string bytes("\0\xff\r\n", 4);
  std::string body =
      Part("file", "model/provider.loombc", bytes) +
      Part("request", "model/model.json", "{\"model\":\"demo\"}") + "--b--\r\n";
  iree_string_view_t json;
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(Parse(body, iree_allocator_system(), &json, &package));
  EXPECT_EQ(std::string(json.data, json.size), "{\"model\":\"demo\"}");
  ReleaseRequest();
  body.assign(body.size(), '?');
  loomc_source_t* source = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_package_open(package, IREE_SV("provider.loombc"), &source));
  loom_runtime_package_release(package);
  const auto contents = loomc_source_contents(source);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(contents.data),
                        contents.data_length),
            bytes);
  loomc_source_release(source);
}

TEST_F(HttpPackageTest, SegmentedFileMaterializesOnceAtPackageBoundary) {
  constexpr size_t kFileLength = 2 * 64 * 1024 + 17;
  std::string bytes(kFileLength, '\xA5');
  bytes[0] = '\0';
  bytes[kFileLength / 2] = '\x7F';
  bytes[kFileLength - 1] = '\xFF';
  const std::string body = Part("request", "model/model.json", "{}") +
                           Part("file", "model/provider.loombc", bytes) +
                           "--b--\r\n";
  ExactAllocationCounter counter;
  counter.target_length = kFileLength;
  iree_string_view_t json;
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(Parse(body, counter.value(), &json, &package));
  EXPECT_EQ(counter.allocation_count, 1u);
  EXPECT_EQ(counter.free_count, 0u);
  ASSERT_EQ(counter.target_pointers.size(), 1u);

  ReleaseRequest();
  loomc_source_t* source = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_package_open(package, IREE_SV("provider.loombc"), &source));
  loom_runtime_package_release(package);
  const auto contents = loomc_source_contents(source);
  EXPECT_EQ(contents.data, counter.target_pointers[0]);
  ASSERT_EQ(contents.data_length, kFileLength);
  EXPECT_EQ(contents.data[0], static_cast<uint8_t>(bytes[0]));
  EXPECT_EQ(contents.data[kFileLength / 2],
            static_cast<uint8_t>(bytes[kFileLength / 2]));
  EXPECT_EQ(contents.data[kFileLength - 1],
            static_cast<uint8_t>(bytes[kFileLength - 1]));
  EXPECT_EQ(counter.free_count, 0u);
  loomc_source_release(source);
  EXPECT_EQ(counter.free_count, 1u);
}

TEST_F(HttpPackageTest, ManyProvidersHaveBoundedAllocationAndExactContents) {
  const iree_allocator_t bounded_allocator = {
      nullptr,
      +[](void* self, iree_allocator_command_t command, const void* params,
          void** inout_pointer) -> iree_status_t {
        if (command != IREE_ALLOCATOR_COMMAND_FREE &&
            static_cast<const iree_allocator_alloc_params_t*>(params)
                    ->byte_length > 1024 * 1024) {
          return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "source package allocation exceeded 1 MiB");
        }
        const auto system = iree_allocator_system();
        return system.ctl(system.self, command, params, inout_pointer);
      }};
  std::string body = Part("request", "model/model.json", "{}");
  for (int i = 0; i < 128; ++i) {
    body += Part("file", "model/provider" + std::to_string(i) + ".loombc",
                 std::to_string(i) + std::string("\0\xff\r\n", 4));
  }
  body += "--b--\r\n";
  iree_string_view_t json;
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(Parse(body, bounded_allocator, &json, &package));
  for (int i = 0; i < 128; ++i) {
    const std::string name = "provider" + std::to_string(i) + ".loombc";
    loomc_source_t* source = nullptr;
    IREE_ASSERT_OK(loom_runtime_package_open(
        package, iree_make_cstring_view(name.c_str()), &source));
    const auto contents = loomc_source_contents(source);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(contents.data),
                          contents.data_length),
              std::to_string(i) + std::string("\0\xff\r\n", 4));
    loomc_source_release(source);
  }
  loom_runtime_package_release(package);
}

TEST_F(HttpPackageTest, InvalidPackagePublishesNothing) {
  const auto request = Part("request", "model.json", "{}");
  for (const auto& body : {
           Part("file", "a.loom", "source") + "--b--",
           request + request + "--b--",
           request + Part("unknown", "a.loom", "source") + "--b--",
           request + Part("file", "../a.loom", "source") + "--b--",
           request + Part("file", "a.loom", "one") +
               Part("file", "a.loom", "two") + "--b--",
           request + Part("file", "a.loom", "source"),
       }) {
    SCOPED_TRACE(body);
    iree_string_view_t json;
    loom_runtime_package_t* package = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(body, iree_allocator_system(), &json, &package));
    EXPECT_EQ(package, nullptr);
    EXPECT_EQ(json.size, 0u);
  }
}

TEST_F(HttpPackageTest, OrdinaryJsonHasNoPackage) {
  iree_byte_span_t storage = iree_byte_span_empty();
  IREE_ASSERT_OK(iree_allocator_malloc(
      iree_allocator_system(), 2, reinterpret_cast<void**>(&storage.data)));
  storage.data_length = 2;
  memcpy(storage.data, "{}", 2);
  iree_byte_sequence_t* body = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
      &storage, iree_allocator_system(), &body));
  const loom_serve_http_request_t request = {.body = body};
  iree_string_view_t json;
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_serve_http_package_parse(
      &request, iree_allocator_system(), &json_storage_, &json, &package));
  EXPECT_EQ(package, nullptr);
  iree_const_byte_span_t body_span;
  ASSERT_TRUE(iree_byte_sequence_try_get_contiguous_span(body, &body_span));
  EXPECT_EQ(json.data, reinterpret_cast<const char*>(body_span.data));
  iree_byte_sequence_release(body);
}

}  // namespace
