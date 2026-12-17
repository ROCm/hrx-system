// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service_test_fixture.h"

#include <cstdlib>
#include <future>
#include <string>

#include "iree/base/internal/json.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/telemetry/sample.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/native_allocator.h"

namespace loom_serve::testing::text {

SourceTextServiceTest::Topics SourceTextServiceTest::Sample(
    const loom_serve_service_t& interface) {
  Topics topics;
  const loom_runtime_telemetry_sample_sink_t sink = {
      &topics, [](void* self, const loom_runtime_telemetry_topic_t* topic,
                  const uint64_t* values) {
        auto& fields = (*static_cast<Topics*>(self))[topic->name];
        EXPECT_TRUE(fields.empty());
        for (size_t i = 0; i < topic->count; ++i) {
          EXPECT_TRUE(fields.emplace(topic->fields[i].name, values[i]).second);
        }
        return iree_ok_status();
      }};
  IREE_EXPECT_OK(interface.telemetry.sample(interface.runtime.self, sink));
  return topics;
}

void SourceTextServiceTest::ExpectInputTokens(const std::string& response,
                                              uint64_t expected) {
  SCOPED_TRACE(response);
  ASSERT_EQ(response.find("HTTP/1.1 200 "), 0u);
  const size_t separator = response.find("\r\n\r\n");
  ASSERT_NE(separator, std::string::npos);
  iree_string_view_t body = iree_make_string_view(
      response.data() + separator + 4, response.size() - separator - 4);
  iree_string_view_t value;
  IREE_ASSERT_OK(
      iree_json_lookup_object_value(body, IREE_SV("input_tokens"), &value));
  uint64_t count = 0;
  IREE_ASSERT_OK(iree_json_parse_uint64(value, &count));
  EXPECT_EQ(count, expected);
}

void SourceTextServiceTest::EditNativeProvider(const std::string& source_path,
                                               const std::string& target_path,
                                               const std::string& original,
                                               const std::string& replacement) {
  std::ifstream input(source_path);
  ASSERT_TRUE(input.good());
  std::string source((std::istreambuf_iterator<char>(input)), {});
  const size_t position = source.find(original);
  ASSERT_NE(position, std::string::npos);
  source.replace(position, original.size(), replacement);
  std::ofstream output(target_path);
  output << source;
  output.close();
  ASSERT_TRUE(output.good());
}

void SourceTextServiceTest::CompileWorkspaceVariant(
    uint64_t workspace_bytes, loom_serve_text_variant_t** out_variant,
    std::string* out_source_path) {
  *out_variant = nullptr;
  const std::string stem =
      "workspace_variant_" + std::to_string(workspace_bytes);
  const auto path = iree::testing::MakeTempFilePath(stem.c_str(), ".loom");
  const std::string replacement =
      std::string("  %bytes = index.constant ") +
      std::to_string(workspace_bytes) +
      " : offset\n"
      "  %temporary = buffer.alloca<global> align(16) %bytes : buffer\n"
      "  kernel.launch @consume(%bias, %temporary, %metadata, %origins, "
      "%arena, %tokens) : (view<1xi32>, buffer, buffer, buffer, buffer, "
      "buffer)\n"
      "  kernel.launch @select(%temporary, %metadata, %origins, %arena, "
      "%outputs)";
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      directory_ + "/advance.loom", path,
      "  kernel.launch @consume(%bias, %residual, %metadata, %origins, "
      "%arena, %tokens) : (view<1xi32>, buffer, buffer, buffer, buffer, "
      "buffer)\n"
      "  kernel.launch @select(%residual, %metadata, %origins, %arena, "
      "%outputs)",
      replacement));
  const auto provider = iree_make_cstring_view(path.c_str());
  const loom_runtime_sources_t sources = {.count = 1, .values = &provider};
  struct Compilation {
    // Owned terminal status, consumed after candidate publication.
    iree_status_t status = iree_ok_status();
    // Publishes the callback-owned candidate to the outer test thread.
    std::promise<loom_serve_text_variant_t*> ready;
  } completion;
  IREE_ASSERT_OK(loom_serve_text_model_compile_variant_async(
      model_, &sources, nullptr,
      [](void* user_data, iree_status_t status, void* variant,
         const loom_runtime_compilation_report_t*) {
        auto* completion = static_cast<Compilation*>(user_data);
        completion->status = status;
        completion->ready.set_value(
            static_cast<loom_serve_text_variant_t*>(variant));
      },
      &completion));
  std::unique_ptr<loom_serve_text_variant_t,
                  decltype(&loom_serve_text_variant_free)>
      candidate(completion.ready.get_future().get(),
                loom_serve_text_variant_free);
  IREE_ASSERT_OK(completion.status);
  *out_variant = candidate.release();
  if (out_source_path) {
    *out_source_path = path;
  }
}

iree_status_t SourceTextServiceTest::LoadWithDemand(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_text_options_t& options, iree_allocator_t host_allocator,
    loom_serve_text_model_t** out_model) {
  *out_model = nullptr;
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  struct LoadWait {
    // Registration exclusively advanced by this workspace owner.
    loom_serve_text_load_t* load = nullptr;
    // Terminal status joined with workspace progress.
    iree_status_t status = iree_ok_status();
    // Every accepted producer has retired before the model transfers.
    bool complete = false;
  } wait;
  iree_status_t status = loom_serve_text_load_allocate(
      device, pool, &options,
      [](void* payload) {
        iree_notification_post(static_cast<iree_notification_t*>(payload),
                               IREE_ALL_WAITERS);
      },
      &notification, host_allocator, &wait.load);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_workspace_await(
        loom_runtime_pool_workspace(pool), &notification,
        [](void* user_data) {
          auto* wait = static_cast<LoadWait*>(user_data);
          wait->status = loom_serve_text_load_advance(
              wait->load, LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND, &wait->complete);
          return wait->complete || !iree_status_is_ok(wait->status);
        },
        &wait);
    status = iree_status_join(status, wait.status);
    EXPECT_TRUE(wait.complete);
    *out_model = loom_serve_text_load_take_model(wait.load);
    loom_serve_text_load_free(wait.load);
  }
  iree_notification_deinitialize(&notification);
  return status;
}

void SourceTextServiceTest::CompleteResize(loom_serve_text_resize_t* resize) {
  std::unique_ptr<loom_serve_text_resize_t,
                  decltype(&loom_serve_text_resize_free)>
      owner(resize, loom_serve_text_resize_free);
  auto* workspace =
      loom_runtime_pool_workspace(loom_serve_text_model_pool(model_));
  bool admitted = false;
  loom_runtime_storage_acquisition_t* acquisition = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_acquire_resize(model_, resize, &admitted,
                                                      &acquisition));
  ASSERT_TRUE(admitted);
  IREE_ASSERT_OK(loom_runtime_test_storage_await(workspace, acquisition));
  loom_runtime_execution_frontier_t frontier;
  IREE_ASSERT_OK(
      loom_serve_text_model_submit_resize(model_, resize, &frontier));
  owner.reset();
  for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
    IREE_ASSERT_OK(loom_runtime_workspace_wait(
        workspace, frontier.semaphores[i], frontier.values[i]));
  }
  loom_serve_text_model_complete_resize(model_);
}

void SourceTextServiceTest::ResetWorkspaceBacking() {
  auto* memory_pool = loom_runtime_pool_memory(storage_owner_);
  if (!memory_pool) {
    return;
  }
  auto* workspace = loom_runtime_pool_workspace(storage_owner_);
  IREE_ASSERT_OK(loom_runtime_test_workspace_await_idle(workspace));
  iree_device_size_t retained_bytes = 0;
  IREE_ASSERT_OK(loom_runtime_workspace_trim(workspace, &retained_bytes));
  EXPECT_EQ(retained_bytes, 0u);
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(memory_pool));
  IREE_ASSERT_OK(loom_runtime_workspace_advance(workspace));
  EXPECT_EQ(loom_runtime_workspace_memory_usage(workspace).committed_bytes, 0u);
}

void SourceTextServiceTest::FreeVirtualBuffer(
    loom_runtime_virtual_buffer_t* buffer) {
  IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(buffer));
}

void SourceTextServiceTest::FillPoolLeaving(
    uint64_t headroom, loom_runtime_storage_statistics_t* filler_statistics,
    VirtualBufferOwner* out_filler, uint64_t* out_filler_bytes) {
  auto* memory_pool = loom_runtime_pool_memory(storage_owner_);
  const uint64_t limit = loom_runtime_memory_pool_limit(memory_pool);
  const uint64_t live = loom_runtime_memory_pool_live_bytes(memory_pool);
  ASSERT_GT(limit, live + headroom);
  const uint64_t filler_bytes = limit - live - headroom;
  loom_runtime_virtual_buffer_t* filler = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      memory_pool, loom_runtime_pool_state_geometry(storage_owner_),
      filler_bytes, 256, filler_statistics, &filler));
  out_filler->reset(filler);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(filler, 0, filler_bytes));
  const auto full = loom_runtime_memory_pool_statistics(memory_pool);
  EXPECT_EQ(full.committed_bytes + headroom - full.cached_bytes, limit);
  if (out_filler_bytes) {
    *out_filler_bytes = filler_bytes;
  }
}

void SourceTextServiceTest::SetUp() {
  SetUpWithListener(loom_serve_http_listener_options_default(),
                    host_allocator_);
}

void SourceTextServiceTest::SetUpWithListener(
    loom_serve_http_listener_options_t listener_options,
    iree_allocator_t listener_allocator) {
  auto application_options = loom_runtime_test_application_options_default();
  application_options.worker_count = WorkerCount();
  application_options.device_count = DeviceCount();
  if (application_options.backing == LOOM_RUNTIME_POOL_BACKING_ELASTIC) {
    application_options.memory_limit = 64 * 1024 * 1024;
  }
  loom_runtime_test_application_t* application = nullptr;
  IREE_ASSERT_OK(loom_runtime_test_application_acquire(
      &application_options, host_allocator_, &application));
  host_ = loom_runtime_test_application_host(application);
  group_ = loom_runtime_test_application_device_group(application);
  device_ = loom_runtime_test_application_device_at(application, 0);
  storage_owner_ = loom_runtime_device_group_pool_at(
      loom_runtime_test_application_device_group(application), 0);
  const char* source_path = std::getenv("LOOM_SERVE_TEST_MODEL_SOURCE");
  ASSERT_NE(source_path, nullptr);
  const std::string source = source_path;
  directory_ = source.substr(0, source.find_last_of('/'));
  IREE_ASSERT_OK(document_.Load(directory_ + "/model.json"));
  tokenizer_ = directory_ + "/tokenizer.json";
  weights_ = iree::testing::MakeTempFilePath("text_fixture", ".safetensors");
  ASSERT_NO_FATAL_FAILURE(WriteWeights(2));
  if (NeedsStandaloneModel()) {
    auto options = ModelOptions();
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
  }
  auto server_options = ServerOptions();
  IREE_ASSERT_OK(loom_serve_http_server_allocate(
      loom_runtime_host_proactor_pool(host_), &server_options, host_allocator_,
      &server_));
  listener_options.address = IREE_SV("127.0.0.1:0");
  IREE_ASSERT_OK(loom_serve_http_listener_allocate(
      server_, &listener_options, listener_allocator, &listener_));
  IREE_ASSERT_OK(http_.Initialize(server_, listener_));
}

void SourceTextServiceTest::TearDown() {
  if (http_.joinable()) {
    loom_serve_http_server_request_stop(server_);
    IREE_EXPECT_OK(http_.Join());
  }
  loom_runtime_device_group_set_observer(group_, {});
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
  loom_serve_http_server_free(server_);
  IREE_EXPECT_OK(loom_serve_text_model_free(model_));
}

}  // namespace loom_serve::testing::text
