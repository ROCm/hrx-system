// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <memory>

#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/host/reclamation.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::RegisteredSourceTextServiceTest;
using loom_serve::testing::text::SourceTextServiceTest;

class TextPrefillLimitTest
    : public RegisteredSourceTextServiceTest,
      public ::testing::WithParamInterface<loom_service_text_schedule_mode_t> {
};

TEST_P(TextPrefillLimitTest, UsesSelectedEntryPointCapacity) {
  const auto prepare =
      iree::testing::MakeTempFilePath("single_token_row_prefill", ".loom");
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(directory_ + "/prepare.loom",
                                             prepare, "func.return %prefill,",
                                             "func.return %c1_i64,"));
  auto options = ModelOptions();
  options.sources.prepare = iree_make_cstring_view(prepare.c_str());
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  Start(4, GetParam());
  const auto response = Read(Send(Request(Message("user", "abxa"), 1)));
  ASSERT_EQ(Content(response), Oracle::Complete("abxa", 1)) << response;
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  const bool packed = GetParam() == LOOM_SERVICE_TEXT_SCHEDULE_PACKED;
  EXPECT_NE(log.find(packed ? R"("scheduled_tokens":4,)"
                            : R"("scheduled_tokens":1,)"),
            std::string::npos)
      << log;
}

INSTANTIATE_TEST_SUITE_P(ExecutionModes, TextPrefillLimitTest,
                         ::testing::Values(LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
                                           LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED,
                                           LOOM_SERVICE_TEXT_SCHEDULE_MATCHED));

TEST_F(RegisteredSourceTextServiceTest,
       LongContextPublishesCapacityAndAdmitsCompleteRequests) {
  ASSERT_NO_FATAL_FAILURE(StartManaged());
  auto declaration = Declaration("fixture-text", directory_);
  const std::string field = R"("context_capacity":96)";
  const auto offset = declaration.find(field);
  ASSERT_NE(offset, std::string::npos);
  declaration.replace(offset, field.size(), R"("context_capacity":1048576)");
  const auto registered = Read(Send(declaration, "", "/v1/models/register"));
  ASSERT_EQ(registered.find("HTTP/1.1 202"), 0u) << registered;
  const auto status =
      WaitModelState("fixture-text", R"("registration":"ready")");
  EXPECT_NE(status.find(R"("context_length":1048576)"), std::string::npos);
  EXPECT_NE(status.find(R"("max_output_tokens":1048576)"), std::string::npos);

  // The request parser accepts the output count; complete-input admission
  // rejects it because the prompt also occupies the deployment's context.
  const auto rejected = Read(Send(Request(Message("user", "abxa"), 1048576)));
  EXPECT_NE(
      rejected.find("request exceeds the available context size of 1048576"),
      std::string::npos)
      << rejected;
  const auto response = Read(Send(Request(Message("user", "abxa"), 4)));
  EXPECT_EQ(Content(response), Oracle::Complete("abxa", 4));
}

TEST_F(SourceTextServiceTest, DefaultOutputFitsRemainingContext) {
  Start();
  const std::string first = Content(Read(
      Send(Request(Message("user", "abxa"), 2), "X-Loom-Session: root\r\n")));
  ASSERT_EQ(first, Oracle::Complete("abxa", 2));
  // The rendered history occupies seven positions including its delimiter.
  // With 95 input tokens, the 96-position model can select two more.
  const std::string suffix(88, 'b');
  const std::string messages = Message("user", "abxa") + "," +
                               Message("assistant", first) + "," +
                               Message("user", suffix);
  const std::string body =
      R"({"model":"fixture-text","stream":true,)"
      R"("stream_options":{"include_usage":true},"messages":[)" +
      messages + "]}";
  for (const bool retained : {true, false}) {
    const auto response =
        Read(Send(body, retained ? "X-Loom-Session: root\r\n" : ""));
    EXPECT_EQ(Content(response),
              Oracle::Complete("abxa" + first + "#" + suffix, 2));
    EXPECT_NE(response.find(R"("finish_reason":"length")"), std::string::npos);
    EXPECT_NE(response.find(R"("prompt_tokens":95)"), std::string::npos);
    EXPECT_NE(response.find(R"("completion_tokens":2)"), std::string::npos);
    if (retained) {
      EXPECT_NE(response.find(R"("cached_tokens":5)"), std::string::npos);
    }
  }
  const auto rejected = Read(Send(Request(messages, 3)));
  EXPECT_NE(rejected.find("95 input tokens and max_tokens=3 require 97"),
            std::string::npos)
      << rejected;
}

TEST_F(SourceTextServiceTest, PreparationActivatesWeightsWhenDemandArrives) {
  // Move arrival across owner turns, including turns after weight preparation
  // while recording or state initialization still owns the load. The final
  // pass finishes before demand arrives and must leave the registration cold.
  for (size_t demand_turn = 0;; ++demand_turn) {
    SCOPED_TRACE(demand_turn);
    auto* pool = loom_runtime_pool_memory(storage_owner_);
    if (pool) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    }
    const auto before = loom_runtime_pool_statistics(storage_owner_);
    const auto options = ModelOptions();
    iree_notification_t notification;
    iree_notification_initialize(&notification);
    loom_serve_text_load_t* load = nullptr;
    IREE_ASSERT_OK(loom_serve_text_load_allocate(
        device_, storage_owner_, &options,
        [](void* payload) {
          iree_notification_post(static_cast<iree_notification_t*>(payload),
                                 IREE_ALL_WAITERS);
        },
        &notification, host_allocator_, &load));
    bool complete = false;
    size_t turn = 0;
    bool demanded = false;
    while (!complete) {
      const auto ticket = iree_notification_prepare_wait(&notification);
      const uint32_t flags =
          turn++ >= demand_turn ? LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND : 0u;
      demanded |= flags != 0;
      IREE_ASSERT_OK(loom_serve_text_load_advance(load, flags, &complete));
      if (complete) {
        iree_notification_cancel_wait(&notification);
      } else {
        iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    auto* model = loom_serve_text_load_take_model(load);
    loom_serve_text_load_free(load);
    const auto parameters =
        loom_runtime_residency_snapshot(loom_serve_text_model_residency(model));
    // Warmup owns an independent invocation. Preparation does not import its
    // weight-ready dependency into the mutable-state execution timeline.
    EXPECT_FALSE(parameters.active);
    EXPECT_EQ(parameters.pin_count, 0u);
    EXPECT_EQ(parameters.activity.activations, demanded ? 1u : 0u);
    auto* row = loom_serve_text_model_row(model, 0);
    const int32_t token = Oracle::Id('a');
    IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
    Oracle reference;
    reference.Consume("a");
    EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
    EXPECT_EQ(loom_serve_text_model_parameter_activity(model).activations, 1u);
    loom_serve_text_warmup_poll(loom_serve_text_model_warmup(model));
    IREE_ASSERT_OK(
        loom_serve_text_warmup_status(loom_serve_text_model_warmup(model)));
    IREE_ASSERT_OK(loom_serve_text_model_free(model));
    iree_notification_deinitialize(&notification);
    // Model retirement releases logical ownership. Native disposal may finish
    // later and remains charged to the shared pool until its outer join.
    if (pool) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    }
    const auto after = loom_runtime_pool_statistics(storage_owner_);
    EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
    EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);
    if (!demanded) {
      break;
    }
  }
}

TEST_F(SourceTextServiceTest,
       CancellationRetiresDemandedPreparationAtEveryOwnerTurn) {
  for (size_t cancel_turn = 0;; ++cancel_turn) {
    SCOPED_TRACE(cancel_turn);
    auto* pool = loom_runtime_pool_memory(storage_owner_);
    if (pool) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    }
    const auto before = loom_runtime_pool_statistics(storage_owner_);
    const auto options = ModelOptions();
    iree_notification_t notification;
    iree_notification_initialize(&notification);
    loom_serve_text_load_t* load = nullptr;
    IREE_ASSERT_OK(loom_serve_text_load_allocate(
        device_, storage_owner_, &options,
        [](void* payload) {
          iree_notification_post(static_cast<iree_notification_t*>(payload),
                                 IREE_ALL_WAITERS);
        },
        &notification, host_allocator_, &load));
    bool complete = false;
    bool cancelled = false;
    size_t turn = 0;
    iree_status_t status = iree_ok_status();
    while (!complete) {
      const auto ticket = iree_notification_prepare_wait(&notification);
      uint32_t flags = LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND;
      // Cancellation is latched by the owner, even when later turns report
      // demand alone. It must join accepted callbacks and warmup ownership.
      if (turn++ == cancel_turn) {
        flags |= LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL;
        cancelled = true;
      }
      status = loom_serve_text_load_advance(load, flags, &complete);
      if (complete) {
        iree_notification_cancel_wait(&notification);
      } else {
        IREE_ASSERT_OK(status);
        iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    if (cancelled) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED, status);
    } else {
      IREE_EXPECT_OK(status);
    }
    auto* model = loom_serve_text_load_take_model(load);
    loom_serve_text_load_free(load);
    if (cancelled) {
      EXPECT_TRUE(loom_serve_text_model_is_retired(model));
    }
    IREE_ASSERT_OK(loom_serve_text_model_free(model));
    iree_notification_deinitialize(&notification);
    if (pool) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    }
    const auto after = loom_runtime_pool_statistics(storage_owner_);
    EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
    EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);
    if (!cancelled) {
      break;
    }
  }
}

TEST_F(SourceTextServiceTest,
       PreparedModelRemainsUsableAfterAllocatorTrimFailure) {
  struct TrimAllocator {
    // Storage provider that outlives this test's host and device group.
    iree_allocator_t backing = iree_allocator_system();
    // Explicit reclamation calls after terminal preparation.
    iree_host_size_t calls = 0;
    // External control failure injected independently of allocation/free.
    bool reject = true;
  } state;
  const iree_allocator_t allocator = {
      &state,
      [](void* self, iree_allocator_command_t command, const void* parameters,
         void** pointer) -> iree_status_t {
        auto* state = static_cast<TrimAllocator*>(self);
        if (command == IREE_ALLOCATOR_COMMAND_TRIM) {
          ++state->calls;
          if (state->reject) {
            return iree_status_from_code(IREE_STATUS_UNAVAILABLE);
          }
        }
        return state->backing.ctl(state->backing.self, command, parameters,
                                  pointer);
      },
  };
  loom_runtime_host_t* host = nullptr;
  IREE_ASSERT_OK(loom_runtime_test_host_create(2, allocator, &host));
  const std::unique_ptr<loom_runtime_host_t,
                        decltype(&loom_runtime_host_release)>
      host_owner(host, loom_runtime_host_release);
  iree_hal_driver_t* driver = nullptr;
  IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host, &driver));
  const std::unique_ptr<iree_hal_driver_t, decltype(&iree_hal_driver_release)>
      driver_owner(driver, iree_hal_driver_release);
  const auto* target = loom_runtime_test_device();
  const loom_runtime_device_options_t device_options = {
      .driver = driver,
      .uri = target->device_uri,
  };
  loom_runtime_device_group_t* group = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(host, 1, &device_options,
                                                    allocator, &group));
  const auto release_group = [](loom_runtime_device_group_t* group) {
    IREE_EXPECT_OK(loom_runtime_device_group_free(group));
  };
  const std::unique_ptr<loom_runtime_device_group_t, decltype(release_group)>
      group_owner(group, release_group);
  const bool elastic =
      target->service_backing == LOOM_RUNTIME_POOL_BACKING_ELASTIC;
  const loom_runtime_pool_options_t pool_options = {
      .elastic = elastic,
      .weight_slab_size = 2 * 1024 * 1024,
      .state_slab_size = 2 * 1024 * 1024,
      .memory_limit = elastic ? 64 * 1024 * 1024u : 0,
  };
  loom_runtime_pool_t* pool = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group, {.name = IREE_SV("reclamation"), .device_mask = 1}, &pool_options,
      &pool));
  auto* device = loom_runtime_device_group_at(group, 0);
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  const auto wake = [](void* payload) {
    iree_notification_post(static_cast<iree_notification_t*>(payload),
                           IREE_ALL_WAITERS);
  };
  const auto options = ModelOptions();
  for (const bool reject : {true, false}) {
    SCOPED_TRACE(reject);
    state.reject = reject;
    const auto trim_count = state.calls;
    loom_serve_text_load_t* load = nullptr;
    IREE_ASSERT_OK(loom_serve_text_load_allocate(
        device, pool, &options, wake, &notification, allocator, &load));
    struct LoadWait {
      // Borrowed load advanced by this pool's exclusive outer owner.
      loom_serve_text_load_t* load;
      // Owned load result joined with physical allocation progress.
      iree_status_t status = iree_ok_status();
      // Terminal preparation and accepted consumer retirement have completed.
      bool complete = false;
    } wait{load};
    iree_status_t status = loom_runtime_workspace_await(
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
    EXPECT_EQ(state.calls, trim_count);
    auto* model = loom_serve_text_load_take_model(load);
    loom_serve_text_load_free(load);
    EXPECT_EQ(loom_serve_text_model_parameter_activity(model).activations, 1u);
    IREE_ASSERT_OK(status);
    status = loom_runtime_host_trim_compiler_idle(host, 0, iree_time_now());
    if (reject) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, status);
    } else {
      IREE_ASSERT_OK(status);
    }
    EXPECT_EQ(state.calls, trim_count + 1);
    // Reclamation is independent of the successfully prepared model. Its
    // executable owners survive both a successful and failed allocator hint.
    auto* row = loom_serve_text_model_row(model, 0);
    const int32_t token = Oracle::Id('a');
    IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
    Oracle reference;
    reference.Consume("a");
    EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
    IREE_ASSERT_OK(loom_serve_text_model_free(model));
    if (auto* memory = loom_runtime_pool_memory(pool)) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(memory));
    }
    // Idle backing belongs to the shared pool; no model consumer may remain.
    EXPECT_FALSE(loom_runtime_pool_is_in_use(pool));
  }
  iree_notification_deinitialize(&notification);
}

TEST_F(SourceTextServiceTest,
       GroupedPreparationReclaimsAndRetainsNativeOutput) {
  loom_runtime_reclamation_t reclamation;
  IREE_ASSERT_OK(loom_runtime_reclamation_initialize(host_, 0, &reclamation));
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_runtime_reclamation_set_observer(
      &reclamation, {[](void* payload) {
                       iree_notification_post(
                           static_cast<iree_notification_t*>(payload),
                           IREE_ALL_WAITERS);
                     },
                     &notification});
  loom_serve_text_model_t* models[4] = {};
  loom_runtime_host_preparation_begin(host_);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(models) && iree_status_is_ok(status); ++i) {
    auto options = ModelOptions();
    options.prefill_capacity = 4 * (i + 1);
    options.span_capacity = i + 1;
    status = loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                            host_allocator_, &models[i]);
    bool progress = false;
    status = iree_status_join(status, loom_runtime_reclamation_advance(
                                          &reclamation, false, &progress));
    // A gap between complete models is still inside the caller's preparation
    // workflow. It cannot arm idle reclamation or submit a trimming task.
    EXPECT_FALSE(loom_runtime_reclamation_is_pending(&reclamation));
    EXPECT_EQ(loom_runtime_host_compiler_idle_deadline(host_, 0),
              IREE_TIME_INFINITE_FUTURE);
  }
  loom_runtime_host_preparation_end(host_);
  EXPECT_NE(loom_runtime_host_compiler_idle_deadline(host_, 0),
            IREE_TIME_INFINITE_FUTURE);
  for (;;) {
    const auto ticket = iree_notification_prepare_wait(&notification);
    bool progress = false;
    iree_status_t advance_status = loom_runtime_reclamation_advance(
        &reclamation, !iree_status_is_ok(status), &progress);
    status = iree_status_join(status, advance_status);
    if (!loom_runtime_reclamation_is_pending(&reclamation)) {
      iree_notification_cancel_wait(&notification);
      break;
    }
    if (progress) {
      iree_notification_cancel_wait(&notification);
    } else {
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  EXPECT_EQ(loom_runtime_host_compiler_idle_deadline(host_, 0),
            IREE_TIME_INFINITE_FUTURE);
  bool progress = false;
  status = iree_status_join(
      status, loom_runtime_reclamation_advance(&reclamation, true, &progress));
  loom_runtime_reclamation_set_observer(&reclamation, {});
  loom_runtime_reclamation_deinitialize(&reclamation);
  iree_notification_deinitialize(&notification);
  for (auto* model : models) {
    if (model && iree_status_is_ok(status)) {
      auto* row = loom_serve_text_model_row(model, 0);
      const int32_t token = Oracle::Id('a');
      status = loom_serve_text_row_prefill(row, 1, &token);
      if (iree_status_is_ok(status)) {
        Oracle reference;
        reference.Consume("a");
        EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
      }
    }
    status = iree_status_join(status, loom_serve_text_model_free(model));
  }
  IREE_ASSERT_OK(status);
}

TEST_F(RegisteredSourceTextServiceTest,
       IndependentParameterPreparationJoinsAllDomains) {
  for (const bool fail_policy : {false, true}) {
    SCOPED_TRACE(fail_policy);
    const auto package =
        iree::testing::MakeTempFilePath("text_parameter_domains");
    ASSERT_TRUE(std::filesystem::create_directory(package));
    for (const char* file : {"advance.loom", "storage.loom", "sequence.loom",
                             "control.loom", "model.json", "tokenizer.json"}) {
      ASSERT_TRUE(std::filesystem::copy_file(directory_ + "/" + file,
                                             package + "/" + file));
    }
    // Text reads through staging and a preparation kernel. Media binds the
    // same checkpoint directly. Both must be ready before the pooled epoch.
    EditNativeProvider(directory_ + "/prepare.loom", package + "/prepare.loom",
                       "func.call @parameter(%media_stage, %c0_i32, "
                       "%c0_source, %checkpoint, %policy)",
                       "%media_policy = buffer.constant "
                       "utf8(\"media-weights.loom\") : buffer\n"
                       "  func.call @parameter(%media_stage, %c0_i32, "
                       "%c0_source, %checkpoint, %media_policy)");
    EditNativeProvider(package + "/prepare.loom", package + "/prepare.loom",
                       "func.return %prefill, %c2_i32, %state",
                       "func.return %prefill, %c0_i32, %state");
    ASSERT_TRUE(std::filesystem::copy_file(directory_ + "/weights.loom",
                                           package + "/media-weights.loom"));
    if (fail_policy) {
      std::ofstream output(package + "/weights.loom");
      output << "invalid preparation policy\n";
      ASSERT_TRUE(output.good());
    } else {
      ASSERT_TRUE(std::filesystem::copy_file(
          directory_ + "/staged_weights.loom", package + "/weights.loom"));
    }
    auto* pool = loom_runtime_pool_memory(storage_owner_);
    if (pool) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    }
    const auto before = loom_runtime_pool_statistics(storage_owner_);
    auto options = ModelOptions();
    options.sources.base_directory = iree_make_cstring_view(package.c_str());
    std::vector<iree_string_view_t> providers(
        options.sources.values, options.sources.values + options.sources.count);
    if (!fail_policy) {
      providers.push_back(IREE_SV("weights.loom"));
      options.sources.values = providers.data();
      options.sources.count = providers.size();
    }
    auto status = loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_);
    if (fail_policy) {
      IREE_EXPECT_NOT_OK(status);
      EXPECT_EQ(model_, nullptr);
    } else {
      IREE_ASSERT_OK(status);
      const int32_t token = Oracle::Id('a');
      auto* row = loom_serve_text_model_row(model_, 0);
      IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
      Oracle reference;
      reference.Consume("a");
      EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
      const auto activity = loom_serve_text_model_parameter_activity(model_);
      EXPECT_EQ(activity.activations, 2u);
      EXPECT_EQ(activity.prepared_bytes, sizeof(int32_t));
    }
    status = loom_serve_text_model_free(model_);
    model_ = nullptr;
    IREE_ASSERT_OK(status);
    if (pool) {
      IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    }
    const auto after = loom_runtime_pool_statistics(storage_owner_);
    EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
    EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);
  }
}

TEST_F(RegisteredSourceTextServiceTest, InvalidLaterPublicationCommitsNoRows) {
  const auto control =
      iree::testing::MakeTempFilePath("invalid_text_publication", ".loom");
  ASSERT_NO_FATAL_FAILURE(
      EditNativeProvider(directory_ + "/control.loom", control,
                         "view.store %selected_count, %published[%i, 2]",
                         "view.store %consumed, %published[%i, 2]"));
  auto options = ModelOptions();
  options.sources.control = iree_make_cstring_view(control.c_str());
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  const int32_t inputs[] = {Oracle::Id('a'), Oracle::Id('b')};
  const loom_serve_text_span_t spans[] = {
      {3, 1, inputs, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
      {0, 2, inputs, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
  };
  loom_runtime_execution_frontier_t ready;
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(model_, 2, spans, nullptr,
                                                    nullptr, nullptr, &ready));
  for (size_t i = 0; i < IREE_ARRAYSIZE(ready.semaphores); ++i) {
    IREE_ASSERT_OK(
        loom_runtime_workspace_wait(loom_runtime_pool_workspace(storage_owner_),
                                    ready.semaphores[i], ready.values[i]));
  }
  loom_serve_text_result_t results[] = {{.output_count = 17},
                                        {.output_count = 23}};
  iree_status_t status = loom_serve_text_model_complete_epoch(model_, results);
  EXPECT_NE(iree::Status::ToString(status).find(
                "row 0 published 2 outputs with credit 1"),
            std::string::npos);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, status);
  EXPECT_EQ(results[0].output_count, 17u);
  EXPECT_EQ(results[1].output_count, 23u);
  for (const auto& span : spans) {
    EXPECT_EQ(loom_serve_text_row_position(
                  loom_serve_text_model_row(model_, span.row_index)),
              0u);
  }
}

TEST_F(SourceTextServiceTest, FailedControlCompileRetiresNativePreparation) {
  auto* pool = loom_runtime_pool_memory(storage_owner_);
  if (pool) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  const auto before = loom_runtime_pool_statistics(storage_owner_);
  const auto control =
      iree::testing::MakeTempFilePath("invalid_text_control", ".loom");
  {
    std::ofstream output(control);
    output << "invalid control program\n";
    ASSERT_TRUE(output.good());
  }
  auto options = ModelOptions();
  options.sources.control = iree_make_cstring_view(control.c_str());
  loom_serve_text_model_t* failed = nullptr;
  IREE_EXPECT_NOT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &failed));
  EXPECT_EQ(failed, nullptr);
  if (pool) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  const auto after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
  EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);

  // The failed load retires its producers without closing the shared compiler
  // host or interfering with another model's execution domain.
  auto* row = loom_serve_text_model_row(model_, 0);
  const int32_t token = Oracle::Id('a');
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle reference;
  reference.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
}

TEST_F(SourceTextServiceTest, FailedLinkRetiresAcceptedInitialization) {
  const auto package = iree::testing::MakeTempFilePath("failed_text_link");
  ASSERT_TRUE(std::filesystem::create_directory(package));
  for (const char* file :
       {"prepare.loom", "advance.loom", "storage.loom", "sequence.loom",
        "model.json", "weights.loom", "tokenizer.json"}) {
    ASSERT_TRUE(std::filesystem::copy_file(directory_ + "/" + file,
                                           package + "/" + file));
  }
  {
    std::ifstream input(directory_ + "/control.loom");
    std::string source((std::istreambuf_iterator<char>(input)), {});
    const auto offset = source.find("import(\"runner\")");
    ASSERT_NE(offset, std::string::npos);
    source.replace(offset, std::string("import(\"runner\")").size(),
                   "import(\"missing\")");
    std::ofstream output(package + "/control.loom");
    output << source;
    ASSERT_TRUE(output.good());
  }
  auto* pool = loom_runtime_pool_memory(storage_owner_);
  if (pool) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  const auto before = loom_runtime_pool_statistics(storage_owner_);
  auto options = ModelOptions();
  options.sources.base_directory = iree_make_cstring_view(package.c_str());
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  const auto wake = [](void* payload) {
    iree_notification_post(static_cast<iree_notification_t*>(payload),
                           IREE_ALL_WAITERS);
  };
  loom_serve_text_load_t* load = nullptr;
  IREE_ASSERT_OK(loom_serve_text_load_allocate(device_, storage_owner_,
                                               &options, wake, &notification,
                                               host_allocator_, &load));
  bool complete = false;
  iree_status_t status = iree_ok_status();
  while (!complete) {
    const auto ticket = iree_notification_prepare_wait(&notification);
    status = loom_serve_text_load_advance(
        load, LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND, &complete);
    if (complete) {
      iree_notification_cancel_wait(&notification);
    } else {
      IREE_ASSERT_OK(status);
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  EXPECT_NE(
      iree::Status::ToString(status).find("requires missing module 'missing'"),
      std::string::npos);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, status);
  auto* partial = loom_serve_text_load_take_model(load);
  EXPECT_EQ(loom_serve_text_model_parameter_activity(partial).activations, 1u);
  loom_serve_text_load_free(load);
  loom_serve_text_model_retire(partial, wake, &notification);
  EXPECT_TRUE(iree_notification_await(
      &notification,
      [](void* payload) {
        return loom_serve_text_model_is_retired(
            static_cast<loom_serve_text_model_t*>(payload));
      },
      partial, iree_infinite_timeout()));
  IREE_ASSERT_OK(loom_serve_text_model_free_retired(partial));
  iree_notification_deinitialize(&notification);
  if (pool) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  const auto after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
  EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);
  auto* row = loom_serve_text_model_row(model_, 0);
  const int32_t token = Oracle::Id('a');
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle reference;
  reference.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
}

TEST_F(SourceTextServiceTest, MissingCheckpointFailsBeforeParameterPlacement) {
  auto* pool = loom_runtime_pool_memory(storage_owner_);
  if (pool) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  const auto before = loom_runtime_pool_statistics(storage_owner_);
  auto options = ModelOptions();
  const auto missing = iree::testing::MakeTempFilePath("missing_checkpoint");
  ASSERT_FALSE(std::filesystem::exists(missing));
  options.weights_path = iree_make_cstring_view(missing.c_str());
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_serve_text_load_t* load = nullptr;
  IREE_ASSERT_OK(loom_serve_text_load_allocate(
      device_, storage_owner_, &options,
      [](void* payload) {
        iree_notification_post(static_cast<iree_notification_t*>(payload),
                               IREE_ALL_WAITERS);
      },
      &notification, host_allocator_, &load));
  bool complete = false;
  iree_status_t status = iree_ok_status();
  while (!complete) {
    const auto ticket = iree_notification_prepare_wait(&notification);
    status = loom_serve_text_load_advance(
        load, LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND, &complete);
    if (complete) {
      iree_notification_cancel_wait(&notification);
    } else {
      IREE_ASSERT_OK(status);
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, status);
  auto* partial = loom_serve_text_load_take_model(load);
  const auto parameters = loom_serve_text_model_weight_statistics(partial);
  EXPECT_EQ(parameters.reserved_bytes, 0u);
  EXPECT_EQ(parameters.committed_bytes, 0u);
  EXPECT_EQ(loom_serve_text_model_parameter_activity(partial).activations, 0u);
  loom_serve_text_load_free(load);
  EXPECT_TRUE(loom_serve_text_model_is_retired(partial));
  IREE_ASSERT_OK(loom_serve_text_model_free_retired(partial));
  iree_notification_deinitialize(&notification);
  if (pool) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  const auto after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
  EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);
  // The failed preparation did not retire shared queues or existing models.
  auto* row = loom_serve_text_model_row(model_, 0);
  const int32_t token = Oracle::Id('a');
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle reference;
  reference.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
}

class PooledTextServiceTest
    : public SourceTextServiceTest,
      public ::testing::WithParamInterface<iree_host_size_t> {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.pool_capacity = GetParam();
    return options;
  }
};

class WideCohortTextServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.context_capacity = 256;
    options.pool_capacity = 4096;
    options.row_count = 257;
    options.prefill_capacity = 256;
    options.span_capacity = 129;
    return options;
  }
};

class GrowingTextServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    const auto application_options =
        loom_runtime_test_application_options_default();
    const loom_runtime_pool_options_t pool_options = {
        .elastic =
            application_options.backing == LOOM_RUNTIME_POOL_BACKING_ELASTIC,
        .weight_slab_size = application_options.slab_size,
        .state_slab_size = application_options.slab_size,
    };
    const std::string name =
        "growth" + std::to_string(loom_runtime_device_group_pool_count(group_));
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {iree_make_cstring_view(name.c_str()), 1}, &pool_options,
        &pool_));
    const auto options = ModelOptions();
    IREE_ASSERT_OK(loom_serve_text_model_allocate(device_, pool_, &options,
                                                  host_allocator_, &model_));
    EXPECT_EQ(loom_serve_text_model_pool(model_), pool_);
    EXPECT_EQ(
        loom_runtime_residency_cache(loom_serve_text_model_residency(model_)),
        loom_runtime_pool_residency_cache(pool_));
  }

  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.context_capacity = 256;
    options.pool_capacity = 4096;
    options.prefill_capacity = 4096;
    options.span_capacity = 129;
    return options;
  }

  // Explicit storage owner independent of the execution device's default pool.
  loom_runtime_pool_t* pool_ = nullptr;
};

TEST_F(GrowingTextServiceTest, GrowthKeepsLiveHistoriesHandlesAndCheckpoints) {
  const auto default_before = loom_runtime_pool_statistics(storage_owner_);
  std::vector<Oracle> references(129);
  auto* original = loom_serve_text_model_row(model_, 0);
  const int32_t prompt[] = {0, 1, 2};
  IREE_ASSERT_OK(loom_serve_text_row_prefill(original, 3, prompt));
  references[0].Consume("abx");
  loom_serve_text_checkpoint_t* checkpoint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(original, &checkpoint));
  ASSERT_NE(checkpoint, nullptr);
  const auto activity = loom_serve_text_model_parameter_activity(model_);
  for (size_t capacity : {17u, 129u}) {
    const auto previous_count = loom_serve_text_model_row_count(model_);
    const auto previous = loom_serve_text_model_memory_statistics(model_);
    loom_serve_text_resize_t* resize = nullptr;
    IREE_ASSERT_OK(
        loom_serve_text_model_prepare_resize(model_, capacity, &resize));
    ASSERT_NE(resize, nullptr);
    // The worker prepares host state only. Pool accounting and visible model
    // ownership remain unchanged until the serialized owner submits growth.
    EXPECT_EQ(loom_serve_text_model_row_count(model_), previous_count);
    EXPECT_EQ(loom_serve_text_model_row(model_, 0), original);
    const auto prepared = loom_serve_text_model_memory_statistics(model_);
    EXPECT_EQ(prepared.reserved_bytes, previous.reserved_bytes);
    EXPECT_EQ(prepared.committed_bytes, previous.committed_bytes);
    EXPECT_EQ(prepared.pending_bytes, previous.pending_bytes);
    EXPECT_EQ(prepared.releasing_bytes, previous.releasing_bytes);
    EXPECT_EQ(prepared.released_bytes, previous.released_bytes);
    loom_runtime_execution_frontier_t frontier;
    auto status =
        loom_serve_text_model_submit_resize(model_, resize, &frontier);
    loom_serve_text_resize_free(resize);
    IREE_ASSERT_OK(status);
    for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
      IREE_ASSERT_OK(loom_runtime_workspace_wait(
          loom_runtime_pool_workspace(pool_), frontier.semaphores[i],
          frontier.values[i]));
    }
    loom_serve_text_model_complete_resize(model_);
    EXPECT_EQ(loom_serve_text_model_row_count(model_), capacity);
    EXPECT_EQ(loom_serve_text_model_row(model_, 0), original);
    EXPECT_EQ(loom_serve_text_model_memory_statistics(model_).committed_bytes,
              previous.committed_bytes);
    std::vector<int32_t> tokens(capacity);
    std::vector<loom_serve_text_span_t> spans(capacity);
    for (size_t i = 0; i < capacity; ++i) {
      tokens[i] = i % 3;
      references[i].Consume(tokens[i]);
      spans[i] = {i, 1, &tokens[i], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT};
    }
    IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, capacity, spans.data()));
    for (size_t i = 0; i < capacity; ++i) {
      EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, i)),
                references[i].Predict())
          << i;
    }
  }
  auto* fork = loom_serve_text_model_row(model_, 128);
  IREE_ASSERT_OK(loom_serve_text_row_reset(fork));
  bool restored = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_restore(fork, checkpoint, &restored));
  ASSERT_TRUE(restored);
  Oracle fork_reference;
  fork_reference.Consume("abx");
  EXPECT_EQ(loom_serve_text_row_token(fork), fork_reference.Predict());
  IREE_ASSERT_OK(loom_serve_text_row_decode(fork));
  fork_reference.Consume(fork_reference.Predict());
  EXPECT_EQ(loom_serve_text_row_token(fork), fork_reference.Predict());
  EXPECT_EQ(loom_serve_text_row_token(original), references[0].Predict());
  loom_serve_text_checkpoint_release(checkpoint);
  const auto after = loom_serve_text_model_parameter_activity(model_);
  EXPECT_EQ(after.activations, activity.activations);
  EXPECT_EQ(after.read_bytes, activity.read_bytes);
  const auto default_after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(default_after.storage.bytes_reserved,
            default_before.storage.bytes_reserved);
  EXPECT_EQ(default_after.retained.reserved_bytes,
            default_before.retained.reserved_bytes);
}

TEST_F(WideCohortTextServiceTest, WideEpochsPreserveSparseResidentsAndForks) {
  constexpr size_t kCount = 129;
  std::vector<Oracle> references(kCount);
  std::vector<int32_t> tokens(2 * kCount);
  std::vector<loom_serve_text_span_t> spans(kCount);
  for (size_t epoch = 0; epoch < 3; ++epoch) {
    for (size_t i = 0; i < kCount; ++i) {
      const size_t row = 256 - 2 * i;
      const size_t count = epoch ? 1 : 1 + i % 2;
      tokens[2 * i] = epoch ? references[i].Predict() : i % 3;
      tokens[2 * i + 1] = (i + 1) % 3;
      for (size_t j = 0; j < count; ++j) {
        references[i].Consume(tokens[2 * i + j]);
      }
      spans[i] = {row, count, &tokens[2 * i],
                  LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT};
    }
    const loom_serve_text_span_t duplicate[] = {spans[0], spans[0]};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_model_epoch(model_, 2, duplicate));
    IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, kCount, spans.data()));
    for (size_t i = 0; i < kCount; ++i) {
      EXPECT_EQ(loom_serve_text_row_token(
                    loom_serve_text_model_row(model_, spans[i].row_index)),
                references[i].Predict());
    }
  }

  // Retained identity 256 forks into 255, neither a bit in a machine word nor
  // an ordinal in the previous cohort. Each writer must detach shared state.
  auto* original = loom_serve_text_model_row(model_, 256);
  auto* fork = loom_serve_text_model_row(model_, 255);
  loom_serve_text_checkpoint_t* checkpoint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(original, &checkpoint));
  ASSERT_NE(checkpoint, nullptr);
  bool restored = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_restore(fork, checkpoint, &restored));
  ASSERT_TRUE(restored);
  const int32_t a = 0, b = 1;
  const loom_serve_text_span_t branches[] = {
      {255, 1, &a, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
      {256, 1, &b, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT}};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 2, branches));
  Oracle fork_reference = references[0];
  fork_reference.Consume(a);
  references[0].Consume(b);
  EXPECT_EQ(loom_serve_text_row_token(fork), fork_reference.Predict());
  EXPECT_EQ(loom_serve_text_row_token(original), references[0].Predict());
  loom_serve_text_checkpoint_release(checkpoint);
  for (size_t i = 0; i < 257; ++i) {
    IREE_ASSERT_OK(
        loom_serve_text_row_reset(loom_serve_text_model_row(model_, i)));
  }
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 4096u);
}

INSTANTIATE_TEST_SUITE_P(PoolCapacity, PooledTextServiceTest,
                         ::testing::Values(iree_host_size_t{256},
                                           iree_host_size_t{4194308},
                                           iree_host_size_t{32 * 1024 * 1024}));

TEST_P(PooledTextServiceTest, ChunkingRowsAndForksMatchDenseOracle) {
  const std::string prompt = "abxabbaaxbabx";
  std::vector<int32_t> tokens;
  for (char character : prompt) {
    tokens.push_back(Oracle::Id(character));
  }
  Oracle reference;
  reference.Consume(prompt);
  auto* full = loom_serve_text_model_row(model_, 0);
  auto* chunks = loom_serve_text_model_row(model_, 1);
  IREE_ASSERT_OK(
      loom_serve_text_row_prefill(full, tokens.size(), tokens.data()));
  for (size_t offset = 0; offset < tokens.size(); offset += 3) {
    IREE_ASSERT_OK(loom_serve_text_row_prefill(
        chunks, std::min<size_t>(3, tokens.size() - offset),
        tokens.data() + offset));
  }
  EXPECT_EQ(loom_serve_text_row_token(full), reference.Predict());
  EXPECT_EQ(loom_serve_text_row_token(chunks), reference.Predict());
  loom_serve_text_checkpoint_t* checkpoint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(full, &checkpoint));
  ASSERT_NE(checkpoint, nullptr);
  auto* fork = loom_serve_text_model_row(model_, 2);
  bool restored = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_restore(fork, checkpoint, &restored));
  ASSERT_TRUE(restored);
  const auto before = loom_serve_text_model_pool_usage(model_);
  const int32_t a = 0;
  const int32_t b = 1;
  const loom_serve_text_span_t spans[] = {
      {0, 1, &a, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
      {2, 1, &b, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
  };
  IREE_ASSERT_OK(
      loom_serve_text_model_epoch(model_, IREE_ARRAYSIZE(spans), spans));
  Oracle branch = reference;
  reference.Consume(a);
  branch.Consume(b);
  EXPECT_EQ(loom_serve_text_row_token(full), reference.Predict());
  EXPECT_EQ(loom_serve_text_row_token(fork), branch.Predict());
  // Both writers detach the pinned partial page; the immutable endpoint stays.
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available + 8,
            before.available);
  IREE_ASSERT_OK(
      loom_serve_text_row_try_restore(chunks, checkpoint, &restored));
  ASSERT_TRUE(restored);
  IREE_ASSERT_OK(loom_serve_text_row_prefill(chunks, 1, &b));
  EXPECT_EQ(loom_serve_text_row_token(chunks), branch.Predict());
  loom_serve_text_checkpoint_release(checkpoint);
  for (size_t i = 0; i < 4; ++i) {
    IREE_ASSERT_OK(
        loom_serve_text_row_reset(loom_serve_text_model_row(model_, i)));
  }
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, GetParam());
}

TEST_P(PooledTextServiceTest, KnownInputCheckpointsPreserveNoPrediction) {
  const std::string prompt = "abxabbaaxba";
  std::vector<int32_t> tokens;
  for (char character : prompt) {
    tokens.push_back(Oracle::Id(character));
  }
  auto* row = loom_serve_text_model_row(model_, 0);
  const loom_serve_text_span_t prefix = {0, tokens.size(), tokens.data(), 0};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &prefix));
  EXPECT_EQ(loom_serve_text_row_position(row), 11u);
  loom_runtime_execution_frontier_t frontier;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_row_submit_decode(row, &frontier));

  loom_serve_text_checkpoint_t* checkpoint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_row_try_pin(row, &checkpoint));
  ASSERT_NE(checkpoint, nullptr);

  // The next ID belongs to the caller, not a local prediction. Consuming it
  // advances retained state without making the row eligible for decoding.
  const int32_t b = Oracle::Id('b');
  const loom_serve_text_span_t append = {0, 1, &b, 0};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &append));
  EXPECT_EQ(loom_serve_text_row_position(row), 12u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_row_submit_decode(row, &frontier));

  auto* fork = loom_serve_text_model_row(model_, 1);
  bool restored = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_restore(fork, checkpoint, &restored));
  ASSERT_TRUE(restored);
  EXPECT_EQ(loom_serve_text_row_position(fork), 11u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_row_submit_decode(fork, &frontier));

  // An explicit later selection observes the independently evolved states.
  const int32_t x = Oracle::Id('x');
  const loom_serve_text_span_t branches[] = {
      {0, 1, &x, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
      {1, 1, &b, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
  };
  IREE_ASSERT_OK(
      loom_serve_text_model_epoch(model_, IREE_ARRAYSIZE(branches), branches));
  Oracle reference;
  reference.Consume(prompt + "bx");
  Oracle branch;
  branch.Consume(prompt + "b");
  EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
  EXPECT_EQ(loom_serve_text_row_token(fork), branch.Predict());
  EXPECT_EQ(loom_serve_text_row_position(row), 13u);
  EXPECT_EQ(loom_serve_text_row_position(fork), 12u);

  // Restoring over a selected row must clear its old prediction as well.
  IREE_ASSERT_OK(loom_serve_text_row_try_restore(row, checkpoint, &restored));
  ASSERT_TRUE(restored);
  EXPECT_EQ(loom_serve_text_row_position(row), 11u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_row_submit_decode(row, &frontier));
  loom_serve_text_checkpoint_release(checkpoint);
  IREE_ASSERT_OK(loom_serve_text_row_reset(row));
  IREE_ASSERT_OK(loom_serve_text_row_reset(fork));
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, GetParam());
}

TEST_F(SourceTextServiceTest, RejectsPoolOutsideSourceIntegerRepresentation) {
  if (sizeof(iree_host_size_t) < sizeof(uint64_t)) {
    GTEST_SKIP() << "host token counts already fit signed i64";
  }
  auto options = ModelOptions();
  options.pool_capacity =
      static_cast<iree_host_size_t>(uint64_t{INT64_MAX} + 1);
  loom_serve_text_model_t* rejected = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &rejected));
  EXPECT_EQ(rejected, nullptr);
}

TEST_F(SourceTextServiceTest, PoolByteLimitDerivesLogicalAddressability) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 0;
  options.cache_limit_bytes = 65536;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  const auto usage = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(usage.block_size, 4u);
  EXPECT_EQ(usage.capacity, 16384u);
  EXPECT_EQ(usage.available, usage.capacity);
}

TEST_F(SourceTextServiceTest, PoolByteLimitMustFitOneContext) {
  auto options = ModelOptions();
  options.pool_capacity = 0;
  options.cache_limit_bytes = 383;
  loom_serve_text_model_t* rejected = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &rejected));
  EXPECT_EQ(rejected, nullptr);
}

TEST_F(SourceTextServiceTest, PoolReservationLimitBoundsLogicalAddressability) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 0;
  options.cache_limit_bytes = 65536;
  options.cache_reservation_limit_bytes = 32768;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  const auto usage = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(usage.block_size, 4u);
  EXPECT_EQ(usage.capacity, 5632u);
  EXPECT_EQ(usage.available, usage.capacity);

  // An explicit pool one page larger must exceed the same reservation limit.
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  options.cache_limit_bytes = 0;
  options.pool_capacity = usage.capacity + usage.block_size;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &model_));
  EXPECT_EQ(model_, nullptr);
}

TEST_F(SourceTextServiceTest, PoolReservationLimitMustFitOneContext) {
  auto options = ModelOptions();
  options.pool_capacity = 0;
  options.cache_limit_bytes = 65536;
  options.cache_reservation_limit_bytes = 10751;
  loom_serve_text_model_t* rejected = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &rejected));
  EXPECT_EQ(rejected, nullptr);
}

TEST_F(SourceTextServiceTest,
       PoolReservationLimitRetainsAutomaticCacheHeadroom) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 0;
  options.cache_limit_bytes = 65536;
  options.cache_reservation_limit_bytes = 32768;
  options.cache = {
      .target_bytes = 4096,
      .session_capacity = LOOM_SERVE_TEXT_CACHE_AUTOMATIC,
  };
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).capacity, 4608u);
  EXPECT_EQ(loom_serve_text_model_cache_selection(model_).target_bytes, 4096u);
}

TEST_F(SourceTextServiceTest, AutomaticEndpointsRequirePooledStorage) {
  auto options = ModelOptions();
  options.pool_capacity = 0;
  options.checkpoint_capacity = 0;
  options.cache = {
      .target_bytes = 1024,
      .session_capacity = LOOM_SERVE_TEXT_CACHE_AUTOMATIC,
  };
  loom_serve_text_load_t* rejected = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_load_allocate(device_, storage_owner_, &options, nullptr,
                                    nullptr, host_allocator_, &rejected));
  EXPECT_EQ(rejected, nullptr);
  loom_serve_text_load_free(rejected);
}

TEST_F(SourceTextServiceTest, WideSourceEpochsRetainExactHttpHistory) {
  for (size_t capacity : {513u, 1024u, 4097u}) {
    SCOPED_TRACE(capacity);
    IREE_ASSERT_OK(loom_serve_text_model_free(model_));
    model_ = nullptr;
    auto options = ModelOptions();
    options.prefill_capacity = capacity;
    options.context_capacity = capacity + 64;
    options.pool_capacity = 4 * ((options.context_capacity + 3) / 4 * 4);
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
    EXPECT_EQ(loom_serve_text_model_prefill_capacity(model_), capacity);
    std::vector<int32_t> tokens(capacity - 9);
    Oracle reference;
    for (size_t i = 0; i < tokens.size(); ++i) {
      tokens[i] = i % 3;
      reference.Consume(tokens[i]);
    }
    auto* full = loom_serve_text_model_row(model_, 0);
    auto* chunks = loom_serve_text_model_row(model_, 1);
    IREE_ASSERT_OK(
        loom_serve_text_row_prefill(full, tokens.size(), tokens.data()));
    for (size_t offset = 0; offset < tokens.size(); offset += 31) {
      IREE_ASSERT_OK(loom_serve_text_row_prefill(
          chunks, std::min<size_t>(31, tokens.size() - offset),
          tokens.data() + offset));
    }
    EXPECT_EQ(loom_serve_text_row_token(full), reference.Predict());
    EXPECT_EQ(loom_serve_text_row_token(chunks), reference.Predict());

    // The decode row and a fresh long prefill fill the same wide epoch.
    const int32_t pending = loom_serve_text_row_token(full);
    tokens.resize(capacity - 1, 1);
    const loom_serve_text_span_t spans[] = {
        {0, 1, &pending, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
        {2, tokens.size(), tokens.data(), LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
    };
    IREE_ASSERT_OK(
        loom_serve_text_model_epoch(model_, IREE_ARRAYSIZE(spans), spans));
    reference.Consume(pending);
    EXPECT_EQ(loom_serve_text_row_token(full), reference.Predict());
    Oracle fresh;
    for (int32_t token : tokens) {
      fresh.Consume(token);
    }
    EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 2)),
              fresh.Predict());
    for (size_t row = 0; row < 4; ++row) {
      IREE_ASSERT_OK(
          loom_serve_text_row_reset(loom_serve_text_model_row(model_, row)));
    }
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available,
              options.pool_capacity);
  }

  // Same server binary and source package, now with a 4097-token submission
  // budget.
  Start(4097);
  std::string prompt;
  for (size_t i = 0; i < 4088; ++i) {
    prompt.push_back("abx"[i % 3]);
  }
  const int retained =
      Send(Request(Message("user", prompt), 2), "X-Loom-Session: wide\r\n");
  const int other = Send(Request(Message("user", std::string(769, 'x'))));
  const std::string first = Content(Read(retained));
  ASSERT_EQ(first, Oracle::Complete(prompt, 2));
  EXPECT_EQ(Content(Read(other)), Oracle::Complete(std::string(769, 'x'), 16));
  const std::string request =
      Request(Message("user", prompt) + "," + Message("assistant", first) +
              "," + Message("user", "bax"));
  const std::string resumed = Read(Send(request, "X-Loom-Session: wide\r\n"));
  EXPECT_EQ(Content(resumed), Oracle::Complete(prompt + first + "#bax", 16));
  EXPECT_NE(resumed.find("\"cached_tokens\":4089"), std::string::npos)
      << resumed;
  EXPECT_EQ(Content(Read(Send(request))), Content(resumed));
}

TEST_F(SourceTextServiceTest,
       SourceRejectsUnsupportedConfigurationAndUsesWeights) {
  auto options = ModelOptions();
  options.draft_depth = LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS;
  loom_serve_text_model_t* unsupported = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &unsupported));
  EXPECT_EQ(unsupported, nullptr);
  options.draft_depth = 0;
  options.options = IREE_SV("{\"unknown\":true}");
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &unsupported));
  EXPECT_EQ(unsupported, nullptr);
  options.options = IREE_SV("{}");
  options.pool_capacity = 0;
  options.checkpoint_capacity = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &unsupported));
  EXPECT_EQ(unsupported, nullptr);
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  ASSERT_NO_FATAL_FAILURE(WriteWeights(7));
  options = ModelOptions();
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  Start();
  const std::string prompt = "axb";
  const std::string actual =
      Content(Read(Send(Request(Message("user", prompt)))));
  EXPECT_EQ(actual, Oracle::Complete(prompt, 16, 7));
  EXPECT_NE(actual, Oracle::Complete(prompt, 16, 2));
}

TEST_F(SourceTextServiceTest, UnusedCheckpointsDoNotAllocateContextMaps) {
  struct Allocations {
    // Largest permitted allocation; zero injects a pin-time host failure.
    std::atomic<uint64_t> maximum_bytes = 64 * 1024 * 1024;
    // Oversized byte extent rejected without allocating its payload.
    std::atomic<uint64_t> rejected_bytes = 0;
    // Successful allocations still owned by the native model load.
    std::atomic<int64_t> live_count = 0;
  } allocations;
  const iree_allocator_t allocator = {
      &allocations,
      [](void* user_data, iree_allocator_command_t command, const void* params,
         void** inout_pointer) -> iree_status_t {
        auto* allocations = static_cast<Allocations*>(user_data);
        if (command != IREE_ALLOCATOR_COMMAND_FREE) {
          const auto length =
              static_cast<const iree_allocator_alloc_params_t*>(params)
                  ->byte_length;
          if (length > allocations->maximum_bytes.load()) {
            allocations->rejected_bytes.store(length);
            return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
          }
        }
        const bool had_pointer = (command == IREE_ALLOCATOR_COMMAND_FREE ||
                                  command == IREE_ALLOCATOR_COMMAND_REALLOC) &&
                                 *inout_pointer != nullptr;
        const auto delegate = iree_allocator_system();
        iree_status_t status =
            delegate.ctl(delegate.self, command, params, inout_pointer);
        if (iree_status_is_ok(status)) {
          if (command == IREE_ALLOCATOR_COMMAND_FREE) {
            allocations->live_count.fetch_sub(had_pointer ? 1 : 0);
          } else if (command != IREE_ALLOCATOR_COMMAND_REALLOC ||
                     !had_pointer) {
            allocations->live_count.fetch_add(*inout_pointer ? 1 : 0);
          }
        }
        return status;
      },
  };
  auto options = ModelOptions();
  options.context_capacity = 262144;
  options.pool_capacity = 262144;
  // Four-token pages permit 65536 map entries per checkpoint. Reserving those
  // entries for every unused endpoint would request 4 GiB or more at load.
  int64_t small_capacity_allocations = 0;
  for (const iree_host_size_t count : {2u, 16384u, 65536u, 65537u}) {
    SCOPED_TRACE(count);
    options.checkpoint_capacity = count;
    allocations.rejected_bytes.store(0);
    loom_serve_text_model_t* model = nullptr;
    IREE_ASSERT_OK(loom_serve_text_model_allocate(device_, storage_owner_,
                                                  &options, allocator, &model));
    if (count == 2) {
      small_capacity_allocations = allocations.live_count.load();
    } else {
      EXPECT_LE(allocations.live_count.load(), small_capacity_allocations);
    }
    const int32_t tokens[] = {0, 1, 2, 0};
    auto* row = loom_serve_text_model_row(model, 0);
    IREE_ASSERT_OK(
        loom_serve_text_row_prefill(row, IREE_ARRAYSIZE(tokens), tokens));
    Oracle reference;
    reference.Consume("abxa");
    loom_serve_text_checkpoint_t* checkpoint = nullptr;
    EXPECT_EQ(allocations.rejected_bytes.load(), 0);
    allocations.maximum_bytes.store(0);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          loom_serve_text_row_try_pin(row, &checkpoint));
    EXPECT_EQ(checkpoint, nullptr);
    EXPECT_GT(allocations.rejected_bytes.load(), 0);
    allocations.maximum_bytes.store(64 * 1024 * 1024);
    allocations.rejected_bytes.store(0);
    IREE_ASSERT_OK(loom_serve_text_row_try_pin(row, &checkpoint));
    ASSERT_NE(checkpoint, nullptr);
    IREE_ASSERT_OK(loom_serve_text_row_decode(row));
    bool restored = false;
    IREE_ASSERT_OK(loom_serve_text_row_try_restore(row, checkpoint, &restored));
    ASSERT_TRUE(restored);
    EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
    loom_serve_text_checkpoint_release(checkpoint);
    IREE_EXPECT_OK(loom_serve_text_model_free(model));
    EXPECT_EQ(allocations.rejected_bytes.load(), 0);
    EXPECT_EQ(allocations.live_count.load(), 0);
  }
}

TEST_F(SourceTextServiceTest, RejectsImagesWithoutProjection) {
  Start();
  const std::string message =
      ImageMessage("a", "image/x-portable-arbitrarymap", kPam, "low", "b");
  const std::string response = Read(Send(Request(message, 2)));
  EXPECT_NE(response.find("400 Bad Request"), std::string::npos) << response;
  EXPECT_EQ(response.find("chat.completion"), std::string::npos) << response;
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "ab"), 2)))),
            Oracle::Complete("ab", 2));
}

TEST_F(SourceTextServiceTest, InputContentLimitDoesNotRetireTheModel) {
  Start();
  std::string message = R"({"role":"user","content":[)";
  for (size_t i = 0; i <= LOOM_SERVE_TEXT_CHAT_MAX_CONTENT_PART_COUNT; ++i) {
    if (i) {
      message += ",";
    }
    message += R"({"type":"text","text":"a"})";
  }
  message += "]}";
  const std::string response = Read(Send(Request(message, 2)));
  EXPECT_NE(response.find("400 Bad Request"), std::string::npos) << response;
  EXPECT_NE(response.find("ordered content parts"), std::string::npos)
      << response;
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "ab"), 2)))),
            Oracle::Complete("ab", 2));
}

// The fixture renders no tool calls and parses none. Let it render any call and
// parse one generated block holding two functions with the native XML codec.
TEST_F(SourceTextServiceTest, XmlToolCallBlockReturnsEachFunction) {
  const auto rendered =
      iree::testing::MakeTempFilePath("xml_tool_render", ".loom");
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      directory_ + "/control.loom", rendered,
      "  func.call @require(%c0, %error) : (i32, buffer)\n", ""));
  const auto control =
      iree::testing::MakeTempFilePath("xml_tool_control", ".loom");
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      rendered, control,
      "func.def public @parse_tools(%schemas: buffer, %response: buffer, "
      "%truncated: i64) -> (buffer) {\n"
      "  %empty = buffer.constant utf8(\"[]\") : buffer\n"
      "  func.return %empty : buffer\n",
      "func.decl import(\"tools\") @parse_xml(%schemas: buffer, %text: buffer, "
      "%truncated: i64) -> (buffer)\n\n"
      "func.def public @parse_tools(%schemas: buffer, %response: buffer, "
      "%truncated: i64) -> (buffer) {\n"
      "  %generated = buffer.constant utf8(\"<tool_call>"
      "<function=get_weather></function>"
      "<function=search><parameter=query>hello</parameter></function>"
      "</tool_call>\") : buffer\n"
      "  %calls = func.call @parse_xml(%schemas, %generated, %truncated) : "
      "(buffer, buffer, i64) -> (buffer)\n"
      "  func.return %calls : buffer\n"));
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.sources.control = iree_make_cstring_view(control.c_str());
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  Start();
  const std::string response = Read(Send(Request(Message("user", "ab"), 2)));
  ASSERT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
  ASSERT_EQ(response.find("error"), std::string::npos) << response;
  const size_t weather = response.find(
      R"("type":"function","function":{"name":"get_weather","arguments":"{}"})");
  const size_t search = response.find(
      R"("type":"function","function":{"name":"search","arguments":"{\"query\":\"hello\"}"})");
  EXPECT_NE(weather, std::string::npos);
  EXPECT_NE(search, std::string::npos);
  EXPECT_LT(weather, search);
  EXPECT_NE(response.find("data: [DONE]"), std::string::npos);
}

}  // namespace
