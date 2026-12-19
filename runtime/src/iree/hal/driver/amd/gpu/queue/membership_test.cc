// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/membership.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <semaphore>
#include <thread>

#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/hal/driver/amd/gpu/profile.h"
#include "iree/hal/driver/amd/gpu/queue/family_spec.h"
#include "iree/hal/driver/amd/gpu/tsan.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Native events coalesce signals. A counting semaphore would preserve stale
// wakes and could hide a missing notification after a source-table handoff.
class NativeEvent {
 public:
  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    waiting_ = true;
    condition_.notify_all();
    condition_.wait(lock, [&] { return signaled_; });
    signaled_ = false;
    waiting_ = false;
  }

  void Signal() {
    std::lock_guard<std::mutex> lock(mutex_);
    signaled_ = true;
    condition_.notify_all();
  }

  void AwaitIdle() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return waiting_ && !signaled_; });
  }

 private:
  // Serializes native event state and dependency observation.
  std::mutex mutex_;
  // Observes actual wait entry without elapsed-time readiness assumptions.
  std::condition_variable condition_;
  // A pending wake, consumed once regardless of how many signals preceded it.
  bool signaled_ = false;
  // Whether the sole completion worker is inside the native wait boundary.
  bool waiting_ = false;
};

// The protocol queue is a dependency. The actual membership implementation
// owns construction, worker/source handoffs, final release, and terminal joins.
class MembershipTest : public ::testing::TestWithParam<uint32_t> {
 protected:
  struct Queue {
    // Real refcounted HAL identity, destroyed by public final release.
    iree_hal_queue_t base;
    // Borrowed dependency controller, live through release and worker joins.
    MembershipTest* owner = nullptr;
    // Production membership's installed final-release callback.
    void (*release)(void*) = nullptr;
    // Borrowed stable slot passed to the release callback.
    void* release_data = nullptr;
    // Protocol admission, closed before the membership handoff.
    std::atomic<bool> closed{false};
    // Optional pause before the driver learns of final release.
    std::binary_semaphore* resume_close = nullptr;
    // Accepted-work lifetime, distinct from the first execution error.
    std::atomic<bool> idle{true};
    // Stable native coordinate supplied to the constructor.
    uint32_t ordinal = 0;
    // Installed dependency width, changed only by the mocked publisher.
    uint32_t frontier_count = 0;
    // Starting epoch inherited from the preceding coordinate owner.
    uint64_t initial_epoch = 0;
    // Native completion backing retained by the coordinate, not the queue.
    iree_hal_amd_gpu_signal_cache_t* signals = nullptr;
    // Borrowed capture selected by the membership policy.
    iree_hal_amd_gpu_profile_t* profile = nullptr;
  };

  void SetUp() override {
    context_.gpu = &gpu_;
    context_.event = reinterpret_cast<amdf_gpu_event_t*>(this);
    context_.event_sink = {[](void*, const iree_hal_device_event_t*) {},
                           nullptr};
    gpu_.event_wait = [](amdf_gpu_event_t* event, uint64_t) {
      reinterpret_cast<MembershipTest*>(event)->event_.Wait();
      return AMDF_STATUS_OK;
    };
    gpu_.event_signal = [](amdf_gpu_event_t* event) {
      reinterpret_cast<MembershipTest*>(event)->event_.Signal();
      return AMDF_STATUS_OK;
    };
    vtable_.destroy = [](iree_hal_queue_t* base) {
      auto* queue = reinterpret_cast<Queue*>(base);
      if (queue->release) {
        reinterpret_cast<const iree_hal_amd_gpu_queue_family_t*>(
            base->queue_family)
            ->lifecycle->close(base);
        queue->release(queue->release_data);
        return;
      }
      ++queue->owner->destroyed_;
      delete queue;
    };
    lifecycle_ = {
        .close =
            [](iree_hal_queue_t* base) {
              auto* queue = reinterpret_cast<Queue*>(base);
              queue->closed = true;
              queue->owner->closed_.release();
              if (queue->resume_close) {
                queue->resume_close->acquire();
              }
            },
        .is_closed =
            [](iree_hal_queue_t* base) {
              return reinterpret_cast<Queue*>(base)->closed.load();
            },
        .is_idle =
            [](iree_hal_queue_t* base) {
              auto* queue = reinterpret_cast<Queue*>(base);
              const bool idle = queue->idle.load();
              if (!idle) {
                queue->owner->busy_.release();
              } else if (queue->owner->observe_idle_) {
                queue->owner->observe_idle_();
              }
              return idle;
            },
        .is_host_idle = [](iree_hal_queue_t*) { return true; },
        .try_inactivate =
            [](iree_hal_queue_t* base, amdf_status_t* out_status) {
              auto* queue = reinterpret_cast<Queue*>(base);
              if (queue->owner->inactivate_) {
                queue->owner->inactivate_(queue);
              }
              *out_status = AMDF_STATUS_OK;
              return true;
            },
        .retire_failed =
            [](iree_hal_queue_t* base, iree_status_code_t) {
              reinterpret_cast<Queue*>(base)->idle = true;
              return true;
            },
        .shutdown =
            [](iree_hal_queue_t* base) {
              auto* queue = reinterpret_cast<Queue*>(base);
              EXPECT_TRUE(queue->idle.load());
              if (queue->owner->shutdown_) {
                queue->owner->shutdown_(queue);
              }
              ++queue->owner->shutdowns_;
              return AMDF_STATUS_OK;
            },
        .trim = [](iree_hal_queue_t*) {},
        .trim_scratch =
            [](iree_hal_queue_t* base) {
              auto* queue = reinterpret_cast<Queue*>(base);
              if (queue->owner->trim_) {
                queue->owner->trim_(queue);
              }
              return AMDF_STATUS_OK;
            },
        .try_set_profile =
            [](iree_hal_queue_t* base, iree_hal_amd_gpu_profile_t* profile,
               iree_status_t* out_status) {
              auto* queue = reinterpret_cast<Queue*>(base);
              *out_status = queue->owner->profile_
                                ? queue->owner->profile_(queue, profile)
                                : iree_ok_status();
              if (iree_status_is_ok(*out_status)) {
                queue->profile = profile;
              }
              return true;
            },
        .notify_failure =
            [](iree_hal_queue_t* base) {
              auto* queue = reinterpret_cast<Queue*>(base);
              if (queue->owner->notify_) {
                queue->owner->notify_(queue);
              }
            },
        .assign_frontier = [](iree_hal_queue_t*, iree_async_frontier_tracker_t*,
                              iree_async_axis_t) {},
        .reserve_frontiers =
            [](iree_hal_queue_t* base, uint32_t count, iree_notification_t*) {
              auto* queue = reinterpret_cast<Queue*>(base);
              if (queue->owner->reserve_) {
                IREE_RETURN_IF_ERROR(queue->owner->reserve_(queue, count));
              }
              queue->frontier_count = count;
              return iree_ok_status();
            },
        .set_release =
            [](iree_hal_queue_t* base, void (*release)(void*), void* data) {
              auto* queue = reinterpret_cast<Queue*>(base);
              queue->release = release;
              queue->release_data = data;
            },
        .completed_epoch = [](iree_hal_queue_t* base) -> uint64_t {
          return reinterpret_cast<Queue*>(base)->initial_epoch + 1;
        },
        .publication_source =
            [](iree_hal_queue_t* base) {
              return iree_hal_amd_gpu_publication_source_t{
                  .publish =
                      [](void* data) {
                        auto* queue = static_cast<Queue*>(data);
                        if (queue->owner->publish_) {
                          queue->owner->publish_(queue);
                        }
                        return false;
                      },
                  .user_data = base,
              };
            },
        .completion_source =
            [](iree_hal_queue_t* base) {
              auto* queue = reinterpret_cast<Queue*>(base);
              if (queue->owner->completion_source_) {
                queue->owner->completion_source_(queue);
              }
              return iree_hal_amd_gpu_completion_source_t{
                  .fn =
                      [](void* data, amdf_status_t,
                         iree_hal_amd_gpu_completion_scope_t* scope,
                         iree_hal_amd_gpu_completion_wait_t*,
                         iree_hal_amd_gpu_completion_copy_t*) {
                        auto* queue = static_cast<Queue*>(data);
                        auto* selected = queue->owner->callout_queue_.load();
                        if (queue == (selected ? selected
                                               : &queue->owner->provisioned_) &&
                            queue->owner->run_callout_.exchange(false)) {
                          iree_hal_amd_gpu_completion_scope_unlock(scope);
                          queue->owner->callout_();
                        }
                        return false;
                      },
                  .user_data = base,
              };
            },
    };
    // This dependency has no resident recordings. Membership still uses the
    // real program registry's ordinary coordinate-growth operation.
    for (auto* programs : program_pools_) {
      programs->host_allocator = iree_allocator_system();
      programs->context = &context_;
      programs->registry.queue_count = 1;
      iree_slim_mutex_initialize(&programs->registry.mutex);
      iree_notification_initialize(&programs->registry.notification);
      iree_slim_mutex_initialize(&programs->constants.growth_mutex);
      iree_slim_mutex_initialize(&programs->constants.mutex);
    }
    membership_.context = &context_;
    membership_.host_allocator = {
        this,
        [](void* self, iree_allocator_command_t command, const void* params,
           void** inout_pointer) {
          auto* test = static_cast<MembershipTest*>(self);
          if (command != IREE_ALLOCATOR_COMMAND_FREE && test->allocate_) {
            IREE_RETURN_IF_ERROR(test->allocate_(
                static_cast<const iree_allocator_alloc_params_t*>(params)
                    ->byte_length));
          } else if (command == IREE_ALLOCATOR_COMMAND_FREE && test->free_) {
            test->free_(*inout_pointer);
          }
          const auto system = iree_allocator_system();
          return system.ctl(system.self, command, params, inout_pointer);
        },
    };
    membership_.publication = &publication_;
    membership_.completion = &completion_;
    family_spec_.flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION;
    family_spec_.provisioned_queue_count = 1;
    family_spec_.maximum_queue_count =
        IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY;
    family_.base.spec = &family_spec_;
    family_.lifecycle = &lifecycle_;
    membership_.program_pool_count = IREE_ARRAYSIZE(program_pools_);
    membership_.program_pools = program_pools_;
    family_.create = [](const iree_hal_amd_gpu_queue_family_t* family,
                        uint32_t ordinal, uint32_t, uint32_t frontier_count,
                        uint64_t initial_epoch,
                        iree_hal_amd_gpu_signal_cache_t* signals,
                        const iree_hal_queue_params_t* params,
                        iree_hal_queue_t** out_queue) {
      auto* self = static_cast<MembershipTest*>(family->user_data);
      if (self->construct_) {
        IREE_RETURN_IF_ERROR(self->construct_(ordinal));
      }
      auto* queue = new Queue;
      queue->owner = self;
      queue->ordinal = ordinal;
      queue->frontier_count = frontier_count;
      queue->initial_epoch = initial_epoch;
      queue->signals = signals;
      iree_hal_queue_initialize(&family->base, params, &self->vtable_,
                                &queue->base);
      *out_queue = &queue->base;
      return iree_ok_status();
    };
    family_.user_data = this;
    family_.live_queue_count = family_spec_.provisioned_queue_count;
    // One provisioned source establishes the device's initial coordinate.
    provisioned_.owner = this;
    provisioned_.idle = true;
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    iree_hal_queue_initialize(&family_.base, &params, &vtable_,
                              &provisioned_.base);
    provisioned_ptr_ = &provisioned_.base;
    membership_.provisioned_count = 1;
    membership_.provisioned = &provisioned_ptr_;
    iree_hal_amd_gpu_queue_membership_initialize(&membership_);
    IREE_ASSERT_OK(iree_hal_amd_gpu_publication_initialize(
        0, nullptr, {}, iree_allocator_system(), &publication_));
    IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
        &context_, 0, nullptr, 0, {}, iree_allocator_system(), &completion_));
    iree_hal_amd_gpu_failure_initialize(&context_.endpoint_info, nullptr,
                                        context_.event_sink, GetParam(),
                                        &failure_);
    membership_.failure = &failure_;
  }

  void TearDown() override {
    if (!completion_finished_) {
      FinishCompletionOwner();
    }
    iree_hal_amd_gpu_publication_deinitialize(&publication_);
    EXPECT_EQ(family_.live_queue_count, family_spec_.provisioned_queue_count);
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_deinitialize(&membership_));
    iree_hal_amd_gpu_failure_deinitialize(&failure_);
    for (auto* programs : program_pools_) {
      iree_hal_amd_gpu_program_pool_deinitialize(programs);
    }
  }

  void AwaitSlotCount(uint32_t count) {
    bool ready = false;
    while (!ready) {
      iree_slim_mutex_lock(&membership_.mutex);
      ready = membership_.slot_count == count;
      iree_slim_mutex_unlock(&membership_.mutex);
      if (!ready) {
        std::this_thread::yield();
      }
    }
  }

  // Called after final release hands each tested queue to membership. The
  // destructor runs before the worker makes the slot vacant and decrements
  // draining_count. Only queues deliberately held by the test may remain.
  void AwaitDestroyed(uint32_t count, int32_t still_draining = 0) {
    auto retired = [&] {
      return iree_atomic_load(&membership_.draining_count,
                              iree_memory_order_acquire) == still_draining;
    };
    EXPECT_TRUE(iree_notification_await(
        &membership_.notification,
        [](void* data) { return (*static_cast<decltype(retired)*>(data))(); },
        &retired, iree_infinite_timeout()));
    EXPECT_EQ(destroyed_.load(), count);
  }

  // Production starts terminal traversal from the worker after its last
  // source drain. Join it before taking over that traversal on this thread.
  void JoinCompletionWorker() {
    if (!completion_.thread) {
      return;
    }
    EXPECT_EQ(iree_hal_amd_gpu_completion_request_stop(&completion_),
              AMDF_STATUS_OK);
    iree_thread_release(completion_.thread);
    completion_.thread = nullptr;
  }

  void FinishCompletionOwner() {
    EXPECT_TRUE(
        iree_hal_amd_gpu_queue_membership_prepare_device_release(&membership_));
    JoinCompletionWorker();
    EXPECT_TRUE(
        iree_hal_amd_gpu_queue_membership_finish_device_release(&membership_));
    iree_notification_deinitialize(&completion_.callout_joined);
    iree_slim_mutex_deinitialize(&completion_.drain_mutex);
    completion_finished_ = true;
  }

  void SourceAllocationProgress(bool fail);
  void CallbackRemovalProgress(bool publication);
  void FailureDuringSourceRemoval(bool publication);

  // Native wake dependency; no GPU is accessed.
  amdf_gpu_api_t gpu_ = {};
  // Borrowed native owner and diagnostic destination.
  iree_hal_amd_gpu_context_t context_ = {};
  // Actual source-lifetime owners joined by the fixture.
  iree_hal_amd_gpu_publication_t publication_ = {};
  // Actual completion observation and sticky execution failure.
  iree_hal_amd_gpu_completion_t completion_ = {};
  // Whether the fixture performed the device owner's final completion join.
  bool completion_finished_ = false;
  // Actual membership implementation, the subject under test.
  iree_hal_amd_gpu_queue_membership_t membership_ = {};
  // Actual shared software failure deadline used by acquired release.
  iree_hal_amd_gpu_failure_t failure_ = {};
  // Empty resident-program registry used during coordinate expansion.
  iree_hal_amd_gpu_program_pool_t programs_ = {};
  // Stable catalog of recording registries sharing membership coordinates.
  iree_hal_amd_gpu_program_pool_t transfer_programs_ = {};
  // All public families participate in one stable dependency coordinate space.
  iree_hal_amd_gpu_program_pool_t* program_pools_[2] = {&programs_,
                                                        &transfer_programs_};
  // Exact mocked protocol lifecycle; native behavior is tested separately.
  iree_hal_amd_gpu_queue_lifecycle_t lifecycle_ = {};
  // Refcounted queue's ordinary public destructor dispatch.
  iree_hal_queue_vtable_t vtable_ = {};
  // Borrowed public queue-family identity.
  iree_hal_amd_gpu_queue_family_t family_ = {};
  // Immutable public count contract consumed by family admission.
  iree_hal_queue_family_spec_t family_spec_ = {};
  // One idle provisioned dependency, never publicly released.
  Queue provisioned_;
  // Borrowed provisioned array entry.
  iree_hal_queue_t* provisioned_ptr_ = nullptr;
  // Coalescing native notification shared by GPU completion and host wakes.
  NativeEvent event_;
  // Admission closure receipt, without elapsed-time readiness assumptions.
  std::counting_semaphore<> closed_{0};
  // Observation of accepted work that still requires its retirement proof.
  std::counting_semaphore<> busy_{0};
  // Completed native destruction count.
  std::atomic<uint32_t> shutdowns_{0};
  // Final host queue destructor count.
  std::atomic<uint32_t> destroyed_{0};
  // Publishes the dependency callout after its function has been initialized.
  std::atomic<bool> run_callout_{false};
  // Optional acquired source selected for the same controlled callback tail.
  std::atomic<Queue*> callout_queue_{nullptr};
  // Scripted queue callback; real membership and worker ownership surround it.
  std::function<void()> callout_;
  // Observes cold lifecycle-source queries at exact ownership boundaries.
  std::function<void(Queue*)> completion_source_;
  // Native constructor dependency, before the complete queue is returned.
  std::function<iree_status_t(uint32_t)> construct_;
  // Native shutdown dependency, after accepted work is idle.
  std::function<void(Queue*)> shutdown_;
  // Native stop dependency, with terminal traversal's lifetime ownership.
  std::function<void(Queue*)> inactivate_;
  // A protocol idle observation, before membership claims removal.
  std::function<void()> observe_idle_;
  // Failure notification dependency, borrowing a live or draining queue.
  std::function<void(Queue*)> notify_;
  // Native scratch detachment dependency, borrowing a live queue.
  std::function<void(Queue*)> trim_;
  // Cold profile transition dependency, borrowing a stable queue generation.
  std::function<iree_status_t(Queue*, iree_hal_amd_gpu_profile_t*)> profile_;
  // Native publication dependency, outside worker source-table bookkeeping.
  std::function<void(Queue*)> publish_;
  // Protocol metadata growth, including caller allocation and publisher join.
  std::function<iree_status_t(Queue*, uint32_t)> reserve_;
  // Host allocation dependency for stable coordinate and source-table storage.
  std::function<iree_status_t(iree_host_size_t)> allocate_;
  // Host storage retirement, including displaced worker source tables.
  std::function<void(void*)> free_;
};

void MembershipTest::CallbackRemovalProgress(bool publication) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* pending = nullptr;
  iree_hal_queue_t* independent = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &pending));
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &independent));
  auto* queue = reinterpret_cast<Queue*>(pending);
  const uint32_t ordinal = queue->ordinal;
  const uint32_t reusable = reinterpret_cast<Queue*>(independent)->ordinal;
  std::binary_semaphore entered{0}, resume{0};
  auto hold = [&] {
    entered.release();
    resume.acquire();
    EXPECT_TRUE(queue->idle.load());
  };
  if (publication) {
    publish_ = [&](Queue* source) {
      if (source == queue) {
        hold();
      }
    };
    iree_hal_amd_gpu_publication_notify(
        &publication_, ordinal + IREE_ARRAYSIZE(membership_.publication_tail));
  } else {
    callout_ = hold;
    callout_queue_ = queue;
    run_callout_ = true;
    EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  }
  entered.acquire();
  std::jthread releaser([&] { iree_hal_queue_release(pending); });
  closed_.acquire();
  if (!publication) {
    // This held callback is the sole completion worker itself. Final release
    // still returns immediately, and source-table growth remains independent;
    // completion-owned destruction resumes only after its current turn ends.
    releaser.join();
    EXPECT_EQ(destroyed_.load(), 0u);
    std::array<iree_hal_queue_t*, 7> added = {};
    for (auto& next : added) {
      IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
          &membership_, &family_, &params, &next));
    }
    iree_hal_queue_release(independent);
    for (auto* next : added) {
      iree_hal_queue_release(next);
    }
    EXPECT_EQ(destroyed_.load(), 0u);
    resume.release();
    AwaitDestroyed(9);
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
    return;
  }
  // Observe removal's ownership handoff, not elapsed time or thread entry.
  // The queue is idle but its last callback still owns the protocol object.
  bool disabled = false;
  while (!disabled) {
    iree_slim_mutex_lock(&publication_.sources.mutex);
    disabled =
        !publication_.sources
             .values[ordinal + IREE_ARRAYSIZE(membership_.publication_tail)]
             .publish;
    iree_slim_mutex_unlock(&publication_.sources.mutex);
    if (!disabled) {
      std::this_thread::yield();
    }
  }
  iree_hal_queue_release(independent);
  AwaitDestroyed(1, /*still_draining=*/1);
  EXPECT_EQ(family_.live_queue_count, 2u);
  iree_hal_queue_t* replacement = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &replacement));
  EXPECT_EQ(reinterpret_cast<Queue*>(replacement)->ordinal, reusable);
  // Repeated swaps and table growth must preserve the held callback's owner.
  std::array<iree_hal_queue_t*, 6> added = {};
  for (auto& next : added) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &next));
  }
  for (auto* next : added) {
    iree_hal_queue_release(next);
  }
  iree_hal_queue_release(replacement);
  AwaitDestroyed(8, /*still_draining=*/1);
  resume.release();
  releaser.join();
  AwaitDestroyed(9);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
}

void MembershipTest::FailureDuringSourceRemoval(bool publication) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  const uint32_t source_ordinal =
      queue->ordinal + IREE_ARRAYSIZE(membership_.publication_tail);
  std::binary_semaphore entered{0}, resume{0};
  auto hold = [&] {
    entered.release();
    resume.acquire();
  };
  std::jthread helper;
  if (publication) {
    publish_ = [&](Queue* source) {
      if (source == queue) {
        hold();
      }
    };
    iree_hal_amd_gpu_publication_notify(&publication_, source_ordinal);
  } else {
    event_.AwaitIdle();
    callout_ = hold;
    callout_queue_ = queue;
    run_callout_ = true;
    helper = std::jthread(
        [&] { iree_hal_amd_gpu_completion_try_drain(&completion_); });
  }
  entered.acquire();

  iree_hal_queue_release(base);
  closed_.acquire();
  bool disabled = false;
  while (!disabled) {
    if (publication) {
      iree_slim_mutex_lock(&publication_.sources.mutex);
      disabled = !publication_.sources.values[source_ordinal].publish;
      iree_slim_mutex_unlock(&publication_.sources.mutex);
    } else {
      iree_slim_mutex_lock(&completion_.drain_mutex);
      for (auto* scope = completion_.active_scopes; scope;
           scope = scope->next) {
        disabled |= !scope->fn && scope->source->user_data == queue;
      }
      iree_slim_mutex_unlock(&completion_.drain_mutex);
    }
    if (!disabled) {
      std::this_thread::yield();
    }
  }

  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  EXPECT_EQ(iree_hal_amd_gpu_completion_request_stop(&completion_),
            AMDF_STATUS_OK);
  resume.release();
  if (helper.joinable()) {
    helper.join();
  }
  JoinCompletionWorker();

  amdf_status_t status = AMDF_STATUS_OK;
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_DATA_LOSS, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_, status);
  EXPECT_EQ(shutdowns_.load(), 1u);
  EXPECT_EQ(destroyed_.load(), 1u);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
}

TEST_P(MembershipTest, RemovedPublisherDoesNotBlockIndependentMembership) {
  CallbackRemovalProgress(true);
}

TEST_P(MembershipTest, ActiveCompletionDoesNotBlockIndependentMembership) {
  CallbackRemovalProgress(false);
}

TEST_P(MembershipTest, TerminalFailureJoinsRemovedPublisher) {
  FailureDuringSourceRemoval(true);
}

TEST_P(MembershipTest, TerminalFailureJoinsRemovedCompletionHelper) {
  FailureDuringSourceRemoval(false);
}

TEST_P(MembershipTest, TerminalFailureJoinsActiveRemovedPublisherTail) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  const uint32_t source_ordinal =
      queue->ordinal + IREE_ARRAYSIZE(membership_.publication_tail);
  std::binary_semaphore entered{0}, resume{0};
  publish_ = [&](Queue* source) {
    if (source == queue) {
      entered.release();
      // Models the publication wrapper tail after its final queue access. The
      // source identity remains active even though lifecycle host state is
      // idle.
      resume.acquire();
    }
  };
  iree_hal_amd_gpu_publication_notify(&publication_, source_ordinal);
  entered.acquire();

  iree_hal_queue_release(base);
  closed_.acquire();
  while (true) {
    iree_slim_mutex_lock(&publication_.sources.mutex);
    const bool disabled = !publication_.sources.values[source_ordinal].publish;
    iree_slim_mutex_unlock(&publication_.sources.mutex);
    if (disabled) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_FALSE(iree_hal_amd_gpu_publication_source_is_joined(&publication_,
                                                             source_ordinal));

  // An AQL failure wake queues publisher work. The disabled source can no
  // longer service it, but native stop must still cover this queue.
  notify_ = [&](Queue* source) { EXPECT_NE(source, queue); };
  uint32_t stops = 0;
  inactivate_ = [&](Queue* source) { stops += source == queue; };
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  EXPECT_EQ(iree_hal_amd_gpu_completion_request_stop(&completion_),
            AMDF_STATUS_OK);
  JoinCompletionWorker();
  amdf_status_t status = AMDF_STATUS_OK;
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_DATA_LOSS, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }

  EXPECT_EQ(stops, 1u);
  iree_hal_amd_gpu_failure_finish(&failure_);
  std::atomic<uint32_t> source_queries{0};
  std::binary_semaphore terminal_removing{0};
  completion_source_ = [&](Queue* source) {
    if (source == queue && ++source_queries == 2) {
      // The first query selects the quiescing slot. The second proves terminal
      // ownership entered exact source removal instead of preserving the slot.
      terminal_removing.release();
    }
  };
  std::jthread finisher([&] {
    iree_hal_amd_gpu_queue_membership_finish_failure(&membership_, status);
  });
  terminal_removing.acquire();
  // Even a late device visitor cannot revive a publisher or borrow this
  // generation while terminal removal is joining the disabled source.
  iree_hal_amd_gpu_queue_membership_notify_failure(&membership_);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_amd_gpu_queue_membership_set_profile(
          &membership_, reinterpret_cast<iree_hal_amd_gpu_profile_t*>(this)));
  resume.release();
  finisher.join();
  completion_source_ = {};
  EXPECT_EQ(destroyed_.load(), 1u);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
}

TEST_P(MembershipTest, FeedbackAndShutdownBracketAllQueuesAfterAcquisition) {
  auto poll = +[](void*, amdf_status_t, iree_hal_amd_gpu_completion_scope_t*,
                  iree_hal_amd_gpu_completion_wait_t*,
                  iree_hal_amd_gpu_completion_copy_t*) { return false; };
  membership_.feedback_source = {poll, &membership_.feedback_source};
  membership_.shutdown_source = {poll, &membership_.shutdown_source};
  iree_hal_amd_gpu_publication_source_t publication[3] = {};
  iree_hal_amd_gpu_completion_source_t initial[3] = {};
  ASSERT_EQ(iree_hal_amd_gpu_queue_membership_write_sources(
                &membership_, publication, initial),
            3u);
  EXPECT_EQ(initial[0].user_data, &membership_.feedback_source);
  EXPECT_EQ(initial[1].user_data, provisioned_ptr_);
  EXPECT_EQ(initial[2].user_data, &membership_.shutdown_source);

  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));
  // Acquisition installs a replacement table including the acquired queue
  // and its retirement source. A terminal round walks it from the start.
  iree_slim_mutex_lock(&completion_.drain_mutex);
  EXPECT_EQ(completion_.sources[0].user_data, &membership_.feedback_source);
  EXPECT_EQ(completion_.sources[1].user_data, provisioned_ptr_);
  EXPECT_EQ(completion_.sources[2].user_data, queue);
  EXPECT_EQ(completion_.sources[completion_.source_count - 1].user_data,
            &membership_.shutdown_source);
  iree_slim_mutex_unlock(&completion_.drain_mutex);
  iree_hal_queue_release(queue);
}

TEST_P(MembershipTest, ReleaseDuringCompletionTailDefersRetirement) {
  struct Download {
    // Arms preemption inside the next bounded completion metadata check.
    std::atomic<bool> pause{false};
    // Observes the worker before a membership change requests replacement.
    std::binary_semaphore entered{0};
    // Resumes observation with ready bytes while replacement is pending.
    std::binary_semaphore resume{0};
    // Receives final CPU-copy completion without another device event.
    std::binary_semaphore copied{0};
    // Worker-owned ready-copy predicate, cleared after the transform.
    bool ready = false;
  } download;
  membership_.shutdown_source = {
      .fn =
          [](void* user_data, amdf_status_t,
             iree_hal_amd_gpu_completion_scope_t*,
             iree_hal_amd_gpu_completion_wait_t*,
             iree_hal_amd_gpu_completion_copy_t* out_copy) {
            auto* download = static_cast<Download*>(user_data);
            if (download->pause.exchange(false)) {
              // Model scheduler preemption during the short metadata check,
              // before the worker can accept the copy outside exclusion.
              download->entered.release();
              download->resume.acquire();
              download->ready = true;
            }
            if (download->ready && out_copy) {
              *out_copy = {
                  .fn =
                      [](void* user_data) {
                        auto* download = static_cast<Download*>(user_data);
                        download->ready = false;
                        download->copied.release();
                      },
                  .user_data = download,
              };
            }
            return false;
          },
      .user_data = &download,
  };
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));
  event_.AwaitIdle();
  download.pause.store(true);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  download.entered.acquire();
  std::jthread releaser([&] { iree_hal_queue_release(queue); });
  closed_.acquire();
  releaser.join();
  EXPECT_EQ(destroyed_.load(), 0u);
  // The completion owner never recursively joins its current tail. Once that
  // bounded turn returns, the retained wake retires both the copy and queue.
  download.resume.release();
  download.copied.acquire();
  AwaitDestroyed(1);
  FinishCompletionOwner();
  EXPECT_EQ(destroyed_.load(), 1u);
}

TEST_P(MembershipTest, CompletionCallbackCanAcquireAndReleaseAnIdleQueue) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* initial = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &initial));
  reinterpret_cast<Queue*>(initial)->idle = true;
  iree_hal_queue_release(initial);
  std::binary_semaphore completed{0};
  callout_ = [&] {
    iree_hal_queue_t* acquired = nullptr;
    iree_status_t status = iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &acquired);
    IREE_EXPECT_OK(status);
    if (acquired) {
      reinterpret_cast<Queue*>(acquired)->idle = true;
      iree_hal_queue_release(acquired);
    }
    completed.release();
  };
  run_callout_.store(true);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  completed.acquire();
  AwaitDestroyed(2);
  EXPECT_EQ(shutdowns_.load(), 2u);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
}

TEST_P(MembershipTest, FailedObservationDefersToTerminalOwnership) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  queue->idle = false;
  std::jthread releaser([&] { iree_hal_queue_release(base); });
  closed_.acquire();
  releaser.join();
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  EXPECT_EQ(iree_hal_amd_gpu_completion_request_stop(&completion_),
            AMDF_STATUS_OK);
  iree_notification_post(&membership_.notification, IREE_ALL_WAITERS);
  // Final release has returned, but the stable slot retains the queue until
  // terminal ownership establishes native quiescence.
  iree_slim_mutex_lock(&membership_.mutex);
  iree_slim_mutex_lock(&membership_.slots_mutex);
  EXPECT_EQ(shutdowns_.load(), 0u);
  EXPECT_EQ(destroyed_.load(), 0u);
  queue->idle = true;
  iree_slim_mutex_unlock(&membership_.slots_mutex);
  iree_slim_mutex_unlock(&membership_.mutex);
  JoinCompletionWorker();
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_,
                                                   AMDF_STATUS_OK);
  EXPECT_EQ(shutdowns_.load(), 1u);
  EXPECT_EQ(destroyed_.load(), 1u);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
}

TEST_P(MembershipTest, ReleasedQueueDoesNotBlockCallbackAcquisition) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* pending = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &pending));
  reinterpret_cast<Queue*>(pending)->idle = false;
  std::jthread releaser([&] { iree_hal_queue_release(pending); });
  closed_.acquire();
  releaser.join();
  EXPECT_EQ(destroyed_.load(), 0u);
  std::binary_semaphore completed{0};
  callout_ = [&] {
    iree_hal_queue_t* acquired = nullptr;
    iree_status_t status = iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &acquired);
    IREE_EXPECT_OK(status);
    if (acquired) {
      reinterpret_cast<Queue*>(acquired)->idle = true;
      iree_hal_queue_release(acquired);
    }
    completed.release();
  };
  run_callout_.store(true);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  completed.acquire();
  AwaitDestroyed(1, /*still_draining=*/1);
  reinterpret_cast<Queue*>(pending)->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(2);
}

TEST_P(MembershipTest, PendingReleasesJoinIndependently) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  iree_hal_queue_t* second = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &second));
  reinterpret_cast<Queue*>(first)->idle = false;
  reinterpret_cast<Queue*>(second)->idle = false;
  std::jthread first_releaser([&] { iree_hal_queue_release(first); });
  closed_.acquire();
  std::jthread second_releaser([&] { iree_hal_queue_release(second); });
  closed_.acquire();
  first_releaser.join();
  second_releaser.join();
  iree_slim_mutex_lock(&membership_.mutex);
  iree_slim_mutex_unlock(&membership_.mutex);
  reinterpret_cast<Queue*>(second)->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(1, /*still_draining=*/1);
  reinterpret_cast<Queue*>(first)->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(2);
}

TEST_P(MembershipTest, FinalReleaseAllocatesNothingAndDefersRetirement) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  queue->idle = false;
  std::atomic<uint32_t> allocations{0};
  allocate_ = [&](iree_host_size_t) {
    ++allocations;
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "unexpected release allocation");
  };

  iree_hal_queue_release(base);
  closed_.acquire();
  EXPECT_EQ(allocations.load(), 0u);
  EXPECT_EQ(destroyed_.load(), 0u);

  allocate_ = {};
  queue->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(1);
}

TEST_P(MembershipTest, CloseRejectsNewVisitorsBeforeReleaseHandoff) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  queue->idle = false;
  std::binary_semaphore resume{0};
  queue->resume_close = &resume;
  trim_ = [&](Queue* source) { EXPECT_NE(source, queue); };
  reserve_ = [&](Queue* source, uint32_t) {
    EXPECT_NE(source, queue);
    return iree_ok_status();
  };
  std::jthread release([&] { iree_hal_queue_release(base); });
  closed_.acquire();

  // The device still lists this generation as LIVE. Trim and the growth
  // required by another queue must progress without visiting it.
  EXPECT_EQ(iree_hal_amd_gpu_queue_membership_trim(&membership_),
            AMDF_STATUS_OK);
  iree_hal_queue_t* sibling = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &sibling));
  EXPECT_GT(provisioned_.frontier_count, queue->frontier_count);
  resume.release();
  release.join();

  // Public profiling is serialized with final release. The earlier
  // generation is still draining but never wrote to this session.
  auto* session = reinterpret_cast<iree_hal_amd_gpu_profile_t*>(this);
  IREE_EXPECT_OK(
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, session));
  EXPECT_EQ(reinterpret_cast<Queue*>(sibling)->profile, session);
  EXPECT_EQ(queue->profile, nullptr);
  IREE_EXPECT_OK(
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, nullptr));
  iree_hal_queue_release(sibling);
  AwaitDestroyed(1, /*still_draining=*/1);
  queue->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(2);
}

TEST_P(MembershipTest, ProfileTransitionLeavesDisabledQueueFreeToRetire) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  const uint32_t source_ordinal =
      queue->ordinal + IREE_ARRAYSIZE(membership_.publication_tail);
  auto* profile = reinterpret_cast<iree_hal_amd_gpu_profile_t*>(this);
  std::binary_semaphore publication_entered{0};
  std::binary_semaphore publication_resume{0};
  publish_ = [&](Queue* source) {
    if (source == queue) {
      publication_entered.release();
      // Models the wrapper tail after its final queue access. Accepted work is
      // already idle, and the public release call has no dependency on return.
      publication_resume.acquire();
    }
  };
  iree_hal_amd_gpu_publication_notify(&publication_, source_ordinal);
  publication_entered.acquire();

  // Public release completes before profiling begins. The internal callback
  // tail keeps this otherwise-idle generation in DRAINING or QUIESCING.
  iree_hal_queue_release(base);
  closed_.acquire();
  bool source_disabled = false;
  while (!source_disabled) {
    iree_slim_mutex_lock(&publication_.sources.mutex);
    source_disabled = !publication_.sources.values[source_ordinal].publish &&
                      publication_.sources.joining;
    iree_slim_mutex_unlock(&publication_.sources.mutex);
    if (!source_disabled) {
      std::this_thread::yield();
    }
  }

  std::binary_semaphore profile_entered{0}, profile_resume{0};
  profile_ = [&](Queue* source, iree_hal_amd_gpu_profile_t* requested) {
    EXPECT_EQ(source, &provisioned_);
    if (source == &provisioned_ && requested == profile) {
      profile_entered.release();
      profile_resume.acquire();
    }
    return iree_ok_status();
  };
  std::jthread profiler([&] {
    IREE_EXPECT_OK(
        iree_hal_amd_gpu_queue_membership_set_profile(&membership_, profile));
  });
  profile_entered.acquire();

  // A slow native call on the provisioned queue cannot pin the released
  // generation. It retires as soon as its own publisher returns.
  publication_resume.release();
  AwaitDestroyed(1);
  profile_resume.release();
  profiler.join();
  IREE_EXPECT_OK(
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, nullptr));
}

TEST_P(MembershipTest, ProfileEndJoinsFinalRecordBeforeNativeShutdown) {
  iree::hal::cts::TestProfileSink sink;
  iree::hal::cts::TestProfileSinkInitialize(&sink);
  const iree_hal_device_profiling_options_t options = {
      .data_families = IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS,
      .sink = iree::hal::cts::TestProfileSinkAsBase(&sink),
  };
  iree_hal_amd_gpu_profile_t* profile = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_profile_begin(
      &options, 1, 1, 0, iree_allocator_system(), &profile));
  std::binary_semaphore ending{0};
  profile_ = [&](Queue* source, iree_hal_amd_gpu_profile_t* requested) {
    EXPECT_FALSE(source->closed.load());
    if (source == &provisioned_ && !requested) {
      ending.release();
    }
    return iree_hal_amd_gpu_profile_register_queue(requested, source->ordinal);
  };
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, profile));
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  const uint32_t ordinal = queue->ordinal;
  iree_hal_amd_gpu_profile_operation_t operation;
  iree_hal_amd_gpu_profile_operation_initialize(
      queue->profile, ordinal, IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, 0, 1,
      1, &operation);
  std::binary_semaphore stopping{0}, resume_stop{0};
  shutdown_ = [&](Queue*) {
    stopping.release();
    resume_stop.acquire();
  };
  // Public work has joined. Hold its last host access to the session.
  queue->idle = false;
  iree_hal_queue_release(base);
  busy_.acquire();
  std::jthread profiler([&] {
    IREE_EXPECT_OK(
        iree_hal_amd_gpu_queue_membership_set_profile(&membership_, nullptr));
    EXPECT_TRUE(queue->idle.load());
  });
  ending.acquire();
  iree_hal_amd_gpu_profile_operation_record(queue->profile, &operation, true,
                                            0);
  queue->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);

  stopping.acquire();
  profiler.join();
  IREE_EXPECT_OK(iree_hal_amd_gpu_profile_end(profile));
  EXPECT_EQ(sink.end_count, 1);
  EXPECT_EQ(sink.queue_event_count, 1);
  if (!sink.queue_events.empty()) {
    EXPECT_EQ(sink.queue_events.front().queue_ordinal, ordinal);
  }
  resume_stop.release();
  AwaitDestroyed(1);
}

TEST_P(MembershipTest, ProfileEnableFailureClearsExistingAndFutureQueues) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  iree_hal_queue_t* second = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &second));
  auto* profile = reinterpret_cast<iree_hal_amd_gpu_profile_t*>(this);
  profile_ = [&](Queue* queue, iree_hal_amd_gpu_profile_t* requested) {
    if (queue == reinterpret_cast<Queue*>(first) && requested == profile) {
      return iree_make_status(IREE_STATUS_DATA_LOSS, "profile enable failure");
    }
    return iree_ok_status();
  };

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, profile));
  EXPECT_EQ(provisioned_.profile, nullptr);
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->profile, nullptr);
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->profile, nullptr);

  iree_hal_queue_t* future = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &future));
  EXPECT_EQ(reinterpret_cast<Queue*>(future)->profile, nullptr);

  profile_ = {};
  iree_hal_queue_release(first);
  iree_hal_queue_release(second);
  iree_hal_queue_release(future);
  AwaitDestroyed(3);
}

TEST_P(MembershipTest, DeviceReleaseRejectsExternallyOwnedQueue) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));

  EXPECT_FALSE(
      iree_hal_amd_gpu_queue_membership_prepare_device_release(&membership_));

  iree_hal_queue_release(queue);
  AwaitDestroyed(1);
}

TEST_P(MembershipTest, RetainedPublisherDoesNotBlockIndependentMembership) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  auto* queue = reinterpret_cast<Queue*>(first);
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  publish_ = [&](Queue* publishing) {
    if (publishing == queue) {
      entered.release();
      resume.acquire();
      publishing->idle = true;
      EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
    }
  };
  queue->idle = false;
  iree_hal_amd_gpu_publication_notify(
      &publication_,
      queue->ordinal + IREE_ARRAYSIZE(membership_.publication_tail));
  entered.acquire();

  // These acquisitions grow and replace the actual immutable source arrays.
  // Native frontier allocation is a separate dependency in this fixture.
  iree_hal_queue_t* independent[4] = {};
  for (auto& acquired : independent) {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &acquired));
  }
  for (auto* acquired : independent) {
    iree_hal_queue_release(acquired);
  }
  AwaitDestroyed(4);
  EXPECT_FALSE(queue->idle.load());

  resume.release();
  iree_hal_queue_release(first);
  AwaitDestroyed(5);
}

TEST_P(MembershipTest, NativeConstructionAllowsIndependentGrowthAndRelease) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  auto* profile = reinterpret_cast<iree_hal_amd_gpu_profile_t*>(this);
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, profile));
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  construct_ = [&](uint32_t ordinal) {
    if (ordinal == 2) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  profile_ = [&](Queue* queue, iree_hal_amd_gpu_profile_t* requested) {
    if (queue->ordinal == 2 && requested) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* second = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &second));
  });
  entered.acquire();
  // The fourth dynamic coordinate widens the vector while the second queue
  // is inside its native constructor. Neither that growth nor another queue's
  // final-release handoff may wait for the constructor.
  iree_hal_queue_t* third = nullptr;
  iree_hal_queue_t* fourth = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &third));
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &fourth));
  EXPECT_EQ(reinterpret_cast<Queue*>(third)->ordinal, 3u);
  EXPECT_EQ(reinterpret_cast<Queue*>(fourth)->ordinal, 4u);
  EXPECT_EQ(membership_.frontiers.count, 8u);
  iree_hal_queue_release(first);
  iree_hal_queue_release(third);
  AwaitDestroyed(2);
  resume.release();
  entered.acquire();
  // Inheriting the active session can also enter the driver. Another queue
  // still retires independently while timestamp configuration is paused.
  iree_hal_queue_release(fourth);
  AwaitDestroyed(3);
  resume.release();
  constructor.join();
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->frontier_count, 8u);
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->profile, profile);
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_queue_membership_set_profile(&membership_, nullptr));
  iree_hal_queue_release(second);
  AwaitDestroyed(4);
}

TEST_P(MembershipTest, TransferQueueRetiresDuringShaderShadowAllocation) {
  family_spec_.role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH;
  auto transfer_spec = family_spec_;
  transfer_spec.role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER |
                             IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_HOST_CALL;
  transfer_spec.provisioned_queue_count = 0;
  auto transfer = family_;
  transfer.base.spec = &transfer_spec;
  transfer.live_queue_count = 0;

  // Only the compute queue requests a shadow. Hold that allocation before
  // returning an error so the real worker also retires the failed constructor.
  std::binary_semaphore allocating{0}, resume{0}, completed{0};
  auto allocate_shadow = [&] {
    allocating.release();
    resume.acquire();
    return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
  };
  iree_allocator_t allocator = {
      &allocate_shadow,
      [](void* self, iree_allocator_command_t, const void*, void**) {
        return (*static_cast<decltype(allocate_shadow)*>(self))();
      }};
  iree_hal_amd_gpu_tsan_options_t options;
  iree_hal_amd_gpu_tsan_options_initialize(&options);
  iree_hal_amd_gpu_tsan_registry_t registry;
  iree_hal_amd_gpu_tsan_registry_initialize(&context_, 0,
                                            membership_.provisioned_count,
                                            &options, allocator, &registry);
  membership_.tsan = &registry;
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  std::jthread constructor([&] {
    iree_hal_queue_t* queue = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          iree_hal_amd_gpu_queue_membership_acquire(
                              &membership_, &family_, &params, &queue));
    EXPECT_EQ(queue, nullptr);
  });
  allocating.acquire();
  iree_hal_queue_t* queue = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &transfer, &params, &queue));
  iree_hal_queue_release(queue);
  AwaitDestroyed(1);
  callout_ = [&] { completed.release(); };
  run_callout_ = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  completed.acquire();
  resume.release();
  constructor.join();
  AwaitDestroyed(2);
  membership_.tsan = nullptr;
  iree_hal_amd_gpu_tsan_registry_deinitialize(&registry);
}

TEST_P(MembershipTest, SlotAllocationAllowsIndependentConstructionAndReuse) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0}, resume{0};
  std::atomic<bool> hold{true};
  allocate_ = [&](iree_host_size_t) {
    if (hold.exchange(false)) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* pending = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &pending));
  });
  entered.acquire();
  EXPECT_EQ(membership_.pending_allocations.slot_count, 1u);
  iree_hal_queue_t* independent = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &independent));
  EXPECT_EQ(reinterpret_cast<Queue*>(independent)->ordinal, 2u);
  iree_hal_queue_release(first);
  AwaitDestroyed(1);
  iree_hal_queue_t* reused = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &reused));
  EXPECT_EQ(reinterpret_cast<Queue*>(reused)->ordinal, 1u);
  EXPECT_EQ(reinterpret_cast<Queue*>(reused)->initial_epoch, 1u);
  iree_hal_queue_release(reused);
  iree_hal_queue_release(independent);
  AwaitDestroyed(3);
  resume.release();
  constructor.join();
  EXPECT_EQ(reinterpret_cast<Queue*>(pending)->ordinal, 3u);
  EXPECT_EQ(membership_.pending_allocations.slot_count, 0u);
  EXPECT_EQ(membership_.slot_count, 3u);
  iree_hal_queue_release(pending);
  allocate_ = {};
}

void MembershipTest::SourceAllocationProgress(bool fail) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* existing[4] = {};
  for (auto& queue : existing) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &queue));
  }
  std::binary_semaphore entered{0}, resume{0};
  std::atomic<uint32_t> allocations{0};
  std::atomic<iree_host_size_t> source_size{0};
  allocate_ = [&](iree_host_size_t size) {
    if (!source_size.load()) {
      iree_slim_mutex_lock(&membership_.mutex);
      if (membership_.pending_allocations.source_capacity) {
        source_size = size;
      }
      iree_slim_mutex_unlock(&membership_.mutex);
    }
    const bool source = size == source_size.load();
    if (source && allocations.fetch_add(1) == 0) {
      entered.release();
      resume.acquire();
      if (fail) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "source storage unavailable");
      }
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* growing = nullptr;
  std::jthread constructor([&] {
    auto status = iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &growing);
    if (fail) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
    } else {
      IREE_EXPECT_OK(status);
    }
  });
  entered.acquire();
  iree_hal_queue_t* dependent = nullptr;
  std::jthread other([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &dependent));
  });
  AwaitSlotCount(6);
  // Two reserved constructors now extend beyond the old table. Removing and
  // reusing an installed source must neither advertise that unprepared extent
  // nor join its allocator. The dependent caller shares the one preparation.
  iree_hal_queue_release(existing[0]);
  existing[0] = nullptr;
  AwaitDestroyed(1);
  iree_hal_queue_t* reused = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &reused));
  EXPECT_EQ(reinterpret_cast<Queue*>(reused)->ordinal, 1u);
  iree_hal_queue_release(reused);
  AwaitDestroyed(2);
  EXPECT_EQ(allocations.load(), 1u);
  resume.release();
  constructor.join();
  other.join();
  EXPECT_EQ(membership_.pending_allocations.source_capacity, 0u);
  EXPECT_EQ(allocations.load(), fail ? 2u : 1u);
  allocate_ = {};
  EXPECT_EQ(reinterpret_cast<Queue*>(dependent)->ordinal, 6u);
  if (fail) {
    EXPECT_EQ(growing, nullptr);
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &growing));
    EXPECT_EQ(reinterpret_cast<Queue*>(growing)->ordinal, 5u);
  }
  for (auto* queue : existing) {
    iree_hal_queue_release(queue);
  }
  iree_hal_queue_release(dependent);
  iree_hal_queue_release(growing);
}

TEST_P(MembershipTest, SourceGrowthAllowsIndependentReleaseAndReuse) {
  SourceAllocationProgress(false);
}

TEST_P(MembershipTest, FailedSourceGrowthWakesDependentAcquisition) {
  SourceAllocationProgress(true);
}

TEST_P(MembershipTest, SourceStorageFreeAllowsIndependentMembership) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* existing[4] = {};
  for (auto& queue : existing) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &queue));
  }
  const void* previous = membership_.sources;
  std::binary_semaphore entered{0}, resume{0};
  free_ = [&](void* pointer) {
    if (pointer == previous) {
      entered.release();
      resume.acquire();
    }
  };
  iree_hal_queue_t* growing = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &growing));
  });
  entered.acquire();
  EXPECT_NE(membership_.sources, previous);
  iree_hal_queue_release(existing[0]);
  existing[0] = nullptr;
  AwaitDestroyed(1);
  iree_hal_queue_t* independent = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &independent));
  EXPECT_EQ(reinterpret_cast<Queue*>(independent)->ordinal, 1u);
  iree_hal_queue_release(independent);
  AwaitDestroyed(2);
  resume.release();
  constructor.join();
  free_ = {};
  for (auto* queue : existing) {
    iree_hal_queue_release(queue);
  }
  iree_hal_queue_release(growing);
}

TEST_P(MembershipTest, FailedSlotAllocationReturnsAdmission) {
  allocate_ = [](iree_host_size_t) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "coordinate storage unavailable");
  };
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &params, &queue));
  EXPECT_EQ(queue, nullptr);
  EXPECT_EQ(membership_.pending_allocations.slot_count, 0u);
  EXPECT_EQ(membership_.slot_count, 0u);
  EXPECT_EQ(family_.live_queue_count, 1u);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
  allocate_ = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));
  EXPECT_EQ(reinterpret_cast<Queue*>(queue)->ordinal, 1u);
  iree_hal_queue_release(queue);
  AwaitDestroyed(1);
  EXPECT_EQ(family_.live_queue_count, 1u);
}

TEST_P(MembershipTest, PendingConstructionReservesFamilyLimit) {
  family_spec_.maximum_queue_count = 2;
  std::binary_semaphore entered{0}, resume{0};
  std::atomic<bool> hold{true};
  allocate_ = [&](iree_host_size_t) {
    if (hold.exchange(false)) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* pending = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &pending));
  });
  entered.acquire();
  EXPECT_EQ(family_.live_queue_count, 2u);
  iree_hal_queue_t* excess = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &params, &excess));
  EXPECT_EQ(excess, nullptr);
  EXPECT_EQ(family_.live_queue_count, 2u);
  resume.release();
  constructor.join();
  allocate_ = {};
  iree_hal_queue_release(pending);
  AwaitDestroyed(1);
  EXPECT_EQ(family_.live_queue_count, 1u);
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &pending));
  EXPECT_EQ(reinterpret_cast<Queue*>(pending)->ordinal, 1u);
  EXPECT_EQ(membership_.slot_count, 1u);
  iree_hal_queue_release(pending);
}

TEST_P(MembershipTest, FamilyLimitReturnsOnlyAfterNativeShutdown) {
  family_spec_.maximum_queue_count = 2;
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));
  std::binary_semaphore entered{0}, resume{0};
  shutdown_ = [&](Queue*) {
    entered.release();
    resume.acquire();
  };
  std::jthread releaser([&] { iree_hal_queue_release(queue); });
  entered.acquire();
  releaser.join();
  iree_hal_queue_t* excess = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &params, &excess));
  EXPECT_EQ(excess, nullptr);
  EXPECT_EQ(family_.live_queue_count, 2u);
  resume.release();
  AwaitDestroyed(1);
  shutdown_ = {};
  EXPECT_EQ(family_.live_queue_count, 1u);
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));
  EXPECT_EQ(reinterpret_cast<Queue*>(queue)->ordinal, 1u);
  iree_hal_queue_release(queue);
}

TEST_P(MembershipTest, ReleasedCapacityCanBeAwaitedWithoutPolling) {
  family_spec_.maximum_queue_count = 2;
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));

  std::binary_semaphore shutdown_entered{0}, resume_shutdown{0};
  shutdown_ = [&](Queue*) {
    shutdown_entered.release();
    resume_shutdown.acquire();
  };
  iree_hal_queue_release(queue);
  shutdown_entered.acquire();

  iree_hal_queue_t* replacement = nullptr;
  iree_status_code_t replacement_status_code = IREE_STATUS_OK;
  std::binary_semaphore acquisition_started{0};
  std::jthread acquirer([&] {
    acquisition_started.release();
    replacement_status_code = iree_status_consume_code(
        iree_hal_amd_gpu_queue_membership_acquire_after_retiring_capacity(
            &membership_, &family_, &params, &replacement));
  });
  acquisition_started.acquire();
  resume_shutdown.release();
  acquirer.join();

  EXPECT_EQ(replacement_status_code, IREE_STATUS_OK);
  ASSERT_NE(replacement, nullptr);
  shutdown_ = {};
  iree_hal_queue_release(replacement);
}

TEST_P(MembershipTest, CooperativeAdmissionLastsThroughNativeShutdown) {
  iree_hal_queue_params_t ordinary;
  iree_hal_queue_params_initialize(&ordinary);
  auto cooperative = ordinary;
  cooperative.features = IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &cooperative, &queue));
  const uint32_t ordinal = reinterpret_cast<Queue*>(queue)->ordinal;

  std::binary_semaphore entered{0}, resume{0};
  shutdown_ = [&](Queue*) {
    entered.release();
    resume.acquire();
  };
  iree_hal_queue_release(queue);
  entered.acquire();
  iree_hal_queue_t* excess = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &cooperative, &excess));
  EXPECT_EQ(excess, nullptr);
  iree_hal_queue_t* independent = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &ordinary, &independent));

  std::binary_semaphore starting{0};
  iree_hal_queue_t* replacement = nullptr;
  std::jthread acquirer([&] {
    starting.release();
    IREE_EXPECT_OK(
        iree_hal_amd_gpu_queue_membership_acquire_after_retiring_capacity(
            &membership_, &family_, &cooperative, &replacement));
  });
  starting.acquire();
  resume.release();
  acquirer.join();
  AwaitDestroyed(1);
  shutdown_ = {};
  if (replacement) {
    EXPECT_EQ(reinterpret_cast<Queue*>(replacement)->ordinal, ordinal);
  }
  iree_hal_queue_release(replacement);
  iree_hal_queue_release(independent);
  iree_hal_queue_release(excess);
}

TEST_P(MembershipTest, PendingSlotAllocationReservesFiniteCapacity) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  // One provisioned coordinate plus these slots leaves exactly one admission.
  iree_hal_queue_t* existing[254] = {};
  for (auto& queue : existing) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &queue));
  }
  std::binary_semaphore entered{0}, resume{0};
  std::atomic<bool> hold{true};
  allocate_ = [&](iree_host_size_t) {
    if (hold.exchange(false)) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* pending = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &pending));
  });
  entered.acquire();
  iree_hal_queue_t* excess = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &params, &excess));
  EXPECT_EQ(excess, nullptr);
  iree_hal_queue_release(existing[0]);
  existing[0] = nullptr;
  AwaitDestroyed(1);
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &existing[0]));
  EXPECT_EQ(reinterpret_cast<Queue*>(existing[0])->ordinal, 1u);
  resume.release();
  constructor.join();
  EXPECT_EQ(reinterpret_cast<Queue*>(pending)->ordinal, 255u);
  EXPECT_EQ(membership_.slot_count, 255u);
  EXPECT_EQ(membership_.pending_allocations.slot_count, 0u);
  allocate_ = {};
  for (auto* queue : existing) {
    iree_hal_queue_release(queue);
  }
  iree_hal_queue_release(pending);
}

TEST_P(MembershipTest, TerminalTraversalJoinsHostSlotAllocation) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0}, resume{0};
  std::atomic<bool> hold{true};
  allocate_ = [&](iree_host_size_t) {
    if (hold.exchange(false)) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  construct_ = [](uint32_t) {
    ADD_FAILURE() << "failed allocation must not begin native construction";
    return iree_ok_status();
  };
  std::jthread constructor([&] {
    iree_hal_queue_t* queue = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                          iree_hal_amd_gpu_queue_membership_acquire(
                              &membership_, &family_, &params, &queue));
    EXPECT_EQ(queue, nullptr);
  });
  entered.acquire();
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  JoinCompletionWorker();
  amdf_status_t status = AMDF_STATUS_OK;
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_try_failure(
      &membership_, IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_STATUS_DATA_LOSS,
      &status));
  // The pending allocation keeps terminal ownership open while both existing
  // queues are closed and the acquired one can still release independently.
  closed_.acquire();
  closed_.acquire();
  iree_hal_queue_release(first);
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
  resume.release();
  constructor.join();
  allocate_ = {};
  EXPECT_EQ(membership_.pending_allocations.slot_count, 0u);
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_DATA_LOSS, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_,
                                                   AMDF_STATUS_OK);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
  EXPECT_EQ(destroyed_.load(), 1u);
}

TEST_P(MembershipTest, FrontierGrowthAllowsIndependentReleaseAndReuse) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* existing[3] = {};
  for (auto& queue : existing) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &queue));
  }
  const auto* released = reinterpret_cast<Queue*>(existing[0]);
  const uint32_t ordinal = released->ordinal;
  const uint64_t next_epoch = released->initial_epoch + 1;
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  reserve_ = [&](Queue* queue, uint32_t count) {
    if (queue == &provisioned_ && count == 8) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* growing = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &growing));
  });
  entered.acquire();

  iree_hal_queue_release(existing[0]);
  existing[0] = nullptr;
  AwaitDestroyed(1);
  iree_hal_queue_t* reused = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &reused));
  if (reused) {
    const auto* queue = reinterpret_cast<Queue*>(reused);
    EXPECT_EQ(queue->ordinal, ordinal);
    EXPECT_EQ(queue->initial_epoch, next_epoch);
    // Reuse needs no unfinished coordinate, but its native constructor must
    // include the pending width so the global visit cannot miss this queue.
    EXPECT_EQ(queue->frontier_count, 8u);
  }
  EXPECT_EQ(membership_.frontiers.count, 4u);
  EXPECT_EQ(membership_.frontiers.pending_count, 8u);
  iree_hal_queue_release(reused);
  AwaitDestroyed(2);

  resume.release();
  constructor.join();
  EXPECT_EQ(membership_.frontiers.count, 8u);
  EXPECT_EQ(membership_.frontiers.pending_count, 0u);
  for (auto* queue : existing) {
    iree_hal_queue_release(queue);
  }
  iree_hal_queue_release(growing);
  AwaitDestroyed(5);
}

TEST_P(MembershipTest, ReleaseHandoffWaitsOnlyForOwnFrontierVisitor) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* existing[3] = {};
  for (auto& queue : existing) {
    IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &queue));
  }
  auto* visited = reinterpret_cast<Queue*>(existing[2]);
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  reserve_ = [&](Queue* queue, uint32_t count) {
    if (queue == visited && count == 8) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* growing = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &growing));
  });
  entered.acquire();
  std::jthread releaser([&] { iree_hal_queue_release(existing[2]); });
  closed_.acquire();
  releaser.join();
  // The visited queue is still borrowed by the frontier caller. Neither of
  // these independent removals may join that caller or the visited queue.
  EXPECT_EQ(destroyed_.load(), 0u);
  iree_hal_queue_release(existing[0]);
  iree_hal_queue_release(existing[1]);
  AwaitDestroyed(2, /*still_draining=*/1);
  resume.release();
  constructor.join();
  AwaitDestroyed(3);
  iree_hal_queue_release(growing);
  AwaitDestroyed(4);
}

TEST_P(MembershipTest, FailedFrontierGrowthReturnsReservedCoordinate) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  reserve_ = [&](Queue* queue, uint32_t count) {
    if (queue == reinterpret_cast<Queue*>(first) && count == 4) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "frontier storage unavailable");
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* second = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &params, &second));
  EXPECT_EQ(second, nullptr);
  EXPECT_EQ(provisioned_.frontier_count, 4u);
  EXPECT_EQ(membership_.frontiers.count, 2u);
  EXPECT_EQ(membership_.frontiers.pending_count, 0u);
  EXPECT_EQ(family_.live_queue_count, 2u);
  reserve_ = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &second));
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->ordinal, 2u);
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->frontier_count, 4u);
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->frontier_count, 4u);
  EXPECT_EQ(membership_.frontiers.count, 4u);
  iree_hal_queue_release(first);
  iree_hal_queue_release(second);
}

TEST_P(MembershipTest, FailedFrontierGrowthWakesDependentAcquisition) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0}, resume{0};
  std::atomic<bool> fail{true};
  std::atomic<uint32_t> constructed{0};
  reserve_ = [&](Queue* queue, uint32_t count) {
    if (queue == &provisioned_ && count == 4 && fail.exchange(false)) {
      entered.release();
      resume.acquire();
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "frontier storage unavailable");
    }
    return iree_ok_status();
  };
  construct_ = [&](uint32_t ordinal) {
    constructed.fetch_add(ordinal >= 2);
    return iree_ok_status();
  };
  std::jthread failing([&] {
    iree_hal_queue_t* queue = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          iree_hal_amd_gpu_queue_membership_acquire(
                              &membership_, &family_, &params, &queue));
    EXPECT_EQ(queue, nullptr);
  });
  entered.acquire();
  iree_hal_queue_t* second = nullptr;
  std::jthread dependent([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &second));
  });
  AwaitSlotCount(3);
  // The dependent caller owns its installed slot while the first expansion
  // is pending. Neither that dependency nor slot allocation excludes release.
  iree_slim_mutex_lock(&membership_.mutex);
  EXPECT_EQ(membership_.slot_count, 3u);
  EXPECT_EQ(membership_.frontiers.count, 2u);
  EXPECT_EQ(membership_.frontiers.pending_count, 4u);
  iree_slim_mutex_unlock(&membership_.mutex);
  EXPECT_EQ(constructed.load(), 0u);
  iree_hal_queue_release(first);
  AwaitDestroyed(1);
  iree_hal_queue_t* reused = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &reused));
  iree_hal_queue_release(reused);
  AwaitDestroyed(2);

  resume.release();
  failing.join();
  dependent.join();
  EXPECT_EQ(constructed.load(), 1u);
  EXPECT_EQ(membership_.frontiers.count, 4u);
  EXPECT_EQ(membership_.frontiers.pending_count, 0u);
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->ordinal, 3u);
  iree_hal_queue_release(second);
}

TEST_P(MembershipTest, PrivateFrontierCatchupAllowsIndependentMembership) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore native_entered{0}, native_resume{0};
  std::binary_semaphore catchup_entered{0}, catchup_resume{0};
  construct_ = [&](uint32_t ordinal) {
    if (ordinal == 2) {
      native_entered.release();
      native_resume.acquire();
    }
    return iree_ok_status();
  };
  reserve_ = [&](Queue* queue, uint32_t count) {
    if (queue->ordinal == 2 && count == 8) {
      catchup_entered.release();
      catchup_resume.acquire();
    }
    return iree_ok_status();
  };
  iree_hal_queue_t* second = nullptr;
  std::jthread constructor([&] {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &second));
  });
  native_entered.acquire();
  iree_hal_queue_t* third = nullptr;
  iree_hal_queue_t* fourth = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &third));
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &fourth));
  native_resume.release();
  catchup_entered.acquire();
  iree_hal_queue_release(first);
  iree_hal_queue_release(third);
  iree_hal_queue_release(fourth);
  AwaitDestroyed(3);
  iree_hal_queue_t* reused = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &reused));
  iree_hal_queue_release(reused);
  AwaitDestroyed(4);
  catchup_resume.release();
  constructor.join();
  EXPECT_EQ(reinterpret_cast<Queue*>(second)->frontier_count, 8u);
  iree_hal_queue_release(second);
  AwaitDestroyed(5);
}

TEST_P(MembershipTest, TerminalTraversalJoinsFrontierExpansion) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  reserve_ = [&](Queue* queue, uint32_t count) {
    if (queue == &provisioned_ && count == 4) {
      entered.release();
      resume.acquire();
    }
    return iree_ok_status();
  };
  construct_ = [](uint32_t) {
    ADD_FAILURE() << "failed expansion must not begin native construction";
    return iree_ok_status();
  };
  std::jthread constructor([&] {
    iree_hal_queue_t* failed = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                          iree_hal_amd_gpu_queue_membership_acquire(
                              &membership_, &family_, &params, &failed));
    EXPECT_EQ(failed, nullptr);
  });
  entered.acquire();
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  JoinCompletionWorker();
  amdf_status_t status = AMDF_STATUS_OK;
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_try_failure(
      &membership_, IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_STATUS_DATA_LOSS,
      &status));
  closed_.acquire();
  closed_.acquire();
  resume.release();
  constructor.join();
  EXPECT_EQ(membership_.frontiers.pending_count, 0u);
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_DATA_LOSS, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_,
                                                   AMDF_STATUS_OK);
  iree_hal_queue_release(first);
  FinishCompletionOwner();
  EXPECT_EQ(destroyed_.load(), 1u);
}

TEST_P(MembershipTest, NativeShutdownDoesNotReserveOtherCoordinates) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  iree_hal_queue_t* second = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &second));
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  shutdown_ = [&](Queue* queue) {
    if (queue->ordinal == 1) {
      entered.release();
      resume.acquire();
    }
  };
  std::jthread releaser([&] { iree_hal_queue_release(first); });
  entered.acquire();
  releaser.join();
  iree_hal_queue_t* third = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &third));
  EXPECT_EQ(reinterpret_cast<Queue*>(third)->ordinal, 3u);
  iree_hal_queue_release(second);
  iree_hal_queue_release(third);
  EXPECT_EQ(destroyed_.load(), 0u);
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
  resume.release();
  AwaitDestroyed(3);
  shutdown_ = {};
  // Once joined, the same stable coordinate is reusable with its continued
  // epoch. The native shutdown did not reset or lend out its signal cache.
  iree_hal_queue_t* reused[3] = {};
  for (uint32_t i = 0; i < 3; ++i) {
    IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
        &membership_, &family_, &params, &reused[i]));
    EXPECT_EQ(reinterpret_cast<Queue*>(reused[i])->ordinal, 3u - i);
    EXPECT_EQ(reinterpret_cast<Queue*>(reused[i])->initial_epoch, 1u);
  }
  for (auto* queue : reused) {
    iree_hal_queue_release(queue);
  }
  AwaitDestroyed(6);
}

TEST_P(MembershipTest, NativeConstructorFailureReturnsItsCoordinate) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  construct_ = [](uint32_t) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "native backing");
  };
  iree_hal_queue_t* failed = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_amd_gpu_queue_membership_acquire(
                            &membership_, &family_, &params, &failed));
  EXPECT_EQ(failed, nullptr);
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_is_empty(&membership_));
  EXPECT_EQ(family_.live_queue_count, 1u);
  construct_ = {};
  iree_hal_queue_t* recovered = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &recovered));
  EXPECT_EQ(reinterpret_cast<Queue*>(recovered)->ordinal, 1u);
  EXPECT_EQ(reinterpret_cast<Queue*>(recovered)->initial_epoch, 0u);
  iree_hal_queue_release(recovered);
}

TEST_P(MembershipTest, ReusesSignalBackingOnlyWithinItsNativeFamily) {
  auto other_lifecycle = lifecycle_;
  other_lifecycle.completed_epoch = [](iree_hal_queue_t* base) -> uint64_t {
    return reinterpret_cast<Queue*>(base)->initial_epoch + 7;
  };
  auto other_family = family_;
  other_family.lifecycle = &other_lifecycle;
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  auto* first_signals = reinterpret_cast<Queue*>(first)->signals;
  EXPECT_EQ(first->queue_family, &family_.base);
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->ordinal, 1u);
  iree_hal_queue_release(first);
  AwaitDestroyed(1);

  // A vacant coordinate still owns protocol-qualified native cells. The other
  // family must receive another coordinate even though no queue is live.
  iree_hal_queue_t* other = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &other_family, &params, &other));
  auto* other_signals = reinterpret_cast<Queue*>(other)->signals;
  EXPECT_EQ(other->queue_family, &other_family.base);
  EXPECT_EQ(reinterpret_cast<Queue*>(other)->ordinal, 2u);
  EXPECT_EQ(reinterpret_cast<Queue*>(other)->initial_epoch, 0u);
  EXPECT_NE(other_signals, first_signals);
  iree_hal_queue_release(other);
  AwaitDestroyed(2);

  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &other_family, &params, &other));
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->ordinal, 1u);
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->initial_epoch, 1u);
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->signals, first_signals);
  EXPECT_EQ(reinterpret_cast<Queue*>(other)->ordinal, 2u);
  EXPECT_EQ(reinterpret_cast<Queue*>(other)->initial_epoch, 7u);
  EXPECT_EQ(reinterpret_cast<Queue*>(other)->signals, other_signals);
  EXPECT_EQ(membership_.slot_count, 2u);
  iree_hal_queue_release(first);
  iree_hal_queue_release(other);
  AwaitDestroyed(4);
}

TEST_P(MembershipTest, MixedFamiliesShareWorkersGrowthAndTerminalOwnership) {
  struct Protocol {
    // Public family identity also selects this mocked native dependency.
    iree_hal_amd_gpu_queue_family_t family;
    // Distinct native lifecycle, retaining the fixture's release contract.
    iree_hal_amd_gpu_queue_lifecycle_t lifecycle;
    // Receipt from the actual shared publication worker.
    std::binary_semaphore published{0};
    // Receipt from the actual shared completion worker.
    std::atomic<bool> observed{false};
    // Number of native scratch trims through this family's contract.
    uint32_t trims = 0;
    // Number of dependency-width changes through this family's contract.
    uint32_t growths = 0;
    // Number of admission closures through this family's contract.
    uint32_t closures = 0;
    // Number of terminal native stop attempts.
    uint32_t stops = 0;
    // Number of failed-capture retirement visits after native stop.
    uint32_t retirements = 0;
    // Number of final host-borrow joins.
    uint32_t joins = 0;
    // Number of final native ownership releases.
    uint32_t shutdowns = 0;

    static Protocol* FromQueue(iree_hal_queue_t* queue) {
      return const_cast<Protocol*>(
          reinterpret_cast<const Protocol*>(queue->queue_family));
    }
  } protocol{family_, lifecycle_};
  iree_hal_queue_family_spec_t protocol_spec = family_spec_;
  protocol_spec.provisioned_queue_count = 0;
  protocol.family.base.spec = &protocol_spec;
  protocol.family.live_queue_count = 0;
  protocol.family.lifecycle = &protocol.lifecycle;
  protocol.lifecycle.publication_source = [](iree_hal_queue_t* base) {
    return iree_hal_amd_gpu_publication_source_t{
        .publish =
            [](void* data) {
              Protocol::FromQueue(static_cast<iree_hal_queue_t*>(data))
                  ->published.release();
              return false;
            },
        .user_data = base,
    };
  };
  protocol.lifecycle.completion_source = [](iree_hal_queue_t* base) {
    return iree_hal_amd_gpu_completion_source_t{
        .fn =
            [](void* data, amdf_status_t, iree_hal_amd_gpu_completion_scope_t*,
               iree_hal_amd_gpu_completion_wait_t*,
               iree_hal_amd_gpu_completion_copy_t*) {
              Protocol::FromQueue(static_cast<iree_hal_queue_t*>(data))
                  ->observed.store(true);
              return false;
            },
        .user_data = base,
    };
  };
  protocol.lifecycle.trim_scratch = nullptr;
  protocol.lifecycle.trim = [](iree_hal_queue_t* base) {
    ++Protocol::FromQueue(base)->trims;
  };
  protocol.lifecycle.reserve_frontiers =
      [](iree_hal_queue_t* base, uint32_t count, iree_notification_t*) {
        ++Protocol::FromQueue(base)->growths;
        reinterpret_cast<Queue*>(base)->frontier_count = count;
        return iree_ok_status();
      };
  protocol.lifecycle.close = [](iree_hal_queue_t* base) {
    reinterpret_cast<Queue*>(base)->closed = true;
    ++Protocol::FromQueue(base)->closures;
  };
  protocol.lifecycle.try_inactivate = [](iree_hal_queue_t* base,
                                         amdf_status_t* out_status) {
    ++Protocol::FromQueue(base)->stops;
    *out_status = AMDF_STATUS_OK;
    return true;
  };
  protocol.lifecycle.retire_failed = [](iree_hal_queue_t* base,
                                        iree_status_code_t) {
    auto* protocol = Protocol::FromQueue(base);
    EXPECT_EQ(protocol->stops, 1u);
    ++protocol->retirements;
    reinterpret_cast<Queue*>(base)->idle = true;
    return true;
  };
  protocol.lifecycle.is_host_idle = [](iree_hal_queue_t* base) {
    ++Protocol::FromQueue(base)->joins;
    return true;
  };
  protocol.lifecycle.shutdown = [](iree_hal_queue_t* base) {
    EXPECT_TRUE(reinterpret_cast<Queue*>(base)->idle.load());
    ++Protocol::FromQueue(base)->shutdowns;
    return AMDF_STATUS_OK;
  };

  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* other = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &protocol.family, &params, &other));
  event_.AwaitIdle();
  EXPECT_TRUE(protocol.observed.load());
  iree_hal_amd_gpu_publication_notify(
      &publication_, reinterpret_cast<Queue*>(other)->ordinal +
                         IREE_ARRAYSIZE(membership_.publication_tail));
  protocol.published.acquire();

  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  EXPECT_EQ(protocol.growths, 1u);
  EXPECT_EQ(reinterpret_cast<Queue*>(other)->frontier_count, 4u);
  EXPECT_EQ(reinterpret_cast<Queue*>(first)->frontier_count, 4u);
  EXPECT_EQ(programs_.registry.queue_count, 4u);
  EXPECT_EQ(transfer_programs_.registry.queue_count, 4u);
  EXPECT_EQ(iree_hal_amd_gpu_queue_membership_trim(&membership_),
            AMDF_STATUS_OK);
  EXPECT_EQ(protocol.trims, 1u);

  reinterpret_cast<Queue*>(other)->idle = false;
  reinterpret_cast<Queue*>(first)->idle = false;
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  JoinCompletionWorker();
  amdf_status_t status = AMDF_STATUS_OK;
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_DATA_LOSS, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }
  EXPECT_EQ(protocol.closures, 1u);
  EXPECT_EQ(protocol.stops, 1u);
  EXPECT_EQ(protocol.retirements, 1u);
  EXPECT_EQ(protocol.joins, 1u);
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_,
                                                   AMDF_STATUS_OK);
  iree_hal_queue_release(first);
  iree_hal_queue_release(other);
  FinishCompletionOwner();
  EXPECT_EQ(protocol.closures, 2u);
  EXPECT_EQ(protocol.shutdowns, 1u);
  EXPECT_EQ(protocol.family.live_queue_count, 0u);
  EXPECT_EQ(shutdowns_.load(), 1u);
  EXPECT_EQ(destroyed_.load(), 2u);
}

TEST_P(MembershipTest, ShaderFailureInvalidatesDrainingIdleObservation) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* base = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &base));
  auto* queue = reinterpret_cast<Queue*>(base);
  std::binary_semaphore observed{0}, resume{0};
  bool first_observation = true;
  observe_idle_ = [&] {
    if (first_observation) {
      first_observation = false;
      observed.release();
      resume.acquire();
    }
  };
  // AQL can enqueue a capacity wake even after the last public release.
  notify_ = [](Queue* notified) { notified->idle = false; };
  iree_hal_queue_release(base);
  observed.acquire();
  iree_hal_amd_gpu_queue_membership_notify_failure(&membership_);
  EXPECT_FALSE(queue->idle.load());
  resume.release();
  event_.AwaitIdle();
  ASSERT_EQ(destroyed_.load(), 0u);

  // Only retiring the wake makes it safe to disable the queue's sources.
  queue->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(1);
}

TEST_P(MembershipTest, ReleaseHandoffWaitsOnlyForOwnLifecycleBorrower) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  notify_ = [&](Queue* queue) {
    if (queue->ordinal == 1) {
      entered.release();
      resume.acquire();
    }
  };
  std::jthread notifier(
      [&] { iree_hal_amd_gpu_queue_membership_notify_failure(&membership_); });
  entered.acquire();
  std::jthread releaser([&] { iree_hal_queue_release(first); });
  closed_.acquire();
  releaser.join();
  iree_hal_queue_t* independent = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &independent));
  iree_hal_queue_release(independent);
  AwaitDestroyed(1, /*still_draining=*/1);
  EXPECT_EQ(shutdowns_.load(), 1u);
  resume.release();
  notifier.join();
  AwaitDestroyed(2);
}

TEST_P(MembershipTest, TerminalFailureJoinsMembershipLifecycleBorrower) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &queue));
  std::binary_semaphore entered{0}, resume{0};
  notify_ = [&](Queue* source) {
    if (source->ordinal == 1) {
      entered.release();
      resume.acquire();
    }
  };
  std::jthread notifier(
      [&] { iree_hal_amd_gpu_queue_membership_notify_failure(&membership_); });
  entered.acquire();

  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  EXPECT_EQ(iree_hal_amd_gpu_completion_request_stop(&completion_),
            AMDF_STATUS_OK);
  iree_hal_queue_release(queue);
  closed_.acquire();
  JoinCompletionWorker();

  amdf_status_t status = AMDF_STATUS_OK;
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_try_failure(
      &membership_, IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_STATUS_DATA_LOSS,
      &status));
  resume.release();
  notifier.join();
  notify_ = {};
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_DATA_LOSS, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_, status);
  EXPECT_EQ(destroyed_.load(), 1u);
}

TEST_P(MembershipTest, ScratchTrimAllowsIndependentAcquisitionAndRelease) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  trim_ = [&](Queue* queue) {
    if (queue->ordinal == 1) {
      entered.release();
      resume.acquire();
      // Native scratch detachment can begin asynchronous backing release.
      // Final queue release must observe and join this accepted owner even
      // though it began after release closed admission to subsequent trims.
      queue->idle = false;
    }
  };
  std::jthread trimmer([&] {
    EXPECT_EQ(iree_hal_amd_gpu_queue_membership_trim(&membership_),
              AMDF_STATUS_OK);
  });
  entered.acquire();
  std::jthread releaser([&] { iree_hal_queue_release(first); });
  closed_.acquire();
  releaser.join();
  iree_hal_queue_t* independent = nullptr;
  IREE_EXPECT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &independent));
  iree_hal_queue_release(independent);
  AwaitDestroyed(1, /*still_draining=*/1);
  resume.release();
  trimmer.join();
  busy_.acquire();
  EXPECT_EQ(shutdowns_.load(), 1u);
  reinterpret_cast<Queue*>(first)->idle = true;
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitDestroyed(2);
}

TEST_P(MembershipTest, TerminalTraversalJoinsAConcurrentConstructor) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  construct_ = [&](uint32_t) {
    entered.release();
    resume.acquire();
    return iree_ok_status();
  };
  std::jthread constructor([&] {
    iree_hal_queue_t* failed = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                          iree_hal_amd_gpu_queue_membership_acquire(
                              &membership_, &family_, &params, &failed));
    EXPECT_EQ(failed, nullptr);
  });
  entered.acquire();
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  JoinCompletionWorker();
  amdf_status_t status = AMDF_STATUS_OK;
  EXPECT_FALSE(iree_hal_amd_gpu_queue_membership_try_failure(
      &membership_, IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_STATUS_UNAVAILABLE,
      &status));
  // Existing owners were closed despite the constructor still being pending.
  closed_.acquire();
  closed_.acquire();
  EXPECT_EQ(status, AMDF_STATUS_OK);
  resume.release();
  // The failed acquisition publishes a bounded release handoff after native
  // construction returns. Terminal ownership retires it with the other queues.
  closed_.acquire();
  constructor.join();
  inactivate_ = [&](Queue*) {
    const bool acquired = iree_slim_mutex_try_lock(&membership_.slots_mutex);
    EXPECT_TRUE(acquired);
    if (acquired) {
      iree_slim_mutex_unlock(&membership_.slots_mutex);
    }
  };
  for (auto phase :
       {IREE_HAL_AMD_GPU_FAILURE_CLOSING, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
        IREE_HAL_AMD_GPU_FAILURE_RETIRING, IREE_HAL_AMD_GPU_FAILURE_JOINING}) {
    EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
        &membership_, phase, IREE_STATUS_UNAVAILABLE, &status));
    EXPECT_EQ(status, AMDF_STATUS_OK);
  }
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_,
                                                   AMDF_STATUS_OK);
  iree_hal_queue_release(first);
  FinishCompletionOwner();
  EXPECT_EQ(destroyed_.load(), 2u);
}

TEST_P(MembershipTest, TerminalCalloutCanReleaseAnIndependentIdleQueue) {
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  iree_hal_queue_t* first = nullptr;
  iree_hal_queue_t* second = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &first));
  IREE_ASSERT_OK(iree_hal_amd_gpu_queue_membership_acquire(
      &membership_, &family_, &params, &second));
  const amdf_status_t error =
      amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_TRUE(iree_hal_amd_gpu_failure_begin(&failure_, error, "native wait",
                                             iree_time_now()));
  iree_hal_amd_gpu_completion_request_failure(&completion_, error);
  JoinCompletionWorker();
  inactivate_ = [&](Queue* queue) {
    if (queue->ordinal == 2) {
      iree_hal_queue_release(first);
      EXPECT_EQ(destroyed_.load(), 0u);
    }
  };
  amdf_status_t status = AMDF_STATUS_OK;
  EXPECT_TRUE(iree_hal_amd_gpu_queue_membership_try_failure(
      &membership_, IREE_HAL_AMD_GPU_FAILURE_INACTIVATING,
      IREE_STATUS_DATA_LOSS, &status));
  EXPECT_EQ(status, AMDF_STATUS_OK);
  iree_hal_amd_gpu_queue_membership_finish_failure(&membership_,
                                                   AMDF_STATUS_OK);
  EXPECT_EQ(destroyed_.load(), 1u);
  iree_hal_queue_release(second);
  FinishCompletionOwner();
  EXPECT_EQ(destroyed_.load(), 2u);
}

INSTANTIATE_TEST_SUITE_P(Deadline, MembershipTest,
                         ::testing::Values(0u, 30000u));

}  // namespace
