// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "iree/base/tooling/flags.h"
#include "iree/hal/vm/types.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/bytecode/module.h"
#include "iree/vm/sync.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/module.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/storage.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"

IREE_FLAG(string, peer_load_sources, "", "Peer-load source catalog.");

namespace {

// Drives a model program whose stage binds another shard's root. The shape
// under test is entirely the ordinary one: a stage's bindings arrive through
// the issue-time binding table that runner.execute_N builds from the hal.buffer
// references the model program passes, and those references come from
// storage.buffer(ordinal). Nothing between the model program and the HAL asks
// which device allocated a bound buffer, so the only thing a peer load needs is
// for one of the model's declared roots to be the peer's region, which the
// hosting service supplies as an adoption.
class PeerLoadTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    IREE_ASSERT_OK(
        loom_runtime_test_host_create(2, iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
  }

  static void TearDownTestSuite() {
    iree_hal_driver_release(driver_);
    loom_runtime_host_release(host_);
    driver_ = nullptr;
    host_ = nullptr;
  }

  void SetUp() override {
    directory_ =
        std::filesystem::path(FLAG_peer_load_sources).parent_path().string();
    loom_runtime_retirement_initialize(&retirement_);
  }

  void TearDown() override {
    for (auto* execution : executions_) {
      if (execution) {
        IREE_EXPECT_OK(loom_runtime_execution_drain(execution));
      }
    }
    iree_vm_process_release(process_);
    if (invocation_) {
      iree_vm_invocation_deinitialize(invocation_);
    }
    iree_vm_program_release(program_);
    iree_vm_module_release(storage_module_);
    iree_vm_module_release(runner_);
    iree_vm_module_release(bytecode_);
    // Roots retire before the retirement owner they were tracked against, and
    // both retire before the pools and the externally owned peer region.
    loom_runtime_storage_release(&storage_);
    loom_runtime_retirement_await(&retirement_);
    loom_runtime_retirement_deinitialize(&retirement_);
    loom_runtime_storage_deinitialize(&storage_, iree_allocator_system());
    if (environment_) {
      iree_vm_environment_free(environment_);
    }
    loom_runtime_preparation_free(preparation_);
    iree_hal_command_buffer_release(command_);
    loom_runtime_jit_release(jit_);
    iree_hal_buffer_release(peer_buffer_);
    for (auto* execution : executions_) {
      loom_runtime_execution_release(execution);
    }
    if (group_) {
      IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    }
  }

  // Distinct physical members when the linked leaf exposes at least |count|
  // devices in its own URI scheme, and otherwise its default device repeated.
  // Only a multi-card host gives the reader and the published tensor separate
  // physical owners, which is why every peer case skips without placement.
  static std::vector<std::string> MemberUris(iree_host_size_t count) {
    const auto* leaf = loom_runtime_test_device();
    const std::string scheme(leaf->driver_name.data, leaf->driver_name.size);
    iree_host_size_t available = 0;
    iree_hal_device_info_t* infos = nullptr;
    iree_status_t query = iree_hal_driver_query_available_devices(
        driver_, leaf->driver_name, iree_allocator_system(), &available,
        &infos);
    if (iree_status_is_ok(query)) {
      iree_allocator_free(iree_allocator_system(), infos);
    } else {
      available = 0;
      iree_status_ignore(query);
    }
    std::vector<std::string> uris;
    for (iree_host_size_t i = 0; i < count; ++i) {
      uris.push_back(available >= count ? scheme + "://" + std::to_string(i)
                                        : std::string(leaf->device_uri.data,
                                                      leaf->device_uri.size));
    }
    return uris;
  }

  // The leaf's own default device, which every linked driver accepts.
  static std::vector<std::string> DefaultUri() {
    const auto* leaf = loom_runtime_test_device();
    return {std::string(leaf->device_uri.data, leaf->device_uri.size)};
  }

  // Sealed group over |uris|, each member keyed by its ordinal.
  void CreateGroup(const std::vector<std::string>& uris) {
    std::vector<loom_runtime_device_options_t> options(uris.size());
    names_.resize(uris.size());
    for (size_t i = 0; i < uris.size(); ++i) {
      names_[i] = "device" + std::to_string(i);
      options[i] = {
          .driver = driver_,
          .uri = iree_make_string_view(uris[i].data(), uris[i].size()),
          .name = iree_make_string_view(names_[i].data(), names_[i].size()),
      };
    }
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(
        host_, options.size(), options.data(), iree_allocator_system(),
        &group_));
  }

  // Exact physical allocation domain of one group device, or INVALID when the
  // topology exposes no unambiguous domain for it.
  uint32_t PhysicalNode(iree_host_size_t device_index) {
    const auto* topology = iree_hal_device_group_topology(
        loom_runtime_device_group_handle(group_));
    uint32_t node = IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID;
    for (uint32_t i = 0; i < iree_hal_topology_node_count(topology); ++i) {
      const auto* candidate = iree_hal_topology_node_at(topology, i);
      if (candidate->kind == IREE_HAL_TOPOLOGY_NODE_KIND_PHYSICAL_DEVICE &&
          candidate->device_ordinal == (uint32_t)device_index) {
        if (node != IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID) {
          return IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID;
        }
        node = candidate->ordinal;
      }
    }
    return node;
  }

  // True while the native allocator can enforce a per-device domain. A shard
  // set requires one, so a host without it cannot place the published tensor
  // on a device other than the reader's and proves nothing about a peer.
  bool PlacementIsEnforceable(iree_host_size_t device_index, uint32_t node) {
    const iree_hal_pool_family_access_t family = {
        .family = iree_hal_queue_family(loom_runtime_device_transfer_queue(
            loom_runtime_device_group_at(group_, device_index))),
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
    };
    const iree_hal_slab_pool_options_t options = {
        .placement = {IREE_HAL_POOL_PLACEMENT_PREFERRED, node},
    };
    iree_hal_pool_t* qualified = nullptr;
    iree_status_t created = iree_hal_slab_pool_create(
        loom_runtime_device_group_handle(group_), {1, &family}, &options,
        iree_allocator_system(), &qualified);
    if (!iree_status_is_ok(created)) {
      iree_status_ignore(created);
      return false;
    }
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(qualified, &capabilities);
    iree_hal_pool_release(qualified);
    return capabilities.placement.mode == IREE_HAL_POOL_PLACEMENT_REQUIRED &&
           capabilities.placement.node == node;
  }

  // Captures the two-root declaration every case in this file shares.
  void DeclareRoots() {
    IREE_ASSERT_OK(
        iree_vm_environment_allocate(iree_allocator_system(), &environment_));
    const iree_vm_ref_type_table_t* table = nullptr;
    IREE_ASSERT_OK(iree_hal_vm_register_types(environment_, &table));
    IREE_ASSERT_OK(iree_hal_vm_types_resolve(table, &types_));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment_, IREE_SV("vm")),
        &vm_types_));
    const std::string path = directory_ + "/prepare.loom";
    const loom_runtime_sources_t local = {.base_directory = IREE_SV(".")};
    IREE_ASSERT_OK(loom_runtime_preparation_allocate(
        loom_runtime_host_target_environment(host_), environment_, &local,
        iree_make_cstring_view(path.c_str()), IREE_SV("declare"),
        LOOM_RUNTIME_PREPARATION_FLAG_STORAGE, iree_vm_variant_span_empty(),
        iree_vm_variant_span_empty(), iree_vm_module_span_empty(),
        &compilation_, iree_allocator_system(), &preparation_));
    ASSERT_EQ(loom_runtime_preparation_storage_count(preparation_), 2u);
  }

  // Compiles and records the peer-reading stage for |device|'s own dispatch
  // family. The recorded command carries no bindings: both roots remain
  // replaceable issue-time bindings, which is the whole reason a runtime
  // supplied region can reach a dispatch at all.
  void RecordStage(loom_runtime_device_t* device) {
    const iree_string_view_t providers[] = {IREE_SV("kernels.loom")};
    const loom_runtime_sources_t sources = {
        .base_directory = iree_make_cstring_view(directory_.c_str()),
        .count = IREE_ARRAYSIZE(providers),
        .values = providers,
    };
    IREE_ASSERT_OK(loom_runtime_device_create_jit(device, &sources, nullptr,
                                                  &compilation_, &jit_));
    const loomc_config_options_t config = {};
    loom_runtime_jit_stage_t* stage = nullptr;
    IREE_ASSERT_OK(
        loom_runtime_jit_compile(jit_, IREE_SV("peer_scale"), &config, &stage));
    iree_status_t recorded = loom_runtime_jit_stage_record(
        stage,
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        loom_runtime_device_command_mode(device), nullptr, nullptr, &command_);
    loom_runtime_jit_stage_free(stage);
    IREE_ASSERT_OK(recorded);
  }

  // Links the model program against the runner stage table and the model's own
  // root table, then resolves its single entry point.
  void CreateModel(loom_runtime_execution_t* execution,
                   iree_vm_function_t* out_entry) {
    const loom_runtime_stage_t stages[] = {{command_, 2}};
    const loom_runtime_module_options_t module_options = {
        .binding_capacity = 2,
        .stages = {IREE_ARRAYSIZE(stages), stages},
    };
    IREE_ASSERT_OK(loom_runtime_module_create(
        &types_, execution, module_options, iree_allocator_system(), &runner_));
    const loom_runtime_storage_module_options_t storage_options = {
        .execution = execution,
        .buffers = {storage_.count, storage_.buffers},
    };
    IREE_ASSERT_OK(loom_runtime_storage_module_create(
        &types_, &vm_types_, storage_options, iree_allocator_system(),
        &storage_module_));
    const std::string path = directory_ + "/model.loom";
    const iree_string_view_t roots[] = {IREE_SVL("read_peer")};
    const loom_runtime_sources_t local = {.base_directory = IREE_SV(".")};
    iree_const_byte_span_t image;
    IREE_ASSERT_OK(loom_runtime_jit_compile_vm(
        loom_runtime_host_target_environment(host_), &local,
        iree_make_cstring_view(path.c_str()), IREE_ARRAYSIZE(roots), roots,
        &compilation_, iree_allocator_system(), &image));
    iree_status_t created = iree_vm_bytecode_module_create_trusted(
        environment_, IREE_SV("model"), {image, iree_allocator_system()},
        iree_allocator_system(), &bytecode_);
    if (!iree_status_is_ok(created)) {
      iree_allocator_free(iree_allocator_system(), (void*)image.data);
    }
    IREE_ASSERT_OK(created);
    iree_vm_module_t* libraries[] = {runner_, storage_module_};
    IREE_ASSERT_OK(iree_vm_program_create(
        {bytecode_, iree_vm_module_span_from_array(libraries)},
        iree_allocator_system(), &program_));
    IREE_ASSERT_OK(iree_vm_invocation_initialize(
        iree_make_byte_span(invocation_storage_.data(),
                            invocation_storage_.size()),
        &invocation_));
    IREE_ASSERT_OK(iree_vm_process_create(program_, invocation_,
                                          iree_vm_variant_span_empty(),
                                          iree_allocator_system(), &process_));
    IREE_ASSERT_OK(iree_vm_process_lookup_function(
        process_, IREE_SV("model"), IREE_SV("read_peer"), out_entry));
  }

  // Whole-region transfer descriptor shared by the upload and the readback.
  static constexpr iree_hal_transfer_region_t WholeRegion() {
    return {.row_length = kPeerBytes, .row_count = 1, .slice_count = 1};
  }

  // One decode step's slice of a tensor-parallel hidden state.
  static constexpr iree_device_size_t kPeerBytes = 9216;
  static constexpr size_t kPeerWords = kPeerBytes / sizeof(int32_t);
  // Declared base alignment of both roots.
  static constexpr uint64_t kAlignment = 256;
  // Shared compiler workers and I/O services outliving every device.
  inline static loom_runtime_host_t* host_ = nullptr;
  // Exact physical driver supplied by the target-specific test leaf.
  inline static iree_hal_driver_t* driver_ = nullptr;
  // Copied compiler evidence retained beyond individual results.
  loom_runtime_compilation_report_t compilation_ = {};
  // One application group over the members this case asked for.
  loom_runtime_device_group_t* group_ = nullptr;
  // Application keys, borrowed by the group through its lifetime.
  std::vector<std::string> names_;
  // Shard pools in shard order, borrowed from the group.
  std::array<loom_runtime_pool_t*, 2> shards_ = {};
  // Independent model timelines, one per participating device.
  std::array<loom_runtime_execution_t*, 2> executions_ = {};
  // Externally owned published tensor, allocated from its own shard's pool.
  iree_hal_buffer_t* peer_buffer_ = nullptr;
  // Model-resident compiler for the reading device.
  loom_runtime_jit_t* jit_ = nullptr;
  // Recorded peer-reading stage, retaining its executable.
  iree_hal_command_buffer_t* command_ = nullptr;
  // Owned cold declarations of the two roots.
  loom_runtime_preparation_t* preparation_ = nullptr;
  // Final ownership of the materialized roots.
  loom_runtime_retirement_t retirement_ = {};
  // Materialized root table, one adopted entry and one allocated entry.
  loom_runtime_storage_t storage_ = {};
  // VM reference type registry outliving every module below.
  iree_vm_environment_t* environment_ = nullptr;
  // HAL and core reference identities borrowed from that environment.
  iree_hal_vm_types_t types_ = {};
  iree_vm_ref_types_t vm_types_ = {};
  // Runner, storage, and model modules of one linked program.
  iree_vm_module_t* runner_ = nullptr;
  iree_vm_module_t* storage_module_ = nullptr;
  iree_vm_module_t* bytecode_ = nullptr;
  iree_vm_program_t* program_ = nullptr;
  // Aligned invocation backing.
  alignas(iree_max_align_t) std::array<uint8_t, 16384> invocation_storage_ = {};
  iree_vm_invocation_t* invocation_ = nullptr;
  iree_vm_process_t* process_ = nullptr;
  // Portable source location from runfiles.
  std::string directory_;
  // Published words and the words the dispatch wrote back, both host side and
  // outliving every accepted transfer including an assertion exit.
  std::array<int32_t, kPeerWords> published_ = {};
  std::array<int32_t, kPeerWords> observed_ = {};
};

// The whole point: a dispatch issued by one device's model program reads a
// tensor that lives in another device's shard pool, word for word.
TEST_F(PeerLoadTest, StageDispatchReadsPeerShardThroughAdoptedRoot) {
  constexpr iree_host_size_t kMemberCount = 2;
  ASSERT_NO_FATAL_FAILURE(CreateGroup(MemberUris(kMemberCount)));
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    const uint32_t node = PhysicalNode(i);
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, node)) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("hidden"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = kMemberCount,
  };
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards_.data()));
  // A host that opened one card twice would place both shards in one domain
  // and the read would never leave it, so the separation is asserted here
  // rather than inferred from the member count.
  std::array<uint32_t, kMemberCount> placed = {};
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(loom_runtime_pool_storage(shards_[i]),
                                     &capabilities);
    ASSERT_EQ(capabilities.placement.mode, IREE_HAL_POOL_PLACEMENT_REQUIRED);
    placed[i] = capabilities.placement.node;
  }
  if (placed[0] == placed[1]) {
    GTEST_SKIP() << "both shards are required onto physical node " << placed[0]
                 << ", so a peer read cannot be distinguished from a local one";
  }
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), shards_[i], &executions_[i]));
  }
  // Shard 1's published tensor: allocated from shard 1's own pool, which is
  // required onto shard 1's physical device, and written through shard 1's own
  // timeline. The reader never writes it.
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(shards_[1]),
      iree_hal_make_pool_reservation_request(kPeerBytes, kAlignment),
      iree_infinite_timeout(), &peer_buffer_));
  for (size_t i = 0; i < published_.size(); ++i) {
    published_[i] = static_cast<int32_t>(0x00c0ffee + 31 * (int)i);
  }
  const iree_hal_transfer_region_t region = WholeRegion();
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = published_.data(),
              .target_buffer = peer_buffer_,
              .region = &region,
          },
  };
  uint64_t work = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(executions_[1], 1, &upload, &work));
  IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[1]));

  // Shard 0's model: its stage, its declarations, and a root table whose first
  // entry is shard 1's region.
  ASSERT_NO_FATAL_FAILURE(RecordStage(loom_runtime_device_group_at(group_, 0)));
  ASSERT_NO_FATAL_FAILURE(DeclareRoots());
  const loom_runtime_storage_adoption_t adoption = {
      .ordinal = 0,
      .buffer = peer_buffer_,
      .offset = 0,
  };
  IREE_ASSERT_OK(loom_runtime_storage_initialize(
      preparation_, loom_runtime_device_group_handle(group_), executions_[0],
      loom_runtime_pool_storage(shards_[0]), 1, &adoption, &retirement_,
      iree_allocator_system(), &storage_));
  ASSERT_EQ(storage_.count, 2u);
  ASSERT_NE(storage_.buffers[0], nullptr);
  ASSERT_NE(storage_.buffers[1], nullptr);
  EXPECT_EQ(iree_hal_buffer_byte_length(storage_.buffers[0]), kPeerBytes);
  EXPECT_EQ(iree_hal_buffer_byte_length(storage_.buffers[1]), kPeerBytes);

  iree_vm_function_t entry = {};
  ASSERT_NO_FATAL_FAILURE(CreateModel(executions_[0], &entry));
  loom_runtime_storage_module_set_access(storage_module_,
                                         LOOM_RUNTIME_STORAGE_ACCESS_SUBMIT);
  iree_vm_variant_t results[1] = {};
  iree_status_t invoked =
      iree_vm_invoke(invocation_, entry, iree_vm_variant_span_empty(),
                     iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  loom_runtime_storage_module_set_access(storage_module_,
                                         LOOM_RUNTIME_STORAGE_ACCESS_NONE);
  IREE_ASSERT_OK(invoked);
  // The correctness proof uses a plain host join rather than a published flag:
  // what is under test is the read, not the ordering primitive.
  IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[0]));

  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = storage_.buffers[1],
              .target = observed_.data(),
              .region = &region,
          },
  };
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(executions_[0], 1, &download, &work));
  IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[0]));
  size_t wrong = 0;
  for (size_t i = 0; i < observed_.size(); ++i) {
    wrong += observed_[i] != published_[i] * 7 + 3;
  }
  EXPECT_EQ(wrong, 0u) << wrong << " of " << observed_.size()
                       << " words were not read from the peer shard";
  if (wrong == 0) {
    fprintf(stderr,
            "read %zu words from a shard required onto physical node %u "
            "through a dispatch on the device owning node %u\n",
            observed_.size(), placed[1], placed[0]);
  }
}

// A misdeclared adopted root is a load failure, before anything is allocated.
// This needs no placement, so it runs on every host.
TEST_F(PeerLoadTest, AdoptedRootQualificationRejectsMisdeclaredRegions) {
  ASSERT_NO_FATAL_FAILURE(CreateGroup(DefaultUri()));
  const loom_runtime_pool_options_t pool_options = {};
  loom_runtime_pool_t* pool = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("local"), UINT64_C(1)}, &pool_options, &pool));
  IREE_ASSERT_OK(loom_runtime_device_create_execution(
      loom_runtime_device_group_at(group_, 0), pool, &executions_[0]));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(pool),
      iree_hal_make_pool_reservation_request(kPeerBytes, kAlignment),
      iree_infinite_timeout(), &peer_buffer_));
  ASSERT_NO_FATAL_FAILURE(DeclareRoots());
  iree_hal_pool_t* storage = loom_runtime_pool_storage(pool);
  iree_hal_device_group_t* handle = loom_runtime_device_group_handle(group_);
  const loom_runtime_storage_adoption_t undeclared = {
      .ordinal = 2, .buffer = peer_buffer_, .offset = 0};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_runtime_storage_initialize(preparation_, handle, executions_[0],
                                      storage, 1, &undeclared, &retirement_,
                                      iree_allocator_system(), &storage_));
  const loom_runtime_storage_adoption_t absent = {
      .ordinal = 0, .buffer = nullptr, .offset = 0};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_storage_initialize(preparation_, handle, executions_[0],
                                      storage, 1, &absent, &retirement_,
                                      iree_allocator_system(), &storage_));
  const loom_runtime_storage_adoption_t twice[] = {
      {.ordinal = 0, .buffer = peer_buffer_, .offset = 0},
      {.ordinal = 0, .buffer = peer_buffer_, .offset = 0},
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      loom_runtime_storage_initialize(preparation_, handle, executions_[0],
                                      storage, 2, twice, &retirement_,
                                      iree_allocator_system(), &storage_));
  const loom_runtime_storage_adoption_t misaligned = {
      .ordinal = 0, .buffer = peer_buffer_, .offset = 4};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_storage_initialize(preparation_, handle, executions_[0],
                                      storage, 1, &misaligned, &retirement_,
                                      iree_allocator_system(), &storage_));
  const loom_runtime_storage_adoption_t truncated = {
      .ordinal = 0, .buffer = peer_buffer_, .offset = kAlignment};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_runtime_storage_initialize(preparation_, handle, executions_[0],
                                      storage, 1, &truncated, &retirement_,
                                      iree_allocator_system(), &storage_));
  EXPECT_EQ(storage_.count, 0u);
  // The same declaration with a region that fits materializes both roots.
  const loom_runtime_storage_adoption_t accepted = {
      .ordinal = 0, .buffer = peer_buffer_, .offset = 0};
  IREE_ASSERT_OK(loom_runtime_storage_initialize(
      preparation_, handle, executions_[0], storage, 1, &accepted, &retirement_,
      iree_allocator_system(), &storage_));
  ASSERT_EQ(storage_.count, 2u);
  EXPECT_EQ(iree_hal_buffer_byte_length(storage_.buffers[0]), kPeerBytes);
  EXPECT_EQ(iree_hal_buffer_byte_length(storage_.buffers[1]), kPeerBytes);
}

}  // namespace
