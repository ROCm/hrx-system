// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/buffer.h"

#include <array>
#include <string>
#include <vector>

#include "iree/hal/buffer_view_util.h"
#include "iree/hal/memory_scope.h"
#include "iree/hal/testing/mapped_transfer_buffer.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::hal::testing::MakeMappedTransferBuffer;

TEST(BufferViewMathTest, PackedSizes) {
  const auto dense = IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  iree_device_size_t size = 0;
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_size(
      0, nullptr, IREE_HAL_ELEMENT_TYPE_INT_32, dense, &size));
  EXPECT_EQ(size, 4u);
  // Exercise complete groups of eight and every partial group at each width.
  for (uint32_t bits = 1; bits <= UINT8_MAX; ++bits) {
    const auto type =
        iree_hal_make_element_type(IREE_HAL_NUMERICAL_TYPE_UNKNOWN, bits);
    for (iree_hal_dim_t count = 0; count <= 16; ++count) {
      IREE_ASSERT_OK(
          iree_hal_buffer_compute_view_size(1, &count, type, dense, &size));
      EXPECT_EQ(size, (bits * count + 7) / 8);
    }
  }
}

TEST(BufferViewMathTest, LargeRepresentableByteCounts) {
  const auto dense = IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  const iree_hal_dim_t count =
      iree_min(IREE_DEVICE_SIZE_MAX, IREE_HOST_SIZE_MAX);
  iree_device_size_t size = 0;
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_size(
      1, &count, IREE_HAL_ELEMENT_TYPE_UINT_8, dense, &size));
  EXPECT_EQ(size, count);
  EXPECT_EQ(
      iree_hal_element_packed_byte_count(IREE_HAL_ELEMENT_TYPE_UINT_8, count),
      size);
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_size(
      1, &count, IREE_HAL_ELEMENT_TYPE_INT_4, dense, &size));
  EXPECT_EQ(size, count / 2 + 1);
  EXPECT_EQ(
      iree_hal_element_packed_byte_count(IREE_HAL_ELEMENT_TYPE_INT_4, count),
      size);
}

TEST(BufferViewMathTest, ShapeProductAndByteCountOverflows) {
  const auto dense = IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  const iree_hal_dim_t shape[] = {IREE_DEVICE_SIZE_MAX / 2 + 2, 2, 0};
  iree_device_size_t size = 3;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_compute_view_size(2, shape, IREE_HAL_ELEMENT_TYPE_UINT_8,
                                        dense, &size));
  EXPECT_EQ(size, 0u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_compute_view_size(1, shape, IREE_HAL_ELEMENT_TYPE_UINT_16,
                                        dense, &size));
  EXPECT_EQ(size, 0u);
  // A zero dimension makes the full product zero even after a large prefix.
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_size(
      3, shape, IREE_HAL_ELEMENT_TYPE_UINT_16, dense, &size));
  EXPECT_EQ(size, 0u);
}

TEST(BufferViewMathTest, ContiguousRanges) {
  const auto dense = IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  const auto type = IREE_HAL_ELEMENT_TYPE_UINT_16;
  iree_device_size_t offset = 0;
  iree_device_size_t length = 0;
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_range(
      0, nullptr, type, dense, 0, nullptr, 0, nullptr, &offset, &length));
  EXPECT_EQ(offset, 0u);
  EXPECT_EQ(length, 2u);

  const iree_hal_dim_t shape[] = {3, 4, 5};
  const iree_hal_dim_t start[] = {1, 1, 0};
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_offset(3, shape, type, dense, 3,
                                                     start, &offset));
  EXPECT_EQ(offset, 50u);
  const iree_hal_dim_t whole_rows[] = {1, 2, 5};
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_range(
      3, shape, type, dense, 3, start, 3, whole_rows, &offset, &length));
  EXPECT_EQ(offset, 50u);
  EXPECT_EQ(length, 20u);
  const iree_hal_dim_t partial_rows[] = {1, 2, 4};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_buffer_compute_view_range(3, shape, type, dense, 3, start, 3,
                                         partial_rows, &offset, &length));
  EXPECT_EQ(offset, 0u);
  EXPECT_EQ(length, 0u);
  const iree_hal_dim_t empty[] = {2, 3, 0};
  IREE_ASSERT_OK(iree_hal_buffer_compute_view_range(
      3, shape, type, dense, 3, start, 3, empty, &offset, &length));
  EXPECT_EQ(offset, 50u);
  EXPECT_EQ(length, 0u);
}

TEST(BufferViewMathTest, InvalidIndicesAndExtents) {
  const auto dense = IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  const auto type = IREE_HAL_ELEMENT_TYPE_UINT_8;
  const iree_hal_dim_t dim = 3;
  const iree_hal_dim_t start = 2;
  const iree_hal_dim_t extent = IREE_DEVICE_SIZE_MAX;
  iree_device_size_t offset = 1;
  iree_device_size_t length = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_compute_view_range(1, &dim, type, dense, 1, &start, 1,
                                         &extent, &offset, &length));
  EXPECT_EQ(offset, 0u);
  EXPECT_EQ(length, 0u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_buffer_compute_view_offset(
                            1, &dim, type, dense, 1, &dim, &offset));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_buffer_compute_view_offset(
                            1, &dim, type, dense, 0, nullptr, &offset));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_buffer_compute_view_offset(1, &dim, IREE_HAL_ELEMENT_TYPE_INT_4,
                                          dense, 1, &start, &offset));
}

TEST(BufferViewMathTest, UnrepresentableStrides) {
  const auto dense = IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  const iree_hal_dim_t shape[] = {IREE_DEVICE_SIZE_MAX / 2 + 2, 2};
  const iree_hal_dim_t start[] = {shape[0] - 1, 0};
  const iree_hal_dim_t lengths[] = {1, 2};
  iree_device_size_t offset = 1;
  iree_device_size_t length = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_compute_view_offset(
          2, shape, IREE_HAL_ELEMENT_TYPE_UINT_8, dense, 2, start, &offset));
  EXPECT_EQ(offset, 0u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_buffer_compute_view_range(
                            1, shape, IREE_HAL_ELEMENT_TYPE_UINT_16, dense, 1,
                            start, 1, lengths, &offset, &length));
  EXPECT_EQ(offset, 0u);
  EXPECT_EQ(length, 0u);
}

TEST(BufferBindingTest, PublishesEveryInterfaceAndPreservesNativeFacts) {
  uint8_t storage[256] = {};
  const uint16_t types[] = {
      IREE_HAL_BUFFER_INTERFACE_HOST,
      IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
      IREE_HAL_BUFFER_INTERFACE_VULKAN_BUFFER,
      IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA,
      IREE_HAL_BUFFER_INTERFACE_XDNA_FIRMWARE,
      IREE_HAL_BUFFER_INTERFACE_RDMA,
      IREE_HAL_BUFFER_INTERFACE_REGISTERED_IO,
      IREE_HAL_BUFFER_INTERFACE_REMOTE,
      IREE_HAL_BUFFER_INTERFACE_WEBGPU_BUFFER,
  };
  struct NativeTable {
    // Generic representations copied and translated by the shared publisher.
    iree_hal_buffer_native_binding_t bindings[IREE_ARRAYSIZE(types)];
    // Producer-specific value data borrowed unchanged by native consumers.
    uint64_t native_facts;
  } source = {}, target = {};
  source.bindings[0].host_pointer = storage;
  source.bindings[1].device_address = 0x1000;
  source.bindings[2].vulkan = {7, 64};
  source.bindings[3].device_address = 0x2000;
  source.bindings[4].device_address = 0x3000;
  source.bindings[5].rdma = {0x4000, 11, 22};
  source.bindings[6].registered_io = {storage, 33, 128};
  source.bindings[7].remote = {44, 256};
  source.bindings[8].webgpu = {55, 512};
  source.native_facts = 0x123456789ABCDEF0;
  const iree_hal_buffer_binding_layout_t layout = {
      sizeof(source), IREE_ARRAYSIZE(types), 0, types};
  iree_hal_buffer_memory_view_t memory = {
      .bindings = source.bindings,
      .binding_offset = 16,
  };
  iree_hal_buffer_memory_copy_bindings(&memory, &layout, target.bindings);
  EXPECT_EQ(target.bindings[0].host_pointer, storage + 16);
  EXPECT_EQ(target.bindings[1].device_address, 0x1010u);
  EXPECT_EQ(target.bindings[2].vulkan.buffer, 7u);
  EXPECT_EQ(target.bindings[2].vulkan.offset, 80u);
  EXPECT_EQ(target.bindings[3].device_address, 0x2010u);
  EXPECT_EQ(target.bindings[4].device_address, 0x3010u);
  EXPECT_EQ(target.bindings[5].rdma.address, 0x4010u);
  EXPECT_EQ(target.bindings[5].rdma.local_key, 11u);
  EXPECT_EQ(target.bindings[5].rdma.remote_key, 22u);
  EXPECT_EQ(target.bindings[6].registered_io.table, storage);
  EXPECT_EQ(target.bindings[6].registered_io.index, 33u);
  EXPECT_EQ(target.bindings[6].registered_io.offset, 144u);
  EXPECT_EQ(target.bindings[7].remote.object_id, 44u);
  EXPECT_EQ(target.bindings[7].remote.offset, 272u);
  EXPECT_EQ(target.bindings[8].webgpu.buffer, 55u);
  EXPECT_EQ(target.bindings[8].webgpu.offset, 528u);
  EXPECT_EQ(target.native_facts, source.native_facts);

  // A resource without an optional raw address does not acquire one merely
  // because its view begins at a nonzero offset.
  source.bindings[0].host_pointer = nullptr;
  for (uint16_t index : {1, 3, 4}) {
    source.bindings[index].device_address = 0;
  }
  iree_hal_buffer_memory_copy_bindings(&memory, &layout, target.bindings);
  EXPECT_EQ(target.bindings[0].host_pointer, nullptr);
  for (uint16_t index : {1, 3, 4}) {
    EXPECT_EQ(target.bindings[index].device_address, 0u);
  }
}

static std::string FormatMemoryType(iree_hal_memory_type_t memory_type) {
  iree_bitfield_string_temp_t temporary;
  const iree_string_view_t value =
      iree_hal_memory_type_format(memory_type, &temporary);
  return std::string(value.data, value.size);
}

TEST(MemoryTypeTest, EncodesLocalityIndependentlyFromCoherence) {
  EXPECT_EQ(IREE_HAL_MEMORY_TYPE_HOST_LOCAL, 0x42u);
  EXPECT_EQ(
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_COHERENT,
      0x46u);
  EXPECT_EQ(IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
            0x72u);
  EXPECT_EQ(IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
                IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
            0x76u);
}

TEST(MemoryTypeTest, RoundTripsOrthogonalLocalityAndCoherence) {
  static const struct {
    iree_hal_memory_type_t memory_type;
    const char* value;
  } cases[] = {
      {IREE_HAL_MEMORY_TYPE_HOST_LOCAL, "HOST_LOCAL"},
      {IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_COHERENT,
       "HOST_LOCAL|HOST_COHERENT"},
      {IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
       "HOST_LOCAL|DEVICE_LOCAL"},
      {IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
           IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
       "HOST_LOCAL|DEVICE_LOCAL|HOST_COHERENT"},
  };
  for (const auto& test_case : cases) {
    EXPECT_EQ(FormatMemoryType(test_case.memory_type), test_case.value);
    iree_hal_memory_type_t parsed_memory_type = 0;
    IREE_EXPECT_OK(iree_hal_memory_type_parse(
        iree_make_cstring_view(test_case.value), &parsed_memory_type));
    EXPECT_EQ(parsed_memory_type, test_case.memory_type);
  }
}

TEST(BufferRangeTest, AcceptsContainedRanges) {
  iree_hal_buffer_t buffer = {.byte_length = 16};

  IREE_EXPECT_OK(iree_hal_buffer_validate_range(&buffer, 0, 16));
  IREE_EXPECT_OK(iree_hal_buffer_validate_range(&buffer, 7, 9));
  IREE_EXPECT_OK(iree_hal_buffer_validate_range(&buffer, 16, 0));
}

TEST(BufferRangeTest, RejectsOutOfRangeAndOverflowingRanges) {
  iree_hal_buffer_t buffer = {
      .byte_length = 16,
  };

  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_buffer_validate_range(&buffer, 17, 0));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_buffer_validate_range(&buffer, 15, 2));

  buffer.byte_length = IREE_DEVICE_SIZE_MAX;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_validate_range(&buffer, IREE_DEVICE_SIZE_MAX - 3, 8));
}

TEST(BufferRangeTest, ResolvesWholeSubrangesWithoutWrapping) {
  iree_device_size_t offset = 0;
  iree_device_size_t length = 0;
  IREE_ASSERT_OK(iree_hal_buffer_calculate_range(
      8, 16, 4, IREE_HAL_WHOLE_BUFFER, &offset, &length));
  EXPECT_EQ(12u, offset);
  EXPECT_EQ(12u, length);
  IREE_ASSERT_OK(iree_hal_buffer_calculate_range(
      8, 16, 16, IREE_HAL_WHOLE_BUFFER, &offset, &length));
  EXPECT_EQ(24u, offset);
  EXPECT_EQ(0u, length);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_calculate_range(0, 16, 4, IREE_DEVICE_SIZE_MAX - 1,
                                      &offset, &length));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_calculate_range(IREE_DEVICE_SIZE_MAX - 7, 16, 8, 4,
                                      &offset, &length));
  EXPECT_EQ(0u, offset);
  EXPECT_EQ(0u, length);
}

TEST(BufferPermissionTest, OpaqueStorageRequiresEitherDirection) {
  for (iree_hal_buffer_usage_t usage :
       {IREE_HAL_BUFFER_USAGE_STORAGE_READ, IREE_HAL_BUFFER_USAGE_STORAGE_WRITE,
        IREE_HAL_BUFFER_USAGE_STORAGE}) {
    IREE_EXPECT_OK(iree_hal_buffer_validate_usage_any(
        usage, IREE_HAL_BUFFER_USAGE_STORAGE));
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_validate_usage_any(IREE_HAL_BUFFER_USAGE_TRANSFER,
                                         IREE_HAL_BUFFER_USAGE_STORAGE));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_validate_usage(IREE_HAL_BUFFER_USAGE_STORAGE_READ,
                                     IREE_HAL_BUFFER_USAGE_STORAGE_WRITE));
}

TEST(BufferPermissionTest, ValidatesAccessAndUsage) {
  IREE_EXPECT_OK(iree_hal_buffer_validate_access(IREE_HAL_MEMORY_ACCESS_READ,
                                                 IREE_HAL_MEMORY_ACCESS_READ));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_validate_access(IREE_HAL_MEMORY_ACCESS_READ,
                                      IREE_HAL_MEMORY_ACCESS_WRITE));

  IREE_EXPECT_OK(
      iree_hal_buffer_validate_usage(IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
                                     IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_validate_usage(IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
                                     IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET));
}

TEST(BufferPermissionTest, RequiresOnlyReadWritePermissions) {
  for (iree_hal_memory_access_t access :
       {IREE_HAL_MEMORY_ACCESS_READ, IREE_HAL_MEMORY_ACCESS_WRITE,
        IREE_HAL_MEMORY_ACCESS_ALL}) {
    IREE_EXPECT_OK(
        iree_hal_buffer_validate_access(IREE_HAL_MEMORY_ACCESS_ALL, access));
  }
  for (iree_hal_memory_access_t access :
       {0u, 1u << 4, (1u << 5) | IREE_HAL_MEMORY_ACCESS_WRITE}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_hal_buffer_validate_access(IREE_HAL_MEMORY_ACCESS_ALL, access));
  }
}

static void CountBufferRelease(void* user_data, iree_hal_buffer_t* buffer) {
  ++*static_cast<int*>(user_data);
}

struct SubspanAllocatorState {
  // Number of view wrappers allocated but not yet freed.
  iree_host_size_t live_allocation_count = 0;
  // Whether new allocations fail while existing wrappers remain releasable.
  bool fail_allocations = false;
};

static iree_status_t SubspanAllocatorCtl(void* self,
                                         iree_allocator_command_t command,
                                         const void* params, void** inout_ptr) {
  auto* state = static_cast<SubspanAllocatorState*>(self);
  const bool is_allocation = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                             command == IREE_ALLOCATOR_COMMAND_CALLOC;
  if (is_allocation && state->fail_allocations) {
    return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
  }
  iree_allocator_t system_allocator = iree_allocator_system();
  iree_status_t status =
      system_allocator.ctl(system_allocator.self, command, params, inout_ptr);
  if (iree_status_is_ok(status)) {
    if (is_allocation) {
      ++state->live_allocation_count;
    } else if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      --state->live_allocation_count;
    }
  }
  return status;
}

class BufferSubspanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
        iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
        IREE_HAL_MEMORY_ACCESS_ALL, IREE_HAL_BUFFER_USAGE_MAPPING,
        sizeof(storage_), iree_make_byte_span(storage_, sizeof(storage_)),
        ReleaseCallback(), iree_allocator_system(), &root_));
  }

  void TearDown() override {
    iree_hal_buffer_release(root_);
    EXPECT_EQ(0u, allocator_state_.live_allocation_count);
  }

  iree_allocator_t ViewAllocator() {
    return iree_allocator_t{&allocator_state_, SubspanAllocatorCtl};
  }

  iree_hal_buffer_release_callback_t ReleaseCallback() {
    return iree_hal_buffer_release_callback_t{
        +[](void* user_data, iree_hal_buffer_t* buffer) {
          auto* offsets =
              static_cast<std::vector<iree_device_size_t>*>(user_data);
          offsets->push_back(iree_hal_buffer_byte_offset(buffer));
        },
        &released_offsets_};
  }

  // Real backing for all views; callback observations never access retired
  // data.
  alignas(64) uint8_t storage_[1024] = {};
  // Native allocation retained by the fixture unless explicitly released.
  iree_hal_buffer_t* root_ = nullptr;
  // Host allocation accounting for view wrappers only.
  SubspanAllocatorState allocator_state_;
  // Original allocation-relative offsets in callback execution order.
  std::vector<iree_device_size_t> released_offsets_;
};

TEST_F(BufferSubspanTest, NestedViewsAndSiblingsRetainTheReleaseOwner) {
  iree_hal_buffer_t* owner = nullptr;
  IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
      root_, 32, 768, ReleaseCallback(), ViewAllocator(), &owner));
  iree_hal_buffer_t* sibling = nullptr;
  IREE_ASSERT_OK(
      iree_hal_buffer_subspan(owner, 0, 16, ViewAllocator(), &sibling));
  iree_hal_buffer_t* intermediate = nullptr;
  IREE_ASSERT_OK(
      iree_hal_buffer_subspan(owner, 16, 512, ViewAllocator(), &intermediate));
  iree_hal_buffer_t* child = nullptr;
  IREE_ASSERT_OK(
      iree_hal_buffer_subspan(intermediate, 8, 16, ViewAllocator(), &child));
  EXPECT_EQ(root_, iree_hal_buffer_allocated_buffer(child));
  EXPECT_EQ(56u, iree_hal_buffer_byte_offset(child));
  EXPECT_EQ(16u, iree_hal_buffer_byte_length(child));

  iree_hal_buffer_release(owner);
  iree_hal_buffer_release(intermediate);
  EXPECT_EQ(3u, allocator_state_.live_allocation_count);
  EXPECT_TRUE(released_offsets_.empty());
  iree_hal_buffer_release(child);
  EXPECT_EQ(2u, allocator_state_.live_allocation_count);
  EXPECT_TRUE(released_offsets_.empty());
  iree_hal_buffer_release(sibling);
  EXPECT_EQ(0u, allocator_state_.live_allocation_count);
  EXPECT_EQ((std::vector<iree_device_size_t>{32}), released_offsets_);
}

TEST_F(BufferSubspanTest, RepeatedSlicingDoesNotRetainIntermediateViews) {
  for (bool has_owner : {false, true}) {
    SCOPED_TRACE(has_owner);
    iree_hal_buffer_t* view = root_;
    if (has_owner) {
      IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
          root_, 32, 768, ReleaseCallback(), ViewAllocator(), &view));
    } else {
      iree_hal_buffer_retain(view);
    }
    for (int i = 0; i < 256; ++i) {
      iree_hal_buffer_t* child = nullptr;
      IREE_ASSERT_OK(iree_hal_buffer_subspan(view, 1, IREE_HAL_WHOLE_BUFFER,
                                             ViewAllocator(), &child));
      iree_hal_buffer_release(view);
      view = child;
      EXPECT_EQ(root_, iree_hal_buffer_allocated_buffer(view));
      EXPECT_EQ(has_owner ? 2u : 1u, allocator_state_.live_allocation_count);
      EXPECT_TRUE(released_offsets_.empty());
    }
    EXPECT_EQ(has_owner ? 288u : 256u, iree_hal_buffer_byte_offset(view));
    iree_hal_buffer_release(view);
    EXPECT_EQ(0u, allocator_state_.live_allocation_count);
  }
  EXPECT_EQ((std::vector<iree_device_size_t>{32}), released_offsets_);
}

TEST_F(BufferSubspanTest, WholeViewRetainsTheSameOwnerWithoutAllocating) {
  iree_hal_buffer_t* owner = nullptr;
  IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
      root_, 32, 64, ReleaseCallback(), ViewAllocator(), &owner));
  allocator_state_.fail_allocations = true;
  iree_hal_buffer_t* alias = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(owner, 0, IREE_HAL_WHOLE_BUFFER,
                                         ViewAllocator(), &alias));
  EXPECT_EQ(owner, alias);
  iree_hal_buffer_release(owner);
  EXPECT_TRUE(released_offsets_.empty());
  iree_hal_buffer_release(alias);
  EXPECT_EQ((std::vector<iree_device_size_t>{32}), released_offsets_);
}

TEST_F(BufferSubspanTest, IndependentCallbacksComposeInLifetimeOrder) {
  iree_hal_buffer_t* outer = nullptr;
  IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
      root_, 32, 768, ReleaseCallback(), ViewAllocator(), &outer));
  iree_hal_buffer_t* inner = nullptr;
  IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
      outer, 48, 512, ReleaseCallback(), ViewAllocator(), &inner));
  EXPECT_EQ(root_, iree_hal_buffer_allocated_buffer(inner));
  iree_hal_buffer_t* child = nullptr;
  IREE_ASSERT_OK(
      iree_hal_buffer_subspan(inner, 8, 16, ViewAllocator(), &child));
  EXPECT_EQ(root_, iree_hal_buffer_allocated_buffer(child));
  EXPECT_EQ(56u, iree_hal_buffer_byte_offset(child));

  iree_hal_buffer_release(root_);
  root_ = nullptr;
  iree_hal_buffer_release(outer);
  iree_hal_buffer_release(inner);
  EXPECT_TRUE(released_offsets_.empty());
  iree_hal_buffer_release(child);
  // The inner callback runs with its containing owner still retained. The
  // final owner releases the native allocation before its own callback.
  EXPECT_EQ((std::vector<iree_device_size_t>{48, 0, 32}), released_offsets_);
}

TEST_F(BufferSubspanTest, AllocationFailureLeavesOwnershipWithTheCaller) {
  iree_hal_buffer_t* owner = nullptr;
  IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
      root_, 32, 768, ReleaseCallback(), ViewAllocator(), &owner));
  allocator_state_.fail_allocations = true;
  iree_hal_buffer_t* child = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_subspan_buffer_create_with_callback(
          owner, 48, 64, ReleaseCallback(), ViewAllocator(), &child));
  EXPECT_EQ(nullptr, child);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_buffer_subspan(owner, 16, 64, ViewAllocator(), &child));
  EXPECT_EQ(nullptr, child);
  EXPECT_EQ(1u, allocator_state_.live_allocation_count);
  EXPECT_TRUE(released_offsets_.empty());
  iree_hal_buffer_release(owner);
  EXPECT_EQ(0u, allocator_state_.live_allocation_count);
  EXPECT_EQ((std::vector<iree_device_size_t>{32}), released_offsets_);
}

TEST(BufferExportTest, NestedSubspansPreserveStorageCoordinates) {
  alignas(64) uint8_t storage[128] = {};
  int release_count = 0;
  iree_hal_buffer_release_callback_t release_callback = {
      .fn = CountBufferRelease,
      .user_data = &release_count,
  };
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
      iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      IREE_HAL_MEMORY_ACCESS_ALL,
      IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT |
          IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED,
      sizeof(storage), iree_make_byte_span(storage, 96), release_callback,
      iree_allocator_system(), &buffer));

  iree_hal_external_storage_t external_storage = {};
  iree_hal_buffer_range_t logical_range = {};
  IREE_ASSERT_OK(iree_hal_buffer_export(
      buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
      &external_storage, &logical_range));
  EXPECT_EQ(storage, external_storage.payload.host_pointer);
  EXPECT_EQ(sizeof(storage), external_storage.byte_length);
  EXPECT_EQ(0u, logical_range.byte_offset);
  EXPECT_EQ(96u, logical_range.byte_length);
  iree_hal_external_storage_release(&external_storage);

  iree_hal_buffer_t* subspan = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(buffer, 16, 64,
                                         iree_allocator_system(), &subspan));
  iree_hal_buffer_t* nested_subspan = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(
      subspan, 8, 16, iree_allocator_system(), &nested_subspan));
  iree_hal_buffer_release(subspan);
  iree_hal_buffer_release(buffer);

  IREE_ASSERT_OK(iree_hal_buffer_export(
      nested_subspan, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
      &external_storage, &logical_range));
  EXPECT_EQ(storage, external_storage.payload.host_pointer);
  EXPECT_EQ(sizeof(storage), external_storage.byte_length);
  EXPECT_EQ(24u, logical_range.byte_offset);
  EXPECT_EQ(16u, logical_range.byte_length);
  const uint8_t pattern = 0xA7;
  IREE_ASSERT_OK(iree_hal_buffer_map_fill(
      nested_subspan, 0, IREE_HAL_WHOLE_BUFFER, &pattern, sizeof(pattern)));
  auto* exported_bytes =
      static_cast<uint8_t*>(external_storage.payload.host_pointer) +
      logical_range.byte_offset;
  for (size_t i = 0; i < logical_range.byte_length; ++i) {
    EXPECT_EQ(pattern, exported_bytes[i]);
  }
  EXPECT_EQ(0, storage[23]);
  EXPECT_EQ(0, storage[40]);

  iree_hal_external_storage_release(&external_storage);
  IREE_ASSERT_OK(iree_hal_buffer_export(
      nested_subspan, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_DEVICE_ADDRESS),
      &external_storage, &logical_range));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(storage),
            external_storage.payload.device_address);
  EXPECT_EQ(sizeof(storage), external_storage.byte_length);
  EXPECT_EQ(24u, logical_range.byte_offset);
  EXPECT_EQ(16u, logical_range.byte_length);
  EXPECT_EQ(0, release_count);
  iree_hal_external_storage_release(&external_storage);
  iree_hal_buffer_release(nested_subspan);
  EXPECT_EQ(1, release_count);
}

TEST(BufferExportTest, FailureClearsOutputAndPreservesMappingRequirements) {
  alignas(64) uint8_t storage[64] = {};
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
      iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      IREE_HAL_MEMORY_ACCESS_ALL, IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT,
      sizeof(storage), iree_make_byte_span(storage, sizeof(storage)),
      iree_hal_buffer_release_callback_null(), iree_allocator_system(),
      &buffer));

  iree_hal_external_storage_t external_storage = {};
  iree_hal_buffer_range_t logical_range = {};
  IREE_ASSERT_OK(iree_hal_buffer_export(
      buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
      &external_storage, &logical_range));
  iree_hal_external_storage_release(&external_storage);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNAVAILABLE,
      iree_hal_buffer_export(
          buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
          iree_hal_make_external_storage_class(
              IREE_HAL_EXTERNAL_STORAGE_TYPE_OPAQUE_FD),
          &external_storage, &logical_range));
  EXPECT_EQ(IREE_HAL_EXTERNAL_STORAGE_TYPE_NONE,
            external_storage.storage_class.type);
  EXPECT_EQ(0u, external_storage.byte_length);
  EXPECT_EQ(nullptr, external_storage.payload.host_pointer);
  EXPECT_EQ(0u, logical_range.byte_length);

  IREE_ASSERT_OK(iree_hal_buffer_export(
      buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
      &external_storage, &logical_range));
  iree_hal_external_storage_release(&external_storage);
  iree_hal_buffer_release(buffer);
  IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
      iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      IREE_HAL_MEMORY_ACCESS_ALL, IREE_HAL_BUFFER_USAGE_TRANSFER,
      sizeof(storage), iree_make_byte_span(storage, sizeof(storage)),
      iree_hal_buffer_release_callback_null(), iree_allocator_system(),
      &buffer));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_export(
          buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
          iree_hal_make_external_storage_class(
              IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
          &external_storage, &logical_range));
  EXPECT_EQ(IREE_HAL_EXTERNAL_STORAGE_TYPE_NONE,
            external_storage.storage_class.type);
  EXPECT_EQ(0u, external_storage.byte_length);
  EXPECT_EQ(nullptr, external_storage.payload.host_pointer);
  EXPECT_EQ(0u, logical_range.byte_length);
  iree_hal_buffer_release(buffer);
}

class BufferMapTest : public ::testing::TestWithParam<iree_hal_mapping_mode_t> {
 protected:
  void SetUp() override {
    for (size_t i = 0; i < sizeof(storage_); ++i) {
      storage_[i] = i;
    }
    IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
        iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
        IREE_HAL_MEMORY_ACCESS_ALL,
        IREE_HAL_BUFFER_USAGE_MAPPING |
            IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT,
        sizeof(storage_), iree_make_byte_span(storage_, sizeof(storage_)),
        iree_hal_buffer_release_callback_null(), iree_allocator_system(),
        &buffer_));
    iree_hal_buffer_t* outer = nullptr;
    IREE_ASSERT_OK(iree_hal_buffer_subspan(buffer_, 8, 48,
                                           iree_allocator_system(), &outer));
    IREE_ASSERT_OK(
        iree_hal_buffer_subspan(outer, 5, 24, iree_allocator_system(), &view_));
    iree_hal_buffer_release(outer);
  }

  void TearDown() override {
    iree_hal_buffer_release(view_);
    iree_hal_buffer_release(buffer_);
  }

  // Imported host storage, including bytes outside the nested logical view.
  alignas(64) uint8_t storage_[64] = {};
  // Root view of the imported allocation.
  iree_hal_buffer_t* buffer_ = nullptr;
  // Nested view starting at byte 13 of storage_.
  iree_hal_buffer_t* view_ = nullptr;
};

TEST_P(BufferMapTest, ReadWritePreservesContentsWithEitherAliasPromise) {
  for (iree_hal_buffer_map_flags_t flags :
       {IREE_HAL_BUFFER_MAP_FLAG_NONE, IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS}) {
    iree_hal_buffer_mapping_t mapping = {};
    IREE_ASSERT_OK(iree_hal_buffer_map_range(
        view_, GetParam(), IREE_HAL_MEMORY_ACCESS_ALL, flags, 3, 16, &mapping));
    EXPECT_EQ(storage_ + 16, mapping.contents.data);
    EXPECT_EQ(16u, mapping.contents.data_length);
    for (size_t i = 0; i < sizeof(storage_); ++i) {
      EXPECT_EQ(i, storage_[i]);
    }
    IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  }
}

TEST_P(BufferMapTest, PreparedDiscardAppliesOnlyWhenCommitted) {
  iree_hal_buffer_mapping_t mapping = {};
  IREE_ASSERT_OK(iree_hal_buffer_prepare_map_range(
      view_, GetParam(), IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_DISCARD, 3, 16, &mapping));
  EXPECT_EQ(nullptr, mapping.contents.data);
  for (size_t i = 0; i < sizeof(storage_); ++i) {
    EXPECT_EQ(i, storage_[i]);
  }
  IREE_ASSERT_OK(iree_hal_buffer_commit_map_range(&mapping));
  EXPECT_EQ(storage_ + 16, mapping.contents.data);
  memset(mapping.contents.data, 0xA5, mapping.contents.data_length);
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  for (size_t i = 0; i < sizeof(storage_); ++i) {
    EXPECT_EQ(i >= 16 && i < 32 ? 0xA5u : i, storage_[i]);
  }
}

TEST_P(BufferMapTest, RejectsInvalidFlagsBeforeMapping) {
  iree_hal_buffer_mapping_t mapping = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_buffer_map_range(
                            view_, GetParam(), IREE_HAL_MEMORY_ACCESS_READ,
                            IREE_HAL_BUFFER_MAP_FLAG_DISCARD, 0, 8, &mapping));
  EXPECT_EQ(nullptr, mapping.buffer);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_buffer_map_range(view_, GetParam(), IREE_HAL_MEMORY_ACCESS_ALL,
                                static_cast<iree_hal_buffer_map_flags_t>(0x80),
                                0, 8, &mapping));
  EXPECT_EQ(nullptr, mapping.buffer);
  for (size_t i = 0; i < sizeof(storage_); ++i) {
    EXPECT_EQ(i, storage_[i]);
  }
}

INSTANTIATE_TEST_SUITE_P(Modes, BufferMapTest,
                         ::testing::Values(IREE_HAL_MAPPING_MODE_SCOPED,
                                           IREE_HAL_MAPPING_MODE_PERSISTENT));

TEST(BufferHostExecutionTest, CacheOperationsDoNotRequirePublicMaps) {
  for (iree_hal_memory_type_t coherence :
       {0u, static_cast<uint32_t>(IREE_HAL_MEMORY_TYPE_HOST_COHERENT)}) {
    auto buffer = MakeMappedTransferBuffer(coherence);
    buffer->allowed_usage = IREE_HAL_BUFFER_USAGE_STORAGE;
    iree_hal_buffer_t* view = nullptr;
    IREE_ASSERT_OK(iree_hal_buffer_subspan(buffer.get(), 7, 40,
                                           iree_allocator_system(), &view));
    iree_hal_buffer_mapping_t mapping = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_PERMISSION_DENIED,
        iree_hal_buffer_map_range(
            view, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_ALL,
            IREE_HAL_BUFFER_MAP_FLAG_NONE, 3, 8, &mapping));
    iree_byte_span_t span;
    IREE_ASSERT_OK(iree_hal_buffer_native_host_span(view, 3, 8, &span));
    memset(span.data, 0x57, span.data_length);
    IREE_ASSERT_OK(iree_hal_buffer_flush_host_range(view, 3, 8));
    EXPECT_EQ(buffer->flush_count, 1u);
    EXPECT_EQ(buffer->maintenance_range.offset, 10u);
    EXPECT_EQ(buffer->maintenance_range.length, 8u);
    EXPECT_EQ(buffer->device_contents[10], 0x57);
    EXPECT_EQ(buffer->device_contents[9], 0u);
    EXPECT_EQ(buffer->device_contents[18], 0u);
    buffer->device_contents[12] = 0x92;
    IREE_ASSERT_OK(
        iree_hal_buffer_invalidate_host_range(view, 5, IREE_HAL_WHOLE_BUFFER));
    EXPECT_EQ(buffer->invalidate_count, 1u);
    EXPECT_EQ(buffer->maintenance_range.offset, 12u);
    EXPECT_EQ(buffer->maintenance_range.length, 35u);
    EXPECT_EQ(span.data[2], 0x92);
    EXPECT_EQ(buffer->mapping_count, 0u);
    iree_hal_buffer_release(view);
  }
}

TEST(BufferHostExecutionTest, EnforcesRangeAccessAndNativeFailures) {
  auto buffer = MakeMappedTransferBuffer();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_buffer_flush_host_range(buffer.get(), 60, 8));
  buffer->allowed_access = IREE_HAL_MEMORY_ACCESS_READ;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                        iree_hal_buffer_flush_host_range(buffer.get(), 0, 8));
  buffer->allowed_access = IREE_HAL_MEMORY_ACCESS_WRITE;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_invalidate_host_range(buffer.get(), 0, 8));
  EXPECT_EQ(buffer->flush_count, 0u);
  EXPECT_EQ(buffer->invalidate_count, 0u);
  buffer->allowed_access = IREE_HAL_MEMORY_ACCESS_ALL;
  buffer->flush_code = IREE_STATUS_UNAVAILABLE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_buffer_flush_host_range(buffer.get(), 0, 8));
  buffer->invalidate_code = IREE_STATUS_DATA_LOSS;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_buffer_invalidate_host_range(buffer.get(), 0, 8));
  buffer->host_binding.host_pointer = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      iree_hal_buffer_invalidate_host_range(buffer.get(), 0, 8));
  EXPECT_EQ(buffer->flush_count, 1u);
  EXPECT_EQ(buffer->invalidate_count, 1u);
}

TEST(BufferMappedTransferTest, ReadObservesEveryCompletedWrite) {
  for (iree_hal_memory_type_t coherence :
       {0u, static_cast<uint32_t>(IREE_HAL_MEMORY_TYPE_HOST_COHERENT)}) {
    auto source = MakeMappedTransferBuffer(coherence);
    for (uint8_t batch = 1; batch <= 4; ++batch) {
      for (size_t i = 0; i < source->device_contents.size(); ++i) {
        source->device_contents[i] = batch * 17 + i;
      }
      std::array<uint8_t, 8> output = {};
      IREE_ASSERT_OK(iree_hal_buffer_map_read(source.get(), 9, output.data(),
                                              output.size()));
      for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], source->device_contents[9 + i]);
      }
      EXPECT_EQ(source->mapping_count, 0u);
    }
    EXPECT_EQ(source->invalidate_count, coherence ? 0u : 4u);
    EXPECT_EQ(source->flush_count, 0u);
  }
}

TEST(BufferMappedTransferTest, CopyTransitionsOnlyTheCopiedRanges) {
  for (iree_hal_memory_type_t source_coherence :
       {0u, static_cast<uint32_t>(IREE_HAL_MEMORY_TYPE_HOST_COHERENT)}) {
    for (iree_hal_memory_type_t target_coherence :
         {0u, static_cast<uint32_t>(IREE_HAL_MEMORY_TYPE_HOST_COHERENT)}) {
      for (iree_device_size_t length :
           {iree_device_size_t{8}, IREE_HAL_WHOLE_BUFFER}) {
        auto source = MakeMappedTransferBuffer(source_coherence);
        auto target = MakeMappedTransferBuffer(target_coherence);
        const size_t copied_length = length == IREE_HAL_WHOLE_BUFFER ? 50 : 8;
        for (uint8_t batch = 1; batch <= 4; ++batch) {
          for (size_t i = 0; i < source->device_contents.size(); ++i) {
            source->device_contents[i] = batch * 17 + i;
          }
          target->device_contents.fill(0xE7);
          target->host_contents.fill(0xA9);
          IREE_ASSERT_OK(iree_hal_buffer_map_copy(source.get(), 9, target.get(),
                                                  14, length));
          for (size_t i = 0; i < target->device_contents.size(); ++i) {
            EXPECT_EQ(target->device_contents[i],
                      i >= 14 && i < 14 + copied_length
                          ? source->device_contents[9 + i - 14]
                          : 0xE7);
            if (!source_coherence) {
              EXPECT_EQ(source->host_contents[i],
                        i >= 9 && i < 9 + copied_length
                            ? source->device_contents[i]
                            : 0);
            }
          }
          EXPECT_EQ(source->mapping_count, 0u);
          EXPECT_EQ(target->mapping_count, 0u);
        }
        EXPECT_EQ(source->invalidate_count, source_coherence ? 0u : 4u);
        EXPECT_EQ(target->flush_count, target_coherence ? 0u : 4u);
        EXPECT_EQ(source->flush_count, 0u);
        EXPECT_EQ(target->invalidate_count, 0u);
      }
    }
  }
}

TEST(BufferMappedTransferTest, FailedInvalidationReturnsEveryMapping) {
  auto source = MakeMappedTransferBuffer();
  auto target = MakeMappedTransferBuffer();
  source->invalidate_code = IREE_STATUS_UNAVAILABLE;
  source->device_contents.fill(0x37);
  target->device_contents.fill(0xE7);
  std::array<uint8_t, 8> output;
  output.fill(0xA9);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNAVAILABLE,
      iree_hal_buffer_map_read(source.get(), 9, output.data(), output.size()));
  for (uint8_t value : output) {
    EXPECT_EQ(value, 0xA9);
  }
  EXPECT_EQ(source->mapping_count, 0u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_buffer_map_copy(source.get(), 9, target.get(),
                                                 14, output.size()));
  for (uint8_t value : target->device_contents) {
    EXPECT_EQ(value, 0xE7);
  }
  EXPECT_EQ(source->mapping_count, 0u);
  EXPECT_EQ(target->mapping_count, 0u);
  EXPECT_EQ(source->invalidate_count, 2u);
  EXPECT_EQ(target->flush_count, 0u);
}

// Native qualification is the dependency here. The mapping lifecycle, range
// resolution, recipe capture and host executor use their production APIs.
class BufferMappingTransitionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const iree_hal_buffer_binding_layout_t layout = {};
    IREE_ASSERT_OK(iree_hal_memory_contract_create(
        this, 4, &layout, iree_allocator_system(), &contract_));
    contract_->host.access = IREE_HAL_MEMORY_ACCESS_ALL;
    contract_->scopes[2].interfaces = 1u << IREE_HAL_BUFFER_INTERFACE_HOST;
    contract_->scopes[2].usage = IREE_HAL_BUFFER_USAGE_STORAGE;
    IREE_ASSERT_OK(iree_hal_memory_contract_initialize_transitions(
        contract_,
        [](void*, uint32_t producer, uint32_t consumer,
           iree_hal_memory_pair_info_t* out_info) -> iree_status_t {
          out_info->flags = IREE_HAL_MEMORY_PAIR_SHARED_BACKING_REACHABLE;
          out_info->release.kind = IREE_HAL_MEMORY_TRANSITION_KIND_NONE;
          out_info->acquire.kind = IREE_HAL_MEMORY_TRANSITION_KIND_NONE;
          if (producer == 1) {
            out_info->release.kind = IREE_HAL_MEMORY_TRANSITION_KIND_RANGE;
            out_info->release.executor =
                IREE_HAL_MEMORY_TRANSITION_EXECUTOR_HOST_API;
            out_info->release.operation =
                IREE_HAL_MEMORY_TRANSITION_OPERATION_HOST_FLUSH;
            out_info->release.range_granularity = 1;
          }
          if (consumer == 1) {
            out_info->acquire.kind = IREE_HAL_MEMORY_TRANSITION_KIND_RANGE;
            out_info->acquire.executor =
                IREE_HAL_MEMORY_TRANSITION_EXECUTOR_HOST_API;
            out_info->acquire.operation =
                IREE_HAL_MEMORY_TRANSITION_OPERATION_HOST_INVALIDATE;
            out_info->acquire.range_granularity = 1;
          }
          return iree_ok_status();
        },
        nullptr));
    const iree_hal_memory_transition_table_t table = {contract_};
    iree_hal_memory_transition_pair_t pair;
    IREE_ASSERT_OK(iree_hal_memory_transition_prepare_pair(
        table, {this, 1}, {this, 2}, IREE_HAL_MEMORY_TRANSITION_RELEASE,
        &pair));
    release_ = iree_hal_memory_transition_query(table, pair).release;
    release_recipe_ = iree_hal_memory_transition_recipe(
        table, pair, IREE_HAL_MEMORY_TRANSITION_RELEASE);
    IREE_ASSERT_OK(iree_hal_memory_transition_prepare_pair(
        table, {this, 2}, {this, 1}, IREE_HAL_MEMORY_TRANSITION_ACQUIRE,
        &pair));
    acquire_ = iree_hal_memory_transition_query(table, pair).acquire;
    acquire_recipe_ = iree_hal_memory_transition_recipe(
        table, pair, IREE_HAL_MEMORY_TRANSITION_ACQUIRE);
  }

  void TearDown() override { iree_hal_memory_contract_release(contract_); }

  // Captured qualification retained through each host call.
  iree_hal_memory_contract_t* contract_ = nullptr;
  // Required producer-local publication action.
  iree_hal_memory_effects_t release_ = {};
  // Required consumer-local observation action.
  iree_hal_memory_effects_t acquire_ = {};
  // Immutable publication recipe borrowed from the contract.
  const iree_hal_memory_transition_recipe_t* release_recipe_ = nullptr;
  // Immutable observation recipe borrowed from the contract.
  const iree_hal_memory_transition_recipe_t* acquire_recipe_ = nullptr;
};

TEST_F(BufferMappingTransitionTest, EmptyDirectProgramExecutesOnAnyHost) {
  auto buffer = MakeMappedTransferBuffer(IREE_HAL_MEMORY_TYPE_HOST_COHERENT);
  iree_hal_buffer_mapping_t mapping = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      buffer.get(), IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_ALL,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 3, 24, &mapping));
  memset(mapping.contents.data, 0x57, mapping.contents.data_length);
  for (auto kind : {IREE_HAL_MEMORY_TRANSITION_KIND_RANGE,
                    IREE_HAL_MEMORY_TRANSITION_KIND_GLOBAL}) {
    for (auto operation :
         {IREE_HAL_MEMORY_TRANSITION_OPERATION_HOST_FLUSH,
          IREE_HAL_MEMORY_TRANSITION_OPERATION_HOST_INVALIDATE}) {
      const iree_hal_memory_transition_recipe_info_t info = {
          .kind = kind,
          .executor = IREE_HAL_MEMORY_TRANSITION_EXECUTOR_HOST_DIRECT,
          .operation = operation,
          .range_granularity =
              kind == IREE_HAL_MEMORY_TRANSITION_KIND_RANGE ? 1u : 0u,
      };
      const iree_hal_memory_transition_recipe_t recipe = {
          .effects = {static_cast<uint32_t>(
              operation == IREE_HAL_MEMORY_TRANSITION_OPERATION_HOST_FLUSH
                  ? IREE_HAL_MEMORY_EFFECT_HOST_FLUSH
                  : IREE_HAL_MEMORY_EFFECT_HOST_INVALIDATE)},
          .operation_count = 1,
          .operations = &info,
      };
      const iree_hal_buffer_mapping_transition_t transitions[] = {
          {&mapping, 5, 8, &recipe},
          {&mapping, 0, IREE_HAL_WHOLE_BUFFER, &recipe},
          {&mapping, mapping.contents.data_length, 0, &recipe},
      };
      IREE_EXPECT_OK(iree_hal_buffer_mapping_memory_barrier(
          recipe.effects, IREE_ARRAYSIZE(transitions), transitions));
    }
  }
  EXPECT_EQ(buffer->flush_count, 0u);
  EXPECT_EQ(buffer->invalidate_count, 0u);
  for (iree_host_size_t i = 0; i < mapping.contents.data_length; ++i) {
    EXPECT_EQ(mapping.contents.data[i], 0x57);
  }
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
}

TEST_F(BufferMappingTransitionTest,
       NativeApiSurvivesCoherenceAndSubviewOffsets) {
  for (iree_hal_memory_type_t coherence :
       {0u, static_cast<uint32_t>(IREE_HAL_MEMORY_TYPE_HOST_COHERENT)}) {
    auto buffer = MakeMappedTransferBuffer(coherence);
    iree_hal_buffer_t* view = nullptr;
    IREE_ASSERT_OK(iree_hal_buffer_subspan(buffer.get(), 7, 40,
                                           iree_allocator_system(), &view));
    iree_hal_buffer_mapping_t mapping = {};
    IREE_ASSERT_OK(iree_hal_buffer_map_range(
        view, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_ALL,
        IREE_HAL_BUFFER_MAP_FLAG_NONE, 3, 24, &mapping));
    memset(mapping.contents.data, 0x57, mapping.contents.data_length);
    iree_hal_buffer_mapping_transition_t transition = {&mapping, 5, 8,
                                                       release_recipe_};
    IREE_ASSERT_OK(
        iree_hal_buffer_mapping_memory_barrier(release_, 1, &transition));
    EXPECT_EQ(buffer->flush_count, 1u);
    EXPECT_EQ(buffer->maintenance_range.offset, 15u);
    EXPECT_EQ(buffer->maintenance_range.length, 8u);
    EXPECT_EQ(buffer->device_contents[15], 0x57);
    buffer->device_contents[16] = 0x92;
    transition.recipe = acquire_recipe_;
    IREE_ASSERT_OK(
        iree_hal_buffer_mapping_memory_barrier(acquire_, 1, &transition));
    EXPECT_EQ(buffer->invalidate_count, 1u);
    EXPECT_EQ(buffer->maintenance_range.offset, 15u);
    EXPECT_EQ(buffer->maintenance_range.length, 8u);
    EXPECT_EQ(mapping.contents.data[6], 0x92);
    IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
    iree_hal_buffer_release(view);
    EXPECT_EQ(buffer->mapping_count, 0u);
  }
}

TEST_F(BufferMappingTransitionTest, PreflightsTheEntireBatchBeforeMaintenance) {
  auto buffer = MakeMappedTransferBuffer();
  iree_hal_buffer_mapping_t writable = {}, readable = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      buffer.get(), IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, 32, &writable));
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      buffer.get(), IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 32, 32, &readable));
  iree_hal_buffer_mapping_transition_t transitions[] = {
      {&writable, 0, IREE_HAL_WHOLE_BUFFER, release_recipe_},
      {&readable, 0, IREE_HAL_WHOLE_BUFFER, release_recipe_},
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_mapping_memory_barrier(release_, 2, transitions));
  EXPECT_EQ(buffer->flush_count, 0u);
  transitions[1] = {&writable, 31, 2, release_recipe_};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_buffer_mapping_memory_barrier(release_, 2, transitions));
  EXPECT_EQ(buffer->flush_count, 0u);
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&readable));
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&writable));
}

TEST_F(BufferMappingTransitionTest,
       NativeFailureStopsBatchAndPreservesOwnership) {
  auto first = MakeMappedTransferBuffer();
  auto second = MakeMappedTransferBuffer();
  second->flush_code = IREE_STATUS_UNAVAILABLE;
  first->host_contents.fill(0x38);
  second->host_contents.fill(0x29);
  iree_hal_buffer_mapping_t mappings[2] = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      first.get(), IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, 16, &mappings[0]));
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      second.get(), IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, 16, &mappings[1]));
  iree_hal_buffer_mapping_transition_t transitions[] = {
      {&mappings[0], 0, IREE_HAL_WHOLE_BUFFER, release_recipe_},
      {&mappings[1], 0, IREE_HAL_WHOLE_BUFFER, release_recipe_},
      {&mappings[0], 16, 0, release_recipe_},
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNAVAILABLE,
      iree_hal_buffer_mapping_memory_barrier(release_, 3, transitions));
  EXPECT_EQ(first->flush_count, 1u);
  EXPECT_EQ(second->flush_count, 1u);
  EXPECT_EQ(first->device_contents[0], 0x38);
  EXPECT_EQ(second->device_contents[0], 0u);
  EXPECT_EQ(first->mapping_count, 1u);
  EXPECT_EQ(second->mapping_count, 1u);
  for (auto& mapping : mappings) {
    IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  }
}

}  // namespace
