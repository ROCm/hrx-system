// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/vm/error.h"

#include <cstdint>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/environment.h"
#include "iree/vm/test_allocator.h"

namespace {

using iree::vm::testing::CountingAllocator;

TEST(VMErrorTest, EmptyNeedsNoStorage) {
  CountingAllocator allocator(1);
  iree_vm_error_t* owner = nullptr;
  IREE_ASSERT_OK(iree_vm_error_from_status_move(iree_ok_status(),
                                                allocator.allocator(), &owner));
  IREE_ASSERT_OK(
      iree_vm_error_join(owner, nullptr, allocator.allocator(), &owner));
  EXPECT_EQ(owner, nullptr);
  EXPECT_EQ(iree_vm_error_code(owner), IREE_STATUS_OK);
  EXPECT_EQ(iree_vm_error_diagnostic_count(owner), 0u);
  EXPECT_EQ(allocator.allocation_count(), 0u);
  IREE_EXPECT_OK(iree_vm_error_consume_status(owner));
}

static iree_status_t RecordPayload(void* user_data,
                                   const iree_status_payload_t* payload) {
  static_cast<std::vector<uintptr_t>*>(user_data)->push_back(
      reinterpret_cast<uintptr_t>(payload));
  return iree_ok_status();
}

TEST(VMErrorTest, PreservesPayloadsAndMovesTheLastOwnerBeyondTeardown) {
  iree_vm_environment_t* environment = nullptr;
  IREE_ASSERT_OK(
      iree_vm_environment_allocate(iree_allocator_system(), &environment));
  iree_vm_ref_types_t types;
  IREE_ASSERT_OK(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  EXPECT_NE(types.error, types.buffer);

  CountingAllocator allocator;
  iree_status_t value =
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid dimensions");
  value = iree_status_annotate_copy(value, IREE_SV("input 2"));
  const uintptr_t identity = reinterpret_cast<uintptr_t>(value);
  std::vector<uintptr_t> before;
  IREE_ASSERT_OK(iree_status_enumerate_payloads(value, RecordPayload, &before));
  iree_vm_error_t* owner = nullptr;
  IREE_ASSERT_OK(
      iree_vm_error_from_status_move(value, allocator.allocator(), &owner));

  iree_vm_variant_t argument =
      iree_vm_error_variant_from_ptr_move(&types, &owner);
  EXPECT_EQ(owner, nullptr);
  iree_vm_error_t* receipt = nullptr;
  IREE_ASSERT_OK(
      iree_vm_error_ptr_from_variant_retained(&types, argument, &receipt));
  iree_vm_variant_reset(&argument);
  iree_vm_environment_free(environment);
  EXPECT_EQ(allocator.free_count(), 0u);

  iree_vm_error_retain(receipt);
  iree_status_t shared = iree_vm_error_consume_status(receipt);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
  EXPECT_NE(reinterpret_cast<uintptr_t>(shared), identity);
  EXPECT_TRUE(iree_string_view_equal(iree_status_message(shared),
                                     IREE_SV("invalid dimensions")));
#endif
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, shared);
  const iree_status_t* observed = iree_vm_error_diagnostic_at(receipt, 0);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(*observed), identity);
  iree_status_t unique = iree_vm_error_consume_status(receipt);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(unique), identity);
  std::vector<uintptr_t> after;
  IREE_ASSERT_OK(iree_status_enumerate_payloads(unique, RecordPayload, &after));
  EXPECT_EQ(before, after);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, unique);
  EXPECT_EQ(allocator.allocation_count(), allocator.free_count());
}

TEST(VMErrorTest, JoinRetainsOrderedOriginalsIncludingAliases) {
  CountingAllocator allocator;
  iree_vm_error_t* work = nullptr;
  iree_vm_error_t* cleanup = nullptr;
  IREE_ASSERT_OK(iree_vm_error_from_status_move(
      iree_make_status(IREE_STATUS_NOT_FOUND, "work"), allocator.allocator(),
      &work));
  IREE_ASSERT_OK(iree_vm_error_from_status_move(
      iree_make_status(IREE_STATUS_DATA_LOSS, "cleanup"), allocator.allocator(),
      &cleanup));
  iree_vm_error_t* identity = nullptr;
  IREE_ASSERT_OK(
      iree_vm_error_join(nullptr, work, iree_allocator_null(), &identity));
  EXPECT_EQ(identity, work);
  iree_vm_error_release(identity);

  CountingAllocator fail(1);
  iree_vm_error_t* pair = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_vm_error_join(work, cleanup, fail.allocator(), &pair));
  EXPECT_EQ(pair, nullptr);
  IREE_ASSERT_OK(
      iree_vm_error_join(work, cleanup, allocator.allocator(), &pair));
  iree_vm_error_t* joined = nullptr;
  IREE_ASSERT_OK(
      iree_vm_error_join(pair, work, allocator.allocator(), &joined));
  iree_vm_error_release(pair);
  iree_vm_error_retain(joined);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        iree_vm_error_consume_status(joined));
  EXPECT_EQ(iree_vm_error_code(joined), IREE_STATUS_NOT_FOUND);
  ASSERT_EQ(iree_vm_error_diagnostic_count(joined), 3u);
  EXPECT_EQ(iree_vm_error_diagnostic_at(joined, 0),
            iree_vm_error_diagnostic_at(work, 0));
  EXPECT_EQ(iree_vm_error_diagnostic_at(joined, 1),
            iree_vm_error_diagnostic_at(cleanup, 0));
  EXPECT_EQ(iree_vm_error_diagnostic_at(joined, 2),
            iree_vm_error_diagnostic_at(work, 0));
  iree_vm_error_release(work);
  iree_vm_error_release(cleanup);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        iree_vm_error_consume_status(joined));
  EXPECT_EQ(allocator.allocation_count(), allocator.free_count());
}

TEST(VMErrorTest, AllocationFailureReturnsOriginalError) {
  CountingAllocator allocator(1);
  iree_status_t value = iree_make_status(IREE_STATUS_DATA_LOSS, "partial read");
  const uintptr_t identity = reinterpret_cast<uintptr_t>(value);
  iree_vm_error_t* owner = nullptr;
  iree_status_t status =
      iree_vm_error_from_status_move(value, allocator.allocator(), &owner);
#if IREE_STATUS_FEATURES == 0
  IREE_ASSERT_OK(status);
  EXPECT_EQ(allocator.allocation_count(), 0u);
  status = iree_vm_error_consume_status(owner);
#else
  EXPECT_EQ(owner, nullptr);
  EXPECT_EQ(allocator.allocation_count(), 1u);
#endif
  EXPECT_EQ(reinterpret_cast<uintptr_t>(status), identity);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, status);
  EXPECT_EQ(allocator.free_count(), 0u);
}

}  // namespace
