// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/licenses/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/memory.h"

#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdarg>
#include <cstring>
#include <optional>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/xdna/umd/drm/context.h"
#include "libamdf/src/xdna/umd/drm/device.h"
#include "libamdf/src/xdna/umd/drm/memory.h"

namespace {

// Only the DRM dependency is modeled. Allocation and imported descriptor
// ownership use the production memory implementation and real host resources.
struct NativeMemoryState {
  // File supporting GEM mmap for a driver with explicit device addresses.
  int descriptor = -1;
  // Address returned by GET_BO_INFO, or no reply on an injected I/O error.
  std::optional<uint64_t> device_address;
  // Number of GET_BO_INFO calls during attachment.
  uint32_t query_count = 0;
  // Terminal GEM-close error, or zero for successful local rollback.
  int close_error = ENODEV;
  // Number of native handle release attempts.
  uint32_t close_count = 0;
  // Number of unpublished memory headers returned to the host allocator.
  uint32_t metadata_free_count = 0;
  // Whether the modeled GEM handle remains unreleased.
  bool handle_live = false;
  // Independent backing reference held by a modeled imported GEM handle.
  int backing_descriptor = -1;
};

// Calls outside the fixture retain the real DRM dependency.
thread_local NativeMemoryState* native_memory = nullptr;

}  // namespace

extern "C" int __real_ioctl(int descriptor, unsigned long request, ...);

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  void* argument = va_arg(arguments, void*);
  va_end(arguments);
  if (native_memory == nullptr) {
    return __real_ioctl(descriptor, request, argument);
  }
  EXPECT_EQ(descriptor, native_memory->descriptor);
  switch (request) {
    case DRM_IOCTL_AMDXDNA_CREATE_BO: {
      auto* create = static_cast<amdxdna_drm_create_bo*>(argument);
      EXPECT_EQ(create->type, AMDXDNA_BO_SHARE);
      EXPECT_FALSE(native_memory->handle_live);
      if (create->vaddr != 0) {
        const auto* table =
            reinterpret_cast<const amdxdna_drm_va_tbl*>(create->vaddr);
        if (table->dmabuf_fd >= 0) {
          native_memory->backing_descriptor = dup(table->dmabuf_fd);
          EXPECT_GE(native_memory->backing_descriptor, 0);
        }
      }
      create->handle = 0x1234;
      native_memory->handle_live = true;
      return 0;
    }
    case DRM_IOCTL_AMDXDNA_GET_BO_INFO: {
      EXPECT_TRUE(native_memory->handle_live);
      ++native_memory->query_count;
      if (!native_memory->device_address.has_value()) {
        errno = EIO;
        return -1;
      }
      auto* info = static_cast<amdxdna_drm_get_bo_info*>(argument);
      info->map_offset = 0;
      info->vaddr = AMDXDNA_INVALID_ADDR;
      info->xdna_addr = *native_memory->device_address;
      return 0;
    }
    case DRM_IOCTL_GEM_CLOSE: {
      auto* release = static_cast<drm_gem_close*>(argument);
      EXPECT_EQ(release->handle, 0x1234u);
      EXPECT_TRUE(native_memory->handle_live);
      ++native_memory->close_count;
      if (native_memory->close_error != 0) {
        errno = native_memory->close_error;
        return -1;
      }
      if (native_memory->backing_descriptor != -1) {
        EXPECT_EQ(close(native_memory->backing_descriptor), 0);
        native_memory->backing_descriptor = -1;
      }
      native_memory->handle_live = false;
      return 0;
    }
    default:
      ADD_FAILURE() << "unexpected DRM memory ioctl: " << request;
      errno = ENOTTY;
      return -1;
  }
}

namespace {

class LinuxXdnaMemoryRollbackTest : public ::testing::Test {
 protected:
  void SetUp() override {
    native_memory = &native_;
    native_.descriptor = memfd_create("amdf-memory", MFD_CLOEXEC);
    ASSERT_GE(native_.descriptor, 0);
    device_.descriptor = native_.descriptor;
    device_.page_size = 4096;
    device_.cache_line_size = 64;
    device_.profile = &device_profile_;
    device_.host_allocator = amdf_allocator_system();
    device_.host_allocator.user_data = &native_;
    device_.host_allocator.free = [](void* user_data, void* allocation) {
      ++static_cast<NativeMemoryState*>(user_data)->metadata_free_count;
      amdf_free(amdf_allocator_system(), allocation);
    };
    std::memset(&result_, 0xA5, sizeof(result_));
  }

  void TearDown() override {
    EXPECT_EQ(native_.close_count, 1u);
    EXPECT_EQ(native_.metadata_free_count, 1u);
    EXPECT_EQ(native_.handle_live, native_.close_error != 0);
    EXPECT_EQ(memory_, nullptr);
    amdf_xdna_umd_memory_result_t original_result;
    std::memset(&original_result, 0xA5, sizeof(original_result));
    EXPECT_EQ(std::memcmp(&result_, &original_result, sizeof(result_)), 0);
    // A failed native close is deliberately not retried. Only the model's
    // independent test-file reference is reclaimed here, not a real GEM handle.
    if (native_.backing_descriptor != -1) {
      EXPECT_EQ(close(native_.backing_descriptor), 0);
    }
    EXPECT_EQ(close(native_.descriptor), 0);
    native_memory = nullptr;
  }

  amdf_memory_native_profile_t QueryProfile(uint32_t ordinal) {
    amdf_memory_native_profile_t profile = {};
    EXPECT_EQ(
        amdf_xdna_umd_device_query_memory_profile(&device_, ordinal, &profile),
        AMDF_STATUS_OK);
    return profile;
  }

  void ReleasePreparedState() {
    ASSERT_NE(memory_, nullptr);
    EXPECT_TRUE(native_.handle_live);
    EXPECT_EQ(native_.close_count, 0u);
    EXPECT_EQ(native_.metadata_free_count, 0u);
    const amdf_status_t status = amdf_xdna_umd_memory_destroy(memory_);
    if (native_.close_error != 0) {
      EXPECT_EQ(status, amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO,
                                         native_.close_error));
      EXPECT_EQ(native_.metadata_free_count, 0u);
      amdf_xdna_umd_memory_abandon(memory_);
    } else {
      EXPECT_EQ(status, AMDF_STATUS_OK);
    }
    memory_ = nullptr;
  }

  // Native failure and resource-consumption state.
  NativeMemoryState native_;
  // Complete address-translation limits for the test device.
  amdf_xdna_device_profile_t device_profile_ = {
      .dma = {.byte_offset = 0x80000000u, .address_bit_count = 48},
  };
  // Explicit live native device borrowed by the constructor.
  amdf_xdna_umd_device_t device_ = {};
  // Constructing owner's native state, including failed preparation progress.
  amdf_xdna_umd_memory_t* memory_ = nullptr;
  // Sentinel output unchanged by failed construction.
  amdf_xdna_umd_memory_result_t result_;
};

TEST_F(LinuxXdnaMemoryRollbackTest, RetainsFailedPreparationUntilOwnerCleanup) {
  const amdf_memory_native_profile_t profile = QueryProfile(0);
  amdf_memory_create_result_t failure = {};
  const amdf_memory_native_create_info_t create_info = {
      .byte_length = 4096,
      .failure = &failure,
  };
  EXPECT_EQ(amdf_xdna_umd_memory_prepare(&device_, &profile, &create_info,
                                         &memory_, &result_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(failure.failed_step, AMDF_MEMORY_CREATE_STEP_ATTACH_ACCESS);
  EXPECT_EQ(failure.access_ordinal, 0u);
  ReleasePreparedState();
}

TEST_F(LinuxXdnaMemoryRollbackTest, OwnerCanReleasePartiallyPreparedBuffer) {
  native_.close_error = 0;
  const amdf_memory_native_profile_t profile = QueryProfile(0);
  const amdf_memory_native_create_info_t create_info = {.byte_length = 4096};
  EXPECT_EQ(amdf_xdna_umd_memory_prepare(&device_, &profile, &create_info,
                                         &memory_, &result_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  ReleasePreparedState();
}

TEST_F(LinuxXdnaMemoryRollbackTest,
       ReleasesOwnedHostAliasWhenNativeBackingReleaseFails) {
  const amdf_memory_native_profile_t profile = QueryProfile(0);
  const amdf_memory_native_create_info_t create_info = {.byte_length = 4096};
  ASSERT_EQ(amdf_xdna_umd_memory_prepare(&device_, &profile, &create_info,
                                         &memory_, &result_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  void* alias = mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(alias, MAP_FAILED);
  memory_->host_view.base = alias;
  memory_->host_view.mapped_length = 4096;
  EXPECT_EQ(amdf_xdna_umd_memory_destroy(memory_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, native_.close_error));
  EXPECT_EQ(amdf_xdna_umd_memory_remaining_backing_byte_length(memory_), 4096u);
  EXPECT_EQ(memory_->host_view.mapped_length, 0u);
  amdf_xdna_umd_memory_abandon(memory_);
  memory_ = nullptr;
  unsigned char residency = 0;
  EXPECT_EQ(mincore(alias, 4096, &residency), -1);
  EXPECT_EQ(errno, ENOMEM);
}

class LinuxXdnaRegistrationFailureTest
    : public LinuxXdnaMemoryRollbackTest,
      public ::testing::WithParamInterface<std::optional<uint64_t>> {};

TEST_P(LinuxXdnaRegistrationFailureTest, LeavesCallerPagesAlone) {
  native_.device_address = GetParam();
  void* pages = mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pages, MAP_FAILED);
  const amdf_memory_native_profile_t profile = QueryProfile(2);
  amdf_memory_create_result_t failure = {};
  const amdf_memory_native_create_info_t create_info = {
      .byte_length = 4096,
      .registered_host_pointer = pages,
      .failure = &failure,
  };
  EXPECT_EQ(amdf_xdna_umd_memory_prepare(&device_, &profile, &create_info,
                                         &memory_, &result_),
            GetParam().has_value()
                ? amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL)
                : amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(failure.failed_step, AMDF_MEMORY_CREATE_STEP_ATTACH_ACCESS);
  ReleasePreparedState();
  unsigned char residency = 0;
  EXPECT_EQ(mincore(pages, 4096, &residency), 0);
  EXPECT_EQ(munmap(pages, 4096), 0);
}

// A failed query, absent explicit address, or misaligned native page base
// cannot turn a borrowed host pointer into an explicit device address.
INSTANTIATE_TEST_SUITE_P(ExplicitAddress, LinuxXdnaRegistrationFailureTest,
                         ::testing::Values(std::nullopt, AMDXDNA_INVALID_ADDR,
                                           UINT64_C(0x10001)));

TEST_F(LinuxXdnaMemoryRollbackTest,
       FailedImportDoesNotConsumeCallerDescriptor) {
  // File metadata is real; the ioctl model supplies the DMA-BUF/GEM contract.
  const int descriptor = memfd_create("drm-memory-rollback", MFD_CLOEXEC);
  ASSERT_GE(descriptor, 0);
  ASSERT_EQ(ftruncate(descriptor, 4096), 0);
  uint32_t release_count = 0;
  const amdf_external_memory_t external_memory = {
      .type = AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD,
      .payload = {.file_descriptor = descriptor},
      .byte_length = 4096,
      .release =
          [](void* user_data, amdf_external_memory_type_t,
             amdf_external_memory_payload_t) {
            ++*static_cast<uint32_t*>(user_data);
          },
      .release_user_data = &release_count,
  };
  const amdf_memory_native_profile_t profile = QueryProfile(1);
  const amdf_memory_native_import_info_t import_info = {};
  EXPECT_EQ(
      amdf_xdna_umd_memory_prepare_import(&device_, &profile, &import_info,
                                          &external_memory, &memory_, &result_),
      amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  ReleasePreparedState();
  EXPECT_EQ(release_count, 0u);
  EXPECT_GE(fcntl(descriptor, F_GETFD), 0);
  EXPECT_GE(native_.backing_descriptor, 0);
  EXPECT_NE(native_.backing_descriptor, descriptor);
  EXPECT_EQ(close(descriptor), 0);
  EXPECT_GE(fcntl(native_.backing_descriptor, F_GETFD), 0);
}

class LinuxXdnaBorrowedViewTest
    : public LinuxXdnaMemoryRollbackTest,
      public ::testing::WithParamInterface<uint32_t> {};

TEST_P(LinuxXdnaBorrowedViewTest, SvaBorrowSurvivesNativeImportRelease) {
  native_.close_error = 0;
  device_.uses_sva = true;
  const int descriptor = memfd_create("xdna-host-import", MFD_CLOEXEC);
  ASSERT_GE(descriptor, 0);
  ASSERT_EQ(ftruncate(descriptor, device_.page_size), 0);
  void* const mapping = mmap(nullptr, device_.page_size, PROT_READ | PROT_WRITE,
                             MAP_SHARED, descriptor, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  const amdf_external_memory_t backing = {
      .type = AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD,
      .payload = {.file_descriptor = descriptor},
      .byte_length = device_.page_size,
  };
  const auto profile = QueryProfile(GetParam());
  const amdf_memory_native_import_info_t import_info = {
      .origin = AMDF_MEMORY_NATIVE_IMPORT_ORIGIN_CONSTRUCTION,
      .host_backing = mapping,
  };
  amdf_xdna_umd_memory_result_t result = {};
  ASSERT_EQ(amdf_xdna_umd_memory_prepare_import(
                &device_, &profile, &import_info, &backing, &memory_, &result),
            AMDF_STATUS_OK);
  EXPECT_EQ(result.device_address, reinterpret_cast<uintptr_t>(mapping));
  EXPECT_EQ(result.dma_address,
            result.device_address + device_profile_.dma.byte_offset);
  EXPECT_EQ(close(descriptor), 0);
  EXPECT_GE(native_.backing_descriptor, 0);
  *static_cast<uint32_t*>(mapping) = 71;
  ReleasePreparedState();
  EXPECT_EQ(native_.backing_descriptor, -1);
  EXPECT_EQ(*static_cast<uint32_t*>(mapping), 71u);
  EXPECT_EQ(munmap(mapping, device_.page_size), 0);
}

// Peer DMA-BUF imports and already-published platform backing both borrow a
// permanent view. Neither owns the mapping or needs a second DRM mmap.
INSTANTIATE_TEST_SUITE_P(Backing, LinuxXdnaBorrowedViewTest,
                         ::testing::Values(1u, 3u));

class LinuxXdnaAddressModeTest : public LinuxXdnaMemoryRollbackTest,
                                 public ::testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(LinuxXdnaMemoryRollbackTest::SetUp());
    native_.close_error = 0;
    device_.uses_sva = GetParam();
    native_.device_address = device_.uses_sva ? AMDXDNA_INVALID_ADDR : 0x10000;
  }
};

TEST_P(LinuxXdnaAddressModeTest, RegistrationBorrowsTheOriginalPages) {
  alignas(4096) uint8_t pages[2 * 4096] = {};
  const auto profile = QueryProfile(2);
  const amdf_memory_native_create_info_t create_info = {
      .byte_length = 4096,
      .registered_host_pointer = pages + 3,
  };
  amdf_xdna_umd_memory_result_t result = {};
  ASSERT_EQ(amdf_xdna_umd_memory_prepare(&device_, &profile, &create_info,
                                         &memory_, &result),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.query_count, 1u);
  EXPECT_EQ(memory_->host_view.base, pages);
  EXPECT_EQ(result.source_byte_offset, 3u);
  EXPECT_EQ(result.native_allocation_byte_length, sizeof(pages));
  EXPECT_EQ(result.device_address, device_.uses_sva
                                       ? reinterpret_cast<uintptr_t>(pages + 3)
                                       : *native_.device_address + 3);
  EXPECT_EQ(result.dma_address,
            result.device_address + device_profile_.dma.byte_offset);
  ReleasePreparedState();
}

TEST_P(LinuxXdnaAddressModeTest, ImportOwnsItsCrossPageSubrange) {
  // The exporter and DRM connection map the same file at offset zero.
  const int descriptor = dup(device_.descriptor);
  ASSERT_GE(descriptor, 0);
  ASSERT_EQ(ftruncate(descriptor, 2 * device_.page_size), 0);
  const uint32_t original[] = {31, 47};
  const uint64_t offset = device_.page_size - sizeof(uint32_t);
  ASSERT_EQ(pwrite(descriptor, original, sizeof(original), offset),
            sizeof(original));
  const amdf_external_memory_t backing = {
      .type = AMDF_EXTERNAL_MEMORY_TYPE_OPAQUE_FD,
      .payload = {.file_descriptor = descriptor},
      .source_byte_offset = offset,
      .byte_length = sizeof(original),
  };
  const auto profile = QueryProfile(1);
  const amdf_memory_native_import_info_t import_info = {
      .origin = AMDF_MEMORY_NATIVE_IMPORT_ORIGIN_EXTERNAL,
  };
  amdf_xdna_umd_memory_result_t result = {};
  ASSERT_EQ(amdf_xdna_umd_memory_prepare_import(
                &device_, &profile, &import_info, &backing, &memory_, &result),
            AMDF_STATUS_OK);
  ASSERT_EQ(close(descriptor), 0);
  EXPECT_EQ(result.dma_address,
            result.device_address + device_profile_.dma.byte_offset);
  EXPECT_EQ(native_.query_count, device_.uses_sva ? 0u : 2u);
  const amdf_memory_map_info_t request = {
      .byte_length = sizeof(original),
      .flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE,
  };
  amdf_xdna_umd_host_mapping_t* mapping = nullptr;
  amdf_xdna_umd_host_mapping_result_t view = {};
  ASSERT_EQ(amdf_xdna_umd_memory_map(memory_, &profile.host_mapping, &request,
                                     &mapping, &view),
            AMDF_STATUS_OK);
  auto* words = static_cast<uint32_t*>(view.pointer);
  EXPECT_EQ(result.device_address, device_.uses_sva
                                       ? reinterpret_cast<uintptr_t>(words)
                                       : *native_.device_address + offset);
  EXPECT_EQ(words[0], original[0]);
  EXPECT_EQ(words[1], original[1]);
  words[1] = 71;
  uint32_t updated = 0;
  ASSERT_EQ(pread(native_.backing_descriptor, &updated, sizeof(updated),
                  device_.page_size),
            sizeof(updated));
  EXPECT_EQ(updated, 71u);
  amdf_xdna_umd_host_mapping_destroy(mapping);
  ReleasePreparedState();
  EXPECT_EQ(native_.backing_descriptor, -1);
}

INSTANTIATE_TEST_SUITE_P(AddressModes, LinuxXdnaAddressModeTest,
                         ::testing::Bool());

TEST(LinuxXdnaMemoryPairTest, DescribesOnlyTheExactLocalXdnaSite) {
  const amdf_memory_access_info_t access_info = {
      .access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
  };
  amdf_queue_family_info_t family = {
      .command_type = AMDF_QUEUE_COMMAND_TYPE_XDNA,
      .format_version = AMDF_XDNA_QUEUE_FORMAT_VERSION_1,
      .roles = AMDF_QUEUE_ROLE_COMPUTE,
  };
  const amdf_memory_site_query_t query = {
      .access = access_info.access,
      .queue_family_info = &family,
  };
  amdf_memory_site_description_t description = {};
  ASSERT_EQ(amdf_xdna_umd_memory_describe_site(&query, &description),
            AMDF_STATUS_OK);
  EXPECT_EQ(description.capabilities, AMDF_MEMORY_SITE_CAPABILITY_READ |
                                          AMDF_MEMORY_SITE_CAPABILITY_WRITE);
  EXPECT_EQ(description.release.kind, AMDF_CACHE_TRANSITION_KIND_NONE);
  EXPECT_EQ(description.release.executor, AMDF_CACHE_TRANSITION_EXECUTOR_NONE);
  EXPECT_EQ(description.acquire.kind, AMDF_CACHE_TRANSITION_KIND_NONE);
  EXPECT_EQ(description.acquire.executor, AMDF_CACHE_TRANSITION_EXECUTOR_NONE);
  EXPECT_EQ(description.atomic_reach.scope_32, AMDF_ATOMIC_SCOPE_NONE);
  EXPECT_EQ(description.atomic_reach.scope_64, AMDF_ATOMIC_SCOPE_NONE);

  family.command_type = AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
  std::memset(&description, 0x5A, sizeof(description));
  const amdf_memory_site_description_t original = description;
  EXPECT_EQ(amdf_status_code(
                amdf_xdna_umd_memory_describe_site(&query, &description)),
            AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(std::memcmp(&description, &original, sizeof(description)), 0);
}

TEST(LinuxXdnaHostViewTest, BorrowsIndependentSubrangesWithoutAllocating) {
  alignas(64) uint8_t backing[1024] = {};
  amdf_xdna_umd_device_t device = {
      .host_allocator = amdf_allocator_system(),
  };
  device.host_allocator.allocate = [](void*, uint64_t, uint64_t) -> void* {
    ADD_FAILURE() << "a persistent native host view requires no allocation";
    return nullptr;
  };
  device.cache_line_size = 64;
  amdf_xdna_umd_memory_t memory = {
      .device = &device,
  };
  memory.buffer.host_pointer = backing;
  memory.host_view.base = backing;
  memory.source_byte_offset = 17;
  const amdf_host_mapping_capabilities_t capabilities = {
      .supported_access =
          AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE,
  };
  amdf_memory_map_info_t request = {
      .byte_length = 64,
      .flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE,
  };
  amdf_xdna_umd_host_mapping_t* mappings[2] = {};
  amdf_xdna_umd_host_mapping_result_t views[2] = {};
  for (size_t i = 0; i < 2; ++i) {
    request.byte_offset = 128 + i * 256;
    ASSERT_EQ(amdf_xdna_umd_memory_map(&memory, &capabilities, &request,
                                       &mappings[i], &views[i]),
              AMDF_STATUS_OK);
    EXPECT_EQ(views[i].pointer,
              backing + memory.source_byte_offset + request.byte_offset);
    EXPECT_EQ(views[i].byte_length, request.byte_length);
    std::memset(views[i].pointer, 0xA0 + i, request.byte_length);
    EXPECT_EQ(amdf_xdna_umd_host_mapping_cache_control(
                  mappings[i], AMDF_HOST_CACHE_OPERATION_FLUSH,
                  request.byte_offset, request.byte_length),
              AMDF_STATUS_OK);
  }
  amdf_xdna_umd_host_mapping_destroy(mappings[0]);
  EXPECT_EQ(amdf_xdna_umd_host_mapping_cache_control(
                mappings[1], AMDF_HOST_CACHE_OPERATION_INVALIDATE, 384, 64),
            AMDF_STATUS_OK);
  EXPECT_EQ(static_cast<uint8_t*>(views[1].pointer)[63], 0xA1);
  amdf_xdna_umd_host_mapping_destroy(mappings[1]);
  EXPECT_EQ(backing[17 + 128], 0xA0);
  EXPECT_EQ(backing[17 + 384], 0xA1);
}

TEST(LinuxXdnaMemoryProfileTest,
     SeparatesOwnedImportedAndRegisteredHostProfiles) {
  const amdf_xdna_device_profile_t device_profile = {
      .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 48},
  };
  amdf_xdna_umd_device_t device = {
      .profile = &device_profile,
      .page_size = 4096,
  };
  amdf_memory_native_profile_t profile = {};
  ASSERT_EQ(amdf_xdna_umd_device_query_memory_profile(&device, 0, &profile),
            AMDF_STATUS_OK);

  EXPECT_EQ(profile.ordinal, 0u);
  EXPECT_EQ(profile.memory_class, AMDF_MEMORY_CLASS_SYSTEM);
  EXPECT_EQ(profile.roles, AMDF_MEMORY_PROFILE_ROLE_CREATE |
                               AMDF_MEMORY_PROFILE_ROLE_EXPORT |
                               AMDF_MEMORY_PROFILE_ROLE_HOST_MAP);
  EXPECT_EQ(profile.guaranteed_flags, AMDF_MEMORY_FLAG_HOST_VISIBLE |
                                          AMDF_MEMORY_FLAG_SHAREABLE |
                                          AMDF_MEMORY_FLAG_DEVICE_ADDRESS);
  EXPECT_EQ(profile.guaranteed_device_access,
            AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE);
  EXPECT_EQ(profile.supported_device_access,
            AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE);
  EXPECT_EQ(profile.device_address.address_bit_count, 48u);
  EXPECT_EQ(profile.device_address.minimum_address, 0u);
  EXPECT_EQ(profile.device_address.maximum_address, (UINT64_C(1) << 48) - 1);
  EXPECT_EQ(profile.allocation.maximum_byte_length,
            (UINT64_C(1) << 48) - UINT64_C(0x80000000));
  EXPECT_EQ(profile.address_kinds,
            (UINT64_C(1) << AMDF_MEMORY_ADDRESS_XDNA_FIRMWARE) |
                (UINT64_C(1) << AMDF_MEMORY_ADDRESS_XDNA_DMA));
  EXPECT_EQ(profile.allocation.minimum_alignment, 4096u);
  EXPECT_EQ(profile.allocation.maximum_alignment, 4096u);
  EXPECT_EQ(profile.host_mapping.byte_offset_granularity, 1u);
  EXPECT_EQ(profile.host_mapping.properties,
            AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK);
  ASSERT_EQ(profile.external_memory_support_count, 2u);
  EXPECT_EQ(profile.external_memory_support[0].type,
            AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD);
  EXPECT_EQ(profile.external_memory_support[0].flags,
            AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_EXPORT |
                AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_SOURCE_OFFSET |
                AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_CROSS_PROCESS);
  EXPECT_EQ(profile.external_memory_support[0].source_offset_alignment, 1u);
  EXPECT_EQ(profile.external_memory_support[0].byte_length_alignment, 1u);

  amdf_memory_native_profile_t imported_profile = {};
  ASSERT_EQ(
      amdf_xdna_umd_device_query_memory_profile(&device, 1, &imported_profile),
      AMDF_STATUS_OK);
  EXPECT_EQ(imported_profile.ordinal, 1u);
  EXPECT_EQ(imported_profile.memory_class, AMDF_MEMORY_CLASS_SYSTEM);
  EXPECT_EQ(imported_profile.roles, AMDF_MEMORY_PROFILE_ROLE_IMPORT |
                                        AMDF_MEMORY_PROFILE_ROLE_HOST_MAP);
  EXPECT_EQ(imported_profile.guaranteed_flags,
            AMDF_MEMORY_FLAG_HOST_VISIBLE | AMDF_MEMORY_FLAG_DEVICE_ADDRESS);
  EXPECT_EQ(imported_profile.import.minimum_alignment, 1u);
  EXPECT_EQ(imported_profile.import.maximum_alignment, 4096u);
  EXPECT_EQ(imported_profile.host_mapping.properties, 0u);
  ASSERT_EQ(imported_profile.external_memory_support_count, 2u);
  EXPECT_EQ(imported_profile.external_memory_support[0].host_properties, 0u);
  EXPECT_EQ(imported_profile.external_memory_support[1].host_properties,
            AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK);
  EXPECT_EQ(imported_profile.external_memory_support[0].flags,
            AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_IMPORT |
                AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_SOURCE_OFFSET |
                AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_CROSS_PROCESS |
                AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_FOREIGN_API);

  amdf_memory_native_profile_t registered_profile = {};
  ASSERT_EQ(amdf_xdna_umd_device_query_memory_profile(&device, 2,
                                                      &registered_profile),
            AMDF_STATUS_OK);
  EXPECT_EQ(registered_profile.ordinal, 2u);
  EXPECT_EQ(registered_profile.memory_class, AMDF_MEMORY_CLASS_SYSTEM);
  EXPECT_EQ(registered_profile.roles, AMDF_MEMORY_PROFILE_ROLE_REGISTER |
                                          AMDF_MEMORY_PROFILE_ROLE_HOST_MAP);
  EXPECT_EQ(registered_profile.guaranteed_flags,
            AMDF_MEMORY_FLAG_HOST_VISIBLE | AMDF_MEMORY_FLAG_DEVICE_ADDRESS);
  EXPECT_EQ(registered_profile.guaranteed_device_access,
            AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE);
  EXPECT_EQ(registered_profile.supported_device_access,
            AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE);
  EXPECT_EQ(registered_profile.registration.byte_length_granularity, 1u);
  EXPECT_EQ(registered_profile.registration.registered_host_pointer_alignment,
            1u);
  EXPECT_EQ(registered_profile.registration.minimum_alignment, 1u);
  EXPECT_EQ(registered_profile.registration.maximum_alignment, 4096u);
  EXPECT_EQ(registered_profile.registration.native_byte_length_granularity,
            4096u);
  EXPECT_EQ(registered_profile.host_mapping.byte_offset_granularity, 1u);
  EXPECT_EQ(registered_profile.external_memory_support_count, 0u);

  amdf_memory_native_profile_t host_import_profile = {};
  ASSERT_EQ(amdf_xdna_umd_device_query_memory_profile(&device, 3,
                                                      &host_import_profile),
            AMDF_STATUS_OK);
  EXPECT_EQ(host_import_profile.ordinal, 3u);
  EXPECT_EQ(host_import_profile.roles,
            AMDF_MEMORY_NATIVE_PROFILE_ROLE_HOST_IMPORT |
                AMDF_MEMORY_PROFILE_ROLE_HOST_MAP);
  EXPECT_EQ(host_import_profile.host_mapping.properties, 0u);
  EXPECT_EQ(host_import_profile.import.maximum_byte_length,
            imported_profile.import.maximum_byte_length);
  EXPECT_EQ(
      host_import_profile.guaranteed_flags & AMDF_MEMORY_FLAG_MAPPING_SOURCE,
      0u);

  device.uses_sva = true;
  for (uint32_t ordinal : {1u, 3u}) {
    amdf_memory_native_profile_t alias_profile = {};
    ASSERT_EQ(amdf_xdna_umd_device_query_memory_profile(&device, ordinal,
                                                        &alias_profile),
              AMDF_STATUS_OK);
    EXPECT_NE(alias_profile.guaranteed_flags & AMDF_MEMORY_FLAG_MAPPING_SOURCE,
              0u);
    EXPECT_NE(alias_profile.supported_flags & AMDF_MEMORY_FLAG_MAPPING_SOURCE,
              0u);
  }

  profile.ordinal = UINT32_MAX;
  EXPECT_EQ(amdf_status_code(amdf_xdna_umd_device_query_memory_profile(
                &device, 4, &profile)),
            AMDF_STATUS_CODE_OUT_OF_RANGE);
  EXPECT_EQ(profile.ordinal, UINT32_MAX);
}

TEST(LinuxXdnaMemoryProfileTest, ControllerAlignmentFollowsAddressMode) {
  const amdf_xdna_device_info_t info = {
      .instruction = {.address_alignment = 8192},
  };
  const amdf_xdna_device_profile_t target = {
      .info = &info,
      .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 57},
  };
  amdf_xdna_umd_device_t device = {.profile = &target, .page_size = 4096};
  amdf_xdna_umd_context_t context = {
      .device = &device,
      .controller_capacity = 32,
  };
  for (bool uses_sva : {false, true}) {
    SCOPED_TRACE(uses_sva);
    device.uses_sva = uses_sva;
    amdf_memory_native_profile_t profile = {};
    amdf_xdna_umd_context_query_memory_profile(&context, &profile);
    const uint64_t alignment = uses_sva ? 8192 : 4096;
    EXPECT_EQ(profile.device_address.minimum_alignment, alignment);
    EXPECT_EQ(profile.allocation.minimum_alignment, alignment);
    EXPECT_EQ(profile.allocation.maximum_alignment, alignment);
    EXPECT_EQ(profile.allocation.native_byte_length_prefix, 0u);
    EXPECT_EQ(profile.allocation.native_byte_length_granularity, 4096u);
  }
}

TEST(LinuxXdnaMemoryProfileTest, RequiresQualifiedDmaAddressFacts) {
  const amdf_xdna_device_profile_t device_profile = {};
  amdf_xdna_umd_device_t device = {
      .profile = &device_profile,
      .page_size = 4096,
  };
  amdf_memory_native_profile_t profile;
  std::memset(&profile, 0xA5, sizeof(profile));
  const amdf_memory_native_profile_t original = profile;
  EXPECT_EQ(amdf_status_code(amdf_xdna_umd_device_query_memory_profile(
                &device, 0, &profile)),
            AMDF_STATUS_CODE_OUT_OF_RANGE);
  EXPECT_EQ(std::memcmp(&profile, &original, sizeof(profile)), 0);
}

TEST(LinuxXdnaMemoryAddressTest, TranslatesCompleteLogicalRanges) {
  const amdf_xdna_device_profile_t profile = {
      .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 48},
  };
  amdf_xdna_umd_device_t device = {.profile = &profile};
  amdf_xdna_umd_memory_t memory = {.device = &device};
  const uint64_t maximum_address = (UINT64_C(1) << 48) - 1;
  const uint64_t maximum_native_address =
      maximum_address - profile.dma.byte_offset;
  uint64_t address = UINT64_MAX;
  EXPECT_EQ(amdf_linux_xdna_memory_translate_dma_address(
                &memory, 0, maximum_native_address + 1, &address),
            AMDF_STATUS_OK);
  EXPECT_EQ(address, profile.dma.byte_offset);

  memory.buffer.device_address = maximum_native_address - 4095;
  EXPECT_EQ(
      amdf_linux_xdna_memory_translate_dma_address(&memory, 17, 4079, &address),
      AMDF_STATUS_OK);
  EXPECT_EQ(address, maximum_address - 4078);
  EXPECT_EQ(
      amdf_linux_xdna_memory_translate_dma_address(&memory, 4095, 1, &address),
      AMDF_STATUS_OK);
  EXPECT_EQ(address, maximum_address);
}

TEST(LinuxXdnaMemoryAddressTest, RejectsOverflowWithoutPublishingAddress) {
  const amdf_xdna_device_profile_t profile = {
      .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 48},
  };
  amdf_xdna_umd_device_t device = {.profile = &profile};
  amdf_xdna_umd_memory_t memory = {.device = &device};
  const uint64_t maximum_native_address =
      (UINT64_C(1) << 48) - 1 - profile.dma.byte_offset;
  const struct {
    // Untranslated native buffer base returned by the driver.
    uint64_t native_address;
    // Byte offset of the requested logical range in that buffer.
    uint64_t byte_offset;
    // Nonempty logical extent to translate.
    uint64_t byte_length;
  } cases[] = {
      {maximum_native_address + 1, 0, 1},
      {maximum_native_address, 1, 1},
      {maximum_native_address, 0, 2},
      {0, 0, maximum_native_address + 2},
      {maximum_native_address - 4095, 17, 4080},
      {UINT64_MAX, 0, 1},
      {1, UINT64_MAX, 1},
      {1, 0, UINT64_MAX},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.native_address);
    SCOPED_TRACE(test_case.byte_offset);
    SCOPED_TRACE(test_case.byte_length);
    memory.buffer.device_address = test_case.native_address;
    uint64_t address = UINT64_C(0x12345678);
    EXPECT_EQ(
        amdf_status_code(amdf_linux_xdna_memory_translate_dma_address(
            &memory, test_case.byte_offset, test_case.byte_length, &address)),
        AMDF_STATUS_CODE_OUT_OF_RANGE);
    EXPECT_EQ(address, UINT64_C(0x12345678));
  }
}

}  // namespace
