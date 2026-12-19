// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/drm/buffer.h"

#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdarg>
#include <cstdint>
#include <optional>

#include "gtest/gtest.h"
#include "libamdf/src/xdna/umd/drm/device.h"

namespace {

// Only GEM ioctls are replaced. CPU mapping, sharing, and unmapping use a real
// file-backed allocation through the production buffer implementation.
struct NativeBufferState {
  // File whose contents stand in for the native BO's host backing.
  int descriptor = -1;
  // BO size in bytes, established from the host's mapping granularity.
  size_t byte_length = 0;
  // Number of native address queries, including the required mmap offset.
  uint32_t query_count = 0;
  // Error returned instead of the initial mapping-offset query.
  int query_error = 0;
  // Error on the address query after a successful mapping.
  int mapped_query_error = 0;
  // Native allocation failure before handle publication.
  int create_error = 0;
  // Raw device address at the first GET_BO_INFO.
  uint64_t device_address = AMDXDNA_INVALID_ADDR;
  // CPU address for a suballocation of an already-mapped heap.
  uint64_t host_address = AMDXDNA_INVALID_ADDR;
  // Address returned by the real mmap on the backing file.
  uintptr_t mapped_address = 0;
  // Post-mmap device address, or the mapping itself when unspecified.
  std::optional<uint64_t> mapped_device_address;
  // Post-mmap CPU address, or the mapping itself when unspecified.
  std::optional<uint64_t> mapped_host_address;
  // Number of native handle releases.
  uint32_t release_count = 0;
  // Native handle-release failure.
  int release_error = 0;
};

// Scoped to each single-threaded fixture invocation.
NativeBufferState* native_buffer = nullptr;

class LinuxXdnaBufferMappingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const long page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    native_.byte_length = static_cast<size_t>(page_size);
    native_.descriptor = memfd_create("amdf-xdna-buffer", MFD_CLOEXEC);
    ASSERT_GE(native_.descriptor, 0);
    ASSERT_EQ(ftruncate(native_.descriptor, native_.byte_length), 0);
    device_.descriptor = native_.descriptor;
    device_.page_size = native_.byte_length;
    device_.profile = &profile_;
    native_buffer = &native_;
  }

  void TearDown() override {
    EXPECT_EQ(amdf_linux_xdna_buffer_deinitialize(native_.descriptor, &buffer_),
              AMDF_STATUS_OK);
    native_buffer = nullptr;
    if (native_.descriptor >= 0) {
      EXPECT_EQ(close(native_.descriptor), 0);
    }
  }

  amdf_status_t CreateAndAttach(uint32_t type, size_t alignment) {
    const amdf_status_t status = amdf_linux_xdna_buffer_create(
        native_.descriptor, type, native_.byte_length, &buffer_);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    return amdf_linux_xdna_buffer_attach(&device_, alignment, &buffer_);
  }

  void ReleaseMapping() {
    ASSERT_NE(buffer_.mapping.base, nullptr);
    ASSERT_EQ(amdf_linux_xdna_buffer_deinitialize(native_.descriptor, &buffer_),
              AMDF_STATUS_OK);
    EXPECT_EQ(native_.release_count, 1u);
    EXPECT_EQ(buffer_.mapping.base, nullptr);
    EXPECT_EQ(buffer_.host_pointer, nullptr);
    EXPECT_EQ(buffer_.handle, 0u);
  }

  // Native dependency owner, live through production buffer release.
  NativeBufferState native_;
  // DMA address width of the modeled endpoint.
  amdf_xdna_device_profile_t profile_ = {.dma = {.address_bit_count = 48}};
  // Activated connection borrowing the file above.
  amdf_xdna_umd_device_t device_ = {};
  // Actual buffer owner under test, including partial attachment state.
  amdf_linux_xdna_buffer_t buffer_ = {};
};

TEST_F(LinuxXdnaBufferMappingTest,
       CommandsShareHostBackingWithoutDeviceAddress) {
  ASSERT_EQ(CreateAndAttach(AMDXDNA_BO_CMD, device_.page_size), AMDF_STATUS_OK);
  ASSERT_NE(buffer_.host_pointer, nullptr);
  EXPECT_EQ(buffer_.device_address, 0u);
  EXPECT_EQ(native_.query_count, 1u);
  // The packet and its result share the backing identified by the handle.
  *static_cast<uint32_t*>(buffer_.host_pointer) = 0x12345671;
  uint32_t packet = 0;
  ASSERT_EQ(pread(native_.descriptor, &packet, sizeof(packet), 0),
            sizeof(packet));
  EXPECT_EQ(packet, 0x12345671u);
  packet = 0x12345674;
  ASSERT_EQ(pwrite(native_.descriptor, &packet, sizeof(packet), 0),
            sizeof(packet));
  EXPECT_EQ(*static_cast<uint32_t*>(buffer_.host_pointer), packet);
  ASSERT_NO_FATAL_FAILURE(ReleaseMapping());
}

TEST_F(LinuxXdnaBufferMappingTest,
       DeviceMemoryStillRequiresPostMappingAddress) {
  device_.uses_sva = true;
  native_.mapped_query_error = ENXIO;
  EXPECT_EQ(CreateAndAttach(AMDXDNA_BO_SHARE, device_.page_size),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENXIO));
  EXPECT_EQ(native_.query_count, 2u);
  EXPECT_EQ(buffer_.host_pointer, nullptr);
  // The failed attachment retains its mapping for local rollback.
  ASSERT_NO_FATAL_FAILURE(ReleaseMapping());
}

TEST_F(LinuxXdnaBufferMappingTest,
       OffsetQueryFailureLeavesOnlyHandleToRelease) {
  native_.query_error = EIO;
  EXPECT_EQ(CreateAndAttach(AMDXDNA_BO_CMD, device_.page_size),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(buffer_.host_pointer, nullptr);
  EXPECT_EQ(buffer_.mapping.base, nullptr);
  ASSERT_EQ(amdf_linux_xdna_buffer_deinitialize(native_.descriptor, &buffer_),
            AMDF_STATUS_OK);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST_F(LinuxXdnaBufferMappingTest, MappedAddressesFollowTheConnectionMode) {
  constexpr uint64_t kAbsent = AMDXDNA_INVALID_ADDR;
  constexpr auto kMapped = std::nullopt;
  constexpr uint64_t kDevice = 0x10000000;
  constexpr auto kOk = AMDF_STATUS_CODE_OK;
  constexpr auto kInvalid = AMDF_STATUS_CODE_INTERNAL;
  const uint64_t page = device_.page_size;
  const uint64_t last_page = (UINT64_C(1) << 48) - page;
  const uint64_t last_pair = last_page - page;
  const uint64_t wrapping_pair = UINT64_MAX - page + 1;
  const struct {
    // Address mode established by the unmapped SHARE probe at activation.
    bool uses_sva;
    // Backing role under that mode.
    uint32_t type;
    // Device address at the initial mapping-offset query.
    uint64_t before;
    // Device address after mmap, or kMapped to echo the actual mapping.
    std::optional<uint64_t> device;
    // CPU address after mmap, or kMapped to echo the actual mapping.
    std::optional<uint64_t> host;
    // Expected attachment result.
    amdf_status_code_t status;
  } cases[] = {
      // SVA must track the mapping. The device field can also echo it.
      {true, AMDXDNA_BO_SHARE, kAbsent, kAbsent, kMapped, kOk},
      {true, AMDXDNA_BO_SHARE, kAbsent, kMapped, kMapped, kOk},
      {true, AMDXDNA_BO_SHARE, kAbsent, kMapped, kAbsent, kInvalid},
      {true, AMDXDNA_BO_SHARE, kAbsent, kMapped, 1, kInvalid},
      {true, AMDXDNA_BO_SHARE, kAbsent, 0, kMapped, kInvalid},
      {true, AMDXDNA_BO_SHARE, kDevice, kMapped, kMapped, kInvalid},
      // An explicit address survives mmap, with or without a CPU address.
      {false, AMDXDNA_BO_SHARE, kDevice, kDevice, kAbsent, kOk},
      {false, AMDXDNA_BO_SHARE, kDevice, kDevice, kMapped, kOk},
      {false, AMDXDNA_BO_SHARE, 0, 0, kAbsent, kOk},
      {false, AMDXDNA_BO_SHARE, page, page, kAbsent, kOk},
      {false, AMDXDNA_BO_SHARE, kDevice, kDevice, 1, kInvalid},
      {false, AMDXDNA_BO_SHARE, kAbsent, kAbsent, kMapped, kInvalid},
      {false, AMDXDNA_BO_SHARE, kAbsent, kDevice, kAbsent, kInvalid},
      {false, AMDXDNA_BO_SHARE, kDevice, kAbsent, kMapped, kInvalid},
      {false, AMDXDNA_BO_SHARE, kDevice, kDevice * 2, kMapped, kInvalid},
      {false, AMDXDNA_BO_SHARE, 17, 17, kAbsent, kInvalid},
      // The second page must also fit in the device address space.
      {false, AMDXDNA_BO_SHARE, last_pair, last_pair, kAbsent, kOk},
      {false, AMDXDNA_BO_SHARE, last_page, last_page, kAbsent,
       AMDF_STATUS_CODE_OUT_OF_RANGE},
      {false, AMDXDNA_BO_SHARE, wrapping_pair, wrapping_pair, kAbsent,
       AMDF_STATUS_CODE_OUT_OF_RANGE},
      // A heap has a fixed firmware aperture even under SVA.
      {true, AMDXDNA_BO_DEV_HEAP, kDevice, kDevice, kMapped, kOk},
      {true, AMDXDNA_BO_DEV_HEAP, kDevice, kDevice, kAbsent, kInvalid},
      {true, AMDXDNA_BO_DEV_HEAP, kAbsent, kAbsent, kMapped, kInvalid},
      {false, AMDXDNA_BO_DEV_HEAP, kDevice, kDevice, kAbsent, kOk},
      {false, AMDXDNA_BO_DEV_HEAP, page, page, kAbsent, kInvalid},
      {false, AMDXDNA_BO_DEV_HEAP, kDevice, kDevice * 2, kAbsent, kInvalid},
  };
  native_.byte_length = 2 * page;
  ASSERT_EQ(ftruncate(native_.descriptor, native_.byte_length), 0);
  for (const auto& test : cases) {
    SCOPED_TRACE(&test - cases);
    device_.uses_sva = test.uses_sva;
    native_.device_address = test.before;
    native_.mapped_device_address = test.device;
    native_.mapped_host_address = test.host;
    const size_t alignment = test.uses_sva || test.type == AMDXDNA_BO_DEV_HEAP
                                 ? native_.byte_length
                                 : device_.page_size;
    ASSERT_EQ(CreateAndAttach(test.type, alignment),
              amdf_make_api_status(test.status));
    EXPECT_EQ(native_.query_count, 2u);
    if (test.status == kOk) {
      const auto address = reinterpret_cast<uintptr_t>(buffer_.host_pointer);
      EXPECT_EQ(address, native_.mapped_address);
      EXPECT_EQ(address % alignment, 0u);
      EXPECT_EQ(buffer_.device_address,
                test.uses_sva && test.type == AMDXDNA_BO_SHARE ? address
                                                               : test.before);
    } else {
      EXPECT_EQ(buffer_.host_pointer, nullptr);
      EXPECT_EQ(buffer_.device_address, 0u);
    }
    ASSERT_NO_FATAL_FAILURE(ReleaseMapping());
    native_.query_count = 0;
    native_.release_count = 0;
    native_.mapped_address = 0;
  }
}

TEST_F(LinuxXdnaBufferMappingTest, DeviceRangesBorrowOnlyTheLiveHeap) {
  const uint64_t page = device_.page_size;
  void* backing = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(backing, MAP_FAILED);
  constexpr uint64_t kBase = 0x4000000;
  device_.heap.byte_length = page * 2;
  device_.heap.device_address = kBase;
  device_.heap.host_pointer = backing;
  const uintptr_t host = reinterpret_cast<uintptr_t>(backing);
  const auto check = [&](bool sva, uint64_t address, uint64_t cpu, bool valid) {
    SCOPED_TRACE(address);
    device_.uses_sva = sva;
    native_.device_address = address;
    native_.host_address = cpu;
    const amdf_status_t status = CreateAndAttach(AMDXDNA_BO_DEV, page);
    EXPECT_EQ(status, valid ? AMDF_STATUS_OK
                            : amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL));
    EXPECT_EQ(native_.query_count, 1u);
    EXPECT_EQ(buffer_.mapping.base, nullptr);
    EXPECT_EQ(buffer_.device_address, valid ? address : 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer_.host_pointer),
              valid ? host + (address - kBase) : 0);
    EXPECT_EQ(amdf_linux_xdna_buffer_deinitialize(device_.descriptor, &buffer_),
              AMDF_STATUS_OK);
    native_.query_count = 0;
  };
  check(true, kBase + page, host + page, true);
  check(true, kBase + page, AMDXDNA_INVALID_ADDR, false);
  check(false, kBase + page, AMDXDNA_INVALID_ADDR, true);
  check(false, kBase + page, host, false);
  check(false, kBase - page, AMDXDNA_INVALID_ADDR, false);
  check(false, kBase + 2 * page, AMDXDNA_INVALID_ADDR, false);
  EXPECT_EQ(munmap(backing, page * 2), 0);
}

TEST_F(LinuxXdnaBufferMappingTest, SvaAdmissionNeedsNoHostMapping) {
  bool uses_sva = false;
  ASSERT_EQ(amdf_linux_xdna_buffer_query_sva(native_.descriptor,
                                             native_.byte_length, &uses_sva),
            AMDF_STATUS_OK);
  EXPECT_TRUE(uses_sva);
  EXPECT_EQ(native_.query_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST_F(LinuxXdnaBufferMappingTest, IovaAdmissionDoesNotInferAddressEquality) {
  native_.device_address = UINT64_C(0x10000000);
  bool uses_sva = true;
  ASSERT_EQ(amdf_linux_xdna_buffer_query_sva(native_.descriptor,
                                             native_.byte_length, &uses_sva),
            AMDF_STATUS_OK);
  EXPECT_FALSE(uses_sva);
  EXPECT_EQ(native_.query_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST_F(LinuxXdnaBufferMappingTest, ModeAllocationFailurePreservesOutput) {
  native_.create_error = ENOMEM;
  bool uses_sva = true;
  EXPECT_EQ(amdf_linux_xdna_buffer_query_sva(native_.descriptor,
                                             native_.byte_length, &uses_sva),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  EXPECT_TRUE(uses_sva);
  EXPECT_EQ(native_.query_count, 0u);
  EXPECT_EQ(native_.release_count, 0u);
}

TEST_F(LinuxXdnaBufferMappingTest, ModeQueryFailureClosesBeforeReturning) {
  native_.query_error = EIO;
  bool uses_sva = true;
  EXPECT_EQ(amdf_linux_xdna_buffer_query_sva(native_.descriptor,
                                             native_.byte_length, &uses_sva),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_TRUE(uses_sva);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST_F(LinuxXdnaBufferMappingTest, ModeReleaseFailureDoesNotPublishAdmission) {
  native_.release_error = EBUSY;
  bool uses_sva = false;
  EXPECT_EQ(amdf_linux_xdna_buffer_query_sva(native_.descriptor,
                                             native_.byte_length, &uses_sva),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBUSY));
  EXPECT_FALSE(uses_sva);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST(LinuxXdnaBufferTest, CreateFailureLeavesOutputUnchanged) {
  amdf_linux_xdna_buffer_t buffer = {
      .handle = 0x10,
      .type = AMDXDNA_BO_DEV,
      .byte_length = 0x2000,
      .device_address = UINT64_C(0x12340000),
      .host_pointer = reinterpret_cast<void*>(uintptr_t{0x56780000}),
  };
  buffer.mapping.base = reinterpret_cast<void*>(uintptr_t{0x9ABC0000});
  buffer.mapping.byte_length = 0x3000;

  EXPECT_EQ(amdf_linux_xdna_buffer_create(-1, AMDXDNA_BO_SHARE, 4096, &buffer),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBADF));
  EXPECT_EQ(buffer.handle, 0x10u);
  EXPECT_EQ(buffer.type, AMDXDNA_BO_DEV);
  EXPECT_EQ(buffer.byte_length, 0x2000u);
  EXPECT_EQ(buffer.device_address, UINT64_C(0x12340000));
  EXPECT_EQ(buffer.host_pointer,
            reinterpret_cast<void*>(uintptr_t{0x56780000}));
  EXPECT_EQ(buffer.mapping.base,
            reinterpret_cast<void*>(uintptr_t{0x9ABC0000}));
  EXPECT_EQ(buffer.mapping.byte_length, 0x3000u);
}

TEST(LinuxXdnaBufferTest, ImportFailureLeavesOutputUnchanged) {
  amdf_linux_xdna_buffer_t buffer = {
      .handle = 0x10,
      .type = AMDXDNA_BO_DEV,
      .byte_length = 0x2000,
      .device_address = UINT64_C(0x12340000),
      .host_pointer = reinterpret_cast<void*>(uintptr_t{0x56780000}),
  };
  buffer.mapping.base = reinterpret_cast<void*>(uintptr_t{0x9ABC0000});
  buffer.mapping.byte_length = 0x3000;

  EXPECT_EQ(amdf_linux_xdna_buffer_import_dma_buf(-1, 7, 4096, &buffer),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBADF));
  EXPECT_EQ(buffer.handle, 0x10u);
  EXPECT_EQ(buffer.type, AMDXDNA_BO_DEV);
  EXPECT_EQ(buffer.byte_length, 0x2000u);
  EXPECT_EQ(buffer.device_address, UINT64_C(0x12340000));
  EXPECT_EQ(buffer.host_pointer,
            reinterpret_cast<void*>(uintptr_t{0x56780000}));
  EXPECT_EQ(buffer.mapping.base,
            reinterpret_cast<void*>(uintptr_t{0x9ABC0000}));
  EXPECT_EQ(buffer.mapping.byte_length, 0x3000u);
}

TEST(LinuxXdnaBufferTest, RegistrationFailureLeavesOutputUnchanged) {
  amdf_linux_xdna_buffer_t buffer = {
      .handle = 0x10,
      .type = AMDXDNA_BO_DEV,
      .byte_length = 0x2000,
      .device_address = UINT64_C(0x12340000),
      .host_pointer = reinterpret_cast<void*>(uintptr_t{0x56780000}),
  };
  buffer.mapping.base = reinterpret_cast<void*>(uintptr_t{0x9ABC0000});
  buffer.mapping.byte_length = 0x3000;

  EXPECT_EQ(
      amdf_linux_xdna_buffer_register_host_pages(
          -1, reinterpret_cast<void*>(uintptr_t{0x100000}), 4096, &buffer),
      amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBADF));
  EXPECT_EQ(buffer.handle, 0x10u);
  EXPECT_EQ(buffer.type, AMDXDNA_BO_DEV);
  EXPECT_EQ(buffer.byte_length, 0x2000u);
  EXPECT_EQ(buffer.device_address, UINT64_C(0x12340000));
  EXPECT_EQ(buffer.host_pointer,
            reinterpret_cast<void*>(uintptr_t{0x56780000}));
  EXPECT_EQ(buffer.mapping.base,
            reinterpret_cast<void*>(uintptr_t{0x9ABC0000}));
  EXPECT_EQ(buffer.mapping.byte_length, 0x3000u);
}

TEST(LinuxXdnaBufferTest, ExportFailureLeavesOutputUnchanged) {
  const amdf_linux_xdna_buffer_t buffer = {
      .handle = 0x10,
      .type = AMDXDNA_BO_SHARE,
      .byte_length = 0x2000,
  };
  int descriptor = 73;

  EXPECT_EQ(amdf_linux_xdna_buffer_export_dma_buf(-1, &buffer, &descriptor),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EBADF));
  EXPECT_EQ(descriptor, 73);
}

}  // namespace

// Observe the kernel-selected VA without replacing mmap or assuming the
// backing starts at the beginning of an over-aligned reservation.
extern "C" void* __real_mmap(void* address, size_t length, int protection,
                             int flags, int descriptor, off_t offset);

extern "C" void* __wrap_mmap(void* address, size_t length, int protection,
                             int flags, int descriptor, off_t offset) {
  void* mapping =
      __real_mmap(address, length, protection, flags, descriptor, offset);
  if (mapping != MAP_FAILED && native_buffer &&
      descriptor == native_buffer->descriptor) {
    native_buffer->mapped_address = reinterpret_cast<uintptr_t>(mapping);
  }
  return mapping;
}

extern "C" int __real_ioctl(int descriptor, unsigned long request, ...);

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  void* argument = va_arg(arguments, void*);
  va_end(arguments);
  if (native_buffer == nullptr) {
    return __real_ioctl(descriptor, request, argument);
  }
  EXPECT_EQ(descriptor, native_buffer->descriptor);
  if (request == DRM_IOCTL_AMDXDNA_CREATE_BO) {
    auto* create = static_cast<amdxdna_drm_create_bo*>(argument);
    EXPECT_EQ(create->size, native_buffer->byte_length);
    if (native_buffer->create_error != 0) {
      errno = native_buffer->create_error;
      return -1;
    }
    create->handle = 17;
    return 0;
  }
  if (request == DRM_IOCTL_AMDXDNA_GET_BO_INFO) {
    auto* info = static_cast<amdxdna_drm_get_bo_info*>(argument);
    EXPECT_EQ(info->handle, 17u);
    ++native_buffer->query_count;
    const bool mapped = native_buffer->mapped_address != 0;
    const int error =
        mapped ? native_buffer->mapped_query_error : native_buffer->query_error;
    if (error != 0) {
      errno = error;
      return -1;
    }
    info->map_offset = 0;
    if (mapped) {
      const uintptr_t address = native_buffer->mapped_address;
      info->vaddr = native_buffer->mapped_host_address.value_or(address);
      info->xdna_addr = native_buffer->mapped_device_address.value_or(address);
    } else {
      info->vaddr = native_buffer->host_address;
      info->xdna_addr = native_buffer->device_address;
    }
    return 0;
  }
  if (request == DRM_IOCTL_GEM_CLOSE) {
    EXPECT_EQ(static_cast<drm_gem_close*>(argument)->handle, 17u);
    ++native_buffer->release_count;
    if (native_buffer->release_error != 0) {
      errno = native_buffer->release_error;
      return -1;
    }
    return 0;
  }
  ADD_FAILURE() << "Unexpected native buffer request: " << request;
  errno = ENOTTY;
  return -1;
}
