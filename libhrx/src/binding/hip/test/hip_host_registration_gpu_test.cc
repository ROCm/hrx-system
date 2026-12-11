// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <utility>

#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "iree/testing/gtest.h"

namespace {

constexpr size_t kMappingByteLength = 8192;

// Source VMA kind whose exact host permissions are registered with the GPU.
enum class ReadOnlyMappingKind {
  kSharedFile,
  kPrivateFile,
  kAnonymous,
};

template <typename Cleanup>
class ScopeExit {
 public:
  explicit ScopeExit(Cleanup cleanup) : cleanup_(std::move(cleanup)) {}
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;
  ~ScopeExit() {
    if (active_) {
      cleanup_();
    }
  }
  void Release() { active_ = false; }

 private:
  Cleanup cleanup_;
  bool active_ = true;
};

template <typename Cleanup>
ScopeExit(Cleanup) -> ScopeExit<Cleanup>;

class HipHostRegistrationGpuTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(dso_.Open()) << dso_.error();
    const auto initialize = dso_.Resolve<decltype(&hipInit)>("hipInit");
    ASSERT_NE(initialize, nullptr);
    ASSERT_EQ(hipSuccess, initialize(0));
  }

  static void TearDownTestSuite() {
    if (dso_.is_open()) {
      const auto deinitialize =
          dso_.Resolve<decltype(&hipHALDeinit)>("hipHALDeinit");
      ASSERT_NE(deinitialize, nullptr);
      EXPECT_EQ(hipSuccess, deinitialize());
      EXPECT_TRUE(dso_.Close()) << dso_.error();
    }
  }

  void SetUp() override {
    register_host_ =
        dso_.Resolve<decltype(&hipHostRegister)>("hipHostRegister");
    unregister_host_ =
        dso_.Resolve<decltype(&hipHostUnregister)>("hipHostUnregister");
    host_device_pointer_ = dso_.Resolve<decltype(&hipHostGetDevicePointer)>(
        "hipHostGetDevicePointer");
    host_flags_ = dso_.Resolve<decltype(&hipHostGetFlags)>("hipHostGetFlags");
    allocate_ = dso_.Resolve<decltype(&hipMalloc)>("hipMalloc");
    release_ = dso_.Resolve<decltype(&hipFree)>("hipFree");
    copy_ = dso_.Resolve<decltype(&hipMemcpy)>("hipMemcpy");
    ASSERT_NE(register_host_, nullptr);
    ASSERT_NE(unregister_host_, nullptr);
    ASSERT_NE(host_device_pointer_, nullptr);
    ASSERT_NE(host_flags_, nullptr);
    ASSERT_NE(allocate_, nullptr);
    ASSERT_NE(release_, nullptr);
    ASSERT_NE(copy_, nullptr);
  }

  void CreateReadOnlyMapping(
      ReadOnlyMappingKind kind,
      const std::array<uint8_t, kMappingByteLength>& data, void** out_mapping) {
    *out_mapping = MAP_FAILED;
    if (kind == ReadOnlyMappingKind::kAnonymous) {
      void* pointer = mmap(nullptr, data.size(), PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      ASSERT_NE(pointer, MAP_FAILED) << strerror(errno);
      ScopeExit cleanup([&] { EXPECT_EQ(munmap(pointer, data.size()), 0); });
      memcpy(pointer, data.data(), data.size());
      ASSERT_EQ(mprotect(pointer, data.size(), PROT_READ), 0)
          << strerror(errno);
      *out_mapping = pointer;
      cleanup.Release();
      return;
    }

    char path[] = "/tmp/hrx-host-registration-XXXXXX";
    const int descriptor = mkstemp(path);
    ASSERT_GE(descriptor, 0) << strerror(errno);
    ScopeExit close_descriptor(
        [&] { EXPECT_EQ(close(descriptor), 0) << strerror(errno); });
    ASSERT_EQ(unlink(path), 0) << strerror(errno);
    size_t written = 0;
    while (written < data.size()) {
      const ssize_t result =
          pwrite(descriptor, data.data() + written, data.size() - written,
                 static_cast<off_t>(written));
      ASSERT_GT(result, 0) << strerror(errno);
      written += static_cast<size_t>(result);
    }
    const int mapping_flags =
        kind == ReadOnlyMappingKind::kSharedFile ? MAP_SHARED : MAP_PRIVATE;
    void* pointer =
        mmap(nullptr, data.size(), PROT_READ, mapping_flags, descriptor, 0);
    ASSERT_NE(pointer, MAP_FAILED) << strerror(errno);
    *out_mapping = pointer;
  }

  void ExerciseReadOnlyMapping(ReadOnlyMappingKind kind, unsigned int flags) {
    std::array<uint8_t, kMappingByteLength> expected;
    for (size_t i = 0; i < expected.size(); ++i) {
      expected[i] = static_cast<uint8_t>(i * 17 + 3);
    }
    void* mapping = MAP_FAILED;
    CreateReadOnlyMapping(kind, expected, &mapping);
    ASSERT_NE(mapping, MAP_FAILED);
    ScopeExit unmap([&] {
      EXPECT_EQ(munmap(mapping, expected.size()), 0) << strerror(errno);
    });

    void* device_allocation = nullptr;
    ASSERT_EQ(hipSuccess, allocate_(&device_allocation, expected.size()));
    ScopeExit release_allocation(
        [&] { EXPECT_EQ(hipSuccess, release_(device_allocation)); });

    ASSERT_EQ(hipSuccess, register_host_(mapping, expected.size(), flags));
    ScopeExit unregister(
        [&] { EXPECT_EQ(hipSuccess, unregister_host_(mapping)); });

    unsigned int actual_flags = 0;
    EXPECT_EQ(hipSuccess, host_flags_(&actual_flags, mapping));
    EXPECT_EQ(actual_flags, flags);
    EXPECT_EQ(hipErrorHostMemoryAlreadyRegistered,
              register_host_(mapping, expected.size(), flags));
    void* device_pointer = nullptr;
    ASSERT_EQ(hipSuccess, host_device_pointer_(&device_pointer, mapping, 0));
    EXPECT_EQ(device_pointer, mapping);
    ASSERT_EQ(hipSuccess, copy_(device_allocation, device_pointer,
                                expected.size(), hipMemcpyDeviceToDevice));
    std::array<uint8_t, kMappingByteLength> actual = {};
    ASSERT_EQ(hipSuccess, copy_(actual.data(), device_allocation, actual.size(),
                                hipMemcpyDeviceToHost));
    EXPECT_EQ(actual, expected);
  }

  size_t QueryPageSize() {
    const long page_size = sysconf(_SC_PAGESIZE);
    EXPECT_GT(page_size, 0);
    EXPECT_EQ(page_size > 0 ? page_size & (page_size - 1) : 1, 0);
    return page_size > 0 ? static_cast<size_t>(page_size) : 0;
  }

  // One exact public HIP runtime incarnation shared by every mapping case.
  static inline hrx::hip::testing::HipDso dso_;
  // Imports caller-owned host storage.
  decltype(&hipHostRegister) register_host_ = nullptr;
  // Retires the logical host registration.
  decltype(&hipHostUnregister) unregister_host_ = nullptr;
  // Exports the GPU address established for registered host storage.
  decltype(&hipHostGetDevicePointer) host_device_pointer_ = nullptr;
  // Returns the public registration flags retained with the host range.
  decltype(&hipHostGetFlags) host_flags_ = nullptr;
  // Allocates the device-local copy target.
  decltype(&hipMalloc) allocate_ = nullptr;
  // Releases the device-local copy target.
  decltype(&hipFree) release_ = nullptr;
  // Copies through the registered GPU address and back to ordinary host memory.
  decltype(&hipMemcpy) copy_ = nullptr;
};

TEST_F(HipHostRegistrationGpuTest, SharedReadOnlyFileMapping) {
  ExerciseReadOnlyMapping(
      ReadOnlyMappingKind::kSharedFile,
      hipHostRegisterMapped | hipExtHostRegisterCoarseGrained);
}

TEST_F(HipHostRegistrationGpuTest, PrivateReadOnlyFileMapping) {
  ExerciseReadOnlyMapping(ReadOnlyMappingKind::kPrivateFile,
                          hipHostRegisterMapped);
}

TEST_F(HipHostRegistrationGpuTest, AnonymousMappingChangedToReadOnly) {
  ExerciseReadOnlyMapping(ReadOnlyMappingKind::kAnonymous,
                          hipHostRegisterMapped);
}

TEST_F(HipHostRegistrationGpuTest,
       UnregistersAfterTheApplicationUnmapsTheSourceVma) {
  const size_t page_size = QueryPageSize();
  ASSERT_GT(page_size, 0u);
  void* pointer = mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pointer, MAP_FAILED) << strerror(errno);
  ScopeExit unmap(
      [&] { EXPECT_EQ(munmap(pointer, page_size), 0) << strerror(errno); });
  memset(pointer, 0xA5, page_size);
  ASSERT_EQ(mprotect(pointer, page_size, PROT_READ), 0) << strerror(errno);
  ASSERT_EQ(hipSuccess,
            register_host_(pointer, page_size, hipHostRegisterMapped));

  ASSERT_EQ(munmap(pointer, page_size), 0) << strerror(errno);
  unmap.Release();
  EXPECT_EQ(hipSuccess, unregister_host_(pointer));
}

}  // namespace
