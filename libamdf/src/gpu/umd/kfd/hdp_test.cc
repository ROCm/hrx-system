// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/kfd/hdp.h"

#include <drm/amdgpu_drm.h>
#include <linux/kfd_ioctl.h>
#include <sys/mman.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <cstdarg>
#include <thread>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"

namespace {

struct NativeHdpState {
  // Native VM mutation lock borrowed by the device.
  amdf_gpu_kfd_memory_lock_t memory_lock = {};
  // Last special-allocation request received by the native boundary.
  kfd_ioctl_alloc_memory_of_gpu_args allocation = {};
  // Real anonymous reservation substituted for the uncached MMIO page.
  void* reservation = nullptr;
  // Native offset used to replace the reservation with the register page.
  off_t mapping_offset = 0;
  // Error injected at the special-allocation boundary, or zero for success.
  int allocation_error = 0;
  // Number of allocation attempts interrupted before native ownership exists.
  uint32_t allocation_interruptions = 0;
  // Total native allocation attempts, including interruptions.
  uint32_t allocation_count = 0;
  // Error injected at the posting-read boundary, or zero for success.
  int posting_error = 0;
  // Number of posting reads interrupted before normal native completion.
  uint32_t interrupted_posting_count = 0;
  // Native timestamp returned on a successful query.
  uint64_t timestamp = 0x12345678;
  // Clock probes made before mapping the register page.
  uint32_t probe_count = 0;
  // Posting reads across all publishers of the mapped control.
  std::atomic<uint32_t> posting_count{0};
  // Number of completed CPU mappings of the register page.
  uint32_t cpu_mapping_count = 0;
  // Number of completed GPU attachments of the special allocation.
  uint32_t gpu_mapping_count = 0;
  // Number of completed GPU detachments of the special allocation.
  uint32_t gpu_unmapping_count = 0;
  // Number of completed native allocation releases.
  uint32_t release_count = 0;
  // Whether the special-allocation identity remains live.
  bool allocated = false;
  // Whether the special allocation remains attached to the GPU.
  bool mapped = false;
};

thread_local NativeHdpState* native_state = nullptr;

}  // namespace

extern "C" int __real_ioctl(int descriptor, unsigned long request, ...);

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  void* argument = va_arg(arguments, void*);
  va_end(arguments);
  if (native_state == nullptr) {
    return __real_ioctl(descriptor, request, argument);
  }
  if (request == DRM_IOCTL_AMDGPU_INFO) {
    EXPECT_EQ(descriptor, 23);
    // Publication has no native VM mutation and never takes its lock.
    EXPECT_EQ(pthread_mutex_lock(&native_state->memory_lock.mutex), 0);
    EXPECT_FALSE(native_state->memory_lock.occupied);
    EXPECT_EQ(pthread_mutex_unlock(&native_state->memory_lock.mutex), 0);
    const auto* query = static_cast<const drm_amdgpu_info*>(argument);
    EXPECT_EQ(query->query, AMDGPU_INFO_TIMESTAMP);
    EXPECT_EQ(query->return_size, sizeof(uint64_t));
    if (native_state->mapped) {
      auto* control = static_cast<uint32_t*>(native_state->reservation);
      EXPECT_EQ(__atomic_load_n(control, __ATOMIC_RELAXED), 1u);
      ++native_state->posting_count;
    } else {
      EXPECT_EQ(native_state->reservation, nullptr);
      ++native_state->probe_count;
    }
    if (native_state->interrupted_posting_count != 0) {
      --native_state->interrupted_posting_count;
      errno = EINTR;
      return -1;
    }
    if (native_state->posting_error != 0) {
      errno = native_state->posting_error;
      return -1;
    }
    *reinterpret_cast<uint64_t*>(query->return_pointer) =
        native_state->timestamp;
    return 0;
  }
  EXPECT_EQ(descriptor, 17);
  EXPECT_EQ(pthread_mutex_lock(&native_state->memory_lock.mutex), 0);
  EXPECT_TRUE(native_state->memory_lock.occupied);
  EXPECT_EQ(pthread_mutex_unlock(&native_state->memory_lock.mutex), 0);
  switch (request) {
    case AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: {
      auto* allocate =
          static_cast<kfd_ioctl_alloc_memory_of_gpu_args*>(argument);
      native_state->allocation = *allocate;
      EXPECT_FALSE(native_state->allocated);
      ++native_state->allocation_count;
      if (native_state->allocation_interruptions != 0) {
        --native_state->allocation_interruptions;
        errno = EINTR;
        return -1;
      }
      if (native_state->allocation_error != 0) {
        errno = native_state->allocation_error;
        return -1;
      }
      allocate->handle = 0x1234;
      allocate->mmap_offset = 0x68000;
      native_state->allocated = true;
      return 0;
    }
    case AMDKFD_IOC_MAP_MEMORY_TO_GPU: {
      auto* map = static_cast<kfd_ioctl_map_memory_to_gpu_args*>(argument);
      EXPECT_EQ(map->handle, 0x1234u);
      EXPECT_EQ(map->n_devices, 1u);
      EXPECT_EQ(*reinterpret_cast<uint32_t*>(map->device_ids_array_ptr), 19u);
      map->n_success = 1;
      native_state->mapped = true;
      ++native_state->gpu_mapping_count;
      return 0;
    }
    case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: {
      auto* unmap =
          static_cast<kfd_ioctl_unmap_memory_from_gpu_args*>(argument);
      EXPECT_EQ(unmap->handle, 0x1234u);
      EXPECT_EQ(unmap->n_devices, 1u);
      EXPECT_EQ(*reinterpret_cast<uint32_t*>(unmap->device_ids_array_ptr), 19u);
      unmap->n_success = 1;
      native_state->mapped = false;
      ++native_state->gpu_unmapping_count;
      return 0;
    }
    case AMDKFD_IOC_FREE_MEMORY_OF_GPU: {
      const auto* release =
          static_cast<const kfd_ioctl_free_memory_of_gpu_args*>(argument);
      EXPECT_EQ(release->handle, 0x1234u);
      EXPECT_TRUE(native_state->allocated);
      EXPECT_FALSE(native_state->mapped);
      native_state->allocated = false;
      ++native_state->release_count;
      return 0;
    }
    default:
      ADD_FAILURE() << "unexpected native HDP operation " << request;
      errno = ENOTTY;
      return -1;
  }
}

extern "C" void* __real_mmap(void* address, size_t length, int protection,
                             int flags, int descriptor, off_t offset);

extern "C" void* __wrap_mmap(void* address, size_t length, int protection,
                             int flags, int descriptor, off_t offset) {
  if (native_state == nullptr) {
    return __real_mmap(address, length, protection, flags, descriptor, offset);
  }
  if ((flags & MAP_ANONYMOUS) != 0) {
    EXPECT_EQ(address, nullptr);
    EXPECT_EQ(length, 4096u);
    EXPECT_EQ(protection, PROT_NONE);
    EXPECT_EQ(descriptor, -1);
    void* result =
        __real_mmap(address, length, protection, flags, descriptor, offset);
    native_state->reservation = result;
    return result;
  }
  EXPECT_EQ(address, native_state->reservation);
  EXPECT_EQ(length, 4096u);
  EXPECT_EQ(protection, PROT_WRITE);
  EXPECT_EQ(flags, MAP_SHARED | MAP_FIXED);
  EXPECT_EQ(descriptor, 17);
  EXPECT_EQ(offset, 0x68000);
  // The test inspects stores to its own anonymous backing.
  if (mprotect(address, length, PROT_READ | PROT_WRITE) != 0) {
    return MAP_FAILED;
  }
  native_state->mapping_offset = offset;
  ++native_state->cpu_mapping_count;
  return address;
}

namespace {

static amdf_gpu_kfd_topology_t Topology(uint32_t major, uint32_t minor,
                                        uint32_t stepping) {
  amdf_gpu_kfd_topology_t topology = {};
  topology.properties.gfx_ip = {major, minor, stepping};
  return topology;
}

class KfdHdpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    native_state = &native_;
    ASSERT_EQ(amdf_gpu_kfd_memory_lock_initialize(&native_.memory_lock), 0);
    device_.host_allocator = amdf_allocator_system();
    device_.descriptor = 17;
    device_.render_descriptor = 23;
    device_.memory_lock = &native_.memory_lock;
    device_.page_size = 4096;
    device_.topology = Topology(12, 0, 1);
    device_.topology.gpu_id = 19;
    device_.topology.memory_features =
        AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY |
        AMDF_GPU_DEVICE_FEATURE_HOST_VISIBLE_LOCAL_MEMORY;
    device_.topology.virtual_address.end = UINT64_MAX;
  }

  void TearDown() override {
    if (hdp_ != nullptr) {
      EXPECT_EQ(amdf_gpu_kfd_hdp_destroy(hdp_), AMDF_STATUS_OK);
    }
    EXPECT_FALSE(native_.allocated);
    EXPECT_FALSE(native_.mapped);
    native_state = nullptr;
    amdf_gpu_kfd_memory_lock_deinitialize(&native_.memory_lock);
  }

  NativeHdpState native_;
  amdf_gpu_umd_device_t device_ = {};
  amdf_gpu_kfd_hdp_t* hdp_ = nullptr;
};

TEST_F(KfdHdpTest, MapsPublishesAndReleasesExactRegisterPage) {
  native_.allocation_interruptions = 2;
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(native_.allocation_count, 3u);
  ASSERT_NE(hdp_, nullptr);
  EXPECT_EQ(native_.allocation.va_addr,
            reinterpret_cast<uintptr_t>(native_.reservation));
  EXPECT_EQ(native_.allocation.size, 4096u);
  EXPECT_EQ(native_.allocation.gpu_id, 19u);
  EXPECT_EQ(native_.allocation.flags,
            KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
                AMDF_GPU_KFD_ALLOC_MEM_FLAGS_WRITABLE |
                KFD_IOC_ALLOC_MEM_FLAGS_COHERENT);
  EXPECT_EQ(native_.cpu_mapping_count, 1u);
  EXPECT_EQ(native_.gpu_mapping_count, 1u);
  auto* control = static_cast<volatile uint32_t*>(native_.reservation);
  EXPECT_EQ(*control, 0u);
  EXPECT_EQ(native_.probe_count, 1u);
  ASSERT_EQ(amdf_gpu_kfd_hdp_publish_host_writes(hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(*control, 1u);
  EXPECT_EQ(native_.posting_count, 1u);

  ASSERT_EQ(amdf_gpu_kfd_hdp_destroy(hdp_), AMDF_STATUS_OK);
  hdp_ = nullptr;
  EXPECT_EQ(native_.gpu_unmapping_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST_F(KfdHdpTest, CompletesCdnaFlushWithNativeTimestampRead) {
  device_.topology.properties.gfx_ip = {9, 4, 2};
  device_.topology.gc_ip = {9, 4, 3, true};
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  ASSERT_NE(hdp_, nullptr);
  EXPECT_EQ(native_.posting_count, 0u);
  ASSERT_EQ(amdf_gpu_kfd_hdp_publish_host_writes(hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(native_.posting_count, 1u);
}

TEST_F(KfdHdpTest, ConcurrentPublishersShareRegister) {
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  ASSERT_NE(hdp_, nullptr);
  std::array<std::thread, 4> publishers;
  std::barrier<> ready(publishers.size());
  for (auto& publisher : publishers) {
    publisher = std::thread([&] {
      native_state = &native_;
      ready.arrive_and_wait();
      for (uint32_t i = 0; i < 256; ++i) {
        EXPECT_EQ(amdf_gpu_kfd_hdp_publish_host_writes(hdp_), AMDF_STATUS_OK);
      }
    });
  }
  for (auto& publisher : publishers) {
    publisher.join();
  }
  EXPECT_EQ(*static_cast<volatile uint32_t*>(native_.reservation), 1u);
  EXPECT_EQ(native_.posting_count, publishers.size() * 256);
  EXPECT_EQ(native_.cpu_mapping_count, 1u);
}

TEST_F(KfdHdpTest, PropagatesPostingReadFailureWithoutConsumingMapping) {
  device_.topology.properties.gfx_ip = {11, 5, 1};
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  ASSERT_NE(hdp_, nullptr);
  native_.posting_error = EIO;
  EXPECT_EQ(amdf_gpu_kfd_hdp_publish_host_writes(hdp_),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(native_.posting_count, 1u);
  EXPECT_TRUE(native_.allocated);
  EXPECT_TRUE(native_.mapped);
}

TEST_F(KfdHdpTest, RestartsInterruptedPostingRead) {
  device_.topology.properties.gfx_ip = {11, 7, 0};
  native_.interrupted_posting_count = 1;
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  ASSERT_NE(hdp_, nullptr);
  EXPECT_EQ(native_.probe_count, 2u);
  native_.interrupted_posting_count = 1;
  ASSERT_EQ(amdf_gpu_kfd_hdp_publish_host_writes(hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(native_.posting_count, 2u);
}

TEST_F(KfdHdpTest, MissingClockLeavesRemapUnavailable) {
  native_.timestamp = 0;
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(hdp_, nullptr);
  EXPECT_EQ(native_.probe_count, 1u);
  EXPECT_EQ(native_.allocation_count, 0u);
}

TEST_F(KfdHdpTest, FailedProbeLeavesOutputUnchanged) {
  auto* const sentinel = reinterpret_cast<amdf_gpu_kfd_hdp_t*>(uintptr_t{1});
  auto* output = sentinel;
  native_.posting_error = ENODEV;
  EXPECT_EQ(amdf_gpu_kfd_hdp_create(&device_, &output),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENODEV));
  EXPECT_EQ(output, sentinel);
  native_.posting_error = 0;
  native_.timestamp = UINT64_MAX;
  EXPECT_EQ(amdf_gpu_kfd_hdp_create(&device_, &output),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(output, sentinel);
  EXPECT_EQ(native_.allocation_count, 0u);
}

TEST_F(KfdHdpTest, InaccessibleClockCannotPublishWrites) {
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  ASSERT_NE(hdp_, nullptr);
  for (const uint64_t timestamp : {UINT64_C(0), UINT64_MAX}) {
    native_.timestamp = timestamp;
    EXPECT_EQ(amdf_gpu_kfd_hdp_publish_host_writes(hdp_),
              amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  }
  EXPECT_EQ(native_.posting_count, 2u);
}

TEST_F(KfdHdpTest, VirtualFunctionNeedsNoNativeRegisterMapping) {
  device_.topology.virtual_function = true;
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(hdp_, nullptr);
  EXPECT_EQ(native_.probe_count, 0u);
  EXPECT_EQ(native_.reservation, nullptr);
  EXPECT_EQ(native_.allocation.size, 0u);
}

TEST_F(KfdHdpTest, Gc121HasNoRemapEvenWithFullHostVisibility) {
  device_.topology.gc_ip = {12, 1, 0, true};
  device_.topology.properties.gfx_ip = {12, 5, 0};
  native_.allocation_error = ENOMEM;
  EXPECT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(hdp_, nullptr);
  EXPECT_EQ(native_.probe_count, 0u);
  EXPECT_EQ(native_.allocation_count, 0u);
}

TEST_F(KfdHdpTest, AcquisitionFailureDoesNotChangeAdvertisedSupport) {
  native_.allocation_error = ENOMEM;
  auto* const sentinel = reinterpret_cast<amdf_gpu_kfd_hdp_t*>(uintptr_t{1});
  auto* output = sentinel;
  EXPECT_EQ(amdf_gpu_kfd_hdp_create(&device_, &output),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM));
  EXPECT_EQ(output, sentinel);
  EXPECT_EQ(native_.cpu_mapping_count, 0u);
  EXPECT_EQ(native_.gpu_mapping_count, 0u);
  EXPECT_EQ(native_.release_count, 0u);
}

TEST_F(KfdHdpTest, PropagatesNativeFailuresOtherThanAbsence) {
  native_.allocation_interruptions = 1;
  native_.allocation_error = EIO;
  auto* const sentinel = reinterpret_cast<amdf_gpu_kfd_hdp_t*>(uintptr_t{1});
  amdf_gpu_kfd_hdp_t* output = sentinel;
  EXPECT_EQ(amdf_gpu_kfd_hdp_create(&device_, &output),
            amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO));
  EXPECT_EQ(native_.allocation_count, 2u);
  EXPECT_EQ(output, sentinel);
}

TEST_F(KfdHdpTest, SkipsUnqualifiedDevicesWithoutNativeWork) {
  for (const auto& topology :
       {Topology(9, 0, 9), Topology(9, 4, 3), Topology(9, 5, 1),
        Topology(10, 3, 0), Topology(11, 6, 0), Topology(12, 1, 0),
        Topology(12, 5, 0), Topology(13, 0, 0)}) {
    device_.topology.properties.gfx_ip = topology.properties.gfx_ip;
    ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
    ASSERT_EQ(hdp_, nullptr);
  }

  device_.topology = Topology(12, 0, 1);
  device_.topology.memory_features = AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY;
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(hdp_, nullptr);
  EXPECT_EQ(native_.reservation, nullptr);

  device_.topology.memory_features |=
      AMDF_GPU_DEVICE_FEATURE_HOST_VISIBLE_LOCAL_MEMORY;
  device_.page_size = 65536;
  ASSERT_EQ(amdf_gpu_kfd_hdp_create(&device_, &hdp_), AMDF_STATUS_OK);
  EXPECT_EQ(hdp_, nullptr);
  EXPECT_EQ(native_.probe_count, 0u);
  EXPECT_EQ(native_.reservation, nullptr);
}

}  // namespace
