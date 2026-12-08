// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/module.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "common/context.h"
#include "common/hrx_bridge.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/executable.h"
#include "libhrx/src/libhrx/hrx_internal.h"

namespace {

struct FakeFunction {
  std::string name;
  iree_hal_executable_function_info_t info = {};
  std::vector<iree_hal_executable_function_parameter_t> parameters;
  bool parameters_available = true;
};

// Metadata-only native executable. HRX consumes this once to build its
// immutable snapshot; module projection must never call back into it.
class FakeExecutable {
 public:
  FakeExecutable() = default;

  void Initialize(const iree_hal_queue_family_t* queue_family) {
    iree_hal_executable_initialize(queue_family, &kVtable, &base_);
  }

  FakeExecutable(const FakeExecutable&) = delete;
  FakeExecutable& operator=(const FakeExecutable&) = delete;

  iree_hal_executable_t* base() { return &base_; }

  void AddFunction(
      std::string name, uint32_t constant_byte_length, uint16_t binding_count,
      std::vector<iree_hal_executable_function_parameter_t> parameters,
      iree_hal_executable_function_flags_t flags =
          IREE_HAL_EXECUTABLE_FUNCTION_FLAG_NONE,
      bool parameters_available = true) {
    FakeFunction function;
    function.name = std::move(name);
    function.info.flags = flags;
    function.info.constant_byte_length = constant_byte_length;
    function.info.binding_count = binding_count;
    function.info.parameter_count = static_cast<uint16_t>(parameters.size());
    function.info.maximum_workgroup_invocations = 256;
    function.info.workgroup_size[0] = 1;
    function.info.workgroup_size[1] = 1;
    function.info.workgroup_size[2] = 1;
    function.parameters = std::move(parameters);
    function.parameters_available = parameters_available;
    functions_.push_back(std::move(function));
  }

  int function_info_call_count() const { return function_info_call_count_; }
  int function_parameters_call_count() const {
    return function_parameters_call_count_;
  }

 private:
  static FakeExecutable* Cast(iree_hal_executable_t* base_executable) {
    IREE_HAL_ASSERT_TYPE(base_executable, &kVtable);
    return reinterpret_cast<FakeExecutable*>(base_executable);
  }

  static void Destroy(iree_hal_executable_t* base_executable) {
    (void)base_executable;
  }

  static iree_host_size_t FunctionCount(
      iree_hal_executable_t* base_executable) {
    return Cast(base_executable)->functions_.size();
  }

  static iree_status_t FunctionInfo(
      iree_hal_executable_t* base_executable,
      iree_hal_executable_function_t function,
      iree_hal_executable_function_info_t* out_info) {
    FakeExecutable* executable = Cast(base_executable);
    ++executable->function_info_call_count_;
    if (!iree_hal_executable_function_is_index_in_range(
            function, executable->functions_.size())) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE);
    }
    FakeFunction& fake_function =
        executable->functions_[iree_hal_executable_function_index(function)];
    *out_info = fake_function.info;
    out_info->name = iree_make_string_view(fake_function.name.data(),
                                           fake_function.name.size());
    return iree_ok_status();
  }

  static iree_status_t FunctionParameters(
      iree_hal_executable_t* base_executable,
      iree_hal_executable_function_t function, iree_host_size_t capacity,
      iree_hal_executable_function_parameter_t* out_parameters) {
    FakeExecutable* executable = Cast(base_executable);
    ++executable->function_parameters_call_count_;
    if (!iree_hal_executable_function_is_index_in_range(
            function, executable->functions_.size())) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE);
    }
    const FakeFunction& fake_function =
        executable->functions_[iree_hal_executable_function_index(function)];
    if (!fake_function.parameters_available) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE);
    }
    if (capacity < fake_function.parameters.size() ||
        (!out_parameters && !fake_function.parameters.empty())) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE);
    }
    if (!fake_function.parameters.empty()) {
      memcpy(out_parameters, fake_function.parameters.data(),
             fake_function.parameters.size() * sizeof(*out_parameters));
    }
    return iree_ok_status();
  }

  static iree_status_t LookupFunctionByName(
      iree_hal_executable_t* base_executable, iree_string_view_t name,
      iree_hal_executable_function_t* out_function) {
    FakeExecutable* executable = Cast(base_executable);
    for (iree_host_size_t i = 0; i < executable->functions_.size(); ++i) {
      const FakeFunction& function = executable->functions_[i];
      if (iree_string_view_equal(
              iree_make_string_view(function.name.data(), function.name.size()),
              name)) {
        *out_function =
            iree_hal_executable_function_from_index(static_cast<uint32_t>(i));
        return iree_ok_status();
      }
    }
    *out_function = iree_hal_executable_function_invalid();
    return iree_make_status(IREE_STATUS_NOT_FOUND);
  }

  static iree_status_t TryLookupGlobalByName(
      iree_hal_executable_t* base_executable, iree_string_view_t name,
      bool* out_found, iree_hal_executable_global_t* out_global) {
    (void)base_executable;
    (void)name;
    *out_found = false;
    *out_global = iree_hal_executable_global_invalid();
    return iree_ok_status();
  }

  static iree_status_t GlobalInfo(iree_hal_executable_t* base_executable,
                                  iree_hal_executable_global_t global,
                                  iree_hal_executable_global_info_t* out_info) {
    (void)base_executable;
    (void)global;
    memset(out_info, 0, sizeof(*out_info));
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }

  static iree_status_t GlobalBuffer(iree_hal_executable_t* base_executable,
                                    iree_hal_executable_global_t global,
                                    iree_hal_buffer_t** out_buffer) {
    (void)base_executable;
    (void)global;
    (void)out_buffer;
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }

  static const iree_hal_executable_vtable_t kVtable;

  // Must be first so HAL may cast between the base and fake executable.
  iree_hal_executable_t base_;
  std::vector<FakeFunction> functions_;
  int function_info_call_count_ = 0;
  int function_parameters_call_count_ = 0;
};

const iree_hal_executable_vtable_t FakeExecutable::kVtable = {
    .destroy = FakeExecutable::Destroy,
    .function_count = FakeExecutable::FunctionCount,
    .function_info = FakeExecutable::FunctionInfo,
    .function_parameters = FakeExecutable::FunctionParameters,
    .lookup_function_by_name = FakeExecutable::LookupFunctionByName,
    .try_lookup_global_by_name = FakeExecutable::TryLookupGlobalByName,
    .global_info = FakeExecutable::GlobalInfo,
    .global_buffer = FakeExecutable::GlobalBuffer,
};

iree_hal_executable_function_parameter_t MakeParameter(
    iree_hal_executable_function_parameter_type_t type, uint16_t size,
    uint16_t dense_offset, uint16_t native_offset) {
  return iree_hal_executable_function_parameter_t{
      .type = type,
      .flags = IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET,
      .size = size,
      .offset = dense_offset,
      .native_abi_offset = native_offset,
      .name = iree_string_view_empty(),
  };
}

struct FailingAllocator {
  iree_allocator_t delegate = iree_allocator_system();
  int fail_on_allocation = 0;
  int allocation_attempt_count = 0;
  int successful_allocation_count = 0;
  int free_count = 0;

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<FailingAllocator*>(self);
    if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
        command == IREE_ALLOCATOR_COMMAND_CALLOC ||
        command == IREE_ALLOCATOR_COMMAND_REALLOC) {
      ++allocator->allocation_attempt_count;
      if (allocator->allocation_attempt_count ==
          allocator->fail_on_allocation) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "injected allocation failure");
      }
      ++allocator->successful_allocation_count;
    } else if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      ++allocator->free_count;
    }
    return allocator->delegate.ctl(allocator->delegate.self, command, params,
                                   inout_ptr);
  }

  iree_allocator_t AsAllocator() {
    return iree_allocator_t{this, &FailingAllocator::Control};
  }
};

class ModuleMetadataTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(HRX_CALL(status));
    device_ = hrx_device_group_get_device(group_, 0);
    executable_.Initialize(
        iree_hal_device_queue_family(device_->hal_device, 0));
    second_executable_.Initialize(
        iree_hal_device_queue_family(device_->hal_device, 0));
    context_.device = device_->hal_device;
    module_.context = &context_;
    module_.host_allocator = iree_allocator_system();
  }

  void TearDown() override {
    iree_allocator_free(module_.host_allocator, module_.symbols);
    if (module_.executables) {
      for (hrx_executable_t executable : owned_executables_) {
        hrx_executable_release(executable);
      }
    } else {
      hrx_executable_release(module_.executable);
    }
    hrx_device_group_release(group_);
  }

  hrx_executable_t Snapshot(FakeExecutable* executable) {
    hrx_executable_t result = nullptr;
    IREE_EXPECT_OK(
        hrx_executable_create_from_hal(device_, executable->base(), &result));
    return result;
  }

  void InstallPrimary() { module_.executable = Snapshot(&executable_); }

  void InstallBoth() {
    owned_executables_ = {Snapshot(&executable_),
                          Snapshot(&second_executable_)};
    module_.executables = owned_executables_.data();
    module_.executable_count = owned_executables_.size();
    module_.executable = owned_executables_[0];
  }

  FakeExecutable executable_;
  FakeExecutable second_executable_;
  hrx_device_group_t group_ = nullptr;
  hrx_device_t device_ = nullptr;
  iree_hal_streaming_context_t context_ = {};
  iree_hal_streaming_module_t module_ = {};
  std::vector<hrx_executable_t> owned_executables_;
};

TEST_F(ModuleMetadataTest, AcceptsZeroSymbolsWithoutAllocatingStorage) {
  InstallPrimary();
  FailingAllocator allocator;
  module_.host_allocator = allocator.AsAllocator();

  IREE_ASSERT_OK(iree_hal_streaming_module_extract_metadata(&module_));

  EXPECT_EQ(0u, module_.symbol_count);
  EXPECT_EQ(nullptr, module_.symbols);
  EXPECT_EQ(0, allocator.allocation_attempt_count);
  module_.host_allocator = iree_allocator_system();
}

TEST_F(ModuleMetadataTest,
       ProjectsBorrowedSnapshotsWithoutNativeMetadataQueries) {
  executable_.AddFunction(
      "mixed_kernel", /*constant_byte_length=*/6, /*binding_count=*/1,
      {
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/4, /*dense_offset=*/0, /*native_offset=*/0),
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING,
                        /*size=*/8, /*dense_offset=*/0, /*native_offset=*/8),
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/2, /*dense_offset=*/4, /*native_offset=*/16),
      },
      IREE_HAL_EXECUTABLE_FUNCTION_FLAG_REQUIRES_UNIFORM_WORKGROUPS);
  executable_.AddFunction(
      "tail_kernel", /*constant_byte_length=*/1, /*binding_count=*/0,
      {MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                     /*size=*/1, /*dense_offset=*/0, /*native_offset=*/8)});
  InstallPrimary();
  const int info_calls = executable_.function_info_call_count();
  const int parameter_calls = executable_.function_parameters_call_count();
  hrx_executable_export_info_t expected_info = {};
  IREE_ASSERT_OK(HRX_CALL(
      hrx_executable_export_info(module_.executable, 0, &expected_info)));

  FailingAllocator allocator;
  module_.host_allocator = allocator.AsAllocator();
  IREE_ASSERT_OK(iree_hal_streaming_module_extract_metadata(&module_));

  ASSERT_EQ(2u, module_.symbol_count);
  ASSERT_NE(nullptr, module_.symbols);
  EXPECT_EQ(1, allocator.allocation_attempt_count);
  EXPECT_EQ(info_calls, executable_.function_info_call_count());
  EXPECT_EQ(parameter_calls, executable_.function_parameters_call_count());
  const iree_hal_streaming_symbol_t& mixed = module_.symbols[0];
  EXPECT_EQ(module_.executable, mixed.executable);
  EXPECT_EQ(0u, mixed.export_ordinal);
  EXPECT_EQ(expected_info.parameter_layout, mixed.export_info.parameter_layout);
  EXPECT_EQ(18u,
            mixed.export_info.parameter_layout->minimum_native_byte_length);
  EXPECT_EQ(HRX_EXECUTABLE_EXPORT_FLAG_REQUIRES_UNIFORM_WORKGROUPS,
            mixed.export_info.flags);
  EXPECT_EQ(-1, iree_atomic_load(&mixed.preferred_shared_memory_carveout,
                                 iree_memory_order_relaxed));
  EXPECT_EQ(&module_.symbols[0] + 1, &module_.symbols[1]);

  iree_hal_streaming_symbol_t* found_symbol = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_module_function(
      &module_, "  mixed_kernel.kd  ", &found_symbol));
  EXPECT_EQ(&module_.symbols[0], found_symbol);

  iree_allocator_free(module_.host_allocator, module_.symbols);
  module_.symbols = nullptr;
  EXPECT_EQ(1, allocator.free_count);
  module_.host_allocator = iree_allocator_system();
}

TEST_F(ModuleMetadataTest, MergesSeveralExecutableSnapshotsInSourceOrder) {
  executable_.AddFunction(
      "first_kernel", /*constant_byte_length=*/1, /*binding_count=*/0,
      {MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                     /*size=*/1, /*dense_offset=*/0, /*native_offset=*/0)});
  second_executable_.AddFunction(
      "second_kernel", /*constant_byte_length=*/1, /*binding_count=*/0,
      {MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                     /*size=*/1, /*dense_offset=*/0, /*native_offset=*/0)});
  InstallBoth();

  IREE_ASSERT_OK(iree_hal_streaming_module_extract_metadata(&module_));

  ASSERT_EQ(2u, module_.symbol_count);
  EXPECT_EQ(owned_executables_[0], module_.symbols[0].executable);
  EXPECT_EQ(owned_executables_[1], module_.symbols[1].executable);
  EXPECT_TRUE(
      iree_string_view_equal(module_.symbols[0].name, IREE_SV("first_kernel")));
  EXPECT_TRUE(iree_string_view_equal(module_.symbols[1].name,
                                     IREE_SV("second_kernel")));
}

TEST_F(ModuleMetadataTest, PreservesUnavailableParameterReflection) {
  executable_.AddFunction(
      "opaque_kernel", /*constant_byte_length=*/4, /*binding_count=*/0,
      {MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                     /*size=*/4, /*dense_offset=*/0, /*native_offset=*/0)},
      IREE_HAL_EXECUTABLE_FUNCTION_FLAG_NONE,
      /*parameters_available=*/false);
  InstallPrimary();

  IREE_ASSERT_OK(iree_hal_streaming_module_extract_metadata(&module_));

  ASSERT_EQ(1u, module_.symbol_count);
  EXPECT_EQ(1u, module_.symbols[0].export_info.parameter_count);
  EXPECT_EQ(nullptr, module_.symbols[0].export_info.parameter_layout);
}

TEST_F(ModuleMetadataTest, FailsTheOnlySymbolAllocationAtomically) {
  executable_.AddFunction(
      "allocation_failure", /*constant_byte_length=*/4, /*binding_count=*/0,
      {MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                     /*size=*/4, /*dense_offset=*/0, /*native_offset=*/0)});
  InstallPrimary();
  FailingAllocator allocator;
  allocator.fail_on_allocation = 1;
  module_.host_allocator = allocator.AsAllocator();

  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_streaming_module_extract_metadata(&module_));
  EXPECT_EQ(1, allocator.allocation_attempt_count);
  EXPECT_EQ(0, allocator.successful_allocation_count);
  EXPECT_EQ(0, allocator.free_count);
  EXPECT_EQ(nullptr, module_.symbols);

  module_.host_allocator = iree_allocator_system();
}

}  // namespace
