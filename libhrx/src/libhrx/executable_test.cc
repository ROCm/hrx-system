// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "executable.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "hrx_internal.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

struct FakeFunction {
  std::string name;
  iree_hal_executable_function_info_t info = {};
  std::vector<iree_hal_executable_function_parameter_t> parameters;
  bool parameters_available = true;
};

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
      bool parameters_available = true) {
    FakeFunction function;
    function.name = std::move(name);
    function.info.constant_byte_length = constant_byte_length;
    function.info.binding_count = binding_count;
    function.info.parameter_count = static_cast<uint16_t>(parameters.size());
    function.info.workgroup_size[0] = 1;
    function.info.workgroup_size[1] = 1;
    function.info.workgroup_size[2] = 1;
    function.parameters = std::move(parameters);
    function.parameters_available = parameters_available;
    functions_.push_back(std::move(function));
  }

  void OverrideFunctionCount(iree_host_size_t function_count) {
    has_function_count_override_ = true;
    function_count_override_ = function_count;
  }

  int function_info_call_count() const { return function_info_call_count_; }
  int function_parameters_call_count() const {
    return function_parameters_call_count_;
  }
  int destroy_call_count() const { return destroy_call_count_; }

 private:
  static FakeExecutable* Cast(iree_hal_executable_t* base_executable) {
    IREE_HAL_ASSERT_TYPE(base_executable, &kVtable);
    return reinterpret_cast<FakeExecutable*>(base_executable);
  }

  static void Destroy(iree_hal_executable_t* base_executable) {
    ++Cast(base_executable)->destroy_call_count_;
  }

  static iree_host_size_t FunctionCount(
      iree_hal_executable_t* base_executable) {
    FakeExecutable* executable = Cast(base_executable);
    return executable->has_function_count_override_
               ? executable->function_count_override_
               : executable->functions_.size();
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
    (void)base_executable;
    (void)name;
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
    (void)out_info;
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

  // Must remain first so the HAL resource may be cast to its implementation.
  iree_hal_executable_t base_;
  std::vector<FakeFunction> functions_;
  bool has_function_count_override_ = false;
  iree_host_size_t function_count_override_ = 0;
  int function_info_call_count_ = 0;
  int function_parameters_call_count_ = 0;
  int destroy_call_count_ = 0;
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
    uint16_t dense_offset, uint16_t native_offset,
    bool has_native_offset = true) {
  return iree_hal_executable_function_parameter_t{
      .type = type,
      .flags = static_cast<iree_hal_executable_function_parameter_flags_t>(
          has_native_offset
              ? IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET
              : IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NONE),
      .size = size,
      .offset = dense_offset,
      .native_abi_offset = native_offset,
      .name = iree_string_view_empty(),
  };
}

class ExecutableMetadataTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(hrx_status_to_iree(status));
    device_ = hrx_device_group_get_device(group_, 0);
    executable_.Initialize(
        iree_hal_device_queue_family(device_->hal_device, 0));
  }

  void TearDown() override { hrx_device_group_release(group_); }

  hrx_executable_t Snapshot() {
    hrx_executable_t result = nullptr;
    IREE_EXPECT_OK(
        hrx_executable_create_from_hal(device_, executable_.base(), &result));
    return result;
  }

  FakeExecutable executable_;
  hrx_device_group_t group_ = nullptr;
  hrx_device_t device_ = nullptr;
};

TEST_F(ExecutableMetadataTest, SelectsBorrowedExecutableTarget) {
  hrx_queue_t dispatch_queue = nullptr;
  for (uint32_t family_ordinal = 0;
       family_ordinal < hrx_device_queue_family_count(device_);
       ++family_ordinal) {
    hrx_queue_family_info_t family_info = {};
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_device_query_queue_family(device_, family_ordinal, &family_info)));
    if (family_info.provisioned_queue_count != 0 &&
        (family_info.roles & HRX_QUEUE_ROLE_DISPATCH) != 0) {
      dispatch_queue = hrx_device_get_queue(device_, family_ordinal, 0);
      break;
    }
  }
  ASSERT_NE(nullptr, dispatch_queue);

  hrx_executable_target_info_t target_info = {};
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_queue_select_executable_target(
      dispatch_queue, {.data = "cpu", .size = sizeof("cpu") - 1},
      HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT, &target_info)));
  EXPECT_NE(nullptr, target_info.target);
  EXPECT_NE(nullptr, target_info.target_key.data);
  EXPECT_NE(0u, target_info.target_key.size);

  const uint8_t invalid_executable_data = 0;
  const hrx_executable_load_options_t load_options = {
      .flags = HRX_EXECUTABLE_LOAD_FLAG_NONE,
  };
  hrx_executable_t executable = nullptr;
  iree_status_t status = hrx_status_to_iree(hrx_executable_load_data(
      dispatch_queue, /*target=*/nullptr,
      {.data = &invalid_executable_data, .data_length = 1}, &load_options,
      &executable));
  EXPECT_EQ(IREE_STATUS_INVALID_ARGUMENT, iree_status_code(status));
  iree_status_ignore(status);
  EXPECT_EQ(nullptr, executable);
}

TEST_F(ExecutableMetadataTest, SnapshotsSourceAndNativeLayoutsExactlyOnce) {
  executable_.AddFunction("empty", /*constant_byte_length=*/0,
                          /*binding_count=*/0, {});
  executable_.AddFunction(
      "native_12", /*constant_byte_length=*/4, /*binding_count=*/1,
      {
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING,
                        /*size=*/8, /*dense_offset=*/0, /*native_offset=*/0),
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/4, /*dense_offset=*/0, /*native_offset=*/8),
      });
  executable_.AddFunction(
      "native_16", /*constant_byte_length=*/4, /*binding_count=*/1,
      {
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/4, /*dense_offset=*/0, /*native_offset=*/0),
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING,
                        /*size=*/8, /*dense_offset=*/0, /*native_offset=*/8),
      });
  executable_.AddFunction(
      "native_9", /*constant_byte_length=*/9, /*binding_count=*/0,
      {
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/8, /*dense_offset=*/0, /*native_offset=*/0),
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/1, /*dense_offset=*/8, /*native_offset=*/8),
      });
  executable_.AddFunction(
      "partial", /*constant_byte_length=*/5, /*binding_count=*/0,
      {
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/4, /*dense_offset=*/0, /*native_offset=*/0),
          MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                        /*size=*/1, /*dense_offset=*/4, /*native_offset=*/0,
                        /*has_native_offset=*/false),
      });
  executable_.AddFunction(
      "unavailable", /*constant_byte_length=*/4, /*binding_count=*/0,
      {MakeParameter(IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                     /*size=*/4, /*dense_offset=*/0, /*native_offset=*/0)},
      /*parameters_available=*/false);

  hrx_executable_t executable = Snapshot();
  ASSERT_NE(nullptr, executable);
  EXPECT_EQ(6, executable_.function_info_call_count());
  EXPECT_EQ(5, executable_.function_parameters_call_count());

  size_t export_count = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_executable_export_count(executable, &export_count)));
  EXPECT_EQ(6u, export_count);

  hrx_executable_export_info_t empty = {};
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_executable_export_info(executable, 0, &empty)));
  ASSERT_NE(nullptr, empty.parameter_layout);
  EXPECT_EQ(0u, empty.parameter_layout->parameter_count);
  EXPECT_EQ(0u, empty.parameter_layout->packed_byte_length);
  EXPECT_EQ(0u, empty.parameter_layout->minimum_native_byte_length);
  EXPECT_EQ(HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
            empty.parameter_layout->flags);

  hrx_executable_export_info_t native_12 = {};
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_executable_export_info(executable, 1, &native_12)));
  ASSERT_NE(nullptr, native_12.parameter_layout);
  ASSERT_EQ(2u, native_12.parameter_layout->parameter_count);
  EXPECT_EQ(12u, native_12.parameter_layout->packed_byte_length);
  EXPECT_EQ(12u, native_12.parameter_layout->minimum_native_byte_length);
  EXPECT_EQ(HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
            native_12.parameter_layout->parameters[0].type);
  EXPECT_EQ(8u, native_12.parameter_layout->parameters[0].size);
  EXPECT_EQ(0u, native_12.parameter_layout->parameters[0].dense_offset);
  EXPECT_EQ(0u, native_12.parameter_layout->parameters[0].native_offset);
  EXPECT_EQ(HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
            native_12.parameter_layout->parameters[1].type);
  EXPECT_EQ(4u, native_12.parameter_layout->parameters[1].size);
  EXPECT_EQ(0u, native_12.parameter_layout->parameters[1].dense_offset);
  EXPECT_EQ(8u, native_12.parameter_layout->parameters[1].native_offset);
  EXPECT_EQ(nullptr, native_12.parameter_layout->names);

  hrx_executable_export_info_t native_16 = {};
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_executable_export_info(executable, 2, &native_16)));
  ASSERT_NE(nullptr, native_16.parameter_layout);
  EXPECT_EQ(12u, native_16.parameter_layout->packed_byte_length);
  EXPECT_EQ(16u, native_16.parameter_layout->minimum_native_byte_length);
  EXPECT_EQ(8u, native_16.parameter_layout->parameters[1].native_offset);
  EXPECT_EQ(8u, native_16.parameter_layout->parameters[1].size);

  hrx_executable_export_info_t native_9 = {};
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_executable_export_info(executable, 3, &native_9)));
  ASSERT_NE(nullptr, native_9.parameter_layout);
  EXPECT_EQ(9u, native_9.parameter_layout->packed_byte_length);
  EXPECT_EQ(9u, native_9.parameter_layout->minimum_native_byte_length);

  hrx_executable_export_info_t partial = {};
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_executable_export_info(executable, 4, &partial)));
  ASSERT_NE(nullptr, partial.parameter_layout);
  EXPECT_EQ(5u, partial.parameter_layout->packed_byte_length);
  EXPECT_EQ(4u, partial.parameter_layout->minimum_native_byte_length);
  EXPECT_EQ(HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NONE,
            partial.parameter_layout->flags);
  EXPECT_EQ(HRX_EXECUTABLE_PARAMETER_FLAG_NONE,
            partial.parameter_layout->parameters[1].flags);

  hrx_executable_export_info_t unavailable = {};
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_executable_export_info(executable, 5, &unavailable)));
  EXPECT_EQ(1u, unavailable.parameter_count);
  EXPECT_EQ(nullptr, unavailable.parameter_layout);

  hrx_executable_export_info_t repeated = {};
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_executable_export_info(executable, 1, &repeated)));
  EXPECT_EQ(native_12.parameter_layout, repeated.parameter_layout);
  EXPECT_EQ(6, executable_.function_info_call_count());
  EXPECT_EQ(5, executable_.function_parameters_call_count());

  iree_status_t status =
      hrx_status_to_iree(hrx_executable_export_info(executable, 6, &repeated));
  EXPECT_EQ(IREE_STATUS_OUT_OF_RANGE, iree_status_code(status));
  iree_status_ignore(status);

  hrx_executable_release(executable);
  EXPECT_EQ(1, executable_.destroy_call_count());
}

TEST_F(ExecutableMetadataTest, RejectsUnrepresentableFunctionCount) {
  if (sizeof(iree_host_size_t) <= sizeof(uint32_t)) {
    GTEST_SKIP() << "host-size function counts cannot exceed uint32_t";
  }
  executable_.OverrideFunctionCount(static_cast<iree_host_size_t>(UINT32_MAX) +
                                    1);

  hrx_executable_t executable = nullptr;
  iree_status_t status =
      hrx_executable_create_from_hal(device_, executable_.base(), &executable);
  EXPECT_EQ(IREE_STATUS_OUT_OF_RANGE, iree_status_code(status));
  iree_status_ignore(status);
  EXPECT_EQ(nullptr, executable);
  EXPECT_EQ(0, executable_.function_info_call_count());
  EXPECT_EQ(1, executable_.destroy_call_count());
}

}  // namespace
