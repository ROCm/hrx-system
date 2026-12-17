// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/value_io.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/fpu_state.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/memory/heap_pool.h"
#include "iree/io/file_contents.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"

namespace iree {
namespace {

using ::iree::testing::status::StatusIs;
using ::testing::ElementsAreArray;

class ValueIOTest : public ::testing::Test {
 protected:
  void SetUp() override {
    host_allocator_ = iree_allocator_system();
    IREE_ASSERT_OK(
        iree_tooling_value_io_context_allocate(host_allocator_, &context_));
    const iree_hal_pool_host_access_t host_access = {
        .access = IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
        .modes = IREE_HAL_MAPPING_MODE_SCOPED,
    };
    IREE_ASSERT_OK(iree_hal_heap_pool_create(host_access, host_allocator_,
                                             host_allocator_, &pool_));
  }

  void TearDown() override {
    for (const auto& path : temp_paths_) {
      path.Remove();
    }
    iree_hal_pool_release(pool_);
    iree_tooling_value_io_context_free(context_);
  }

  std::string CreateTempFileWithContents(iree_const_byte_span_t contents) {
    iree::testing::TempFilePath path("iree_value_io_test");
    IREE_EXPECT_OK(iree_io_file_contents_write(path.path_view(), contents,
                                               host_allocator_));
    std::string result = path.path();
    temp_paths_.push_back(std::move(path));
    return result;
  }

  template <typename T>
  void AssertBufferContents(iree_hal_buffer_t* buffer,
                            std::vector<T> expected_contents) {
    ASSERT_EQ(iree_hal_buffer_byte_length(buffer),
              expected_contents.size() * sizeof(T));
    std::vector<T> actual_contents(expected_contents.size());
    IREE_ASSERT_OK(iree_hal_buffer_map_read(
        buffer, 0, actual_contents.data(), actual_contents.size() * sizeof(T)));
    EXPECT_THAT(actual_contents, ElementsAreArray(expected_contents));
  }

  template <typename T>
  void AssertBufferViewContents(iree_hal_buffer_view_t* buffer_view,
                                std::vector<iree_hal_dim_t> expected_shape,
                                iree_hal_element_type_t expected_element_type,
                                std::vector<T> expected_contents) {
    ASSERT_EQ(iree_hal_buffer_view_shape_rank(buffer_view),
              expected_shape.size());
    for (iree_host_size_t i = 0; i < expected_shape.size(); ++i) {
      EXPECT_EQ(iree_hal_buffer_view_shape_dim(buffer_view, i),
                expected_shape[i]);
    }
    EXPECT_EQ(iree_hal_buffer_view_element_type(buffer_view),
              expected_element_type);
    AssertBufferContents(iree_hal_buffer_view_buffer(buffer_view),
                         expected_contents);
  }

  iree_allocator_t host_allocator_;
  iree_tooling_value_io_context_t* context_ = nullptr;
  iree_hal_pool_t* pool_ = nullptr;
  std::vector<iree::testing::TempFilePath> temp_paths_;
};

TEST_F(ValueIOTest, ParsesScalarSpecs) {
  iree_tooling_value_t value = {};

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("i32=-42"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_I32);
  EXPECT_EQ(value.storage.i32, -42);

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("u32=0x2A"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_U32);
  EXPECT_EQ(value.storage.u32, 42u);

  IREE_ASSERT_OK(
      iree_tooling_value_spec_parse(IREE_SV("i64=-1234567890123"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_I64);
  EXPECT_EQ(value.storage.i64, -1234567890123ll);

  IREE_ASSERT_OK(
      iree_tooling_value_spec_parse(IREE_SV("u64=0x1122334455667788"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_U64);
  EXPECT_EQ(value.storage.u64, 0x1122334455667788ull);

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("f32=3.5"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_F32);
  EXPECT_EQ(value.storage.f32, 3.5f);

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("f64=-6.25"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_F64);
  EXPECT_EQ(value.storage.f64, -6.25);

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("0xDEADBEEF"), &value));
  EXPECT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_RAW_U32);
  EXPECT_EQ(value.storage.u32, 0xDEADBEEFu);
}

TEST_F(ValueIOTest, RejectsAmbiguousOrMalformedScalarSpecs) {
  iree_tooling_value_t value = {};
  EXPECT_THAT(Status(iree_tooling_value_spec_parse(IREE_SV("42"), &value)),
              StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(
      Status(iree_tooling_value_spec_parse(IREE_SV("u32=12wat"), &value)),
      StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(Status(iree_tooling_value_spec_parse(IREE_SV("u32=-1"), &value)),
              StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(
      Status(iree_tooling_value_spec_parse(IREE_SV("0x100000000"), &value)),
      StatusIs(StatusCode::kInvalidArgument));
  EXPECT_THAT(Status(iree_tooling_value_spec_parse(IREE_SV("i8=1"), &value)),
              StatusIs(StatusCode::kInvalidArgument));
}

TEST_F(ValueIOTest, WholeIntegerLiterals) {
  iree_tooling_value_t value = {};
  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("i32=010"), &value));
  EXPECT_EQ(value.storage.i32, 10);
  IREE_ASSERT_OK(iree_tooling_value_spec_parse(
      IREE_SV("i64=-0x8000000000000000"), &value));
  EXPECT_EQ(value.storage.i64, INT64_MIN);
  std::string padded = "u64=" + std::string(1024, '0') + "18446744073709551615";
  IREE_ASSERT_OK(iree_tooling_value_spec_parse(
      iree_make_cstring_view(padded.c_str()), &value));
  EXPECT_EQ(value.storage.u64, UINT64_MAX);
  static const iree_string_view_t invalid[] = {
      IREE_SVL("u32=+1"),
      IREE_SVL("u64= -1"),
      IREE_SVL("i32=4294967297"),
      IREE_SVL("0x1\0junk"),
      IREE_SVL("i64=9223372036854775808"),
      IREE_SVL("u64=18446744073709551616"),
      IREE_SVL("i32=123\0abc"),
      IREE_SVL("u64=0xAB\0C"),
      IREE_SVL("u32=")};
  for (auto spec : invalid) {
    EXPECT_THAT(Status(iree_tooling_value_spec_parse(spec, &value)),
                StatusIs(StatusCode::kInvalidArgument));
  }
}

TEST_F(ValueIOTest, WritesAbiWords) {
  iree_tooling_value_t value = {};
  uint32_t words[2] = {};
  iree_host_size_t word_count = 0;

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("0xDEADBEEF"), &value));
  IREE_ASSERT_OK(iree_tooling_value_write_abi_words(
      &value, IREE_ARRAYSIZE(words), words, &word_count));
  EXPECT_EQ(word_count, 1u);
  EXPECT_EQ(words[0], 0xDEADBEEFu);

  IREE_ASSERT_OK(
      iree_tooling_value_spec_parse(IREE_SV("u64=0x1122334455667788"), &value));
  IREE_ASSERT_OK(iree_tooling_value_write_abi_words(
      &value, IREE_ARRAYSIZE(words), words, &word_count));
  EXPECT_EQ(word_count, 2u);
  uint64_t round_trip_u64 = 0;
  memcpy(&round_trip_u64, words, sizeof(round_trip_u64));
  EXPECT_EQ(round_trip_u64, 0x1122334455667788ull);

  IREE_ASSERT_OK(iree_tooling_value_spec_parse(IREE_SV("f32=3.5"), &value));
  IREE_ASSERT_OK(iree_tooling_value_write_abi_words(
      &value, IREE_ARRAYSIZE(words), words, &word_count));
  EXPECT_EQ(word_count, 1u);
  float round_trip_f32 = 0.0f;
  memcpy(&round_trip_f32, words, sizeof(round_trip_f32));
  EXPECT_EQ(round_trip_f32, 3.5f);
}

// Exercise ordinary flags and typed kernel inputs through their public parsers.
IREE_FLAG(bool, scalar_bool, false, "Boolean flag.");
IREE_FLAG(string, scalar_text, "", "String flag.");
IREE_FLAG(int32_t, scalar_i32, 0, "Signed 32-bit integer.");
IREE_FLAG(int64_t, scalar_i64, 0, "Signed 64-bit integer.");
IREE_FLAG(float, scalar_f32, 0.0f, "Binary32 scalar.");
IREE_FLAG(double, scalar_f64, 0.0, "Binary64 scalar.");

static Status ParseFlag(std::string argument) {
  char program[] = "value_io_test";
  char* args[] = {program, argument.data(), nullptr};
  char** argv = args;
  int argc = 2;
  return Status(iree_flags_parse(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv));
}

TEST_F(ValueIOTest, IntegerFlagsRequireCompleteDecimalValues) {
  IREE_ASSERT_OK(ParseFlag("--scalar_i32=+009"));
  EXPECT_EQ(FLAG_scalar_i32, 9);
  IREE_ASSERT_OK(ParseFlag("--scalar_i32=-2147483648"));
  IREE_ASSERT_OK(ParseFlag("--scalar_i64=9223372036854775807"));
  for (const char* spec :
       {"i32", "i32=", "i32=2147483648", "i32=-2147483649", "i32=1.5",
        "i32=0x10", "i64", "i64=144GiB", "i64=1 2", "i64=9223372036854775808",
        "i64=-9223372036854775809"}) {
    EXPECT_THAT(ParseFlag(std::string("--scalar_") + spec),
                StatusIs(StatusCode::kInvalidArgument))
        << spec;
    EXPECT_EQ(FLAG_scalar_i32, INT32_MIN);
    EXPECT_EQ(FLAG_scalar_i64, INT64_MAX);
  }
}

TEST_F(ValueIOTest, BooleanFlagsRejectMisspelledValues) {
  for (const char* spec :
       {"--scalar_bool", "--scalar_bool=true", "--scalar_bool=1"}) {
    IREE_ASSERT_OK(ParseFlag(spec));
    EXPECT_TRUE(FLAG_scalar_bool);
    EXPECT_THAT(ParseFlag("--scalar_bool=truu"),
                StatusIs(StatusCode::kInvalidArgument));
    EXPECT_TRUE(FLAG_scalar_bool);
  }
  for (const char* spec : {"--scalar_bool=false", "--scalar_bool=0"}) {
    IREE_ASSERT_OK(ParseFlag(spec));
    EXPECT_FALSE(FLAG_scalar_bool);
    EXPECT_THAT(ParseFlag("--scalar_bool=2"),
                StatusIs(StatusCode::kInvalidArgument));
    EXPECT_FALSE(FLAG_scalar_bool);
  }
}

TEST_F(ValueIOTest, FlagFileRejectsEmbeddedNul) {
  IREE_ASSERT_OK(ParseFlag("--scalar_i64=7"));
  const char file[] = "--scalar_i64=123\0suffix\n";
  std::string path = CreateTempFileWithContents(
      iree_make_const_byte_span(file, sizeof(file) - 1));
  EXPECT_THAT(ParseFlag("--flagfile=" + path),
              StatusIs(StatusCode::kInvalidArgument));
  EXPECT_EQ(FLAG_scalar_i64, 7);
}

TEST_F(ValueIOTest, EmptyStringFlagsEndAtTheLineBoundary) {
  for (const char* text :
       {"--scalar_text\n--scalar_i32=1", "--scalar_text=\n--scalar_i32=1",
        "--scalar_text=\"\"\n--scalar_i32=1"}) {
    const std::string path = CreateTempFileWithContents(
        iree_make_const_byte_span(text, strlen(text)));
    IREE_ASSERT_OK(ParseFlag("--flagfile=" + path));
    EXPECT_STREQ(FLAG_scalar_text, "");
    EXPECT_EQ(FLAG_scalar_i32, 1);
  }
}

template <typename T>
static T LoadBits(const void* storage) {
  T bits;
  std::memcpy(&bits, storage, sizeof(bits));
  return bits;
}

static void ExpectScalarBits(const std::string& spec, uint64_t expected) {
  SCOPED_TRACE(spec);
  IREE_ASSERT_OK(ParseFlag("--scalar_" + spec));
  iree_tooling_value_t value;
  IREE_ASSERT_OK(iree_tooling_value_spec_parse(
      iree_make_string_view(spec.data(), spec.size()), &value));
  uint32_t words[2];
  iree_host_size_t word_count;
  IREE_ASSERT_OK(iree_tooling_value_write_abi_words(
      &value, IREE_ARRAYSIZE(words), words, &word_count));
  if (value.kind == IREE_TOOLING_VALUE_KIND_F32) {
    ASSERT_EQ(word_count, 1u);
    EXPECT_EQ(words[0], expected);
    EXPECT_EQ(LoadBits<uint32_t>(&FLAG_scalar_f32), expected);
  } else {
    ASSERT_EQ(value.kind, IREE_TOOLING_VALUE_KIND_F64);
    ASSERT_EQ(word_count, 2u);
    EXPECT_EQ(LoadBits<uint64_t>(words), expected);
    EXPECT_EQ(LoadBits<uint64_t>(&FLAG_scalar_f64), expected);
  }
}

TEST(ToolingFloatTest, FlagsAndKernelArgumentsAgreeBitForBit) {
  // Rounding through double would make this an exact binary32 tie.
  ExpectScalarBits("f32=1.0000000596046448", 0x3F800001);
  ExpectScalarBits("f32=.7", 0x3F333333);
  ExpectScalarBits("f64=+7e-1", UINT64_C(0x3FE6666666666666));
  ExpectScalarBits("f32=1.4e-45", 1);
  ExpectScalarBits("f64=-5e-324", UINT64_C(0x8000000000000001));
  ExpectScalarBits("f32=-0e9999", 0x80000000);
  ExpectScalarBits("f64=-0x0p-9999", UINT64_C(0x8000000000000000));
  ExpectScalarBits("f32=0X1P0", 0x3F800000);
  ExpectScalarBits("f64=-0x1.8p0", UINT64_C(0xBFF8000000000000));
  ExpectScalarBits("f32=0x1.000001p-150", 1);
  ExpectScalarBits("f64=0x1.0000000000001p-1075", 1);
  ExpectScalarBits("f32=-infinity", 0xFF800000);
  ExpectScalarBits("f64=+inf", UINT64_C(0x7FF0000000000000));
  ExpectScalarBits("f32=NaN(42)", 0x7FC0002A);
  ExpectScalarBits("f64=-nan(0x7b)", UINT64_C(0xFFF800000000007B));

  const std::string zeros(1024, '0');
  ExpectScalarBits("f32=1.000000059604644775390625" + zeros + "1", 0x3F800001);
  ExpectScalarBits("f64=7" + zeros + "e-1025", UINT64_C(0x3FE6666666666666));
}

TEST(ToolingFloatTest, RejectsMalformedAndOutOfRangeInput) {
  FLAG_scalar_f32 = 2.0f;
  FLAG_scalar_f64 = 3.0;
  iree_tooling_value_t value;
  for (const char* spec :
       {"f32=", "f64=oops", "f32=0,7", "f64=0,7", "f32=1x", "f64=1e", "f32=0x",
        "f64=0x1p", "f32=1e39", "f64=-1e309", "f32=1e-46", "f64=-1e-324",
        "f32=0x1p-150", "f64=-0x1p-1075", "f32=0x1.ffffffp127", "f64=-0x1p1024",
        "f32=0x3f800000", "f64=-0x1.8"}) {
    SCOPED_TRACE(spec);
    EXPECT_THAT(Status(iree_tooling_value_spec_parse(IREE_SV(spec), &value)),
                StatusIs(StatusCode::kInvalidArgument));
    EXPECT_THAT(ParseFlag(std::string("--scalar_") + spec),
                StatusIs(StatusCode::kInvalidArgument));
    EXPECT_EQ(FLAG_scalar_f32, 2.0f);
    EXPECT_EQ(FLAG_scalar_f64, 3.0);
  }
  EXPECT_THAT(
      Status(iree_tooling_value_spec_parse(IREE_SVL("f64=1\0x"), &value)),
      StatusIs(StatusCode::kInvalidArgument));
}

TEST_F(ValueIOTest, FloatingPointFlagsRoundTripThroughFlagFile) {
  temp_paths_.emplace_back("iree_float_flags");
  const std::string& path = temp_paths_.back().path();
  const char* const literals[][2] = {
      {"0x1.000002p0", "0x1.0000000000001p0"},      {"0x1p-149", "0x1p-1074"},
      {"0x1.fffffep127", "0x1.fffffffffffffp1023"}, {"-0", "-inf"},
      {"-nan(0x123456)", "nan(0x123456789abcd)"},
  };
  for (const auto& pair : literals) {
    SCOPED_TRACE(pair[0]);
    IREE_ASSERT_OK(ParseFlag(std::string("--scalar_f32=") + pair[0]));
    IREE_ASSERT_OK(ParseFlag(std::string("--scalar_f64=") + pair[1]));
    const uint32_t expected32 = LoadBits<uint32_t>(&FLAG_scalar_f32);
    const uint64_t expected64 = LoadBits<uint64_t>(&FLAG_scalar_f64);
    FILE* file = fopen(path.c_str(), "w");
    ASSERT_NE(file, nullptr);
    // Even the widening of a float for printing must preserve subnormals.
    const iree_fpu_state_t saved =
        iree_fpu_state_push(IREE_FPU_STATE_FLAG_FLUSH_DENORMALS_TO_ZERO);
    iree_flags_dump(IREE_FLAG_DUMP_MODE_DEFAULT, file);
    iree_fpu_state_pop(saved);
    ASSERT_EQ(fclose(file), 0);

    FLAG_scalar_f32 = 0;
    FLAG_scalar_f64 = 0;
    IREE_ASSERT_OK(ParseFlag("--flagfile=" + path));
    EXPECT_EQ(LoadBits<uint32_t>(&FLAG_scalar_f32), expected32);
    EXPECT_EQ(LoadBits<uint64_t>(&FLAG_scalar_f64), expected64);
  }
}

TEST_F(ValueIOTest, ParsesInlineBufferView) {
  iree_hal_buffer_view_t* buffer_view = nullptr;
  IREE_ASSERT_OK(iree_tooling_buffer_view_spec_parse(
      context_, IREE_SV("2x2xi32=[42 43][44 45]"), pool_,
      /*min_alignment=*/0, &buffer_view));
  AssertBufferViewContents<int32_t>(
      buffer_view, {2, 2}, IREE_HAL_ELEMENT_TYPE_INT_32, {42, 43, 44, 45});
  iree_hal_buffer_view_release(buffer_view);
}

TEST_F(ValueIOTest, ParsesStorageBuffer) {
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_tooling_storage_buffer_spec_parse(
      context_, IREE_SV("&2xi32=[7 8]"), pool_, /*min_alignment=*/0, &buffer));
  AssertBufferContents<int32_t>(buffer, {7, 8});
  iree_hal_buffer_release(buffer);
}

TEST_F(ValueIOTest, ParsesBinaryFileBufferViewsSequentially) {
  const int32_t file_contents[] = {1, 2, 3, 4};
  std::string path = CreateTempFileWithContents(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));
  std::string first_spec = "2xi32=@" + path;
  std::string next_spec = "2xi32=+" + path;

  iree_hal_buffer_view_t* first_view = nullptr;
  IREE_ASSERT_OK(iree_tooling_buffer_view_spec_parse(
      context_, iree_make_string_view(first_spec.data(), first_spec.size()),
      pool_, /*min_alignment=*/0, &first_view));
  AssertBufferViewContents<int32_t>(first_view, {2},
                                    IREE_HAL_ELEMENT_TYPE_INT_32, {1, 2});

  iree_hal_buffer_view_t* next_view = nullptr;
  IREE_ASSERT_OK(iree_tooling_buffer_view_spec_parse(
      context_, iree_make_string_view(next_spec.data(), next_spec.size()),
      pool_, /*min_alignment=*/0, &next_view));
  AssertBufferViewContents<int32_t>(next_view, {2},
                                    IREE_HAL_ELEMENT_TYPE_INT_32, {3, 4});

  iree_hal_buffer_view_t* reset_view = nullptr;
  IREE_ASSERT_OK(iree_tooling_buffer_view_spec_parse(
      context_, iree_make_string_view(first_spec.data(), first_spec.size()),
      pool_, /*min_alignment=*/0, &reset_view));
  AssertBufferViewContents<int32_t>(reset_view, {2},
                                    IREE_HAL_ELEMENT_TYPE_INT_32, {1, 2});

  iree_hal_buffer_view_release(reset_view);
  iree_hal_buffer_view_release(next_view);
  iree_hal_buffer_view_release(first_view);
}

TEST_F(ValueIOTest, ParsesBindingKinds) {
  iree_tooling_buffer_binding_t view_binding = {};
  IREE_ASSERT_OK(iree_tooling_buffer_binding_spec_parse(
      context_, IREE_SV("2xi32=[10 11]"), pool_, /*min_alignment=*/0,
      &view_binding));
  EXPECT_EQ(view_binding.kind, IREE_TOOLING_BUFFER_BINDING_KIND_BUFFER_VIEW);
  EXPECT_NE(view_binding.buffer, nullptr);
  EXPECT_NE(view_binding.buffer_view, nullptr);
  EXPECT_EQ(view_binding.byte_offset, 0u);
  EXPECT_EQ(view_binding.byte_length, 8u);
  AssertBufferViewContents<int32_t>(view_binding.buffer_view, {2},
                                    IREE_HAL_ELEMENT_TYPE_INT_32, {10, 11});
  iree_tooling_buffer_binding_deinitialize(&view_binding);

  iree_tooling_buffer_binding_t storage_binding = {};
  IREE_ASSERT_OK(iree_tooling_buffer_binding_spec_parse(
      context_, IREE_SV("&2xi32=[12 13]"), pool_, /*min_alignment=*/0,
      &storage_binding));
  EXPECT_EQ(storage_binding.kind,
            IREE_TOOLING_BUFFER_BINDING_KIND_STORAGE_BUFFER);
  EXPECT_NE(storage_binding.buffer, nullptr);
  EXPECT_EQ(storage_binding.buffer_view, nullptr);
  EXPECT_EQ(storage_binding.byte_offset, 0u);
  EXPECT_EQ(storage_binding.byte_length, 8u);
  AssertBufferContents<int32_t>(storage_binding.buffer, {12, 13});
  iree_tooling_buffer_binding_deinitialize(&storage_binding);
}

}  // namespace
}  // namespace iree
