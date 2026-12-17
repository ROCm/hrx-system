// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/numpy_io.h"

#include <string>
#include <vector>

#include "iree/hal/memory/heap_pool.h"
#include "iree/io/memory_stream.h"
#include "iree/io/vec_stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tooling/testdata/npy/npy_files.h"

namespace iree {
namespace {

using iree::testing::status::IsOk;
using iree::testing::status::StatusIs;
using ::testing::ElementsAreArray;

using StreamPtr =
    std::unique_ptr<iree_io_stream_t, void (*)(iree_io_stream_t*)>;

class NumpyIOTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const iree_hal_pool_host_access_t host_access = {
        .access = IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
        .modes = IREE_HAL_MAPPING_MODE_SCOPED,
    };
    IREE_ASSERT_OK(iree_hal_heap_pool_create(
        host_access, iree_allocator_system(), iree_allocator_system(), &pool_));
  }

  void TearDown() override { iree_hal_pool_release(pool_); }

  StreamPtr OpenInputFile(const char* name) {
    const struct iree_file_toc_t* file_toc = iree_numpy_npy_files_create();
    for (size_t i = 0; i < iree_numpy_npy_files_size(); ++i) {
      if (strcmp(file_toc[i].name, name) != 0) {
        continue;
      }
      iree_io_stream_t* stream = NULL;
      IREE_CHECK_OK(iree_io_memory_stream_wrap(
          IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_SEEKABLE,
          iree_make_byte_span((void*)file_toc[i].data, file_toc[i].size),
          iree_io_stream_release_callback_null(), iree_allocator_system(),
          &stream));
      return StreamPtr(stream, iree_io_stream_release);
    }
    return StreamPtr{nullptr, iree_io_stream_release};
  }

  StreamPtr OpenInputBytes(const std::vector<uint8_t>& contents) {
    iree_io_stream_t* stream = NULL;
    IREE_CHECK_OK(iree_io_memory_stream_wrap(
        IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_SEEKABLE,
        iree_make_byte_span((void*)contents.data(), contents.size()),
        iree_io_stream_release_callback_null(), iree_allocator_system(),
        &stream));
    return StreamPtr(stream, iree_io_stream_release);
  }

  StreamPtr OpenOutputFile(const char* name) {
    iree_io_stream_t* stream = NULL;
    IREE_CHECK_OK(iree_io_vec_stream_create(
        IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
            IREE_IO_STREAM_MODE_SEEKABLE,
        // /*block_size=*/32 * 1024,
        /*block_size=*/64, iree_allocator_system(), &stream));
    return StreamPtr(stream, iree_io_stream_release);
  }

  iree_hal_pool_t* pool_ = nullptr;
};

static std::vector<uint8_t> MakeNpyV1Bytes(std::string header_dict,
                                           std::vector<uint8_t> contents) {
  const size_t header_prefix_length = 10;
  size_t header_length = header_dict.size() + /*\n*/ 1;
  while ((header_prefix_length + header_length) % 64 != 0) {
    ++header_length;
  }

  std::vector<uint8_t> file;
  file.reserve(header_prefix_length + header_length + contents.size());
  file.insert(file.end(), {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0});
  file.push_back((uint8_t)(header_length & 0xFF));
  file.push_back((uint8_t)((header_length >> 8) & 0xFF));
  file.insert(file.end(), header_dict.begin(), header_dict.end());
  file.resize(header_prefix_length + header_length - /*\n*/ 1, ' ');
  file.push_back('\n');
  file.insert(file.end(), contents.begin(), contents.end());
  return file;
}

template <typename T>
static void AssertBufferViewContents(iree_hal_buffer_view_t* buffer_view,
                                     std::vector<iree_hal_dim_t> shape,
                                     iree_hal_element_type_t element_type,
                                     iree_hal_encoding_type_t encoding_type,
                                     std::vector<T> expected_contents) {
  ASSERT_EQ(iree_hal_buffer_view_shape_rank(buffer_view), shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    ASSERT_EQ(iree_hal_buffer_view_shape_dim(buffer_view, i), shape[i]);
  }
  ASSERT_EQ(iree_hal_buffer_view_element_type(buffer_view), element_type);
  ASSERT_EQ(iree_hal_buffer_view_encoding_type(buffer_view), encoding_type);

  iree_hal_buffer_t* buffer = iree_hal_buffer_view_buffer(buffer_view);
  ASSERT_EQ(iree_hal_buffer_view_byte_length(buffer_view),
            expected_contents.size() * sizeof(T));

  std::vector<T> actual_contents;
  actual_contents.resize(expected_contents.size());
  IREE_ASSERT_OK(iree_hal_buffer_map_read(buffer, 0, actual_contents.data(),
                                          actual_contents.size() * sizeof(T)));

  ASSERT_THAT(actual_contents, ElementsAreArray(expected_contents));
}

template <typename T>
static void LoadArrayAndAssertContents(iree_io_stream_t* stream,
                                       iree_hal_pool_t* pool,
                                       std::vector<iree_hal_dim_t> shape,
                                       iree_hal_element_type_t element_type,
                                       iree_hal_encoding_type_t encoding_type,
                                       std::vector<T> contents) {
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_ASSERT_OK(
      iree_numpy_npy_load_ndarray(stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT,
                                  pool, /*min_alignment=*/0, &buffer_view));
  AssertBufferViewContents<T>(buffer_view, shape, element_type, encoding_type,
                              contents);
  iree_hal_buffer_view_release(buffer_view);
}

// Tests that an empty file returns EOF.
TEST_F(NumpyIOTest, LoadEmptyFile) {
  auto stream = OpenInputFile("empty.npy");

  // Should start at EOF - the file is empty.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));

  // Try (and fail) to parse something from the empty file.
  iree_hal_buffer_view_t* buffer_view = NULL;
  EXPECT_THAT(Status(iree_numpy_npy_load_ndarray(
                  stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_,
                  /*min_alignment=*/0, &buffer_view)),
              StatusIs(StatusCode::kOutOfRange));

  // Should still be at EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading a single array from a file.
TEST_F(NumpyIOTest, LoadSingleArray) {
  auto stream = OpenInputFile("single.npy");

  // np.array([1.1, 2.2, 3.3], dtype=np.float32)
  LoadArrayAndAssertContents<float>(
      stream.get(), pool_, {3}, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1.1f, 2.2f, 3.3f});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

TEST_F(NumpyIOTest, LoadHeaderWithoutTrailingDictComma) {
  auto file = MakeNpyV1Bytes(
      "{'descr': '|i1', 'fortran_order': False, 'shape': (3,)}", {1, 2, 3});
  auto stream = OpenInputBytes(file);

  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {3}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 2, 3});

  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

TEST_F(NumpyIOTest, RejectMalformedHeaderWithoutDictSeparator) {
  auto file = MakeNpyV1Bytes(
      "{'descr': '|i1' 'fortran_order': False, 'shape': (3,)}", {1, 2, 3});
  auto stream = OpenInputBytes(file);

  iree_hal_buffer_view_t* buffer_view = NULL;
  EXPECT_THAT(Status(iree_numpy_npy_load_ndarray(
                  stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_,
                  /*min_alignment=*/0, &buffer_view)),
              StatusIs(StatusCode::kInvalidArgument));
}

TEST_F(NumpyIOTest, InvalidWidthsAndDimensionsLeavePayloadUnread) {
  const char* headers[] = {
      "{'descr': '|V33', 'fortran_order': False, 'shape': (1,)}",
      "{'descr': '|V32', 'fortran_order': False, 'shape': (1,)}",
      "{'descr': '|u0', 'fortran_order': False, 'shape': (1,)}",
      "{'descr': '|u4294967297', 'fortran_order': False, 'shape': (1,)}",
      "{'descr': '|u1x', 'fortran_order': False, 'shape': (1,)}",
      "{'descr': '|u0x1', 'fortran_order': False, 'shape': (1,)}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': (-1,)}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': (1.5,)}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': (1,,)}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': "
      "(18446744073709551616,)}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': '1,'}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': (1,}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': (1)}",
      "{'descr': '|u1', 'fortran_order': False, 'shape': (), 'shape': ()}",
      "{'descr': '|u1', 'fortran_order': 'False', 'shape': ()}",
      "{'fortran_order': False, 'shape': (), 'descr': '|u1}",
      "{'fortran_order': False, 'shape': (), 'descr': ''}",
      "{'descr': '|u1', 'shape': ()}",
      "{'fortran_order': False, 'shape': ()}",
      "{'descr': '|u1', 'fortran_order': False}"};
  for (const char* header : headers) {
    SCOPED_TRACE(header);
    auto file = MakeNpyV1Bytes(header, {7});
    auto stream = OpenInputBytes(file);
    iree_hal_buffer_view_t* view = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_numpy_npy_load_ndarray(
            stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_, 0, &view));
    EXPECT_EQ(view, nullptr);
    iree_hal_buffer_view_release(view);
    EXPECT_EQ(iree_io_stream_offset(stream.get()), file.size() - 1);
  }
}

TEST_F(NumpyIOTest, LargestByteWidthAndPaddedTuple) {
  auto file = MakeNpyV1Bytes(
      R"({"shape": ( 1, 1, ), "fortran_order": False, "descr": "|V31"})",
      std::vector<uint8_t>(31, 7));
  auto stream = OpenInputBytes(file);
  iree_hal_buffer_view_t* view = nullptr;
  IREE_ASSERT_OK(iree_numpy_npy_load_ndarray(
      stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_, 0, &view));
  EXPECT_EQ(iree_hal_buffer_view_shape_rank(view), 2u);
  EXPECT_EQ(iree_hal_buffer_view_element_size(view), 31u);
  EXPECT_EQ(iree_hal_buffer_view_byte_length(view), 31u);
  EXPECT_TRUE(iree_io_stream_is_eos(stream.get()));
  iree_hal_buffer_view_release(view);
}

TEST_F(NumpyIOTest, TruncatedLengthFieldsAndPayload) {
  // Short prefix, short length, and a v2 length exceeding the file.
  std::vector<uint8_t> v2 = {0x93, 'N', 'U',  'M',  'P',  'Y',
                             2,    0,   0xFF, 0xFF, 0xFF, 0xFF};
  for (size_t length : {1u, 9u, 12u}) {
    std::vector<uint8_t> file(v2.begin(), v2.begin() + length);
    auto stream = OpenInputBytes(file);
    iree_hal_buffer_view_t* view = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_DATA_LOSS,
        iree_numpy_npy_load_ndarray(
            stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_, 0, &view));
    EXPECT_EQ(view, nullptr);
  }
  // The missing payload must be detected before requesting pool storage.
  auto file = MakeNpyV1Bytes(
      "{'descr': '|u1', 'fortran_order': False, 'shape': (268435456,)}", {7});
  auto stream = OpenInputBytes(file);
  iree_hal_buffer_view_t* view = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_numpy_npy_load_ndarray(
          stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_, 0, &view));
  EXPECT_EQ(view, nullptr);
  EXPECT_EQ(iree_io_stream_offset(stream.get()), file.size() - 1);
}

TEST_F(NumpyIOTest, PackedElementsCannotBeSavedAsBytes) {
  auto stream = OpenOutputFile("packed.npy");
  const iree_hal_dim_t shape[] = {2};
  iree_hal_buffer_view_t* view = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_view_create_uninitialized(
      pool_, 0, IREE_ARRAYSIZE(shape), shape, IREE_HAL_ELEMENT_TYPE_UINT_4,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, &view));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_numpy_npy_save_ndarray(
                            stream.get(), IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT,
                            view, iree_hal_pool_host_allocator(pool_)));
  EXPECT_EQ(iree_io_stream_length(stream.get()), 0);
  iree_hal_buffer_view_release(view);
}

TEST_F(NumpyIOTest, HeaderVersionIncludesPaddingAndNewline) {
  // These dictionaries occupy 65525 and 65528 bytes. Both fit in a
  // uint16_t, but only the first still fits when padded.
  for (size_t rank : {21824u, 21825u}) {
    auto stream = OpenOutputFile("large_header.npy");
    std::vector<iree_hal_dim_t> shape(rank, 0);
    iree_hal_buffer_view_t* view = nullptr;
    IREE_ASSERT_OK(iree_hal_buffer_view_create_uninitialized(
        pool_, 0, rank, shape.data(), IREE_HAL_ELEMENT_TYPE_UINT_8,
        IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, &view));
    auto status = iree_numpy_npy_save_ndarray(
        stream.get(), IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT, view,
        iree_hal_pool_host_allocator(pool_));
    iree_hal_buffer_view_release(view);
    IREE_ASSERT_OK(status);
    IREE_ASSERT_OK(
        iree_io_stream_seek(stream.get(), IREE_IO_STREAM_SEEK_SET, 6));
    uint8_t version[2];
    IREE_ASSERT_OK(iree_io_stream_read(stream.get(), 2, version, nullptr));
    EXPECT_EQ(version[0], rank == 21824 ? 1 : 2);
    uint32_t header_length = 0;
    IREE_ASSERT_OK(iree_io_stream_read(stream.get(), version[0] == 1 ? 2 : 4,
                                       &header_length, nullptr));
    EXPECT_EQ(iree_io_stream_offset(stream.get()) + header_length,
              iree_io_stream_length(stream.get()));
    // The encoded rank exceeds the reader's shape storage.
    IREE_ASSERT_OK(
        iree_io_stream_seek(stream.get(), IREE_IO_STREAM_SEEK_SET, 0));
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_numpy_npy_load_ndarray(
            stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool_, 0, &view));
    EXPECT_EQ(view, nullptr);
  }
}

// Tests loading multiple arrays from a concatenated file.
TEST_F(NumpyIOTest, LoadMultipleArrays) {
  auto stream = OpenInputFile("multiple.npy");

  // np.array([1.1, 2.2, 3.3], dtype=np.float32)
  LoadArrayAndAssertContents<float>(
      stream.get(), pool_, {3}, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1.1f, 2.2f, 3.3f});

  // np.array([[0, 1], [2, 3]], dtype=np.int32)
  LoadArrayAndAssertContents<int32_t>(
      stream.get(), pool_, {2, 2}, IREE_HAL_ELEMENT_TYPE_SINT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {0, 1, 2, 3});

  // np.array(42, dtype=np.int32)
  LoadArrayAndAssertContents<int32_t>(
      stream.get(), pool_, {}, IREE_HAL_ELEMENT_TYPE_SINT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {42});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading arrays with various shapes.
TEST_F(NumpyIOTest, ArrayShapes) {
  auto stream = OpenInputFile("array_shapes.npy");

  // np.array(1, dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1});

  // np.array([], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {0}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {});

  // np.array([1], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1});

  // np.array([[1], [2]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {2, 1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 2});

  // np.array([[0], [1], [2], [3], [4], [5], [6], [7]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {8, 1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {0, 1, 2, 3, 4, 5, 6, 7});

  // np.array([[1, 2], [3, 4]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {2, 2}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 2, 3, 4});

  // np.array([[[1], [2]], [[3], [4]]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {2, 2, 1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 2, 3, 4});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading arrays with various element types.
TEST_F(NumpyIOTest, ArrayTypes) {
  auto stream = OpenInputFile("array_types.npy");

  // np.array([True, False], dtype=np.bool_)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_BOOL_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 0});

  // np.array([-1, 1], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {-1, 1});

  // np.array([-20000, 20000], dtype=np.int16)
  LoadArrayAndAssertContents<int16_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_SINT_16,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {-20000, 20000});

  // np.array([-2000000, 2000000], dtype=np.int32)
  LoadArrayAndAssertContents<int32_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_SINT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {-2000000, 2000000});

  // np.array([-20000000000, 20000000000], dtype=np.int64)
  LoadArrayAndAssertContents<int64_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_SINT_64,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {-20000000000, 20000000000});

  // np.array([1, 255], dtype=np.uint8)
  LoadArrayAndAssertContents<uint8_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_UINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 255});

  // np.array([1, 65535], dtype=np.uint16)
  LoadArrayAndAssertContents<uint16_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_UINT_16,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 65535});

  // np.array([1, 4294967295], dtype=np.uint32)
  LoadArrayAndAssertContents<uint32_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_UINT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 4294967295u});

  // np.array([1, 18446744073709551615], dtype=np.uint64)
  LoadArrayAndAssertContents<uint64_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_UINT_64,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1, 18446744073709551615ull});

  // np.array([-1.1, 1.1], dtype=np.float16)
  LoadArrayAndAssertContents<uint16_t>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_FLOAT_16,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {0xBC66, 0x3C66});

  // np.array([-1.1, 1.1], dtype=np.float32)
  LoadArrayAndAssertContents<float>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {-1.1f, 1.1f});

  // np.array([-1.1, 1.1], dtype=np.float64)
  LoadArrayAndAssertContents<double>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_FLOAT_64,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {-1.1, 1.1});

  // np.array([1 + 5j, 2 + 6j], dtype=np.complex64)
  LoadArrayAndAssertContents<float>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_COMPLEX_FLOAT_64,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1.0f, 5.0f, 2.0f, 6.0f});

  // np.array([-1.1, 1.1], dtype=np.float64)
  LoadArrayAndAssertContents<double>(
      stream.get(), pool_, {2}, IREE_HAL_ELEMENT_TYPE_COMPLEX_FLOAT_128,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1.0, 5.0, 2.0, 6.0});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

static void RoundTripArrays(iree_io_stream_t* source_stream,
                            iree_io_stream_t* target_stream,
                            iree_hal_pool_t* pool) {
  while (!iree_io_stream_is_eos(source_stream)) {
    iree_hal_buffer_view_t* buffer_view = NULL;
    IREE_ASSERT_OK(iree_numpy_npy_load_ndarray(
        source_stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, pool,
        /*min_alignment=*/0, &buffer_view));
    IREE_ASSERT_OK(iree_numpy_npy_save_ndarray(
        target_stream, IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT, buffer_view,
        iree_hal_pool_host_allocator(pool)));
    iree_hal_buffer_view_release(buffer_view);
  }
}

static void CompareStreams(iree_io_stream_t* source_stream,
                           iree_io_stream_t* target_stream) {
  iree_io_stream_pos_t source_size = iree_io_stream_length(source_stream);
  iree_io_stream_pos_t target_size = iree_io_stream_length(target_stream);
  ASSERT_EQ(source_size, target_size) << "streams should have the same length";

  IREE_ASSERT_OK(
      iree_io_stream_seek(source_stream, IREE_IO_STREAM_SEEK_SET, 0));
  IREE_ASSERT_OK(
      iree_io_stream_seek(target_stream, IREE_IO_STREAM_SEEK_SET, 0));

  std::vector<uint8_t> source_data;
  source_data.resize(source_size);
  std::vector<uint8_t> target_data;
  target_data.resize(target_size);
  IREE_ASSERT_OK(iree_io_stream_read(source_stream, source_data.size(),
                                     source_data.data(), NULL));
  IREE_ASSERT_OK(iree_io_stream_read(target_stream, target_data.size(),
                                     target_data.data(), NULL));
  ASSERT_THAT(target_data, ElementsAreArray(source_data));

  ASSERT_EQ(iree_io_stream_is_eos(source_stream),
            iree_io_stream_is_eos(target_stream))
      << "streams should have the same length";
}

// Tests round-tripping a single array.
TEST_F(NumpyIOTest, RoundTripSingleArray) {
  auto source_stream = OpenInputFile("single.npy");
  auto target_stream = OpenOutputFile("single_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), pool_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Tests round-tripping multiple array.
TEST_F(NumpyIOTest, RoundTripMultipleArrays) {
  auto source_stream = OpenInputFile("multiple.npy");
  auto target_stream = OpenOutputFile("multiple_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), pool_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Tests round-tripping arrays with various shapes.
TEST_F(NumpyIOTest, RoundTripArrayShapes) {
  auto source_stream = OpenInputFile("array_shapes.npy");
  auto target_stream = OpenOutputFile("array_shapes_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), pool_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Tests round-tripping arrays with various types.
TEST_F(NumpyIOTest, RoundTripArrayTypes) {
  auto source_stream = OpenInputFile("array_types.npy");
  auto target_stream = OpenOutputFile("array_types_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), pool_);
  CompareStreams(source_stream.get(), target_stream.get());
}

}  // namespace
}  // namespace iree
