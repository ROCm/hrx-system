// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/io/formats/gguf/gguf_parser.h"

// GGUF stores relative tensor offsets but omits byte lengths. Derive each
// unpadded length from the tensor dimensions and serialized GGML block layout.
// https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h
// https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py

#define GGUF_MAGIC 0x46554747
#define GGUF_MIN_VERSION 2
#define GGUF_MAX_VERSION 3
#define GGUF_DEFAULT_ALIGNMENT 32
#define GGUF_ALIGNMENT_MULTIPLE 8u

enum ggml_type_e {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q4_1 = 3,
  GGML_TYPE_Q5_0 = 6,
  GGML_TYPE_Q5_1 = 7,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q8_1 = 9,
  GGML_TYPE_Q2_K = 10,
  GGML_TYPE_Q3_K = 11,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q5_K = 13,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_Q8_K = 15,
  GGML_TYPE_IQ2_XXS = 16,
  GGML_TYPE_IQ2_XS = 17,
  GGML_TYPE_IQ3_XXS = 18,
  GGML_TYPE_IQ1_S = 19,
  GGML_TYPE_IQ4_NL = 20,
  GGML_TYPE_IQ3_S = 21,
  GGML_TYPE_IQ2_S = 22,
  GGML_TYPE_IQ4_XS = 23,
  GGML_TYPE_I8 = 24,
  GGML_TYPE_I16 = 25,
  GGML_TYPE_I32 = 26,
  GGML_TYPE_I64 = 27,
  GGML_TYPE_F64 = 28,
  GGML_TYPE_IQ1_M = 29,
  GGML_TYPE_BF16 = 30,
  // Types 31-33 were removed from the GGUF file format.
  GGML_TYPE_TQ1_0 = 34,
  GGML_TYPE_TQ2_0 = 35,
  // Types 36-38 were removed from the GGUF file format.
  GGML_TYPE_MXFP4 = 39,
  GGML_TYPE_NVFP4 = 40,
  GGML_TYPE_Q1_0 = 41,
  GGML_TYPE_Q2_0 = 42,
  GGML_TYPE_F8_E4M3 = 43,
  GGML_TYPE_PTQ1_0 = 143,
};
typedef uint32_t ggml_type_t;

// Encoded geometry for the current GGML file types. A block includes its scales
// and quantized payload. Q8_1 uses two F16 fields, K blocks have 256 values,
// and PTQ1_0 stores 26 packed bytes and an F16 scale per 128 values.
// Removed and unassigned IDs have zero block elements.
typedef struct {
  // Number of logical tensor elements represented by one encoded block.
  uint16_t block_elements;
  // Number of serialized bytes in one complete block, including metadata.
  uint16_t block_bytes;
} ggml_type_traits_t;
static const ggml_type_traits_t ggml_type_traits[] = {
    [GGML_TYPE_F32] = {1, 4},        [GGML_TYPE_F16] = {1, 2},
    [GGML_TYPE_Q4_0] = {32, 18},     [GGML_TYPE_Q4_1] = {32, 20},
    [GGML_TYPE_Q5_0] = {32, 22},     [GGML_TYPE_Q5_1] = {32, 24},
    [GGML_TYPE_Q8_0] = {32, 34},     [GGML_TYPE_Q8_1] = {32, 36},
    [GGML_TYPE_Q2_K] = {256, 84},    [GGML_TYPE_Q3_K] = {256, 110},
    [GGML_TYPE_Q4_K] = {256, 144},   [GGML_TYPE_Q5_K] = {256, 176},
    [GGML_TYPE_Q6_K] = {256, 210},   [GGML_TYPE_Q8_K] = {256, 292},
    [GGML_TYPE_IQ2_XXS] = {256, 66}, [GGML_TYPE_IQ2_XS] = {256, 74},
    [GGML_TYPE_IQ3_XXS] = {256, 98}, [GGML_TYPE_IQ1_S] = {256, 50},
    [GGML_TYPE_IQ4_NL] = {32, 18},   [GGML_TYPE_IQ3_S] = {256, 110},
    [GGML_TYPE_IQ2_S] = {256, 82},   [GGML_TYPE_IQ4_XS] = {256, 136},
    [GGML_TYPE_I8] = {1, 1},         [GGML_TYPE_I16] = {1, 2},
    [GGML_TYPE_I32] = {1, 4},        [GGML_TYPE_I64] = {1, 8},
    [GGML_TYPE_F64] = {1, 8},        [GGML_TYPE_IQ1_M] = {256, 56},
    [GGML_TYPE_BF16] = {1, 2},       [GGML_TYPE_TQ1_0] = {256, 54},
    [GGML_TYPE_TQ2_0] = {256, 66},   [GGML_TYPE_MXFP4] = {32, 17},
    [GGML_TYPE_NVFP4] = {64, 36},    [GGML_TYPE_Q1_0] = {128, 18},
    [GGML_TYPE_Q2_0] = {64, 18},     [GGML_TYPE_F8_E4M3] = {1, 1},
    [GGML_TYPE_PTQ1_0] = {128, 28},
};

enum gguf_metadata_value_type_e {
  GGUF_METADATA_VALUE_TYPE_UINT8 = 0,
  GGUF_METADATA_VALUE_TYPE_INT8 = 1,
  GGUF_METADATA_VALUE_TYPE_UINT16 = 2,
  GGUF_METADATA_VALUE_TYPE_INT16 = 3,
  GGUF_METADATA_VALUE_TYPE_UINT32 = 4,
  GGUF_METADATA_VALUE_TYPE_INT32 = 5,
  GGUF_METADATA_VALUE_TYPE_FLOAT32 = 6,
  GGUF_METADATA_VALUE_TYPE_BOOL = 7,
  GGUF_METADATA_VALUE_TYPE_STRING = 8,
  GGUF_METADATA_VALUE_TYPE_ARRAY = 9,
  GGUF_METADATA_VALUE_TYPE_UINT64 = 10,
  GGUF_METADATA_VALUE_TYPE_INT64 = 11,
  GGUF_METADATA_VALUE_TYPE_FLOAT64 = 12,
};
typedef uint32_t gguf_metadata_value_type_t;

// Serialized widths of fixed-size metadata values.
static const uint8_t gguf_metadata_value_type_sizes[] = {
    [GGUF_METADATA_VALUE_TYPE_UINT8] = 1,
    [GGUF_METADATA_VALUE_TYPE_INT8] = 1,
    [GGUF_METADATA_VALUE_TYPE_UINT16] = 2,
    [GGUF_METADATA_VALUE_TYPE_INT16] = 2,
    [GGUF_METADATA_VALUE_TYPE_UINT32] = 4,
    [GGUF_METADATA_VALUE_TYPE_INT32] = 4,
    [GGUF_METADATA_VALUE_TYPE_FLOAT32] = 4,
    [GGUF_METADATA_VALUE_TYPE_BOOL] = 1,
    [GGUF_METADATA_VALUE_TYPE_UINT64] = 8,
    [GGUF_METADATA_VALUE_TYPE_INT64] = 8,
    [GGUF_METADATA_VALUE_TYPE_FLOAT64] = 8,
};

typedef struct {
  // Tensor name referencing the mapped file contents.
  iree_string_view_t name;
  // Number of encoded uint64_t dimension values.
  uint32_t dimension_count;
  // Little-endian dimension values referencing byte-aligned file contents.
  const uint8_t* dimension_data;
  // GGML tensor element type.
  ggml_type_t type;
  // Byte offset within the tensor data region.
  uint64_t offset;
} gguf_tensor_info_t;

typedef struct iree_io_gguf_parser_t {
  // Handle of the file being parsed.
  iree_io_file_handle_t* file_handle;
  // Index being appended to during parsing.
  iree_io_parameter_index_t* index;
  // Required byte alignment of the tensor data region and relative offsets.
  uint32_t alignment;
  // Absolute file offset of the first byte of the tensor data region.
  uint64_t tensor_data_offset;
  // Number of bytes available from the tensor data offset through EOF.
  uint64_t tensor_data_size;
} iree_io_gguf_parser_t;

// Aligns |value| up to an arbitrary nonzero |alignment| while checking for
// overflow.
static bool iree_io_gguf_checked_align_u64(uint64_t value, uint32_t alignment,
                                           uint64_t* out_aligned_value) {
  const uint64_t remainder = value % alignment;
  const uint64_t padding = remainder == 0 ? 0 : alignment - remainder;
  return iree_checked_add_u64(value, padding, out_aligned_value);
}

// Returns the strongest power-of-two alignment guaranteed by |alignment|.
static uint64_t iree_io_gguf_power_of_two_alignment(uint32_t alignment) {
  return alignment & (~alignment + 1u);
}

static iree_status_t iree_io_gguf_calculate_storage_size(
    const gguf_tensor_info_t* tensor_info, uint64_t* out_storage_size) {
  *out_storage_size = 0;
  if (tensor_info->type >= IREE_ARRAYSIZE(ggml_type_traits) ||
      ggml_type_traits[tensor_info->type].block_elements == 0) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "GGML tensor type %" PRIu32 " not supported",
                            tensor_info->type);
  }
  const ggml_type_traits_t type_traits = ggml_type_traits[tensor_info->type];

  uint64_t row_length = 1;
  uint64_t element_count = 1;
  for (uint32_t i = 0; i < tensor_info->dimension_count; ++i) {
    const uint64_t dimension = iree_unaligned_load_le_u64(
        tensor_info->dimension_data + i * sizeof(uint64_t));
    if (i == 0) {
      row_length = dimension;
    }
    if (!iree_checked_mul_u64(element_count, dimension, &element_count)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "GGML tensor element count overflow");
    }
  }
  if (row_length % (uint64_t)type_traits.block_elements != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "GGML tensor row length %" PRIu64 " is not divisible by type %" PRIu32
        " block size %u",
        row_length, tensor_info->type, (unsigned)type_traits.block_elements);
  }
  const uint64_t block_count =
      element_count / (uint64_t)type_traits.block_elements;
  if (!iree_checked_mul_u64(block_count, (uint64_t)type_traits.block_bytes,
                            out_storage_size)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "GGML tensor storage size overflow");
  }
  return iree_ok_status();
}

static iree_status_t iree_io_gguf_parse_uint32(iree_const_byte_span_t* contents,
                                               uint32_t* out_value) {
  if (contents->data_length < sizeof(*out_value)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "file buffer underrun parsing uint32 value");
  }
  *out_value = iree_unaligned_load_le_u32(contents->data);
  contents->data += sizeof(*out_value);
  contents->data_length -= sizeof(*out_value);
  return iree_ok_status();
}

static iree_status_t iree_io_gguf_parse_uint64(iree_const_byte_span_t* contents,
                                               uint64_t* out_value) {
  if (contents->data_length < sizeof(*out_value)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "file buffer underrun parsing uint64 value");
  }
  *out_value = iree_unaligned_load_le_u64(contents->data);
  contents->data += sizeof(*out_value);
  contents->data_length -= sizeof(*out_value);
  return iree_ok_status();
}

static iree_status_t iree_io_gguf_parse_array(iree_const_byte_span_t* contents,
                                              uint64_t element_count,
                                              uint64_t element_size,
                                              const uint8_t** out_base_ptr) {
  uint64_t total_length = 0;
  if (!iree_checked_mul_u64(element_count, element_size, &total_length)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "GGUF array byte length overflow");
  }
  if (total_length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "attempting to load a 64-bit file on a 32-bit arch "
                            "(out of bounds array length)");
  }
  if (contents->data_length < (iree_host_size_t)total_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "file buffer underrun parsing array");
  }
  *out_base_ptr = contents->data;
  contents->data += (iree_host_size_t)total_length;
  contents->data_length -= (iree_host_size_t)total_length;
  return iree_ok_status();
}

static iree_status_t iree_io_gguf_parse_string(iree_const_byte_span_t* contents,
                                               iree_string_view_t* out_value) {
  uint64_t length = 0;
  IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint64(contents, &length));
  const uint8_t* value_data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_gguf_parse_array(contents, length, sizeof(char), &value_data));
  *out_value =
      iree_make_string_view((const char*)value_data, (iree_host_size_t)length);
  return iree_ok_status();
}

// Scalar and array values share the same element encoding. Only strings
// require walking the individual elements to find the next key.
static iree_status_t iree_io_gguf_skip_metadata_value(
    iree_const_byte_span_t* contents, gguf_metadata_value_type_t value_type) {
  uint64_t count = 1;
  if (value_type == GGUF_METADATA_VALUE_TYPE_ARRAY) {
    IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint32(contents, &value_type));
    IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint64(contents, &count));
    if (value_type == GGUF_METADATA_VALUE_TYPE_ARRAY) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "nested GGUF metadata arrays are unsupported");
    }
  }
  if (value_type == GGUF_METADATA_VALUE_TYPE_STRING) {
    for (uint64_t i = 0; i < count; ++i) {
      iree_string_view_t value;
      IREE_RETURN_IF_ERROR(iree_io_gguf_parse_string(contents, &value));
    }
    return iree_ok_status();
  }
  if (value_type >= IREE_ARRAYSIZE(gguf_metadata_value_type_sizes)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported GGUF metadata value type %" PRIu32,
                            value_type);
  }
  const uint8_t* values = NULL;
  return iree_io_gguf_parse_array(
      contents, count, gguf_metadata_value_type_sizes[value_type], &values);
}

// Only general.alignment affects tensor byte ranges. Zero denotes an absent
// key until the complete metadata section has been read.
static iree_status_t iree_io_gguf_parse_metadata(
    iree_const_byte_span_t* contents, uint64_t count, uint32_t* out_alignment) {
  uint32_t alignment = 0;
  for (uint64_t i = 0; i < count; ++i) {
    iree_string_view_t key;
    gguf_metadata_value_type_t value_type = 0;
    IREE_RETURN_IF_ERROR(iree_io_gguf_parse_string(contents, &key));
    IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint32(contents, &value_type));
    if (!iree_string_view_equal(key, IREE_SV("general.alignment"))) {
      IREE_RETURN_IF_ERROR(
          iree_io_gguf_skip_metadata_value(contents, value_type));
      continue;
    }
    if (alignment != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate general.alignment metadata key");
    }
    if (value_type != GGUF_METADATA_VALUE_TYPE_UINT32) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "general.alignment metadata value must be uint32");
    }
    IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint32(contents, &alignment));
    // GGUF specifies multiples of eight. The llama.cpp reader and writer
    // also support the smaller powers of two.
    if (alignment == 0 || (alignment % GGUF_ALIGNMENT_MULTIPLE != 0 &&
                           !iree_is_power_of_two_uint64(alignment))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "general.alignment must be 1, 2, 4, or a positive multiple of %u "
          "(got %" PRIu32 ")",
          GGUF_ALIGNMENT_MULTIPLE, alignment);
    }
  }
  *out_alignment = alignment ? alignment : GGUF_DEFAULT_ALIGNMENT;
  return iree_ok_status();
}

typedef iree_status_t(IREE_API_PTR* iree_io_gguf_tensor_info_callback_fn_t)(
    void* user_data, const gguf_tensor_info_t* tensor_info);
static iree_status_t iree_io_gguf_enumerate_tensor_info(
    iree_const_byte_span_t* contents, uint64_t count,
    iree_io_gguf_tensor_info_callback_fn_t callback, void* user_data) {
  for (uint64_t i = 0; i < count; ++i) {
    gguf_tensor_info_t tensor_info = {0};
    IREE_RETURN_IF_ERROR(
        iree_io_gguf_parse_string(contents, &tensor_info.name));
    IREE_RETURN_IF_ERROR(
        iree_io_gguf_parse_uint32(contents, &tensor_info.dimension_count));
    IREE_RETURN_IF_ERROR(iree_io_gguf_parse_array(
        contents, tensor_info.dimension_count, sizeof(uint64_t),
        &tensor_info.dimension_data));
    IREE_RETURN_IF_ERROR(
        iree_io_gguf_parse_uint32(contents, &tensor_info.type));
    IREE_RETURN_IF_ERROR(
        iree_io_gguf_parse_uint64(contents, &tensor_info.offset));
    if (callback) {
      IREE_RETURN_IF_ERROR(callback(user_data, &tensor_info));
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_io_gguf_append_tensor_info(
    void* user_data, const gguf_tensor_info_t* tensor_info) {
  iree_io_gguf_parser_t* parser = (iree_io_gguf_parser_t*)user_data;
  if (tensor_info->offset % parser->alignment != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tensor offset %" PRIu64
                            " is not aligned to %u bytes",
                            tensor_info->offset, parser->alignment);
  }

  uint64_t storage_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_io_gguf_calculate_storage_size(tensor_info, &storage_size));

  // Verify the range is within tensor data bounds.
  uint64_t begin = tensor_info->offset;
  uint64_t end = begin + storage_size;
  if (begin > end || end > parser->tensor_data_size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "entry has data offsets outside of the "
                            "available data (begin=%" PRIu64 ", end=%" PRIu64
                            ", available=%" PRIu64 ")",
                            begin, end, parser->tensor_data_size);
  }

  // Add entry to the index.
  iree_io_parameter_index_entry_t entry = {
      .key = tensor_info->name,
      .metadata = iree_const_byte_span_empty(),
      .length = storage_size,
      .type = IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE,
      .storage =
          {
              .file =
                  {
                      .handle = parser->file_handle,
                      .offset = parser->tensor_data_offset + begin,
                      .minimum_alignment = iree_io_gguf_power_of_two_alignment(
                          parser->alignment),
                  },
          },
  };
  return iree_io_parameter_index_add(parser->index, &entry);
}

static iree_status_t iree_io_parse_gguf_index_from_memory(
    iree_io_file_handle_t* file_handle, iree_const_byte_span_t file_contents,
    iree_io_parameter_index_t* index) {
  iree_const_byte_span_t contents = file_contents;
  uint32_t magic = 0;
  IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint32(&contents, &magic));
  if (magic != GGUF_MAGIC) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "GGUF file magic missing or invalid %08X; expected %08X", magic,
        GGUF_MAGIC);
  }
  uint32_t version = 0;
  IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint32(&contents, &version));
  if (version < GGUF_MIN_VERSION || version > GGUF_MAX_VERSION) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "GGUF format version %u is unsupported; expected version %u-%u",
        version, GGUF_MIN_VERSION, GGUF_MAX_VERSION);
  }
  uint64_t tensor_count = 0;
  IREE_RETURN_IF_ERROR(iree_io_gguf_parse_uint64(&contents, &tensor_count));
  uint64_t metadata_kv_count = 0;
  IREE_RETURN_IF_ERROR(
      iree_io_gguf_parse_uint64(&contents, &metadata_kv_count));

  iree_io_gguf_parser_t parser = {
      .file_handle = file_handle,
      .index = index,
  };
  IREE_RETURN_IF_ERROR(iree_io_gguf_parse_metadata(&contents, metadata_kv_count,
                                                   &parser.alignment));

  // A metadata-only shard may end here without tensor data or padding.
  if (tensor_count == 0) {
    return iree_ok_status();
  }

  // Tensor offsets are relative to the end of the variable-length directory
  // rounded up to the file alignment. Locate it before indexing the tensors.
  iree_const_byte_span_t tensor_info_contents = contents;
  IREE_RETURN_IF_ERROR(iree_io_gguf_enumerate_tensor_info(
      &tensor_info_contents, tensor_count, NULL, &parser));

  // Calculate where the tensor data begins in the file. This respects the
  // default alignment or the general.alignment specified by the file.
  const uint64_t unaligned_tensor_data_offset =
      (uint64_t)(tensor_info_contents.data - file_contents.data);
  if (!iree_io_gguf_checked_align_u64(unaligned_tensor_data_offset,
                                      parser.alignment,
                                      &parser.tensor_data_offset)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "GGUF tensor data offset overflow aligning %" PRIu64
                            " to %u bytes",
                            unaligned_tensor_data_offset, parser.alignment);
  }
  if (parser.tensor_data_offset > file_contents.data_length) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "GGUF tensor data offset %" PRIu64 " exceeds file length %" PRIhsz,
        parser.tensor_data_offset, file_contents.data_length);
  }
  parser.tensor_data_size =
      file_contents.data_length - parser.tensor_data_offset;

  // Scan forward through the tensor info now that we know the tensor data
  // offset and add the tensor entries.
  IREE_RETURN_IF_ERROR(iree_io_gguf_enumerate_tensor_info(
      &contents, tensor_count, iree_io_gguf_append_tensor_info, &parser));

  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_io_parse_gguf_index(
    iree_io_file_handle_t* file_handle, iree_io_parameter_index_t* index,
    iree_allocator_t host_allocator) {
  IREE_ASSERT_ARGUMENT(index);
  IREE_TRACE_ZONE_BEGIN(z0);

  // The parser requires a host pointer but will only reference the file handle
  // in the index.
  iree_io_file_mapping_t* file_mapping = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_io_file_map_view(file_handle, IREE_IO_FILE_ACCESS_READ, 0,
                                IREE_HOST_SIZE_MAX,
                                IREE_IO_FILE_MAPPING_FLAG_EXCLUDE_FROM_DUMPS,
                                host_allocator, &file_mapping));

  iree_status_t status = iree_io_parse_gguf_index_from_memory(
      file_handle, iree_io_file_mapping_contents_ro(file_mapping), index);

  iree_io_file_mapping_release(file_mapping);

  IREE_TRACE_ZONE_END(z0);
  return status;
}
