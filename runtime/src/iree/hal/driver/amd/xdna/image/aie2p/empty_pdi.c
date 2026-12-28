// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/image/aie2p/empty_pdi.h"

// Unsigned Versal partial-PDI framing, as emitted for the NPU2 empty device by
// MLIR-AIE's --expand-load-pdis pass: SMAP identification, image-header table,
// one image header, one partition header, and a 16-byte-aligned CDO partition
// holding three no-op commands. libamdf/src/xdna/bootstrap.c writes the same
// framing at run time. Header offsets and lengths are encoded in four-byte
// words, and each header ends with the complement of the sum of its preceding
// little-endian words.

#define IREE_HAL_AMD_XDNA_EMPTY_PDI_LE32(value)     \
  (uint8_t)((uint32_t)(value) & 0xFFu),             \
      (uint8_t)(((uint32_t)(value) >> 8) & 0xFFu),  \
      (uint8_t)(((uint32_t)(value) >> 16) & 0xFFu), \
      (uint8_t)(((uint32_t)(value) >> 24) & 0xFFu)
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_ZERO4                                   \
  IREE_HAL_AMD_XDNA_EMPTY_PDI_LE32(0), IREE_HAL_AMD_XDNA_EMPTY_PDI_LE32(0), \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_LE32(0), IREE_HAL_AMD_XDNA_EMPTY_PDI_LE32(0)
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CHECKSUM(sum) ((uint32_t)~(uint32_t)(sum))

// Byte offsets of each structure; the image length is 368 bytes.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_OFFSET 16
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_OFFSET 144
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_OFFSET 208
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_OFFSET 336

// Image-header table fields.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_VERSION 0x00040000u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IMAGE_COUNT 1u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IMAGE_WORD \
  (IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_OFFSET / 4)
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_PARTITION_COUNT 1u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_PARTITION_WORD \
  (IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_OFFSET / 4)
// Bootgen's partial-PDI ID code, not PCI device identity.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_ID_CODE 0x14CA8093u
// "IDPP": partial-PDI identification string.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IDENTIFICATION 0x50504449u
// Table, image-header, and partition-header lengths in words.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_HEADER_LENGTHS \
  ((128u / 4) | ((64u / 4) << 8) | ((128u / 4) << 16))
// Combined image- and partition-header length in words.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_HEADERS_WORDS ((64u + 128u) / 4)
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_EXTENDED_ID 1u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_CHECKSUM        \
  IREE_HAL_AMD_XDNA_EMPTY_PDI_CHECKSUM(                   \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_VERSION +         \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IMAGE_COUNT +     \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IMAGE_WORD +      \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_PARTITION_COUNT + \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_PARTITION_WORD +  \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_ID_CODE +         \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IDENTIFICATION +  \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_HEADER_LENGTHS +  \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_HEADERS_WORDS +   \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_EXTENDED_ID)

// Image-header fields.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_PARTITION_WORD \
  (IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_OFFSET / 4)
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_PARTITION_COUNT 1u
// "aie_image", NUL-padded to 16 bytes, as little-endian words.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_0 0x5F656961u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_1 0x67616D69u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_2 0x00000065u
// Default subsystem image ID; unique, parent, and function IDs remain zero.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_ID 0x1C000000u
// The generated image sets this trailing reserved word to all ones.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_RESERVED 0xFFFFFFFFu
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_CHECKSUM        \
  IREE_HAL_AMD_XDNA_EMPTY_PDI_CHECKSUM(                   \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_PARTITION_WORD +  \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_PARTITION_COUNT + \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_0 +          \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_1 +          \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_2 +          \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_ID +              \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_RESERVED)

// CDO partition: four header words, their checksum, and three NOP commands.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_HEADER_WORDS 4u
// "CDO".
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_IDENTIFICATION 0x004F4443u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_VERSION 0x00000200u  // CDO 2.0.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_COMMAND_WORDS 3u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_CHECKSUM       \
  IREE_HAL_AMD_XDNA_EMPTY_PDI_CHECKSUM(                \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_HEADER_WORDS +   \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_IDENTIFICATION + \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_VERSION +        \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_COMMAND_WORDS)
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_NOP 0x00000111u  // No arguments.
// Partition data: five header words and three commands.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_WORDS \
  (5u + IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_COMMAND_WORDS)
// Partition storage rounded up to 16 bytes, in words.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_STORAGE_WORDS \
  ((IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_WORDS + 3u) & ~3u)

// Partition-header fields.
// CDO commands address the array themselves; the load address is unused.
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_LOAD_ADDRESS 0xFFFFFFFFu
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_DATA_WORD \
  (IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_OFFSET / 4)
// CDO partition type (2 << 24) and EL3 attributes (3 << 1).
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_ATTRIBUTES 0x02000006u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_SECTION_COUNT 1u
#define IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_CHECKSUM     \
  IREE_HAL_AMD_XDNA_EMPTY_PDI_CHECKSUM(                    \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_STORAGE_WORDS +      \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_WORDS +              \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_STORAGE_WORDS +      \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_LOAD_ADDRESS + \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_LOAD_ADDRESS + \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_DATA_WORD +    \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_ATTRIBUTES +   \
      IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_SECTION_COUNT)

#define LE32 IREE_HAL_AMD_XDNA_EMPTY_PDI_LE32
#define ZERO4 IREE_HAL_AMD_XDNA_EMPTY_PDI_ZERO4

static const uint8_t iree_hal_amd_xdna_aie2p_empty_pdi_bytes[] = {
    // Partial-PDI identification for the 32-bit SMAP bus format.
    LE32(0x000000DDu),
    LE32(0x11223344u),
    LE32(0x55667788u),
    LE32(0x99AABBCCu),

    // Image-header table (32 words).
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_VERSION),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IMAGE_COUNT),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IMAGE_WORD),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_PARTITION_COUNT),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_PARTITION_WORD),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_ID_CODE),
    LE32(0),
    LE32(0),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_IDENTIFICATION),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_HEADER_LENGTHS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_HEADERS_WORDS),
    LE32(0),
    LE32(0),
    LE32(0),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_EXTENDED_ID),
    ZERO4,
    ZERO4,
    ZERO4,
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_TABLE_CHECKSUM),

    // Image header (16 words).
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_PARTITION_WORD),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_PARTITION_COUNT),
    LE32(0),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_1),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_NAME_2),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_ID),
    ZERO4,
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_RESERVED),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_IMAGE_CHECKSUM),

    // Partition header (32 words).
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_STORAGE_WORDS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_WORDS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_STORAGE_WORDS),
    LE32(0),
    LE32(0),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_LOAD_ADDRESS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_LOAD_ADDRESS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_DATA_WORD),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_ATTRIBUTES),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_SECTION_COUNT),
    LE32(0),
    ZERO4,
    ZERO4,
    ZERO4,
    ZERO4,
    LE32(0),
    LE32(0),
    LE32(0),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_PARTITION_CHECKSUM),

    // CDO partition.
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_HEADER_WORDS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_IDENTIFICATION),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_VERSION),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_COMMAND_WORDS),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_CHECKSUM),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_NOP),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_NOP),
    LE32(IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_NOP),
};

#undef LE32
#undef ZERO4

static_assert(sizeof(iree_hal_amd_xdna_aie2p_empty_pdi_bytes) ==
                  IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_OFFSET +
                      IREE_HAL_AMD_XDNA_EMPTY_PDI_CDO_STORAGE_WORDS * 4,
              "empty PDI must end with its aligned CDO partition storage");

iree_const_byte_span_t iree_hal_amd_xdna_aie2p_empty_pdi(void) {
  return iree_make_const_byte_span(
      iree_hal_amd_xdna_aie2p_empty_pdi_bytes,
      sizeof(iree_hal_amd_xdna_aie2p_empty_pdi_bytes));
}
