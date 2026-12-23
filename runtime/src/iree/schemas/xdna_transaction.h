// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native AIE2 (Phoenix/NPU1) transaction executable product format.
//
// This is a non-ELF container for transaction-format-0.1 (generation 3)
// programs. It is separate from the AIE2P/AIE4 XDNA ELF image contract in
// xdna_executable.h: ELF envelopes, PDI loads, preemption, and controller
// pages are not part of this product.
//
// Wire layout (all fields little endian, no implicit padding):
//   header[128]
//   allocation[32] * allocation_count
//   allocation_use[4] * allocation_use_count
//   load[24] * load_count
//   entry[56] * entry_count
//   binding[40] * binding_count
//   relocation[48] * relocation_count
//   command[16] * command_count
//   invocation[16] * invocation_count
//   name_bytes[string_byte_length]
//   zero padding to a four-byte boundary
//   payload bytes[file_byte_length - payload_offset]
//
// Load source offsets are relative to the payload area. Allocation and
// relocation destination offsets are relative to their allocation backing.
//
// Geometry is deliberately split in two:
//   - Raw firmware metadata: five physical columns (origin 0, mask 0x1F),
//     six rows, one memory row. Transaction headers carry the raw row and
//     column metadata (canonical header column byte 5; byte 4 is also accepted
//     by Phoenix firmware).
//   - Compiler placement: four usable columns at physical indices 1..4
//     (origin 1, mask 0xF). Physical column 0 is never a valid placement or
//     transaction operation target.
//
// libamdf owns context admission and any no-effect bootstrap transaction; an
// AIE2 transaction product contains no bootstrap ELF, PDI, or context setup
// operations of its own.
//
// A command is one libamdf command: a contiguous native transaction byte range
// in a COMMAND allocation. A chain (invocation) is one ordered libamdf
// submission of 1..32 commands. All commands in a chain execute in order and
// retire together under one submission completion point. The driver copies each
// non-ELF command into a 112-byte cmd_chain_slot_npu envelope (52-byte slot
// header plus the 60-byte libamdf non-ELF argument payload) in its 4 KiB chain
// buffer; 32 commands occupy 3584 bytes. The 4 KiB value is the driver chain
// envelope, not a transaction payload cap. A command payload is bounded by
// IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH (4-byte granularity), not
// by 4 KiB.
//
// Entry invocation zero establishes entry state. A single invocation with
// next_invocation = 0 is self-contained. Multiple invocations form an ordered
// continuation chain 0 -> 1 -> ... -> N-1 -> N-1. Continuations after
// invocation zero are only usable when the execution environment separately
// proves retained context, backing, and tile state. Time-sliced Phoenix
// contexts do not guarantee tile state across independent submissions, so a
// runtime must start at invocation zero unless that proof exists. A chain's
// completion covers all of its commands; a multi-invocation sequence is
// complete only after every submitted chain has retired in order.
//
// Static relocations source DMA allocation addresses and run when backing is
// loaded. Dynamic relocations source external bindings and run when bindings
// are published. XDNA DMA addresses carry the 48-bit aperture bias
// 0x80000000. Relocation fields encode an address in two words: word 0 bits
// 31:2 hold address bits 31:2 (low bits 1:0 preserved), and word 1 bits 15:0
// hold address bits 47:32 (upper bits 31:16 preserved).

#ifndef IREE_SCHEMAS_XDNA_TRANSACTION_H_
#define IREE_SCHEMAS_XDNA_TRANSACTION_H_

#include "iree/base/api.h"
#include "iree/schemas/xdna_executable.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

enum {
  // Container identity, bytes "XDNT" in little-endian order.
  IREE_XDNA_TRANSACTION_MAGIC = 0x544E4458u,
  // Container format version.
  IREE_XDNA_TRANSACTION_VERSION = 1,
  // Fixed container header byte length.
  IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE = 128,
  // Fixed native transaction format 0.1 header byte length.
  IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE = 16,
  // Native transaction format 0.1 identity.
  IREE_XDNA_TRANSACTION_FORMAT_MAJOR = 0,
  IREE_XDNA_TRANSACTION_FORMAT_MINOR = 1,
  // Phoenix/NPU1 transaction device generation.
  IREE_XDNA_TRANSACTION_DEVICE_GENERATION = 3,
  // Canonical transaction header column byte (raw firmware metadata columns).
  IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT = 5,
  // Raw firmware array geometry, kept distinct from compiler placement.
  IREE_XDNA_TRANSACTION_RAW_COLUMN_ORIGIN = 0,
  IREE_XDNA_TRANSACTION_RAW_COLUMN_COUNT = 5,
  IREE_XDNA_TRANSACTION_RAW_COLUMN_MASK = 0x1F,
  IREE_XDNA_TRANSACTION_RAW_ROW_COUNT = 6,
  IREE_XDNA_TRANSACTION_RAW_MEMORY_ROW_COUNT = 1,
  // Compiler-visible NPU1 placement geometry.
  IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT = 4,
  IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN = 1,
  IREE_XDNA_TRANSACTION_AVAILABLE_COLUMN_MASK = 0xF,
  IREE_XDNA_TRANSACTION_ROW_COUNT = 6,
  IREE_XDNA_TRANSACTION_MEMORY_ROW = 1,
  IREE_XDNA_TRANSACTION_CORE_FIRST_ROW = 2,
  IREE_XDNA_TRANSACTION_CORE_ROW_COUNT = 4,
  IREE_XDNA_TRANSACTION_COLUMN_SHIFT = 25,
  IREE_XDNA_TRANSACTION_ROW_SHIFT = 20,
  // Device instruction transport limits.
  IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT = 32768,
  IREE_XDNA_TRANSACTION_INSTRUCTION_GRANULARITY = 4,
  // XDNA DMA address aperture bias and width.
  IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS = 0x80000000u,
  IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIT_COUNT = 48,
  // Driver chain limits for non-ELF AIE2 commands.
  IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS = 32,
  IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY = 4096,
  // cmd_chain_slot_npu (52 bytes) + non-ELF libamdf argument payload (60).
  IREE_XDNA_TRANSACTION_CHAIN_SLOT_BYTE_LENGTH = 112,
  // Bounded table and metadata sizes.
  IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT = 65535,
  IREE_XDNA_TRANSACTION_MAX_METADATA_BYTE_LENGTH = 16 * 1024 * 1024,
};

#define IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH UINT32_C(0xFFFFFFFC)
#define IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM UINT64_C(0xFFFFFFFFFFFF)

// Supported native transaction opcodes. Operations outside this set are
// rejected explicitly; in particular ELF/PDI loads, preemption, and controller
// operations are not part of the AIE2 transaction product contract.
typedef enum iree_xdna_transaction_opcode_e {
  IREE_XDNA_TRANSACTION_OPCODE_WRITE = 0,
  IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE = 1,
  IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE = 3,
  IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL = 4,
  IREE_XDNA_TRANSACTION_OPCODE_NOOP = 5,
  // Transaction custom TCT sync operation used for array task waits.
  IREE_XDNA_TRANSACTION_OPCODE_SYNC = 128,
} iree_xdna_transaction_opcode_t;

// Allocation address domain.
typedef enum iree_xdna_transaction_allocation_domain_e {
  IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND = 1,
  IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA = 2,
} iree_xdna_transaction_allocation_domain_t;

// Allocation flags.
typedef enum iree_xdna_transaction_allocation_flag_bits_e {
  // Contents are immutable after loading and static relocation.
  IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE = 1u << 0,
  // Device code writes this allocation during execution.
  IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_DEVICE_WRITE = 1u << 1,
} iree_xdna_transaction_allocation_flag_bits_t;

// Runtime resource kind supplied through one binding.
typedef enum iree_xdna_transaction_binding_kind_e {
  IREE_XDNA_TRANSACTION_BINDING_KIND_NONE = 0,
  IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER = 1,
} iree_xdna_transaction_binding_kind_t;

// Required binding address space.
typedef enum iree_xdna_transaction_binding_address_space_e {
  IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_NONE = 0,
  IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL = 1,
  IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_HOST = 2,
} iree_xdna_transaction_binding_address_space_t;

// Binding access bits.
typedef enum iree_xdna_transaction_binding_access_bits_e {
  IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ = 1u << 0,
  IREE_XDNA_TRANSACTION_BINDING_ACCESS_WRITE = 1u << 1,
} iree_xdna_transaction_binding_access_bits_t;
typedef uint32_t iree_xdna_transaction_binding_access_t;

// Binding visibility and cache behavior bits.
typedef enum iree_xdna_transaction_binding_usage_bits_e {
  IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE = 1u << 0,
  IREE_XDNA_TRANSACTION_BINDING_USAGE_HOST_VISIBLE = 1u << 1,
  IREE_XDNA_TRANSACTION_BINDING_USAGE_COHERENT = 1u << 2,
  IREE_XDNA_TRANSACTION_BINDING_USAGE_CACHED = 1u << 3,
} iree_xdna_transaction_binding_usage_bits_t;
typedef uint32_t iree_xdna_transaction_binding_usage_t;

#define IREE_XDNA_TRANSACTION_KNOWN_BINDING_ACCESS                                      \
  ((iree_xdna_transaction_binding_access_t)(IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ | \
                                            IREE_XDNA_TRANSACTION_BINDING_ACCESS_WRITE))
#define IREE_XDNA_TRANSACTION_KNOWN_BINDING_USAGE                                               \
  ((iree_xdna_transaction_binding_usage_t)(IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE | \
                                           IREE_XDNA_TRANSACTION_BINDING_USAGE_HOST_VISIBLE |   \
                                           IREE_XDNA_TRANSACTION_BINDING_USAGE_COHERENT |       \
                                           IREE_XDNA_TRANSACTION_BINDING_USAGE_CACHED))

// Relocation field encoding.
typedef enum iree_xdna_transaction_relocation_kind_e {
  // 48-bit biased XDNA DMA address in a two-word field. Word 0 bits 31:2 hold
  // address bits 31:2 and word 1 bits 15:0 hold address bits 47:32. Other bits
  // in both words are preserved.
  IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48 = 1,
} iree_xdna_transaction_relocation_kind_t;

enum {
  IREE_XDNA_TRANSACTION_ALLOCATION_RECORD_SIZE = 32,
  IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE = 24,
  IREE_XDNA_TRANSACTION_ENTRY_RECORD_SIZE = 56,
  IREE_XDNA_TRANSACTION_BINDING_RECORD_SIZE = 40,
  IREE_XDNA_TRANSACTION_RELOCATION_RECORD_SIZE = 48,
  IREE_XDNA_TRANSACTION_COMMAND_RECORD_SIZE = 16,
  IREE_XDNA_TRANSACTION_INVOCATION_RECORD_SIZE = 16,
};

// Decoded container header.
typedef struct iree_xdna_transaction_header_t {
  // Container magic.
  uint32_t magic;
  // Container format version.
  uint16_t version;
  // Fixed header byte length.
  uint16_t header_byte_length;
  // Core architecture identity (IREE_XDNA_TARGET_GENERATION_AIE2).
  uint32_t target_generation;
  // Incompatible device-profile revision.
  uint32_t device_profile_revision;
  // Execution-profile identity.
  uint64_t device_profile_id;
  // Native firmware protocol identity.
  uint64_t firmware_abi_id;
  // Native transaction format major/minor version.
  uint8_t transaction_format_major;
  uint8_t transaction_format_minor;
  // Native transaction device generation.
  uint8_t transaction_generation;
  // Canonical column byte written in transaction headers (4 or 5).
  uint8_t transaction_header_column_count;
  // Required partition width in usable columns (1..4).
  uint16_t required_column_count;
  // Required partition row count (6).
  uint16_t required_row_count;
  // Raw firmware-reported physical column origin (0).
  uint16_t raw_column_origin;
  // Raw firmware-reported physical column count (5).
  uint16_t raw_column_count;
  // Raw firmware-reported row count (6).
  uint16_t raw_row_count;
  // Raw firmware-reported memory-tile row count (1).
  uint16_t raw_memory_row_count;
  // Number of compiler-usable columns (4).
  uint16_t usable_column_count;
  // Physical index of the first usable column (1).
  uint16_t physical_column_origin;
  // Address bit shift for column and row coordinates.
  uint8_t column_shift;
  uint8_t row_shift;
  // Number of significant bits in translated DMA addresses (48).
  uint8_t dma_address_bit_count;
  uint8_t reserved0;
  // Raw firmware physical column availability mask (0x1F).
  uint64_t raw_column_mask;
  // Compiler-visible column availability mask (0xF).
  uint64_t available_column_mask;
  // Aperture bias added to XDNA DMA addresses (0x80000000).
  uint32_t dma_address_bias;
  uint32_t reserved1;
  // Table cardinalities.
  uint32_t allocation_count;
  uint32_t allocation_use_count;
  uint32_t load_count;
  uint32_t entry_count;
  uint32_t binding_count;
  uint32_t relocation_count;
  uint32_t command_count;
  uint32_t invocation_count;
  uint32_t string_byte_length;
  // Complete image byte length.
  uint32_t file_byte_length;
  uint64_t reserved2;
} iree_xdna_transaction_header_t;

// Decoded allocation row.
typedef struct iree_xdna_transaction_allocation_record_t {
  // Native-command or DMA address domain.
  uint32_t domain;
  // Access requirements.
  uint32_t flags;
  // Required backing capacity in bytes.
  uint64_t byte_length;
  // Power-of-two device-address alignment in bytes.
  uint64_t alignment;
  // First global load row initializing this allocation.
  uint32_t first_load;
  // Number of destination-ordered load rows.
  uint32_t load_count;
} iree_xdna_transaction_allocation_record_t;

// Decoded load row. Source offsets are relative to the payload area.
typedef struct iree_xdna_transaction_load_record_t {
  // Global allocation ordinal receiving the load.
  uint32_t allocation_ordinal;
  // First byte in the destination allocation.
  uint32_t destination_offset;
  // First byte in the payload area.
  uint32_t source_offset;
  // Number of source bytes copied.
  uint32_t file_size;
  // Extent initialized, including the zero-filled tail.
  uint32_t memory_size;
  // Power-of-two load alignment in bytes.
  uint32_t alignment;
} iree_xdna_transaction_load_record_t;

// Decoded entry row. All slice ordinals are global except per-entry references
// such as relocation destination uses, commands, bindings, and invocations.
typedef struct iree_xdna_transaction_entry_record_t {
  // Byte offset within the trailing name table.
  uint32_t name_offset;
  // Number of name bytes, without a terminator.
  uint32_t name_length;
  // First global allocation-use row.
  uint32_t first_allocation_use;
  // Number of allocation uses required by this entry.
  uint32_t allocation_use_count;
  // First global external binding contract.
  uint32_t first_binding;
  // Number of densely indexed external bindings.
  uint32_t binding_count;
  // First global static relocation row.
  uint32_t first_static_relocation;
  // Number of fixups applied once when loading backing.
  uint32_t static_relocation_count;
  // First global dynamic relocation row.
  uint32_t first_dynamic_relocation;
  // Number of fixups applied when rebinding.
  uint32_t dynamic_relocation_count;
  // First global command row.
  uint32_t first_command;
  // Number of native transaction command ranges.
  uint32_t command_count;
  // First global invocation row.
  uint32_t first_invocation;
  // Number of ordered invocation chains.
  uint32_t invocation_count;
} iree_xdna_transaction_entry_record_t;

// Decoded binding row.
typedef struct iree_xdna_transaction_binding_record_t {
  // Runtime resource kind or NONE for an unused ABI slot.
  uint16_t kind;
  // Required resource address space.
  uint16_t address_space;
  // Required read/write access bits.
  uint16_t access;
  // Required visibility and cache behavior.
  uint16_t usage;
  // Minimum bound byte length.
  uint64_t minimum_byte_length;
  // Power-of-two base-address alignment in bytes.
  uint64_t minimum_alignment;
  // Minimum offset within the logical buffer.
  uint64_t minimum_byte_offset;
  // Maximum logical offset; UINT64_MAX adds no upper bound.
  uint64_t maximum_byte_offset;
} iree_xdna_transaction_binding_record_t;

// Decoded relocation row.
typedef struct iree_xdna_transaction_relocation_record_t {
  // Entry-relative destination allocation use.
  uint32_t destination_use;
  // Entry-relative allocation use for static fixups or binding ordinal for
  // dynamic fixups.
  uint32_t source_ordinal;
  // Destination field byte offset within its allocation.
  uint32_t byte_offset;
  // Native field encoding.
  uint32_t kind;
  // Signed byte addend applied to the source address.
  int64_t addend;
  // Minimum relocated address.
  uint64_t minimum_value;
  // Maximum relocated address.
  uint64_t maximum_value;
  // Power-of-two relocated-address alignment.
  uint64_t alignment;
} iree_xdna_transaction_relocation_record_t;

// Decoded command row: one libamdf transaction command range.
typedef struct iree_xdna_transaction_command_record_t {
  // Entry-relative COMMAND allocation use.
  uint32_t allocation_use;
  // Byte offset of the complete native transaction range.
  uint32_t byte_offset;
  // Number of initialized command bytes submitted.
  uint32_t byte_length;
  // Reserved flags; must be zero.
  uint32_t flags;
} iree_xdna_transaction_command_record_t;

// Decoded invocation row: one ordered chain/submission of commands.
typedef struct iree_xdna_transaction_invocation_record_t {
  // Entry-relative first command ordinal.
  uint32_t first_command;
  // Number of commands in this chain (1..32).
  uint32_t command_count;
  // Entry-relative continuation chain; self-contained 0 -> 0.
  uint32_t next_invocation;
  // Reserved flags; must be zero.
  uint32_t flags;
} iree_xdna_transaction_invocation_record_t;

// Execution target facts used to validate a product.
typedef struct iree_xdna_transaction_target_t {
  // Required core architecture identity.
  uint32_t target_generation;
  // Required device-profile revision.
  uint32_t device_profile_revision;
  // Required execution-profile identity.
  uint64_t device_profile_id;
  // Required firmware protocol identity.
  uint64_t firmware_abi_id;
  // Admitted partition width in usable columns (1..4).
  uint16_t column_count;
  // Admitted partition row count (6).
  uint16_t row_count;
  // Required command address alignment.
  uint32_t instruction_alignment;
  // Required command byte-length granularity.
  uint32_t instruction_byte_length_granularity;
  // Expected DMA aperture bias.
  uint32_t dma_address_bias;
  // Expected DMA address bit count.
  uint8_t dma_address_bit_count;
} iree_xdna_transaction_target_t;

// Structured semantic rejection category.
typedef enum iree_xdna_transaction_issue_kind_e {
  IREE_XDNA_TRANSACTION_ISSUE_NONE = 0,
  IREE_XDNA_TRANSACTION_ISSUE_HEADER_MAGIC,
  IREE_XDNA_TRANSACTION_ISSUE_HEADER_VERSION,
  IREE_XDNA_TRANSACTION_ISSUE_HEADER_SIZE,
  IREE_XDNA_TRANSACTION_ISSUE_FILE_LENGTH,
  IREE_XDNA_TRANSACTION_ISSUE_TARGET_IDENTITY,
  IREE_XDNA_TRANSACTION_ISSUE_TRANSACTION_FORMAT,
  IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
  IREE_XDNA_TRANSACTION_ISSUE_TABLE_COUNT,
  IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT,
  IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_DOMAIN,
  IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_FLAGS,
  IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_LENGTH,
  IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_ALIGNMENT,
  IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_LOADS,
  IREE_XDNA_TRANSACTION_ISSUE_LOAD_RANGE,
  IREE_XDNA_TRANSACTION_ISSUE_LOAD_ORDER,
  IREE_XDNA_TRANSACTION_ISSUE_LOAD_ALIGNMENT,
  IREE_XDNA_TRANSACTION_ISSUE_ENTRY_NAME,
  IREE_XDNA_TRANSACTION_ISSUE_ENTRY_RANGES,
  IREE_XDNA_TRANSACTION_ISSUE_BINDING_FIELDS,
  IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
  IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_ORDER,
  IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_TARGET,
  IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_SOURCE,
  IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_ADDRESS,
  IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE,
  IREE_XDNA_TRANSACTION_ISSUE_COMMAND_ALIGNMENT,
  IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
  IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
  IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
  IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES,
  IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_CHAIN_COMMANDS,
  IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_CHAIN_ENVELOPE,
  IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_LIFECYCLE,
} iree_xdna_transaction_issue_kind_t;

// Structured semantic rejection details. |entry_ordinal| and |record_ordinal|
// are UINT32_MAX when not applicable.
typedef struct iree_xdna_transaction_issue_t {
  // Violated format constraint.
  iree_xdna_transaction_issue_kind_t kind;
  // Entry ordinal owning the violating fact.
  uint32_t entry_ordinal;
  // Table row ordinal within its owning slice.
  uint32_t record_ordinal;
  // Observed quantity.
  uint64_t actual;
  // Inclusive minimum accepted quantity.
  uint64_t minimum;
  // Inclusive maximum accepted quantity.
  uint64_t maximum;
} iree_xdna_transaction_issue_t;

// Serialization input description. Counts are copied into the serialized
// header; magic, version, header size, and file length are computed.
typedef struct iree_xdna_transaction_desc_t {
  // Identity and geometry fields. Counts and file length are overwritten.
  iree_xdna_transaction_header_t header;
  // Allocation rows.
  const iree_xdna_transaction_allocation_record_t* allocations;
  uint32_t allocation_count;
  // Global allocation-use rows.
  const uint32_t* allocation_uses;
  uint32_t allocation_use_count;
  // Load rows. Source offsets are payload-relative.
  const iree_xdna_transaction_load_record_t* loads;
  uint32_t load_count;
  // Entry rows.
  const iree_xdna_transaction_entry_record_t* entries;
  uint32_t entry_count;
  // Binding rows.
  const iree_xdna_transaction_binding_record_t* bindings;
  uint32_t binding_count;
  // Relocation rows.
  const iree_xdna_transaction_relocation_record_t* relocations;
  uint32_t relocation_count;
  // Command rows.
  const iree_xdna_transaction_command_record_t* commands;
  uint32_t command_count;
  // Invocation rows.
  const iree_xdna_transaction_invocation_record_t* invocations;
  uint32_t invocation_count;
  // Concatenated entry-name bytes.
  iree_const_byte_span_t names;
  // Payload bytes containing transaction commands and initialized data.
  iree_const_byte_span_t payload;
} iree_xdna_transaction_desc_t;

// Borrowed validated view of a transaction product.
typedef struct iree_xdna_transaction_image_t {
  // Retained source bytes.
  const uint8_t* storage;
  // Complete source byte length.
  size_t storage_length;
  // Decoded header.
  iree_xdna_transaction_header_t header;
  // Fixed-width table pointers.
  const uint8_t* allocations;
  const uint8_t* allocation_uses;
  const uint8_t* loads;
  const uint8_t* entries;
  const uint8_t* bindings;
  const uint8_t* relocations;
  const uint8_t* commands;
  const uint8_t* invocations;
  // Entry-name byte table.
  const uint8_t* names;
  // Payload area.
  const uint8_t* payload;
  size_t payload_length;
} iree_xdna_transaction_image_t;

// Initializes a canonical Phoenix product header. |required_column_count| is
// the admitted partition width (1..4). |header_column_count| is 4 or 5.
void iree_xdna_transaction_header_initialize_phoenix(
    uint16_t required_column_count, uint8_t header_column_count,
    iree_xdna_transaction_header_t* out_header);

// Initializes the canonical Phoenix validation target for a partition width.
void iree_xdna_transaction_target_initialize_phoenix(
    uint16_t column_count, iree_xdna_transaction_target_t* out_target);

// Fixed-width codecs. Encode writes exactly the corresponding record size.
void iree_xdna_transaction_encode_header(
    const iree_xdna_transaction_header_t* value, uint8_t* storage);
iree_xdna_transaction_header_t iree_xdna_transaction_decode_header(
    const uint8_t* storage);
void iree_xdna_transaction_encode_allocation(
    const iree_xdna_transaction_allocation_record_t* value, uint8_t* storage);
iree_xdna_transaction_allocation_record_t
iree_xdna_transaction_decode_allocation(const uint8_t* storage);
void iree_xdna_transaction_encode_load(
    const iree_xdna_transaction_load_record_t* value, uint8_t* storage);
iree_xdna_transaction_load_record_t iree_xdna_transaction_decode_load(
    const uint8_t* storage);
void iree_xdna_transaction_encode_entry(
    const iree_xdna_transaction_entry_record_t* value, uint8_t* storage);
iree_xdna_transaction_entry_record_t iree_xdna_transaction_decode_entry(
    const uint8_t* storage);
void iree_xdna_transaction_encode_binding(
    const iree_xdna_transaction_binding_record_t* value, uint8_t* storage);
iree_xdna_transaction_binding_record_t iree_xdna_transaction_decode_binding(
    const uint8_t* storage);
void iree_xdna_transaction_encode_relocation(
    const iree_xdna_transaction_relocation_record_t* value, uint8_t* storage);
iree_xdna_transaction_relocation_record_t
iree_xdna_transaction_decode_relocation(const uint8_t* storage);
void iree_xdna_transaction_encode_command(
    const iree_xdna_transaction_command_record_t* value, uint8_t* storage);
iree_xdna_transaction_command_record_t iree_xdna_transaction_decode_command(
    const uint8_t* storage);
void iree_xdna_transaction_encode_invocation(
    const iree_xdna_transaction_invocation_record_t* value, uint8_t* storage);
iree_xdna_transaction_invocation_record_t
iree_xdna_transaction_decode_invocation(const uint8_t* storage);

// Returns the driver chain envelope bytes for |command_count| commands.
uint64_t iree_xdna_transaction_chain_envelope_byte_length(
    uint32_t command_count);

// Resolves and validates one relocation address. |source_address| is the
// source allocation or binding device address (already carrying the DMA
// aperture bias where applicable). Returns the relocated address after signed
// addend, range, and alignment checks.
iree_status_t iree_xdna_transaction_resolve_relocation_address(
    const iree_xdna_transaction_relocation_record_t* relocation,
    uint64_t source_address, uint64_t* out_address);

// Writes a resolved 48-bit DMA address into an eight-byte relocation field.
// The caller has already validated the address with
// iree_xdna_transaction_resolve_relocation_address.
void iree_xdna_transaction_patch_dma_address_48(uint8_t* field,
                                                uint64_t address);

// Computes the exact serialized image byte length.
iree_status_t iree_xdna_transaction_image_size(
    const iree_xdna_transaction_desc_t* desc, uint32_t* out_byte_length,
    iree_xdna_transaction_issue_t* out_issue);

// Serializes a product description into caller-provided storage. |storage|
// must be exactly the size returned by iree_xdna_transaction_image_size.
// Semantic validation is performed by iree_xdna_transaction_image_parse.
iree_status_t iree_xdna_transaction_image_serialize(
    const iree_xdna_transaction_desc_t* desc, iree_byte_span_t storage,
    iree_xdna_transaction_issue_t* out_issue);

// Validates and parses a complete product image against |target|. On failure
// |out_image| is zeroed and |out_issue| describes the rejection.
iree_status_t iree_xdna_transaction_image_parse(
    iree_const_byte_span_t storage,
    const iree_xdna_transaction_target_t* target,
    iree_xdna_transaction_image_t* out_image,
    iree_xdna_transaction_issue_t* out_issue);

// Indexed record accessors over a validated image.
iree_xdna_transaction_allocation_record_t
iree_xdna_transaction_image_allocation(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
uint32_t iree_xdna_transaction_image_allocation_use(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_xdna_transaction_load_record_t iree_xdna_transaction_image_load(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_xdna_transaction_entry_record_t iree_xdna_transaction_image_entry(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_xdna_transaction_binding_record_t iree_xdna_transaction_image_binding(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_xdna_transaction_relocation_record_t
iree_xdna_transaction_image_relocation(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_xdna_transaction_command_record_t iree_xdna_transaction_image_command(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_xdna_transaction_invocation_record_t
iree_xdna_transaction_image_invocation(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal);
iree_string_view_t iree_xdna_transaction_image_entry_name(
    const iree_xdna_transaction_image_t* image,
    const iree_xdna_transaction_entry_record_t* entry);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_SCHEMAS_XDNA_TRANSACTION_H_
