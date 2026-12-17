// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// ==========================================================================
// Loom IR Binary Format Specification (.loombc)
// ==========================================================================
//
// This header defines the binary serialization format for loom IR
// modules. It is the authoritative reference for reader and writer
// implementations.
//
// ==========================================================================
// Design goals
// ==========================================================================
//
// - Fast: mmap-friendly, minimal parsing overhead. The symbol table
//   is readable without touching the IR section. Individual function
//   bodies are seekable by offset.
// - Compact: varint encoding, string interning, type interning.
// - Linkable: the symbol table carries full signature metadata for
//   linking without loading IR. One table serves as both the symbol
//   directory and the linker's import/export index.
// - Composable: multiple modules per file (archives). Single-module
//   files are the common case. Modules are independently parseable.
// - 64-bit: offsets are uint64 to support embedded weights (models
//   can be tens of GB).
// - Versionable: format_version in the header. Until Loom bytecode ships
//   outside this tree, readers accept only the current version and reject all
//   others with a clear error. Add explicit migration paths only when a durable
//   compatibility contract exists.
//
// ==========================================================================
// File layout
// ==========================================================================
//
//   +-----------------------+
//   | File header           |  Fixed size. Magic, version, module count.
//   +-----------------------+
//   | Module directory      |  One entry per module. Name + offset + length.
//   +-----------------------+
//   | File string pool      |  Shared strings: module names, source names.
//   +-----------------------+
//   | Module 0              |  Self-contained module data.
//   |   Section directory   |
//   |   Sections...         |
//   +-----------------------+
//   | Module 1 (if archive) |
//   |   ...                 |
//   +-----------------------+
//
// For single-module files (the 95% case), the module directory has
// one entry and the file string pool is minimal.
//
// ==========================================================================
// File header
// ==========================================================================
//
// All multi-byte integers are little-endian.
//
//   offset  size  field
//   0       4     magic: "LOOM" (0x4C 0x4F 0x4F 0x4D)
//   4       1     format_version (LOOM_BYTECODE_FORMAT_VERSION)
//   5       1     location_mode (see loom_bytecode_location_mode_t)
//   6       2     module_count
//   8       4     file_string_pool_length (bytes)
//   12      4     reserved (must be 0)
//   16      ...   producer (null-terminated UTF-8 string)
//
// The producer string identifies the tool that wrote the file
// (e.g., "loom-compile 1.0", "loom-link 1.0"). For diagnostics only.
// The producer ends at the first null byte. Total header size is
// 16 + strlen(producer) + 1, padded to 8-byte alignment.

#ifndef LOOM_FORMAT_BYTECODE_FORMAT_H_
#define LOOM_FORMAT_BYTECODE_FORMAT_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_BYTECODE_MAGIC "LOOM"
#define LOOM_BYTECODE_MAGIC_LENGTH 4
#define LOOM_BYTECODE_FORMAT_VERSION 44

#define LOOM_BYTECODE_SOURCE_TRIVIA_LEADING_BLANK_LINE (1u << 0)
#define LOOM_BYTECODE_SOURCE_TRIVIA_COMMENT_COUNT_SHIFT 1

// File-level source-location mode stored in the file header.
enum loom_bytecode_location_mode_e {
  // Operation locations reference source/fused/opaque location records in the
  // module's LOCATIONS section. This is the default writer mode.
  LOOM_BYTECODE_LOCATION_MODE_SOURCE_LOCATIONS = 0,
  // The file carries no location payload. Modules MUST omit the LOCATIONS
  // section and every operation location reference MUST be 0.
  LOOM_BYTECODE_LOCATION_MODE_NO_LOCATIONS = 1,
  // The file carries source locations plus per-field byte spans for operation
  // syntax. This reserves the wire mode; writers should fail loud until they
  // can populate the extra field-span payload completely.
  LOOM_BYTECODE_LOCATION_MODE_FULL_LOCATIONS = 2,
};
typedef uint8_t loom_bytecode_location_mode_t;

// ==========================================================================
// Module directory
// ==========================================================================
//
// Immediately follows the file header (after alignment padding).
// One entry per module.
//
//   offset  size  field
//   0       4     name_offset (into file string pool)
//   4       2     name_length
//   6       2     flags (see loom_bytecode_module_flags_t)
//   8       8     module_offset (from file start)
//   16      8     module_length (bytes)
//
// Total: 24 bytes per module directory entry.

enum loom_bytecode_module_flag_bits_e {
  // Module contains only declarations (no function bodies).
  // The IR section is empty or absent. Used for fast linking
  // with signature-only information.
  LOOM_BYTECODE_MODULE_FLAG_DECLARATIONS_ONLY = 1u << 0,
};
typedef uint16_t loom_bytecode_module_flags_t;

// ==========================================================================
// Module structure
// ==========================================================================
//
// Each module is a self-contained unit with its own allocation summary,
// section directory, and sections. A module can be parsed independently of
// other modules in the same file.
//
//   +-----------------------+
//   | Module allocation     |  Counts needed before constructing IR tables.
//   | summary               |
//   +-----------------------+
//   | Section directory     |  Section kind + offset + length for each.
//   +-----------------------+
//   | IR section            |  Function bodies: ops, blocks, regions.
//   +-----------------------+
//   | SYMBOLS section       |  Symbol table with full metadata.
//   +-----------------------+
//   | STRINGS section       |  Interned string table.
//   +-----------------------+
//   | SOURCES section       |  Source identifiers (filenames, tags).
//   +-----------------------+
//   | TYPES section         |  Interned type table.
//   +-----------------------+
//   | ENCODINGS section     |  Encoding kind registry + instances.
//   +-----------------------+
//   | OPS section           |  Op table registry (index -> name).
//   +-----------------------+
//   | LOCATIONS section     |  Location table.
//   +-----------------------+
//   | SOURCE_TRIVIA section |  File-level source presentation.
//   +-----------------------+
//   | SYMBOL_REFERENCES     |  Direct dependency and provider-demand rows.
//   +-----------------------+
//   | RESOURCES section     |  Large blobs: weights, executables, etc.
//   |                       |  (last — keeps dense metadata up front,
//   |                       |  potentially multi-GB data at the end)
//   +-----------------------+
//
// Module prefix:
//
//   [section_count: varint]
//   [value_count: varint]   Total SSA value definitions serialized by symbols
//                           and root-region payloads. Readers may reserve this
//                           capacity before constructing IR.
//   [region_count: varint]  Total serialized regions.
//   [block_count: varint]   Total serialized blocks.
//   [op_count: varint]      Total serialized operations.
//
// The allocation counts are construction hints and validation upper bounds for
// this module. They avoid reader scan-ahead just to size tables, but the reader
// still validates the actual parsed counts against the section/region payloads.
//
// Section directory entry:
//
//   offset  size  field
//   0       2     section_kind (see loom_bytecode_section_kind_t)
//   2       2     flags (see loom_bytecode_section_flags_t)
//   4       4     reserved
//   8       8     offset (from module start)
//   16      8     length (bytes, compressed if section flag set)
//   24      8     uncompressed_length (0 if not compressed)
//
// Total: 32 bytes per section directory entry.
//
// Directory entries are sorted by increasing offset and sections are physically
// laid out in the same order. Readers validate non-overlap in one linear pass:
// each entry's offset must be >= the end of the preceding directory/section,
// and offset + length must be within the containing module. Section kinds must
// not repeat. Unknown section kinds are skipped after the same offset, length,
// and overlap validation.

typedef enum loom_bytecode_section_kind_e {
  LOOM_BYTECODE_SECTION_STRINGS = 0,    // Interned string table.
  LOOM_BYTECODE_SECTION_SOURCES = 1,    // Source identifiers (filenames, tags).
  LOOM_BYTECODE_SECTION_TYPES = 2,      // Interned type table.
  LOOM_BYTECODE_SECTION_ENCODINGS = 3,  // Encoding kind registry + instances.
  LOOM_BYTECODE_SECTION_OPS = 4,        // Op table registry (index -> name).
  LOOM_BYTECODE_SECTION_LOCATIONS = 5,  // Location table.
  LOOM_BYTECODE_SECTION_SYMBOLS = 6,    // Symbol table with full metadata.
  LOOM_BYTECODE_SECTION_IR = 7,  // Function bodies: ops, blocks, regions.
  LOOM_BYTECODE_SECTION_RESOURCES =
      8,  // Large binary blobs: compiled executables,
          // embedded weights, constant tensors.
          // Aligned, seekable, mmap-friendly.
          // Referenced by symbols and op attributes.
  LOOM_BYTECODE_SECTION_SOURCE_TRIVIA =
      9,  // Optional module-owned source presentation.
  LOOM_BYTECODE_SECTION_SYMBOL_REFERENCES =
      10,  // Per-symbol dependency and abstract-provider demands.
} loom_bytecode_section_kind_t;

#define LOOM_BYTECODE_SECTION_COUNT 11

// ==========================================================================
// SOURCE_TRIVIA section
// ==========================================================================
//
// Optional module-owned source presentation that is not attached to an
// operation or block. The file header uses the ordinary source-trivia encoding
// with a required zero leading-blank-line bit:
//
//   [file_header: source_trivia]

// ==========================================================================
// Reader validation requirements
// ==========================================================================
//
// The reader MUST validate all untrusted data before use. A .loombc
// file may be malicious. The following checks are mandatory:
//
// Offset/length validation (use iree checked-math helpers):
//   - offset + length must not overflow uint64.
//   - offset >= end of the preceding header, prefix, and directory.
//   - offset + length <= containing region size (file for modules,
//     module for sections).
//   - Section directory entries must be sorted by offset with no duplicates.
//   - Sections must not overlap. Because entries are offset-sorted this is a
//     linear previous-end check, not an O(N^2) interval comparison.
//
// Varint validation:
//   - Reject overlong LEB128 encodings (value fits in fewer bytes
//     than used). Prevents bypassing size heuristics.
//   - Bound-check every byte read against the section/file end.
//     A varint that hits EOF without clearing the continuation bit
//     is a parse error, not a segfault.
//   - Count fields (string_count, type_count, etc.) must be checked
//     against the remaining section bytes before allocating.
//     Reject if count * min_entry_size > remaining_bytes.
//
// Count limits (can be increased in future versions):
//   - Max strings per module: 16M (2^24)
//   - Max types per module: 64K (2^16)
//   - Max ops per module: 16M (2^24)
//   - Max symbols per module: 64K (2^16)
//   - Max resources per module: 64K (2^16)
//   - Max string length: 16M bytes (2^24)
//   - Max locations per module: 16M (2^24)
//
// Determinism:
//   - All alignment padding bytes MUST be zero.
//   - Producer string is informational only; identical inputs must
//     produce identical output when --stamp is not set.
//   - File paths in locations/sources should be relative by default
//     (not absolute) for CAS-friendly deterministic artifacts.
//
// Little-endian only. Big-endian hosts are not supported.

// ==========================================================================
// Variable-length integer encoding
// ==========================================================================
//
// Varints are used throughout for compact integer encoding.
// Encoding: LEB128 (same as DWARF, protobuf, MLIR bytecode).
//
//   value 0-127:     1 byte   (high bit clear)
//   value 128-16383: 2 bytes  (high bit set, continue)
//   ... up to 10 bytes for uint64.
//
// Signed varints use zigzag encoding:
//   encoded = (value << 1) ^ (value >> 63)

// ==========================================================================
// STRINGS section
// ==========================================================================
//
// Interned string table. All strings in the module are deduplicated
// here and referenced by varint index elsewhere.
//
//   [string_count: varint]
//   For each string:
//     [length: varint]
//     [utf8_data: length bytes]
//
// Strings are indexed 0..string_count-1. String 0 is reserved as the empty
// string so value-definition name_id fields can use 0 as "no SSA name".
// The remaining order is determined by the writer, typically insertion order
// during IR numbering.

// ==========================================================================
// SOURCES section
// ==========================================================================
//
// Source identifiers for the location table. Same format as STRINGS but stored
// separately so location provenance stays distinct from IR string data. Source
// IDs are module-local, and linking/remapping interns referenced source names
// into the destination module.
//
//   [source_count: varint]
//   For each source:
//     [length: varint]
//     [utf8_data: length bytes]
//
// Source spellings are unique. Their canonical order is the writer's module
// source-ID order so validated bytecode ordinals can materialize by identity.

// ==========================================================================
// TYPES section
// ==========================================================================
//
// Interned SSA-independent type table. Entries are complete types, serialized
// independently of their runtime representation. Every child type reference,
// including TYPE attributes nested in parameters, names an earlier entry.
// Unbound dynamic dimensions are representable but carry no SSA identity.
// Types with any transitive SSA dependency live in the scoped records below,
// not as unbound templates in this table.
//
//   [type_count: varint]
//   For each type:
//     [kind: byte]
//       0 = none, 1 = scalar, 2 = tile, 3 = tensor, 4 = unassigned,
//       5 = function, 6 = dialect, 7 = encoding, 8 = pool,
//       9 = vector, 10 = view, 11 = buffer, 12 = register,
//       13 = storage, 14 = parameterized, 15 = group, 16 = reference
//     (SCALAR: [element_type: byte])
//     (TILE/TENSOR/VECTOR/VIEW:
//       [element_type: byte]
//       (VIEW with element_type NONE: [reference_element_type_index: varint])
//             Names a prior exact ref/ptr type. Other views inline a scalar
//             kind.
//       [rank: byte]
//       [encoding_attachment: byte]
//             0 = none.
//             1 = static (instance index follows).
//             Must be 0 for VECTOR.
//       [encoding_instance: varint] (0 = none, else 1-based instance index)
//       (VIEW only: [access_alignment: byte])
//             0 = natural physical scalar alignment; otherwise a positive
//             power of two no larger than that natural alignment. Reference
//             views require zero; their cell geometry is target-selected.
//       For each dim (rank times):
//         [is_dynamic: byte]      (0 = static, 1 = dynamic)
//         (if static: [size: varint]))
//     (FUNCTION:
//       [arg_count: varint]
//       [result_count: varint]
//       For each arg/result: [type_index: varint])
//     (DIALECT:
//       [name_id: varint]         (string table index)
//       [param_count: varint]
//       For each param: [type_index: varint])
//     (ENCODING:
//       [role: byte]                (loom_bytecode_encoding_role_t))
//     (POOL: no additional data)
//     (ERROR: no additional data)
//     (GROUP:
//       [rank: byte]
//       For each dim (rank times):
//         [is_dynamic: byte]        (0 = static, 1 = dynamic)
//         (if static: [size: varint]))
//     (REGISTER:
//       [payload0: varint]          (target-owned register payload word)
//       [payload1: varint]          (target-owned register payload word)
//       [has_value_type: byte]      (0 = absent, 1 = present)
//       (if present: [value_type_index: varint]))
//     (STORAGE:
//       [space: byte]               (loom_bytecode_storage_space_t))
//     (PARAMETERIZED:
//       [family_name_id: varint]
//       [present_parameter_count: varint]
//       For each present parameter in declaration order:
//         [parameter_name_id: varint]
//         [value_kind: byte]
//         [value_data: ...])
//     (REFERENCE:
//       [ownership: byte]          (0 = owning ref, 1 = borrowed ptr)
//       [namespace_id: varint]      (external provider namespace in STRINGS)
//       [name_id: varint]           (exact payload name in STRINGS)
//       [declaration_name_id: varint]) (local symbol name in STRINGS)
//
// Parameterized type family and parameter names are stable public identities.
// Dense descriptor pointers and declaration-order slot ordinals never
// serialize. TYPE parameter payloads reference earlier TYPES entries so the
// table remains topologically materializable.
//
// Managed reference identity is ownership plus the external namespace/name.
// The declaration name retains readable source and dependency closure without
// participating in equality. Both key fields must agree with the declaration's
// symbol type contract; validation establishes this before type interning can
// canonicalize aliases. Providers and their payload layouts are not needed to
// read, compare, or link these types.

// ==========================================================================
// Scoped type uses
// ==========================================================================
//
// Function signatures, global declaration-local values, and root-region
// payloads each own an independent SSA numbering and completed-type sequence.
// Nested regions share their root payload's scope. A value definition or TYPE
// attribute in an SSA scope carries a complete type use:
//
//   [reference: varint]
//   [extension_length: varint]
//   [extension: extension_length bytes]
//
// An SSA-independent use has reference = TYPES index << 1 and no extension.
// An SSA-dependent use has reference = 1 and a bounded extension:
//
//   [new_type_count: varint]
//   For each new type in child-before-parent order:
//     [complete_type: ...]
//   [root_ordinal_plus1: varint]
//
// Each new type appends to the scope's completed-type sequence. The root names
// any completed entry, including one emitted by an earlier use. Reusing an
// entry therefore emits zero new types. An extension is consumed exactly;
// neither an unbound template nor a separate binding overlay is serialized.
// Readers construct canonical final types as records complete, and may release
// record scratch immediately. Completed identities remain valid for the scope.
//
// Child references within a complete record are tagged varints:
//   even: TYPES index << 1.
//   odd:  (prior completed ordinal << 1) | 1.
// Every child is already complete. TYPE attributes nested within a complete
// PARAMETERIZED record use this child reference directly, with no extension.
// TYPE attributes outside any SSA scope use an untagged TYPES index instead.
//
// Complete records use the same one-byte kind tags as TYPES. Remaining fields
// are varints unless stated otherwise:
//
//   TILE/TENSOR/VECTOR/VIEW:
//     element_type, rank, encoding_attachment, encoding_reference.
//     VIEW with element_type NONE inserts an untagged static TYPES index after
//     element_type. It must name an exact ref/ptr type, independent of SSA
//     scope. Attachment 0 requires reference 0; attachment 1 names a one-based
//     static ENCODINGS instance; attachment 2 names a zero-based SSA value in
//     scope. VECTOR requires attachment 0. VIEW then carries access_alignment
//     (0 = natural, otherwise reduced). For each dimension: is_dynamic,
//     dimension_payload. A static payload is its size. A dynamic payload is 0
//     for an unbound dimension, otherwise the scope-local SSA value number
//     plus 1.
//   POOL:
//     Dynamic block-size SSA value number plus 1, or 0 if unbound.
//   GROUP:
//     rank, then is_dynamic and dimension_payload for each dimension. A
//     static payload is its size. A dynamic payload is 0 for an unbound
//     dimension, otherwise the scope-local SSA value number plus 1.
//   FUNCTION:
//     arg_count, result_count, then one child reference per argument/result.
//     Each count is at most UINT16_MAX.
//   DIALECT:
//     name_id (STRINGS ordinal), param_count, then child references.
//     The name ordinal has STRINGS width; param_count is at most UINT16_MAX.
//   REGISTER:
//     payload0, payload1, value_type child reference.
//     The semantic value type is always present in a scoped register record.
//   PARAMETERIZED:
//     Family/parameter names and attribute payloads as in TYPES, except TYPE
//     attributes use completed child references and predicates use this scope.
//
// A signature reserves all its workload, argument, and result identities before
// decoding their types. A global reserves all declaration-local identities.
// A root payload reserves each block-argument or operation-result group before
// decoding that group's types. Type bindings may name later members of their
// own definition group, but never an identity in another SSA scope.

// ==========================================================================
// ENCODINGS section
// ==========================================================================
//
// Encoding family registry and parameterized instances.
//
// Families are registered by name. The reader looks up each name in the
// runtime's encoding vtable registry. Unknown families are errors.
//
// Instance parameters are canonical named attributes, using the same
// attribute payload encoding as IR op attrs and text-format `#family<...>`
// spellings. The context vtable validates and interprets those attrs at
// runtime; it does not own a family-private bytecode blob parser.
//
// Parameter names are encoded in canonical key spelling order, with no
// duplicates, recursively for any nested DICT attribute values. Readers
// must reject malformed order/duplicates instead of repairing them; writers
// emit the in-memory canonical order directly.
//
// Each instance records the completed TYPES prefix available to its parameters.
// Prefix counts are monotonic and bounded by the declared type count. Readers
// complete those types using only prior encoding instances, then publish this
// encoding. Remaining types follow the final instance. This forward merge
// preserves acyclic type/encoding dependencies without reconstructing a graph.
// Retained encoding entry ranges start after the prefix count: selected loading
// already has validated dependency order and decodes only reached payloads.
//
//   [encoding_family_count: varint]
//   For each encoding family:
//     [name_id: varint]       (string table index: "q6_k", "q8_0", etc.)
//
//   [instance_count: varint]
//   For each instance:
//     [type_prefix_count: varint] (completed TYPES prefix)
//     [family_index: varint]     (index into the family list above)
//     [alias_string_id_plus1: varint]
//                              0 = no alias.
//                              N > 0: alias string is STRINGS[N - 1].
//     [param_count: varint]   (number of named attribute parameters)
//     For each parameter:
//       [name_id: varint]     (string table index: "block", "group_size", etc.)
//       [value_kind: byte]    (same attribute kind bytes as IR section attrs)
//       [value_data: ...]     (kind-specific encoding, same as IR section)

// ==========================================================================
// OPS section
// ==========================================================================
//
// Op kind registry: maps op table indexes to op names.
//
//   [op_count: varint]
//   For each op kind:
//     [name_id: varint]       (string table index: "tile.contract", etc.)
//
// OPS indexes are dense 0..op_count-1. The zero sentinel exists only on
// references in the IR section via op_table_index_plus1; the in-memory compiler
// and the OPS table remain dense. The reader looks up each name in the
// runtime's op vtable registry. Unknown op names are fatal because bytecode is
// not allowed to materialize opaque or half-valid operations.

// ==========================================================================
// LOCATIONS section
// ==========================================================================
//
// Location table. Entry 0 is always kind=NONE (unknown).
//
// LOOM_BYTECODE_LOCATION_MODE_SOURCE_LOCATIONS requires the normal LOCATIONS
// section below. LOOM_BYTECODE_LOCATION_MODE_NO_LOCATIONS omits this section
// entirely and requires every op location reference to be 0.
// LOOM_BYTECODE_LOCATION_MODE_FULL_LOCATIONS uses this section plus an
// extension payload carrying per-field spans; that extension is reserved until
// both writers and readers can produce and consume it completely.
//
// Locations are serialized with their own byte layout (not overlaid
// on runtime structs). The reader constructs runtime location entries
// from the bytecode data.
//
//   [location_count: varint]
//   For each location:
//     [kind: byte]   (0=none, 1=file, 2=fused, 3=opaque, 4=tagged)
//     [flags: byte]
//     (FILE:
//       [source_index: varint]  (index into SOURCES section)
//       [start_line: varint]
//       [start_col: varint]
//       [end_line: varint]
//       [end_col: varint])
//     (FUSED:
//       [child_count: varint]
//       For each child: [location_index: varint])
//     (OPAQUE:
//       [source_index: varint]  (tag: "torch", "jax", etc.)
//       [data_length: varint]
//       [data: bytes])
//     (TAGGED:
//       [tag: varint]
//       [child_location_index: varint]  (0 if no child)
//       [data_length: varint]
//       [data: bytes])

// ==========================================================================
// SYMBOLS section
// ==========================================================================
//
// The symbol table is the linker's primary data structure. Every
// module-level named entity (function, global, executable, record) has an
// entry here with full metadata — enough for linking without touching the IR
// section.
//
// The section header contains import and export offset tables that
// let the linker iterate just the imports or exports without
// scanning all N symbols. Each offset is a byte offset from the
// start of the symbol entries to that symbol's data, enabling
// O(1) access to any import or export.
//
// Section layout:
//
//   [symbol_count: varint]
//   [import_count: varint]
//   [export_count: varint]
//   [root_region_payload_count: varint]
//   // Import offset table: byte offsets to import symbol entries.
//   For each import (import_count times):
//     [symbol_entry_offset: uint64]
//   // Export offset table: byte offsets to export symbol entries.
//   For each export (export_count times):
//     [symbol_entry_offset: uint64]
//   // Symbol entries follow.
//
// Imports: A symbol with LOOM_BYTECODE_SYMBOL_FLAG_IMPORT set is a
// forward declaration of a symbol defined in another module.
// The linker resolves (source_module_id, source_symbol_id) against
// exports from other modules. The import carries full signature
// metadata for verification during linking.
//
// Exports: A symbol with LOOM_BYTECODE_SYMBOL_FLAG_EXPORT set. Public
// definitions are exports, as are private func-like definitions with an
// explicit export contract. The export offset table lets the linker enumerate
// available symbols without scanning private internals or decoding attributes.
//
// Source trivia: every [source_trivia: varint] scalar packs the following
// leading-comment count in bits 1 and above and a leading-blank-line bit in
// bit 0. The comment count is therefore source_trivia >> 1. Writers
// canonicalize any authored run of empty lines to the single retained bit.
// Nonempty comment_data begins with the conventional single ASCII space after
// the // marker. In-memory comment payloads omit that separator: writers add
// exactly one and readers remove exactly one while retaining any additional
// indentation. Empty comments have zero-length comment_data. File-header
// payloads may end with LF to preserve a blank line between comment paragraphs.
//
// Symbol entry format:
//
//   [name_id: varint]
//   [kind: byte]            (FUNC_DEF=0, FUNC_DECL=1,
//                            TEMPLATE_DECL=2, TEMPLATE_DEF=3,
//                            TEMPLATE_UKERNEL=4, GLOBAL=5,
//                            EXECUTABLE=6, RECORD=7)
//   [visibility: byte]      (PUBLIC=0, PRIVATE=1)
//   [flags: u16]            (see loom_bytecode_symbol_flag_bits_e)
//   [location_id: varint]   Defining op's LOCATIONS index; zero if unknown or
//                           when the file uses no_locations mode.
//
//   // Import metadata. Present when LOOM_BYTECODE_SYMBOL_FLAG_IMPORT is
//   // set in flags. Identifies the source module and symbol name
//   // for cross-module linking.
//   (if LOOM_BYTECODE_SYMBOL_FLAG_IMPORT set:
//     [source_module_id: varint]  (string table index: module name)
//     [source_symbol_id: varint]) (string table index: symbol name
//                                  in the source module — may differ
//                                  from name_id for import aliasing; presence
//                                  in text is preserved by
//                                  LOOM_BYTECODE_SYMBOL_FLAG_IMPORT_SYMBOL)
//
//   For FUNC_DEF / FUNC_DECL / TEMPLATE_DECL / TEMPLATE_DEF /
//       TEMPLATE_UKERNEL:
//     [def_op_table_index_plus1: varint]
//                         0 is invalid. N > 0 means the defining func-like op
//                         name is OPS[N - 1]. The symbol kind is semantic
//                         linkage metadata; this op reference preserves the
//                         exact dialect op used to define the symbol.
//     [source_trivia: varint]
//     For each leading comment attached to the symbol op:
//       [comment_length: varint]
//       [comment_data: comment_length bytes]  bytes after the leading // marker
//     [calling_convention: byte]
//     [effect_contract: byte]
//     [kernel_workload_arg_count: varint]
//                         Workload signature count for symbols implementing
//                         the kernel interface; zero for ordinary functions.
//     [arg_count: varint]
//     [result_count: varint]
//     For each kernel workload arg:
//       [name_id: varint]       0 = no SSA name; otherwise STRINGS id.
//       [type_use: ...]         Complete type in the signature SSA scope.
//     For each arg:
//       [name_id: varint]       0 = no SSA name; otherwise STRINGS id.
//       [type_use: ...]         Complete type in the signature SSA scope.
//     For each result:
//       [is_tied: byte]
//       [name_id: varint]       0 = no SSA name; otherwise STRINGS id.
//       [type_use: ...]         Complete type in the signature SSA scope.
//       (if tied: [tied_operand_index: varint])
//     [tied_result_count: varint]
//     [predicate_count: varint]
//     For each predicate:
//       [kind: byte]       loom_predicate_kind_t byte value
//       [arg_count: byte]
//       For each arg:
//         [tag: byte]      (1=value, 2=const, 3=f64)
//         (VALUE:   [value_ref: varint] signature-local value number)
//         (CONST:   [value: signed_varint])
//         (F64:     [value_bits: u64 little-endian] IEEE 754 binary64)
//
//     // Template-provider metadata. Present for template.def and
//     // template.ukernel operations.
//     (if defining op declares implements:
//       [template_family: varint]     (string table index)
//       [priority: varint])            0 when the op has no priority field
//
//     [attr_count: varint]      Present attributes except the identity symbol
//                               attr and shared function metadata attrs:
//                               visibility, cc, effect_contract, predicates,
//                               import attrs, implements, and priority.
//     For each present function-specific attribute:
//       [key_id: varint]
//       [value_kind: byte]
//       [value_data: ...]
//
//     // Independently bounded root-region payloads in declared region-slot
//     // order. Definitions may therefore project one structural region
//     // without reading or validating bytes owned by another region.
//     [root_region_payload_count: varint]
//     For each root region payload:
//       [region_index: byte]
//       [ir_offset: u64]    (from IR section start)
//       [ir_length: u32]
//
//   For GLOBAL symbols:
//     [def_op_table_index_plus1: varint]
//                         0 is invalid. N > 0 means the defining global op
//                         name is OPS[N - 1]. The op must define a GLOBAL
//                         symbol and have no operands or regions.
//     [source_trivia: varint]
//     For each leading comment attached to the symbol op:
//       [comment_length: varint]
//       [comment_data: comment_length bytes]  bytes after the leading // marker
//     [result_count: varint]    Number of defining op results. The first
//                               result_count local values are assigned to the
//                               defining op.
//     [local_value_count: varint]
//                               Declaration-local values used by result types
//                               and predicate attrs. Must be >= result_count.
//     For each declaration-local value:
//       [name_id: varint]       0 = no SSA name; otherwise STRINGS id.
//       [type_use: ...]         Complete type in the global's local SSA scope.
//     [attr_count: varint]      Present attributes except the identity symbol
//                               attr, which is reconstructed from name_id.
//     For each present non-identity attribute:
//       [key_id: varint]
//       [value_kind: byte]
//       [value_data: ...]
//
//   For EXECUTABLE symbols:
//     // Compiled device code and target metadata are referenced through
//     // op attributes and RESOURCES payloads. The symbol table itself carries
//     // only the common symbol header fields for EXECUTABLE entries today.
//
//   For RECORD symbols:
//     [def_op_table_index_plus1: varint]
//                         0 is invalid. N > 0 means the defining record op
//                         name is OPS[N - 1]. The op must define a RECORD
//                         symbol and have no operands or results. It may have
//                         one fixed body region.
//     [source_trivia: varint]
//     For each leading comment attached to the symbol op:
//       [comment_length: varint]
//       [comment_data: comment_length bytes]  bytes after the leading // marker
//     [attr_count: varint]      Present attributes except the identity symbol
//                               attr, which is reconstructed from name_id.
//     For each present non-identity attribute:
//       [key_id: varint]
//       [value_kind: byte]
//       [value_data: ...]
//     [root_region_payload_count: varint]
//     For each root region payload:
//       [region_index: byte]
//       [ir_offset: u64]    (from IR section start)
//       [ir_length: u32]

// ==========================================================================
// SYMBOL_REFERENCES section
// ==========================================================================
//
// Canonical dependency metadata used to plan a selected symbol closure without
// reading IR bodies. Dependency targets and abstract provider demands are
// direct SYMBOLS ordinals.
//
// Rows preserve every dependency occurrence and contract demand in
// deterministic analysis order; repeated targets and families are valid.
// Closure planners use dense selection bitmaps to coalesce repeated work while
// traversing only reached rows.
//
// The module dependency row contains references owned by module-level records,
// such as static encoding metadata. The following symbol rows are in SYMBOLS
// ordinal order, including empty rows for symbols with no outgoing edges.
//
// Section layout:
//
//   [symbol_count: varint]
//   [total_dependency_count: varint]
//   [total_template_demand_count: varint]
//   [module_dependency_count: varint]
//   For each module dependency:
//     [source_root_region_index_plus_one: varint] (must be zero)
//     [target_symbol_index: varint]
//     [dependency_contract: varint]
//   For each symbol in SYMBOLS ordinal order:
//     [dependency_count: varint]
//     For each dependency:
//       [source_root_region_index_plus_one: varint]
//       [target_symbol_index: varint]
//       [dependency_contract: varint]
//     [template_demand_count: varint]
//     For each abstract provider demand:
//       [source_root_region_index_plus_one: varint]
//       [family_symbol_index: varint]

// ==========================================================================
// IR section
// ==========================================================================
//
// Root-region payloads: the actual operations, blocks, and nested regions
// attached to one declared region slot of a function-like or record symbol.
// Every root region is an independent byte range named by its symbol-table
// entry. This permits structural projections such as a kernel launch
// configuration to remain body-blind to the kernel implementation region.
//
// Within one root-region payload:
//
// Value definition groups are reserved before their individual definitions are
// decoded. Dynamic dim and SSA encoding bindings may therefore reference any
// value in the current block-argument, op-result, or function-signature group,
// including co-results that appear later in the byte stream. Ordinary operands
// and predicate value args still reference only values defined by earlier
// definition groups.
//
//   [value_count: varint]   Region-local SSA values defined by block args
//                           and operation results in this payload.
//   [region_count: varint]  Regions in this payload, including nested regions.
//   [block_count: varint]   Blocks in this payload, including nested regions.
//   [op_count: varint]      Live operations in this payload, including nested
//                           regions.
//   [source_flags: varint]  loom_region_source_flags_t presentation bits.
//   [block_count: varint]
//   For each block:
//     [has_label: byte]
//     (if has_label: [label_id: varint])
//     [source_trivia: varint]
//     For each leading comment attached to the block label:
//       [comment_length: varint]
//       [comment_data: comment_length bytes]  bytes after the leading // marker
//     [arg_count: varint]
//     For each block arg (these DEFINE SSA values):
//       [name_id: varint]       0 = no SSA name; otherwise STRINGS id.
//       [type_use: ...]         Complete type in the root payload's SSA scope.
//     [op_count: varint]
//     For each op:
//       [op_table_index_plus1: varint]
//                              0 is invalid for operation records.
//                              N > 0: op name is OPS[N - 1].
//       [instance_flags: byte]  Per-op-instance flags. Zero for ops without a
//                               Flags format element.
//       [location_id: varint]
//       [source_trivia: varint]
//       For each leading comment attached to the op:
//         [comment_length: varint]
//         [comment_data: comment_length bytes] bytes after the leading //
//         marker
//       [operand_count: varint]
//       For each operand (these REFERENCE existing SSA values):
//         [value_ref: varint]   (just the value ref, no type info)
//       For ops with LOOM_OP_VTABLE_SEGMENTED_OPERANDS:
//         For each operand descriptor:
//           [segment_count: varint]
//       [successor_count: varint]
//       For each successor:
//         [block_index: varint]  Region-local index of the target block.
//       [result_count: varint]
//       For each result (these DEFINE SSA values):
//         [name_id: varint]     0 = no SSA name; otherwise STRINGS id.
//         [type_use: ...]       Complete type in the root payload's SSA scope.
//       [tied_result_count: varint]
//       For each tied result:
//         [result_index: varint]
//         [operand_index: varint]
//       [attr_count: varint]     (present attributes only; absent optional
//                                op attribute slots are omitted)
//       For each present attribute:
//         [key_id: varint]
//         [value_kind: byte]
//         [value_data: ...]
//
// DICT attribute value_data is encoded recursively as:
//   [entry_count: varint]
//   For each entry:
//     [key_id: varint]
//     [value_kind: byte]
//     [value_data: ...]
//
// Dict entries MUST be stored in canonical key spelling order, with no
// duplicate keys, recursively for nested dict values. Canonical order is
// defined by the decoded UTF-8 key string, not by numeric key_id values.
// Readers should verify this with a one-pass previous-key comparison and
// reject `current_key <= previous_key`; writers trust canonical IR and emit
// entries as-is without re-sorting.
//
// Attribute value_kind bytes are dense wire tags, not loom_attr_kind_t enum
// values: 0=I64, 1=F64, 2=STRING, 3=BOOL, 4=ENUM, 5=I64_ARRAY, 6=SYMBOL,
// 7=TYPE, 8=PREDICATE_LIST, 9=DICT, 10=ENCODING, 11=BYTES,
// 12=SCOPED_ENUM, 13=ENUM_ARRAY, 14=PARAMETERIZED,
// 15=PARAMETERIZED_ARRAY, 16=SIGNED_ENUM_SET, 17=SYMBOL_ARRAY,
// 18=SYMBOL_SET, 19=STRING_ARRAY, 20=UTF8, 21=F64_ARRAY. PREDICATE_LIST uses
// the function metadata predicate encoding above, with VALUE references in
// the enclosing SSA scope. ABSENT is never encoded as a payload value.
// TYPE value_data follows the Scoped type uses contract above: a
// complete type use in SSA scopes, a completed child reference inside a scoped
// record, or an untagged TYPES index in module-level metadata. ENUM value_data
// is the raw uint8 case ordinal; bytecode readers preserve it without
// consulting enum case tables so open enum attrs can survive tools whose op
// tables do not yet name the ordinal. Closed enum policy remains a verifier
// contract. BYTES value_data is [byte_length: varint] followed by that many
// uninterpreted bytes. UTF8 uses the same layout, with a valid UTF-8 payload.
// Neither form adds a terminator; the distinct tags retain the authored form
// even for empty payloads. SCOPED_ENUM value_data is a STRINGS table index
// naming the stable key in the representation contract selected by the
// enclosing function. Dense runtime ordinals are never serialized. ENUM_ARRAY
// value_data is [element_count: varint] followed by that many raw uint8 stable
// enum values. It is valid only for descriptor-backed fields; generic
// dictionary entries cannot carry it. SIGNED_ENUM_SET value_data is
// [word_count: byte] followed by |word_count| little-endian positive uint64
// words and then |word_count| little-endian negative uint64 words. The
// partitions must be disjoint and canonically trimmed. It is valid only for
// closed descriptor-backed enum fields. PARAMETERIZED value_data is encoded as:
//   [family_name_id: varint]
//   [present_parameter_count: varint]
//   For each present parameter in declaration order:
//     [parameter_name_id: varint]
//     [value_kind: byte]
//     [value_data: ...]
// Family and parameter names are stable public identities in STRINGS. Dense
// context-local family kinds and declaration-order slot ordinals never
// serialize. Optional absent slots are omitted; present empty values retain a
// payload and therefore remain distinct from absence.
// PARAMETERIZED_ARRAY value_data is encoded as:
//   [element_count: varint]
//   For each element in order:
//     [PARAMETERIZED value_data: ...]
// The enclosing kind proves that every element is parameterized, so elements
// do not carry a redundant attribute-kind byte. Empty arrays require a
// descriptor-backed field to distinguish them from other aggregate kinds.
// SYMBOL_ARRAY value_data is encoded as:
//   [element_count: varint]
//   For each element in order:
//     [symbol_name_id: varint]
// Symbol names are stable identities in STRINGS; context-local symbol ordinals
// never serialize. Ordering and duplicate references are preserved. Empty
// arrays require a descriptor-backed field to provide the element interface
// and reference role.
// SYMBOL_SET value_data has the same element encoding as SYMBOL_ARRAY. Names
// MUST be stored in strict decoded UTF-8 byte order with no duplicates.
// Readers reject noncanonical order; writers trust canonical IR and emit
// references as-is.
// STRING_ARRAY value_data:
//       [count: varint]
//       [string_id: varint] repeated count times
// Ordering and duplicate strings are preserved.
// F64_ARRAY value_data:
//       [count: varint]
//       [value_bits: u64 little-endian] repeated count times
// Exact IEEE 754 binary64 carrier bits, ordering, and duplicates are preserved.
//       [region_count: varint]
//       For each region:
//         (recursive: source_flags, block_count, blocks...)
//
// Region source_flags directly encode loom_region_source_flags_t. They retain
// authored presentation choices without changing program semantics. Readers
// MUST reject bits not defined by the current bytecode version.

typedef enum loom_bytecode_attr_kind_e {
  LOOM_BYTECODE_ATTR_I64 = 0,
  LOOM_BYTECODE_ATTR_F64 = 1,
  LOOM_BYTECODE_ATTR_STRING = 2,
  LOOM_BYTECODE_ATTR_BOOL = 3,
  LOOM_BYTECODE_ATTR_ENUM = 4,
  LOOM_BYTECODE_ATTR_I64_ARRAY = 5,
  LOOM_BYTECODE_ATTR_SYMBOL = 6,
  LOOM_BYTECODE_ATTR_TYPE = 7,
  LOOM_BYTECODE_ATTR_PREDICATE_LIST = 8,
  LOOM_BYTECODE_ATTR_DICT = 9,
  LOOM_BYTECODE_ATTR_ENCODING = 10,
  LOOM_BYTECODE_ATTR_BYTES = 11,
  LOOM_BYTECODE_ATTR_SCOPED_ENUM = 12,
  LOOM_BYTECODE_ATTR_ENUM_ARRAY = 13,
  LOOM_BYTECODE_ATTR_PARAMETERIZED = 14,
  LOOM_BYTECODE_ATTR_PARAMETERIZED_ARRAY = 15,
  LOOM_BYTECODE_ATTR_SIGNED_ENUM_SET = 16,
  LOOM_BYTECODE_ATTR_SYMBOL_ARRAY = 17,
  LOOM_BYTECODE_ATTR_SYMBOL_SET = 18,
  LOOM_BYTECODE_ATTR_STRING_ARRAY = 19,
  // Same length + payload encoding as BYTES, with validated UTF-8 form.
  LOOM_BYTECODE_ATTR_UTF8 = 20,
  LOOM_BYTECODE_ATTR_F64_ARRAY = 21,
  LOOM_BYTECODE_ATTR_COUNT,
} loom_bytecode_attr_kind_t;

// ==========================================================================
// RESOURCES section
// ==========================================================================
//
// Large binary blobs: compiled executables, embedded weights, constant
// tensors, opaque data. Referenced by index from symbol table entries
// (globals, executables) and op attributes (dense constants).
//
// GLOBAL symbols, EXECUTABLE symbols, and RESOURCES payload references are
// explicit UNIMPLEMENTED holes until their IR contracts settle. Writers must
// fail loud instead of emitting partial resource records.
//
// This section can be very large (GB of model weights). The reader
// mmaps it and accesses by offset rather than loading entirely.
// The section uses a fixed-size directory for O(1) random access
// to any resource by index.
//
// Layout:
//
//   +-----------------------------------------+
//   | loom_bytecode_resource_section_header_t        |  Fixed 8 bytes.
//   +-----------------------------------------+
//   | loom_bytecode_resource_dir_entry_t[entry_count]|  24 bytes each.
//   +-----------------------------------------+
//   | Resource data payloads (aligned)         |
//   +-----------------------------------------+
//
// The header and directory are fixed-size for mmap overlay. The
// reader can cast the section start to the header struct, read
// entry_count, and index directly into the directory array for
// O(1) access to any resource.
//
// Each directory entry stores the byte offset (from section start)
// and length of the resource's data payload. The writer ensures
// each payload starts at the alignment declared in the directory
// entry. The reader uses data_offset to jump directly to the data
// without scanning preceding entries.
//
// All padding bytes between payloads MUST be zero (determinism,
// prevents leaking host memory).

// ==========================================================================
// Linking workflow
// ==========================================================================
//
// Static linking reads only the lightweight sections (STRINGS,
// TYPES, SYMBOLS) from each input module. The IR section is loaded
// only for functions being pulled into the output.
//
//   1. Read SYMBOLS from each input module.
//   2. Resolve: match imports (declarations) to exports (definitions).
//   3. Verify: signatures must be compatible (types, tied, where).
//   4. Compute reachability: from main module's entry points, walk
//      call graph through resolved symbols.
//   5. Load IR only for reachable functions.
//   6. Merge: combine string/type/encoding tables, renumber.
//   7. Internalize: linked symbols become private.
//   8. Write output module.
//
// Recipe pruning: functions with `implements` annotations are live
// as long as the implemented op kind is present in any reachable
// function. After lowering consumes recipes, unmatched ones are DCE'd.
//
// Visibility rules:
//   Archive (merge):  public stays public.
//   Static link:      imported symbols become private.
//   Final link:       only main module's exports stay public.

// ==========================================================================
// Bytecode wire enums
// ==========================================================================
//
// These enums define the byte values used in the bytecode format.
// They are the protocol contract between writers and readers. Internal
// IR enums (loom_type_kind_t, loom_scalar_type_t, etc.) may differ;
// the writer maps internal → wire, the reader maps wire → internal.
//
// Scalar types (loom_scalar_type_t) and these wire values are
// identity-mapped by convention. Both are append-only; do not reorder.

// Type kind byte in the TYPES section. Each type entry begins with
// this byte to identify the type's structure and payload format.
typedef enum loom_bytecode_type_kind_e {
  LOOM_BYTECODE_TYPE_NONE = 0,
  LOOM_BYTECODE_TYPE_SCALAR = 1,
  LOOM_BYTECODE_TYPE_TILE = 2,
  LOOM_BYTECODE_TYPE_TENSOR = 3,
  // Value 4 is intentionally unassigned and must not be reused.
  LOOM_BYTECODE_TYPE_FUNCTION = 5,
  LOOM_BYTECODE_TYPE_DIALECT = 6,
  LOOM_BYTECODE_TYPE_ENCODING = 7,
  LOOM_BYTECODE_TYPE_POOL = 8,
  LOOM_BYTECODE_TYPE_VECTOR = 9,
  LOOM_BYTECODE_TYPE_VIEW = 10,
  LOOM_BYTECODE_TYPE_BUFFER = 11,
  LOOM_BYTECODE_TYPE_REGISTER = 12,
  LOOM_BYTECODE_TYPE_STORAGE = 13,
  // Descriptor-backed type with stable named attribute parameter slots.
  LOOM_BYTECODE_TYPE_PARAMETERIZED = 14,
  LOOM_BYTECODE_TYPE_GROUP = 15,
  // Ownership mode, external key, and module-local declaration name.
  LOOM_BYTECODE_TYPE_REFERENCE = 16,
  // Portable diagnostic value without target-specific type parameters.
  LOOM_BYTECODE_TYPE_ERROR = 17,
} loom_bytecode_type_kind_t;

// Encoding role byte in the TYPES section (ENCODING payload).
// Append-only; do not reorder.
typedef enum loom_bytecode_encoding_role_e {
  LOOM_BYTECODE_ENCODING_ROLE_UNKNOWN = 0,
  LOOM_BYTECODE_ENCODING_ROLE_LAYOUT = 1,
  LOOM_BYTECODE_ENCODING_ROLE_SCHEMA = 2,
  LOOM_BYTECODE_ENCODING_ROLE_STORAGE = 3,
  LOOM_BYTECODE_ENCODING_ROLE_TRANSFORM = 4,
} loom_bytecode_encoding_role_t;

// Storage space byte in the TYPES section (STORAGE payload).
// Append-only; do not reorder.
typedef enum loom_bytecode_storage_space_e {
  LOOM_BYTECODE_STORAGE_SPACE_STACK = 0,
  LOOM_BYTECODE_STORAGE_SPACE_SCRATCH = 1,
  LOOM_BYTECODE_STORAGE_SPACE_PRIVATE = 2,
  LOOM_BYTECODE_STORAGE_SPACE_WORKGROUP = 3,
} loom_bytecode_storage_space_t;

// Encoding/layout attachment discriminator in TILE/TENSOR/VIEW type payloads.
typedef enum loom_bytecode_encoding_attachment_e {
  LOOM_BYTECODE_ENCODING_ATTACHMENT_NONE = 0,
  LOOM_BYTECODE_ENCODING_ATTACHMENT_STATIC = 1,
  LOOM_BYTECODE_ENCODING_ATTACHMENT_SSA = 2,
} loom_bytecode_encoding_attachment_t;

// ==========================================================================
// Code definitions
// ==========================================================================
//
// The structs below describe the on-disk byte layout. They are NOT
// the same as runtime IR types (loom_type_t, loom_value_t, etc.).
// The reader constructs runtime types from bytecode data. The writer
// serializes runtime types into bytecode format. The two layouts can
// evolve independently.
//
// Fixed-size structs (file header, section directory) are used for
// mmap overlays. Variable-length data (types, ops, strings) uses
// varint encoding and is parsed sequentially.

// File header. The producer string follows as a flexible array member.
// Total on-disk size: sizeof(header) + strlen(producer) + 1, padded
// to 8-byte alignment.
typedef struct loom_bytecode_file_header_t {
  // ASCII "LOOM" magic bytes.
  uint8_t magic[LOOM_BYTECODE_MAGIC_LENGTH];
  // Bytecode format version. Readers accept only the current version.
  uint8_t format_version;
  // Source-location payload mode for every module in this file.
  loom_bytecode_location_mode_t location_mode;
  // Number of module directory entries following the padded header.
  uint16_t module_count;
  // Byte length of the file string pool following the module directory.
  uint32_t file_string_pool_length;
  // Reserved for future fixed header fields. Must be zero.
  uint32_t reserved;
  // Null-terminated UTF-8 string identifying the producing tool
  // (e.g., "loom-compile 1.0"). For diagnostics only.
  char producer[];
} loom_bytecode_file_header_t;

// Module directory entry.
typedef struct loom_bytecode_module_dir_entry_t {
  // Byte offset into the file string pool.
  uint32_t name_offset;
  // Length of the module name in bytes.
  uint16_t name_length;
  // Module-level flags.
  loom_bytecode_module_flags_t flags;
  // Absolute byte offset from file start to the module's first byte.
  uint64_t module_offset;
  // Total byte length of the module's data.
  uint64_t module_length;
} loom_bytecode_module_dir_entry_t;

enum loom_bytecode_section_flag_bits_e {
  // Section data is zstd-compressed. The length field holds the
  // compressed size; uncompressed_length holds the original size.
  // RESOURCES sections should NOT be compressed (breaks mmap).
  // Metadata sections (STRINGS, TYPES, OPS, LOCATIONS) may benefit.
  LOOM_BYTECODE_SECTION_FLAG_COMPRESSED = 1u << 0,
};
typedef uint16_t loom_bytecode_section_flags_t;

// Section directory entry within a module.
typedef struct loom_bytecode_section_dir_entry_t {
  // Section kind (loom_bytecode_section_kind_t). Unknown kinds are skipped.
  uint16_t section_kind;
  // Per-section flags (compression, etc.).
  loom_bytecode_section_flags_t flags;
  // Reserved for future section directory fields. Must be zero.
  uint32_t reserved;
  // Byte offset from the module's start.
  uint64_t offset;
  // Byte length. If COMPRESSED flag is set, this is the compressed
  // size; otherwise the raw data size.
  uint64_t length;
  // Original uncompressed size. 0 if section is not compressed.
  uint64_t uncompressed_length;
} loom_bytecode_section_dir_entry_t;

// Symbol kind byte in the SYMBOLS section. These are dense wire values and
// intentionally not equal to loom_symbol_kind_t.
typedef enum loom_bytecode_symbol_kind_e {
  LOOM_BYTECODE_SYMBOL_FUNC_DEF = 0,
  LOOM_BYTECODE_SYMBOL_FUNC_DECL = 1,
  LOOM_BYTECODE_SYMBOL_TEMPLATE_DECL = 2,
  LOOM_BYTECODE_SYMBOL_TEMPLATE_DEF = 3,
  LOOM_BYTECODE_SYMBOL_TEMPLATE_UKERNEL = 4,
  LOOM_BYTECODE_SYMBOL_GLOBAL = 5,
  LOOM_BYTECODE_SYMBOL_EXECUTABLE = 6,
  LOOM_BYTECODE_SYMBOL_RECORD = 7,
  LOOM_BYTECODE_SYMBOL_COUNT_,
} loom_bytecode_symbol_kind_t;

// Symbol visibility byte in the SYMBOLS section.
typedef enum loom_bytecode_symbol_visibility_e {
  LOOM_BYTECODE_SYMBOL_VISIBILITY_PUBLIC = 0,
  LOOM_BYTECODE_SYMBOL_VISIBILITY_PRIVATE = 1,
  LOOM_BYTECODE_SYMBOL_VISIBILITY_COUNT_,
} loom_bytecode_symbol_visibility_t;

// Symbol flags (in the u16 flags field of each symbol entry).
enum loom_bytecode_symbol_flag_bits_e {
  // Symbol is publicly visible (exported). The linker uses this
  // to determine which symbols are available for cross-module
  // references. Matches SYMBOL_FLAG_PUBLIC in the Python IR.
  LOOM_BYTECODE_SYMBOL_FLAG_PUBLIC = 1u << 0,
  // Symbol is an import: declared here, defined in another module.
  // When set, source_module_id and source_symbol_id varints follow
  // the flags field. The linker resolves the import against exports
  // from the named source module.
  LOOM_BYTECODE_SYMBOL_FLAG_IMPORT = 1u << 1,
  // Imported symbol syntax explicitly provided source_symbol_id. When clear,
  // source_symbol_id is still encoded for linker lookup but is the textual
  // default derived from name_id.
  LOOM_BYTECODE_SYMBOL_FLAG_IMPORT_SYMBOL = 1u << 2,
  // Symbol must be preserved by ordinary symbol DCE even when unreachable.
  // Matches SYMBOL_FLAG_RETAIN in the Python IR.
  LOOM_BYTECODE_SYMBOL_FLAG_RETAIN = 1u << 3,
  // Symbol op is a declaration whose contract may be supplied by a provider.
  LOOM_BYTECODE_SYMBOL_FLAG_DECLARATION = 1u << 4,
  // Symbol exists only for test or benchmark tooling.
  LOOM_BYTECODE_SYMBOL_FLAG_TEST_ONLY = 1u << 5,
  // Function metadata contains an explicitly present predicate list. This
  // distinguishes an authored empty list from an absent optional attribute.
  LOOM_BYTECODE_SYMBOL_FLAG_PREDICATES = 1u << 6,
  // Symbol is available for cross-module static linkage. This is independent
  // of source visibility so an explicit export contract can export a private
  // func-like definition without making it a public source symbol.
  LOOM_BYTECODE_SYMBOL_FLAG_EXPORT = 1u << 7,
  // Concrete definition may coalesce with same-named link-once definitions.
  // The producer promises equivalent semantics; linking validates contracts
  // but does not compare definition contents.
  LOOM_BYTECODE_SYMBOL_FLAG_LINK_ONCE = 1u << 8,
};
typedef uint16_t loom_bytecode_symbol_flags_t;

// Resource section header. Fixed-size for mmap overlay.
typedef struct loom_bytecode_resource_section_header_t {
  // Number of resource directory entries following this header.
  uint32_t entry_count;
  // Reserved for future resource-section header fields. Must be zero.
  uint32_t reserved;
} loom_bytecode_resource_section_header_t;

// Resource directory entry. One per resource, stored as a flat array
// immediately after the section header. The reader indexes into this
// array for O(1) access to any resource.
typedef struct loom_bytecode_resource_dir_entry_t {
  // Byte offset from the RESOURCES section start to the resource's
  // data payload. The writer aligns each payload to the declared
  // alignment; the reader jumps directly via this offset.
  uint64_t data_offset;
  // Byte length of the resource data (not including alignment padding).
  uint64_t data_length;
  // Required alignment of the data payload (power of 2, e.g., 64 for
  // cache line, 4096 for page). The writer ensures the data at
  // data_offset satisfies this alignment relative to the section start.
  uint16_t alignment;
  // Reserved for future per-resource fields. Must be zero.
  uint16_t reserved_0;
  // Reserved for future per-resource fields. Must be zero.
  uint32_t reserved_1;
} loom_bytecode_resource_dir_entry_t;

#ifdef __cplusplus
}
#endif

#endif  // LOOM_FORMAT_BYTECODE_FORMAT_H_
