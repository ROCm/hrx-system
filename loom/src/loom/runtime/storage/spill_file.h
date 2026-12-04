// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_SPILL_FILE_H_
#define LOOM_RUNTIME_STORAGE_SPILL_FILE_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Files holding parked K/V outside host memory. Each file is a fixed header
// (magic, version, generation, identity, tag and payload lengths and their
// FNV-1a 64 checksums) followed by the tag and the payload. The tag is the
// owner's description of the parked state; identity names the program,
// weights and state layout that produced it. Files outlive the process that
// wrote them and are found again by a later process of the same prefix and
// shard. They are never synchronized to media, and the header is host-endian.

// Verifies that directory names an existing directory in which files can be
// created and removed.
iree_status_t loom_runtime_spill_directory_validate(
    iree_string_view_t directory);

// Appends the path of one spill file to builder. The name encodes the file
// prefix, shard index and generation, so distinct prefixes, shards and
// snapshots never share a path. Prefix characters outside [A-Za-z0-9.-] are
// escaped so distinct prefixes remain distinct.
iree_status_t loom_runtime_spill_file_format_path(
    iree_string_view_t directory, iree_string_view_t prefix, uint32_t shard,
    uint64_t generation, iree_string_builder_t* builder);

// Identity of the calling process.
uint64_t loom_runtime_spill_process_id(void);

// Writes tag and length bytes of data to path, replacing any existing file.
// The file becomes visible under path only once complete, and a failed write
// leaves no file. A full file system fails with RESOURCE_EXHAUSTED.
iree_status_t loom_runtime_spill_file_write(const char* path,
                                            uint64_t generation,
                                            uint64_t identity,
                                            iree_const_byte_span_t tag,
                                            const uint8_t* data,
                                            iree_host_size_t length);

// Reads exactly length payload bytes from path into data after verifying the
// header, generation, identity, lengths, file size and both checksums.
// Returns DATA_LOSS for a truncated, extended, mislabeled or corrupt file and
// NOT_FOUND when absent; data contents are unspecified on failure.
iree_status_t loom_runtime_spill_file_read(const char* path,
                                           uint64_t generation,
                                           uint64_t identity,
                                           iree_host_size_t tag_length,
                                           iree_host_size_t length,
                                           uint8_t* data);

// What a complete spill file says about itself, read without its payload.
typedef struct loom_runtime_spill_file_info_t {
  uint64_t generation;
  uint64_t identity;
  // Payload bytes.
  uint64_t length;
  // Verified owner tag, allocated from the allocator passed to read_info.
  uint8_t* tag;
  iree_host_size_t tag_length;
} loom_runtime_spill_file_info_t;

// Reads and verifies the header and tag of path. The payload is checked only
// for its length against the file size; its checksum is verified on read.
iree_status_t loom_runtime_spill_file_read_info(
    const char* path, iree_allocator_t host_allocator,
    loom_runtime_spill_file_info_t* out_info);

// Removes path. A missing file is not an error.
iree_status_t loom_runtime_spill_file_remove(const char* path);

// Takes exclusive ownership of prefix and shard in directory for the life of
// the process or until unlock, through a lock file beside the spill files.
// Fails with ALREADY_EXISTS while another process owns them. A no-op returning
// -1 on platforms without file locks.
iree_status_t loom_runtime_spill_directory_lock(iree_string_view_t directory,
                                                iree_string_view_t prefix,
                                                uint32_t shard, int* out_lock);
void loom_runtime_spill_directory_unlock(int lock);

// Calls visit with the path and generation of every complete spill file of
// prefix and shard, and removes their incomplete writes. Files of any other
// prefix or shard are never touched. A no-op on platforms without directory
// enumeration.
iree_status_t loom_runtime_spill_directory_index(
    iree_string_view_t directory, iree_string_view_t prefix, uint32_t shard,
    iree_status_t (*visit)(void* user_data, const char* path,
                           uint64_t generation),
    void* user_data);

// Mixes into identity the sorted names, sizes, modification times and kinds of
// every entry under directory, a few levels deep: an identity of the files a
// model was loaded from that changes when any of them is replaced. Zero starts
// a fresh identity. A no-op on platforms without directory enumeration.
iree_status_t loom_runtime_spill_identity_of_tree(iree_string_view_t directory,
                                                  uint64_t* inout_identity);

// Size of the file system holding directory, in bytes.
iree_status_t loom_runtime_spill_filesystem_query(iree_string_view_t directory,
                                                  uint64_t* out_total_bytes);

// Validates a spill file prefix: one nonempty path component of printable
// ASCII other than "." and "..", without '/' or '\\', at most 128 bytes.
iree_status_t loom_runtime_spill_prefix_validate(iree_string_view_t prefix);

// Extracts the total host memory in bytes from /proc/meminfo-formatted text.
// MemTotal is used rather than MemAvailable so the result does not depend on
// what else is running or on process start order.
iree_status_t loom_runtime_host_memory_parse_meminfo(iree_string_view_t meminfo,
                                                     uint64_t* out_total_bytes);

// Reads the total host memory from the operating system. Unavailable on
// platforms without /proc/meminfo.
iree_status_t loom_runtime_host_memory_query(uint64_t* out_total_bytes);

// Resolves the RAM budget for parked K/V. A explicit byte budget wins;
// otherwise it is percent of host_memory_bytes, which must be nonzero.
iree_status_t loom_runtime_spill_resolve_ram_budget(uint32_t percent,
                                                    bool has_bytes,
                                                    uint64_t bytes,
                                                    uint64_t host_memory_bytes,
                                                    uint64_t* out_budget_bytes);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_SPILL_FILE_H_
