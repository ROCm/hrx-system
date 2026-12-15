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
// (magic, version, generation, payload length, FNV-1a 64 checksum of the
// payload) followed by the payload. The files are a cache of parked state on
// the local machine, not durable storage: they are never synchronized to
// media, and the header is host-endian.

// Verifies that directory names an existing directory in which files can be
// created and removed.
iree_status_t loom_runtime_spill_directory_validate(
    iree_string_view_t directory);

// Appends the path of one spill file to builder. The name encodes the
// deployment name, shard index, owning process and generation, so distinct
// shards, processes and snapshots never share a path. Name characters outside
// [A-Za-z0-9.-] are escaped so distinct names remain distinct.
iree_status_t loom_runtime_spill_file_format_path(
    iree_string_view_t directory, iree_string_view_t name, uint32_t shard,
    uint64_t process_id, uint64_t generation, iree_string_builder_t* builder);

// Identity of the calling process, as encoded in spill file paths.
uint64_t loom_runtime_spill_process_id(void);

// Writes length bytes to path, replacing any existing file. The file becomes
// visible under path only once complete, and a failed write leaves no file.
iree_status_t loom_runtime_spill_file_write(const char* path,
                                            uint64_t generation,
                                            const uint8_t* data,
                                            iree_host_size_t length);

// Reads exactly length bytes from path into data after verifying the header,
// generation, length, file size and checksum. Returns DATA_LOSS for a
// truncated, extended, mislabeled or corrupt file and NOT_FOUND when absent;
// data contents are unspecified on failure.
iree_status_t loom_runtime_spill_file_read(const char* path,
                                           uint64_t generation,
                                           iree_host_size_t length,
                                           uint8_t* data);

// Removes path. A missing file is not an error.
iree_status_t loom_runtime_spill_file_remove(const char* path);

// Removes spill files of this deployment name and shard left by processes
// other than process_id that are no longer running, as well as incomplete
// writes of those processes. Files of live processes are never touched. A
// no-op on platforms without directory enumeration.
iree_status_t loom_runtime_spill_directory_clean(iree_string_view_t directory,
                                                 iree_string_view_t name,
                                                 uint32_t shard,
                                                 uint64_t process_id);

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
