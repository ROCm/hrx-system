// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/spill_file.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

#if defined(IREE_PLATFORM_WINDOWS)
#include <process.h>
#else
#include <dirent.h>
#include <signal.h>
#include <unistd.h>
#endif

#define LOOM_RUNTIME_SPILL_FILE_VERSION 1
#define LOOM_RUNTIME_SPILL_FILE_SUFFIX ".kvspill"
#define LOOM_RUNTIME_SPILL_FILE_PARTIAL_SUFFIX ".tmp"

typedef struct loom_runtime_spill_file_header_t {
  char magic[8];
  uint32_t version;
  uint32_t reserved;
  uint64_t generation;
  uint64_t length;
  uint64_t checksum;
} loom_runtime_spill_file_header_t;

static const char loom_runtime_spill_file_magic[8] = {'L', 'M', 'K', 'V',
                                                      'S', 'P', 'L', '1'};

static uint64_t loom_runtime_spill_checksum(const uint8_t* data,
                                            iree_host_size_t length) {
  uint64_t hash = 14695981039346656037ull;
  for (iree_host_size_t i = 0; i < length; ++i) {
    hash = (hash ^ data[i]) * 1099511628211ull;
  }
  return hash;
}

uint64_t loom_runtime_spill_process_id(void) {
#if defined(IREE_PLATFORM_WINDOWS)
  return (uint64_t)_getpid();
#else
  return (uint64_t)getpid();
#endif
}

// Appends "<escaped name>.s<shard>.p", the part of a file name shared by every
// file of one deployment shard regardless of process and generation.
static iree_status_t loom_runtime_spill_format_owner(
    iree_string_view_t name, uint32_t shard, iree_string_builder_t* builder) {
  for (iree_host_size_t i = 0; i < name.size; ++i) {
    const char c = name.data[i];
    const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '.' || c == '-';
    IREE_RETURN_IF_ERROR(
        safe ? iree_string_builder_append_format(builder, "%c", c)
             : iree_string_builder_append_format(builder, "_%02x",
                                                 (unsigned)(unsigned char)c));
  }
  return iree_string_builder_append_format(builder, ".s%u.p", shard);
}

iree_status_t loom_runtime_spill_file_format_path(
    iree_string_view_t directory, iree_string_view_t name, uint32_t shard,
    uint64_t process_id, uint64_t generation, iree_string_builder_t* builder) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(builder, directory));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "/"));
  IREE_RETURN_IF_ERROR(loom_runtime_spill_format_owner(name, shard, builder));
  return iree_string_builder_append_format(
      builder, "%" PRIu64 ".g%" PRIu64 LOOM_RUNTIME_SPILL_FILE_SUFFIX,
      process_id, generation);
}

iree_status_t loom_runtime_spill_directory_validate(
    iree_string_view_t directory) {
  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  iree_status_t status = iree_string_builder_append_string(&builder, directory);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_format(
        &builder, "/.probe.p%" PRIu64 LOOM_RUNTIME_SPILL_FILE_PARTIAL_SUFFIX,
        loom_runtime_spill_process_id());
  }
  if (iree_status_is_ok(status)) {
    FILE* file = fopen(iree_string_builder_buffer(&builder), "wb");
    if (!file) {
      status = iree_make_status(
          iree_status_code_from_errno(errno),
          "spill directory '%.*s' is not an existing writable directory: %s",
          (int)directory.size, directory.data, strerror(errno));
    } else {
      fclose(file);
      remove(iree_string_builder_buffer(&builder));
    }
  }
  iree_string_builder_deinitialize(&builder);
  return status;
}

iree_status_t loom_runtime_spill_file_write(const char* path,
                                            uint64_t generation,
                                            const uint8_t* data,
                                            iree_host_size_t length) {
  loom_runtime_spill_file_header_t header = {
      .version = LOOM_RUNTIME_SPILL_FILE_VERSION,
      .generation = generation,
      .length = length,
      .checksum = loom_runtime_spill_checksum(data, length),
  };
  memcpy(header.magic, loom_runtime_spill_file_magic, sizeof(header.magic));
  iree_string_builder_t partial;
  iree_string_builder_initialize(iree_allocator_system(), &partial);
  iree_status_t status = iree_string_builder_append_cstring(&partial, path);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(
        &partial, LOOM_RUNTIME_SPILL_FILE_PARTIAL_SUFFIX);
  }
  const char* partial_path = iree_string_builder_buffer(&partial);
  if (iree_status_is_ok(status)) {
    FILE* file = fopen(partial_path, "wb");
    if (!file) {
      status = iree_make_status(iree_status_code_from_errno(errno),
                                "unable to create spill file '%s': %s",
                                partial_path, strerror(errno));
    } else {
      bool ok = fwrite(&header, sizeof(header), 1, file) == 1 &&
                (!length || fwrite(data, length, 1, file) == 1);
      ok = fclose(file) == 0 && ok;
      if (!ok) {
        status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                  "unable to write spill file '%s': %s",
                                  partial_path, strerror(errno));
      }
    }
  }
  if (iree_status_is_ok(status) && rename(partial_path, path) != 0) {
    status = iree_make_status(iree_status_code_from_errno(errno),
                              "unable to publish spill file '%s': %s", path,
                              strerror(errno));
  }
  if (!iree_status_is_ok(status)) {
    remove(partial_path);
  }
  iree_string_builder_deinitialize(&partial);
  return status;
}

iree_status_t loom_runtime_spill_file_read(const char* path,
                                           uint64_t generation,
                                           iree_host_size_t length,
                                           uint8_t* data) {
  FILE* file = fopen(path, "rb");
  if (!file) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "unable to open spill file '%s': %s", path,
                            strerror(errno));
  }
  loom_runtime_spill_file_header_t header;
  iree_status_t status = iree_ok_status();
  if (fread(&header, sizeof(header), 1, file) != 1) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "spill file '%s' is truncated inside its header",
                              path);
  } else if (memcmp(header.magic, loom_runtime_spill_file_magic,
                    sizeof(header.magic)) != 0 ||
             header.version != LOOM_RUNTIME_SPILL_FILE_VERSION) {
    status = iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' has an unrecognized magic or version", path);
  } else if (header.generation != generation || header.length != length) {
    status = iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' belongs to a different snapshot (generation %" PRIu64
        ", length %" PRIu64 "; expected generation %" PRIu64 ", length %" PRIu64
        ")",
        path, header.generation, header.length, generation, (uint64_t)length);
  } else if (length && fread(data, length, 1, file) != 1) {
    status = iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' is truncated: payload shorter than %" PRIu64 " bytes",
        path, (uint64_t)length);
  } else if (fgetc(file) != EOF) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "spill file '%s' has trailing bytes", path);
  } else if (header.checksum != loom_runtime_spill_checksum(data, length)) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "spill file '%s' fails its checksum", path);
  }
  fclose(file);
  return status;
}

iree_status_t loom_runtime_spill_file_remove(const char* path) {
  if (remove(path) != 0 && errno != ENOENT) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "unable to remove spill file '%s': %s", path,
                            strerror(errno));
  }
  return iree_ok_status();
}

#if !defined(IREE_PLATFORM_WINDOWS)

// Matches "<owner><pid>.g<digits>.kvspill[.tmp]" and extracts the pid. The
// digits-then-".g" requirement keeps a name that itself contains ".s<n>.p<m>"
// from matching another deployment's files.
static bool loom_runtime_spill_match_owner(const char* file, const char* owner,
                                           uint64_t* out_process_id) {
  const size_t owner_length = strlen(owner);
  if (strncmp(file, owner, owner_length) != 0) {
    return false;
  }
  const char* cursor = file + owner_length;
  uint64_t process_id = 0;
  const char* digits = cursor;
  while (*cursor >= '0' && *cursor <= '9') {
    process_id = process_id * 10 + (uint64_t)(*cursor - '0');
    ++cursor;
  }
  if (cursor == digits || strncmp(cursor, ".g", 2) != 0) {
    return false;
  }
  cursor += 2;
  digits = cursor;
  while (*cursor >= '0' && *cursor <= '9') {
    ++cursor;
  }
  const size_t suffix_length = strlen(LOOM_RUNTIME_SPILL_FILE_SUFFIX);
  if (cursor == digits ||
      strncmp(cursor, LOOM_RUNTIME_SPILL_FILE_SUFFIX, suffix_length) != 0) {
    return false;
  }
  cursor += suffix_length;
  if (*cursor && strcmp(cursor, LOOM_RUNTIME_SPILL_FILE_PARTIAL_SUFFIX) != 0) {
    return false;
  }
  *out_process_id = process_id;
  return true;
}

static bool loom_runtime_spill_process_is_alive(uint64_t process_id) {
  if (!process_id || process_id > INT32_MAX) {
    return false;
  }
  return kill((pid_t)process_id, 0) == 0 || errno == EPERM;
}

iree_status_t loom_runtime_spill_directory_clean(iree_string_view_t directory,
                                                 iree_string_view_t name,
                                                 uint32_t shard,
                                                 uint64_t process_id) {
  iree_string_builder_t owner;
  iree_string_builder_initialize(iree_allocator_system(), &owner);
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status = loom_runtime_spill_format_owner(name, shard, &owner);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(&path, directory);
  }
  DIR* dir = NULL;
  if (iree_status_is_ok(status)) {
    dir = opendir(iree_string_builder_buffer(&path));
    if (!dir) {
      status = iree_make_status(
          iree_status_code_from_errno(errno),
          "unable to enumerate spill directory '%.*s': %s", (int)directory.size,
          directory.data, strerror(errno));
    }
  }
  struct dirent* entry = NULL;
  while (iree_status_is_ok(status) && dir && (entry = readdir(dir)) != NULL) {
    uint64_t file_process = 0;
    if (!loom_runtime_spill_match_owner(
            entry->d_name, iree_string_builder_buffer(&owner), &file_process) ||
        file_process == process_id ||
        loom_runtime_spill_process_is_alive(file_process)) {
      continue;
    }
    iree_string_builder_reset(&path);
    status = iree_string_builder_append_string(&path, directory);
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_format(&path, "/%s", entry->d_name);
    }
    if (iree_status_is_ok(status)) {
      status =
          loom_runtime_spill_file_remove(iree_string_builder_buffer(&path));
    }
  }
  if (dir) {
    closedir(dir);
  }
  iree_string_builder_deinitialize(&path);
  iree_string_builder_deinitialize(&owner);
  return status;
}

#else

iree_status_t loom_runtime_spill_directory_clean(iree_string_view_t directory,
                                                 iree_string_view_t name,
                                                 uint32_t shard,
                                                 uint64_t process_id) {
  return iree_ok_status();
}

#endif  // !IREE_PLATFORM_WINDOWS

iree_status_t loom_runtime_host_memory_parse_meminfo(
    iree_string_view_t meminfo, uint64_t* out_total_bytes) {
  *out_total_bytes = 0;
  const iree_string_view_t key = IREE_SV("MemTotal:");
  iree_string_view_t rest = meminfo;
  while (rest.size) {
    iree_string_view_t line;
    iree_string_view_split(rest, '\n', &line, &rest);
    if (!iree_string_view_starts_with(line, key)) {
      continue;
    }
    line =
        iree_string_view_trim(iree_string_view_remove_prefix(line, key.size));
    uint64_t kibibytes = 0;
    iree_host_size_t digits = 0;
    while (digits < line.size && line.data[digits] >= '0' &&
           line.data[digits] <= '9') {
      const uint64_t digit = (uint64_t)(line.data[digits++] - '0');
      if (kibibytes > (UINT64_MAX / 1024 - digit) / 10) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "MemTotal exceeds the representable range");
      }
      kibibytes = kibibytes * 10 + digit;
    }
    const iree_string_view_t unit =
        iree_string_view_trim(iree_string_view_remove_prefix(line, digits));
    if (!digits || !iree_string_view_equal(unit, IREE_SV("kB"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "MemTotal is not a size in kB");
    }
    *out_total_bytes = kibibytes * 1024;
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "meminfo text has no MemTotal entry");
}

iree_status_t loom_runtime_host_memory_query(uint64_t* out_total_bytes) {
  *out_total_bytes = 0;
#if defined(IREE_PLATFORM_LINUX)
  FILE* file = fopen("/proc/meminfo", "rb");
  if (!file) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "unable to read /proc/meminfo: %s",
                            strerror(errno));
  }
  char text[4096];
  const size_t size = fread(text, 1, sizeof(text), file);
  fclose(file);
  return loom_runtime_host_memory_parse_meminfo(
      iree_make_string_view(text, size), out_total_bytes);
#else
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "host memory size is only read on Linux");
#endif  // IREE_PLATFORM_LINUX
}

iree_status_t loom_runtime_spill_resolve_ram_budget(
    uint32_t percent, bool has_bytes, uint64_t bytes,
    uint64_t host_memory_bytes, uint64_t* out_budget_bytes) {
  *out_budget_bytes = 0;
  if (has_bytes) {
    *out_budget_bytes = bytes;
    return iree_ok_status();
  }
  if (percent > 100) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "RAM percentage %u exceeds 100", percent);
  }
  if (!host_memory_bytes) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "host memory size is unknown; set an explicit "
                            "byte budget");
  }
  *out_budget_bytes = host_memory_bytes / 100 * percent +
                      host_memory_bytes % 100 * percent / 100;
  return iree_ok_status();
}
