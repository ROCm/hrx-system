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
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

#define LOOM_RUNTIME_SPILL_FILE_VERSION 2
#define LOOM_RUNTIME_SPILL_FILE_SUFFIX ".kvspill"
#define LOOM_RUNTIME_SPILL_FILE_PARTIAL_SUFFIX ".tmp"

typedef struct loom_runtime_spill_file_header_t {
  char magic[8];
  uint32_t version;
  uint32_t reserved;
  uint64_t generation;
  uint64_t identity;
  uint64_t tag_length;
  uint64_t tag_checksum;
  uint64_t length;
  uint64_t checksum;
} loom_runtime_spill_file_header_t;

static const char loom_runtime_spill_file_magic[8] = {'L', 'M', 'K', 'V',
                                                      'S', 'P', 'L', '2'};

static uint64_t loom_runtime_spill_checksum(const uint8_t* data,
                                            iree_host_size_t length) {
  uint64_t hash = 14695981039346656037ull;
  for (iree_host_size_t i = 0; i < length; ++i) {
    hash = (hash ^ data[i]) * 1099511628211ull;
  }
  return hash;
}

static uint64_t loom_runtime_spill_file_size(FILE* file) {
  const long position = ftell(file);
  fseek(file, 0, SEEK_END);
  const long size = ftell(file);
  fseek(file, position, SEEK_SET);
  return size < 0 ? 0 : (uint64_t)size;
}

static iree_status_t loom_runtime_spill_file_read_header(
    FILE* file, const char* path, loom_runtime_spill_file_header_t* header) {
  if (fread(header, sizeof(*header), 1, file) != 1) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "spill file '%s' is truncated inside its header",
                            path);
  }
  if (memcmp(header->magic, loom_runtime_spill_file_magic,
             sizeof(header->magic)) != 0 ||
      header->version != LOOM_RUNTIME_SPILL_FILE_VERSION) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' has an unrecognized magic or version", path);
  }
  if (header->tag_length > IREE_HOST_SIZE_MAX ||
      header->length > IREE_HOST_SIZE_MAX ||
      loom_runtime_spill_file_size(file) !=
          sizeof(*header) + header->tag_length + header->length) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' is truncated or extended past its recorded lengths",
        path);
  }
  return iree_ok_status();
}

uint64_t loom_runtime_spill_process_id(void) {
#if defined(IREE_PLATFORM_WINDOWS)
  return (uint64_t)_getpid();
#else
  return (uint64_t)getpid();
#endif
}

// Appends "<escaped prefix>.s<shard>.g", the part of a file name shared by
// every file of one prefix and shard regardless of generation.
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
  return iree_string_builder_append_format(builder, ".s%u.g", shard);
}

iree_status_t loom_runtime_spill_file_format_path(
    iree_string_view_t directory, iree_string_view_t prefix, uint32_t shard,
    uint64_t generation, iree_string_builder_t* builder) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(builder, directory));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "/"));
  IREE_RETURN_IF_ERROR(loom_runtime_spill_format_owner(prefix, shard, builder));
  return iree_string_builder_append_format(
      builder, "%" PRIu64 LOOM_RUNTIME_SPILL_FILE_SUFFIX, generation);
}

iree_status_t loom_runtime_spill_prefix_validate(iree_string_view_t prefix) {
  bool printable = prefix.size && prefix.size <= 128;
  for (iree_host_size_t i = 0; printable && i < prefix.size; ++i) {
    const char c = prefix.data[i];
    printable = c > ' ' && c < 0x7f && c != '/' && c != '\\';
  }
  if (!printable || iree_string_view_equal(prefix, IREE_SV(".")) ||
      iree_string_view_equal(prefix, IREE_SV(".."))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "spill file prefix '%.*s' must be one path component of 1 to 128 "
        "printable ASCII characters other than '.' and '..', without '/' or "
        "'\\'",
        (int)prefix.size, prefix.data);
  }
  return iree_ok_status();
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
                                            uint64_t identity,
                                            iree_const_byte_span_t tag,
                                            const uint8_t* data,
                                            iree_host_size_t length) {
  loom_runtime_spill_file_header_t header = {
      .version = LOOM_RUNTIME_SPILL_FILE_VERSION,
      .generation = generation,
      .identity = identity,
      .tag_length = tag.data_length,
      .tag_checksum = loom_runtime_spill_checksum(tag.data, tag.data_length),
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
                (!tag.data_length ||
                 fwrite(tag.data, tag.data_length, 1, file) == 1) &&
                (!length || fwrite(data, length, 1, file) == 1);
      int error = ok ? 0 : errno;
      if (fclose(file) != 0 && ok) {
        ok = false;
        error = errno;
      }
      if (!ok) {
        status = iree_make_status(
            error == ENOSPC ? IREE_STATUS_RESOURCE_EXHAUSTED
                            : IREE_STATUS_DATA_LOSS,
            "unable to write spill file '%s': %s", partial_path,
            strerror(error));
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
                                           uint64_t identity,
                                           iree_host_size_t tag_length,
                                           iree_host_size_t length,
                                           uint8_t* data) {
  FILE* file = fopen(path, "rb");
  if (!file) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "unable to open spill file '%s': %s", path,
                            strerror(errno));
  }
  loom_runtime_spill_file_header_t header;
  iree_status_t status =
      loom_runtime_spill_file_read_header(file, path, &header);
  if (iree_status_is_ok(status) &&
      (header.generation != generation || header.identity != identity ||
       header.tag_length != tag_length || header.length != length)) {
    status = iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' belongs to a different snapshot (generation %" PRIu64
        ", length %" PRIu64 "; expected generation %" PRIu64 ", length %" PRIu64
        ")",
        path, header.generation, header.length, generation, (uint64_t)length);
  } else if (iree_status_is_ok(status) &&
             (fseek(file, (long)(sizeof(header) + tag_length), SEEK_SET) != 0 ||
              (length && fread(data, length, 1, file) != 1))) {
    status = iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "spill file '%s' is truncated: payload shorter than %" PRIu64 " bytes",
        path, (uint64_t)length);
  } else if (iree_status_is_ok(status) &&
             header.checksum != loom_runtime_spill_checksum(data, length)) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "spill file '%s' fails its checksum", path);
  }
  fclose(file);
  return status;
}

iree_status_t loom_runtime_spill_file_read_info(
    const char* path, iree_allocator_t host_allocator,
    loom_runtime_spill_file_info_t* out_info) {
  memset(out_info, 0, sizeof(*out_info));
  FILE* file = fopen(path, "rb");
  if (!file) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "unable to open spill file '%s': %s", path,
                            strerror(errno));
  }
  loom_runtime_spill_file_header_t header;
  iree_status_t status =
      loom_runtime_spill_file_read_header(file, path, &header);
  uint8_t* tag = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_uninitialized(
        host_allocator, header.tag_length ? header.tag_length : 1,
        (void**)&tag);
  }
  if (iree_status_is_ok(status) && header.tag_length &&
      fread(tag, header.tag_length, 1, file) != 1) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "spill file '%s' is truncated inside its tag",
                              path);
  }
  if (iree_status_is_ok(status) &&
      header.tag_checksum !=
          loom_runtime_spill_checksum(tag, header.tag_length)) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "spill file '%s' tag fails its checksum", path);
  }
  fclose(file);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, tag);
    return status;
  }
  *out_info = (loom_runtime_spill_file_info_t){
      .generation = header.generation,
      .identity = header.identity,
      .length = header.length,
      .tag = tag,
      .tag_length = header.tag_length,
  };
  return iree_ok_status();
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

// Matches "<owner><digits>.kvspill[.tmp]" and extracts the generation. The
// digits-then-suffix requirement keeps a prefix that itself contains
// ".s<n>.g<m>" from matching another prefix's files.
static bool loom_runtime_spill_match_owner(const char* file, const char* owner,
                                           uint64_t* out_generation,
                                           bool* out_partial) {
  const size_t owner_length = strlen(owner);
  if (strncmp(file, owner, owner_length) != 0) {
    return false;
  }
  const char* cursor = file + owner_length;
  uint64_t generation = 0;
  const char* digits = cursor;
  while (*cursor >= '0' && *cursor <= '9') {
    generation = generation * 10 + (uint64_t)(*cursor - '0');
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
  *out_generation = generation;
  *out_partial = *cursor != 0;
  return true;
}

iree_status_t loom_runtime_spill_directory_lock(iree_string_view_t directory,
                                                iree_string_view_t prefix,
                                                uint32_t shard, int* out_lock) {
  *out_lock = -1;
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status = iree_string_builder_append_string(&path, directory);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&path, "/");
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_format_owner(prefix, shard, &path);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&path, "lock");
  }
  int lock = -1;
  if (iree_status_is_ok(status)) {
    lock = open(iree_string_builder_buffer(&path), O_RDWR | O_CREAT | O_CLOEXEC,
                0644);
    if (lock < 0) {
      status = iree_make_status(iree_status_code_from_errno(errno),
                                "unable to open spill lock '%s': %s",
                                iree_string_builder_buffer(&path),
                                strerror(errno));
    } else if (flock(lock, LOCK_EX | LOCK_NB) != 0) {
      status = iree_make_status(
          IREE_STATUS_ALREADY_EXISTS,
          "spill file prefix '%.*s' shard %u in '%.*s' belongs to another "
          "running process",
          (int)prefix.size, prefix.data, shard, (int)directory.size,
          directory.data);
      close(lock);
      lock = -1;
    }
  }
  iree_string_builder_deinitialize(&path);
  *out_lock = lock;
  return status;
}

void loom_runtime_spill_directory_unlock(int lock) {
  if (lock >= 0) {
    close(lock);
  }
}

static uint64_t loom_runtime_spill_mix(uint64_t hash, const void* data,
                                       iree_host_size_t length) {
  const uint8_t* bytes = data;
  for (iree_host_size_t i = 0; i < length; ++i) {
    hash = (hash ^ bytes[i]) * 1099511628211ull;
  }
  return hash;
}

static int loom_runtime_spill_compare_names(const void* lhs, const void* rhs) {
  return strcmp(*(char* const*)lhs, *(char* const*)rhs);
}

// Mixes the sorted names, sizes, modification times and kinds of every entry
// under path into hash, descending at most depth directory levels.
static iree_status_t loom_runtime_spill_tree_identity(
    iree_string_builder_t* path, int depth, uint64_t* hash) {
  DIR* dir = opendir(iree_string_builder_buffer(path));
  if (!dir) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "unable to read '%s': %s",
                            iree_string_builder_buffer(path), strerror(errno));
  }
  char** names = NULL;
  iree_host_size_t count = 0;
  iree_host_size_t capacity = 0;
  iree_status_t status = iree_ok_status();
  struct dirent* entry = NULL;
  while (iree_status_is_ok(status) && (entry = readdir(dir)) != NULL) {
    if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) {
      continue;
    }
    if (count == capacity) {
      capacity = iree_max(32, 2 * capacity);
      status = iree_allocator_realloc_array(iree_allocator_system(), capacity,
                                            sizeof(*names), (void**)&names);
    }
    if (iree_status_is_ok(status)) {
      const size_t length = strlen(entry->d_name) + 1;
      status = iree_allocator_malloc_uninitialized(
          iree_allocator_system(), length, (void**)&names[count]);
      if (iree_status_is_ok(status)) {
        memcpy(names[count++], entry->d_name, length);
      }
    }
  }
  closedir(dir);
  if (count) {
    qsort(names, count, sizeof(*names), loom_runtime_spill_compare_names);
  }
  const iree_host_size_t base = iree_string_builder_size(path);
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    status = iree_string_builder_append_format(path, "/%s", names[i]);
    struct stat info;
    if (iree_status_is_ok(status) &&
        stat(iree_string_builder_buffer(path), &info) == 0) {
      const uint64_t facts[] = {
          (uint64_t)info.st_size, (uint64_t)info.st_mtim.tv_sec,
          (uint64_t)info.st_mtim.tv_nsec, (uint64_t)(info.st_mode & S_IFMT)};
      *hash = loom_runtime_spill_mix(*hash, names[i], strlen(names[i]) + 1);
      *hash = loom_runtime_spill_mix(*hash, facts, sizeof(facts));
      if (S_ISDIR(info.st_mode) && depth > 0) {
        status = loom_runtime_spill_tree_identity(path, depth - 1, hash);
      }
    }
    path->size = base;
    path->buffer[base] = 0;
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    iree_allocator_free(iree_allocator_system(), names[i]);
  }
  iree_allocator_free(iree_allocator_system(), names);
  return status;
}

iree_status_t loom_runtime_spill_identity_of_tree(iree_string_view_t directory,
                                                  uint64_t* inout_identity) {
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status = iree_string_builder_append_string(&path, directory);
  uint64_t hash = *inout_identity ? *inout_identity : 14695981039346656037ull;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_spill_tree_identity(&path, 8, &hash);
  }
  iree_string_builder_deinitialize(&path);
  if (iree_status_is_ok(status)) {
    *inout_identity = hash;
  }
  return status;
}

iree_status_t loom_runtime_spill_directory_index(
    iree_string_view_t directory, iree_string_view_t prefix, uint32_t shard,
    iree_status_t (*visit)(void* user_data, const char* path,
                           uint64_t generation),
    void* user_data) {
  iree_string_builder_t owner;
  iree_string_builder_initialize(iree_allocator_system(), &owner);
  iree_string_builder_t path;
  iree_string_builder_initialize(iree_allocator_system(), &path);
  iree_status_t status = loom_runtime_spill_format_owner(prefix, shard, &owner);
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
    uint64_t generation = 0;
    bool partial = false;
    if (!loom_runtime_spill_match_owner(entry->d_name,
                                        iree_string_builder_buffer(&owner),
                                        &generation, &partial)) {
      continue;
    }
    iree_string_builder_reset(&path);
    status = iree_string_builder_append_string(&path, directory);
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_format(&path, "/%s", entry->d_name);
    }
    if (iree_status_is_ok(status)) {
      status = partial ? loom_runtime_spill_file_remove(
                             iree_string_builder_buffer(&path))
                       : visit(user_data, iree_string_builder_buffer(&path),
                               generation);
    }
  }
  if (dir) {
    closedir(dir);
  }
  iree_string_builder_deinitialize(&path);
  iree_string_builder_deinitialize(&owner);
  return status;
}

iree_status_t loom_runtime_spill_filesystem_query(iree_string_view_t directory,
                                                  uint64_t* out_total_bytes) {
  *out_total_bytes = 0;
  char* path = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      iree_allocator_system(), directory.size + 1, (void**)&path));
  memcpy(path, directory.data, directory.size);
  path[directory.size] = 0;
  struct statvfs info;
  iree_status_t status = iree_ok_status();
  if (statvfs(path, &info) != 0) {
    status = iree_make_status(iree_status_code_from_errno(errno),
                              "unable to size the file system of '%s': %s",
                              path, strerror(errno));
  } else {
    *out_total_bytes = (uint64_t)info.f_blocks * (uint64_t)info.f_frsize;
  }
  iree_allocator_free(iree_allocator_system(), path);
  return status;
}

#else

iree_status_t loom_runtime_spill_directory_lock(iree_string_view_t directory,
                                                iree_string_view_t prefix,
                                                uint32_t shard, int* out_lock) {
  *out_lock = -1;
  return iree_ok_status();
}

void loom_runtime_spill_directory_unlock(int lock) {}

iree_status_t loom_runtime_spill_directory_index(
    iree_string_view_t directory, iree_string_view_t prefix, uint32_t shard,
    iree_status_t (*visit)(void* user_data, const char* path,
                           uint64_t generation),
    void* user_data) {
  return iree_ok_status();
}

iree_status_t loom_runtime_spill_filesystem_query(iree_string_view_t directory,
                                                  uint64_t* out_total_bytes) {
  *out_total_bytes = 0;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "file system size is only read on POSIX hosts");
}

iree_status_t loom_runtime_spill_identity_of_tree(iree_string_view_t directory,
                                                  uint64_t* inout_identity) {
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
