// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/http/package.h"

#include <string.h>

#include "loom/serve/transport/http/multipart.h"

static iree_status_t loom_serve_http_package_gather(
    const iree_byte_sequence_t* sequence, iree_string_builder_t* storage,
    iree_string_view_t* out_value) {
  *out_value = iree_string_view_empty();
  const uint64_t length = iree_byte_sequence_length(sequence);
  if (length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "package field exceeds host storage");
  }
  iree_string_builder_reset(storage);
  char* data = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      storage, (iree_host_size_t)length, &data, &capacity));
  IREE_RETURN_IF_ERROR(iree_byte_sequence_read(
      sequence, 0, iree_make_byte_span(data, (iree_host_size_t)length)));
  iree_string_builder_commit_append(storage, (iree_host_size_t)length);
  *out_value = iree_string_builder_view(storage);
  return iree_ok_status();
}

iree_status_t loom_serve_http_package_parse(
    const loom_serve_http_request_t* request, iree_allocator_t host_allocator,
    iree_string_builder_t* json_storage, iree_string_view_t* out_json,
    loom_runtime_package_t** out_package) {
  *out_json = iree_string_view_empty();
  *out_package = NULL;
  iree_string_view_t content_type, type;
  loom_serve_http_request_lookup_header(request, IREE_SV("Content-Type"),
                                        &content_type);
  iree_string_view_split(content_type, ';', &type, NULL);
  type = iree_string_view_trim(type);
  if (!content_type.data ||
      iree_string_view_equal_case(type, IREE_SV("application/json"))) {
    *out_json = loom_serve_http_request_body_text(request);
    return iree_ok_status();
  }
  if (!iree_string_view_equal_case(type, IREE_SV("multipart/form-data"))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "source package requires JSON or multipart/form-data");
  }
  const loom_serve_http_part_list_t parts =
      loom_serve_http_multipart_parts(request->multipart);
  iree_status_t status = iree_ok_status();
  loom_runtime_package_file_t* files = NULL;
  iree_byte_span_t* file_storage = NULL;
  if (parts.count) {
    status = iree_allocator_malloc_array(host_allocator, parts.count,
                                         sizeof(*files), (void**)&files);
  }
  if (iree_status_is_ok(status) && parts.count) {
    status = iree_allocator_malloc_array(host_allocator, parts.count,
                                         sizeof(*file_storage),
                                         (void**)&file_storage);
    if (iree_status_is_ok(status)) {
      memset(file_storage, 0, parts.count * sizeof(*file_storage));
    }
  }
  iree_host_size_t count = 0;
  iree_string_view_t json = iree_string_view_empty();
  iree_string_view_t document = iree_string_view_empty();
  for (iree_host_size_t i = 0; i < parts.count && iree_status_is_ok(status);
       ++i) {
    const loom_serve_http_part_t part = parts.values[i];
    if (iree_string_view_equal(part.name, IREE_SV("request"))) {
      if (json.data) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "source package requires one request part");
      } else {
        status =
            loom_serve_http_package_gather(part.contents, json_storage, &json);
        if (iree_status_is_ok(status)) {
          document =
              part.filename.data ? part.filename : IREE_SV("request.json");
        }
      }
    } else if (iree_string_view_equal(part.name, IREE_SV("file")) &&
               part.filename.size) {
      status = iree_byte_sequence_clone(part.contents, host_allocator,
                                        &file_storage[count]);
      if (iree_status_is_ok(status)) {
        files[count] = (loom_runtime_package_file_t){
            .path = part.filename,
            .contents = iree_make_const_byte_span(
                file_storage[count].data, file_storage[count].data_length),
        };
        ++count;
      }
    } else {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "source package accepts request and named file parts");
    }
  }
  if (iree_status_is_ok(status) && !json.size) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "source package requires a nonempty request part");
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_package_create(document, count, files, host_allocator,
                                         out_package);
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    iree_allocator_free(host_allocator, file_storage[i].data);
  }
  iree_allocator_free(host_allocator, file_storage);
  iree_allocator_free(host_allocator, files);
  if (iree_status_is_ok(status)) {
    *out_json = json;
  }
  return status;
}
