// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/media_projector.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#include "loom/runtime/execution/wait.h"
#include "loom/runtime/host/readiness.h"
#include "loom/serve/media/image_request.h"
#include "loom/service/prepared_request.h"
#include "loom/util/digest.h"

enum {
  LOOM_SERVE_MEDIA_FEATURE_CACHE_DEFAULT_ENTRIES = 16,
  LOOM_SERVE_MEDIA_FEATURE_CACHE_MAX_ENTRIES = 1024,
};
#define LOOM_SERVE_MEDIA_FEATURE_CACHE_DEFAULT_BYTES \
  (UINT64_C(256) * 1024 * 1024)

typedef struct loom_serve_text_media_projection_result_t {
  // Owned cohort reference, independent of producer parameter residency.
  loom_service_finite_result_t* result;
  // Original projection ordinal in that cohort, including cancelled peers.
  uint32_t result_index;
  // A preparation-window job owns this projection until publication/removal.
  bool selected;
} loom_serve_text_media_projection_result_t;

struct loom_serve_text_media_request_t {
  // Allocator for this single request allocation.
  iree_allocator_t host_allocator;
  // Borrowed immutable pending chat, accessed only before language admission.
  const loom_serve_text_chat_t* chat;
  // One owned result reference per source projection.
  loom_serve_text_media_projection_result_t* results;
  // Sorted source input spans rebuilt when retained input coordinates change.
  loom_serve_text_media_input_span_t* spans;
  // Number of allocated projection/coordinate records.
  iree_host_size_t count;
  // First projection still needed by prefill. Checked source spans name a
  // contiguous suffix of chat projections; no parallel ordinal array is
  // necessary.
  iree_host_size_t first_projection;
  // Current immutable view borrowed by epoch submission.
  loom_serve_text_media_input_t input;
  // Captured language continuation footprint, excluding image features.
  uint64_t consumer_bytes;
  // Complete request forecast evaluated before decoding its first window.
  loom_service_finite_memory_forecast_t forecast;
  // The declared producer and consumer fit only as sequential phases. Keep
  // future results private until producer completion releases its residency.
  bool await_producer;
  // CPU planning has settled this request, including a failed forecast.
  bool forecasted;
  // One selected cohort may share output backing with peers. All subsequent
  // cohorts are private, bounding retained peer storage independently of the
  // number of projections and preparation windows.
  bool shared_cohort;
  // CPU-only forecast result, transferred after the planning loan joins.
  iree_status_t forecast_status;
  // Owned request rejection, transferred to the HTTP response owner.
  iree_status_t status;
};

static iree_const_byte_span_t loom_serve_text_media_projection_metadata(
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_media_projection_t* projection) {
  return iree_make_const_byte_span(
      projection->metadata_length
          ? iree_string_builder_buffer(&chat->projections.metadata) +
                projection->metadata_offset
          : NULL,
      projection->metadata_length);
}

iree_status_t loom_serve_text_media_request_allocate(
    const loom_serve_text_chat_t* chat, iree_allocator_t host_allocator,
    loom_serve_text_media_request_t** out_request) {
  *out_request = NULL;
  iree_host_size_t length = 0, results_offset = 0, spans_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_serve_text_media_request_t), &length,
      IREE_STRUCT_FIELD(chat->projections.count,
                        loom_serve_text_media_projection_result_t,
                        &results_offset),
      IREE_STRUCT_FIELD(chat->projections.count,
                        loom_serve_text_media_input_span_t, &spans_offset)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, length, (void**)&storage));
  loom_serve_text_media_request_t* request = (void*)storage;
  *request = (loom_serve_text_media_request_t){
      .host_allocator = host_allocator,
      .chat = chat,
      .results = (void*)(storage + results_offset),
      .spans = (void*)(storage + spans_offset),
      .count = chat->projections.count,
  };
  *out_request = request;
  return iree_ok_status();
}

bool loom_serve_text_media_request_bind(
    loom_serve_text_media_request_t* request,
    const loom_serve_text_input_t* input, iree_host_size_t consumed) {
  request->first_projection = request->count;
  request->input = (loom_serve_text_media_input_t){.spans = request->spans};
  bool ready = true;
  for (iree_host_size_t i = 0; i < input->media_span_count; ++i) {
    const loom_serve_text_media_span_t* span = &input->media_spans[i];
    if ((iree_host_size_t)span->input_offset + span->input_count <= consumed) {
      continue;
    }
    const uint32_t index = span->projection_index;
    const loom_serve_text_media_projection_t* projection =
        &request->chat->projections.values[index];
    const loom_serve_text_media_projection_result_t* projected =
        &request->results[index];
    const iree_host_size_t position = request->input.span_count++;
    if (!position) {
      request->first_projection = index;
    }
    request->spans[position] = (loom_serve_text_media_input_span_t){
        .input_offset = span->input_offset,
        .input_count = span->input_count,
        .request_index = projected->result_index,
        .result = projected->result,
        .metadata = loom_serve_text_media_projection_metadata(request->chat,
                                                              projection),
    };
    ready &= projected->result != NULL;
  }
  return ready;
}

void loom_serve_text_media_request_begin(
    loom_serve_text_media_request_t* request) {
  if (!request) {
    return;
  }
  for (iree_host_size_t i = 0; i < request->first_projection; ++i) {
    loom_service_finite_result_release(request->results[i].result);
    request->results[i].result = NULL;
  }
  request->chat = NULL;
}

iree_status_t loom_serve_text_media_request_take_status(
    loom_serve_text_media_request_t* request) {
  if (!request) {
    return iree_ok_status();
  }
  iree_status_t status = request->status;
  request->status = iree_ok_status();
  return status;
}

const loom_serve_text_media_input_t* loom_serve_text_media_request_input(
    const loom_serve_text_media_request_t* request) {
  return request ? &request->input : NULL;
}

void loom_serve_text_media_request_consume(
    loom_serve_text_media_request_t* request, iree_host_size_t consumed) {
  if (!request) {
    return;
  }
  while (request->input.span_count) {
    const loom_serve_text_media_input_span_t* span = request->input.spans;
    if ((iree_host_size_t)span->input_offset + span->input_count > consumed) {
      break;
    }
    loom_serve_text_media_projection_result_t* projected =
        &request->results[request->first_projection++];
    loom_service_finite_result_release(projected->result);
    projected->result = NULL;
    ++request->input.spans;
    --request->input.span_count;
  }
}

void loom_serve_text_media_request_free(
    loom_serve_text_media_request_t* request) {
  if (!request) {
    return;
  }
  for (iree_host_size_t i = 0; i < request->count; ++i) {
    loom_service_finite_result_release(request->results[i].result);
  }
  iree_status_ignore(request->forecast_status);
  iree_allocator_free(request->host_allocator, request);
}

typedef struct loom_serve_text_media_job_t {
  // Borrowed request until publication/cancellation; CPU decode borrows chat.
  loom_serve_text_media_request_t* request;
  // Checked projection ordinal, independent of input-coordinate changes.
  uint32_t projection_index;
  // Expected source feature count, captured before request detachment.
  iree_host_size_t rows;
  // Placement-independent projected-feature cache key, captured at offer.
  loom_sha256_t cache_key;
  // Whether this projection may be inserted into the feature cache on GPU
  // completion. Cleared when forecast requires sequential await_producer.
  bool cacheable;
  // Owned decoded packet retained through producer completion.
  iree_vm_buffer_t* packet;
  // Owned source input, possibly aliasing packet.
  loom_service_prepared_request_t prepared;
  // CPU-produced per-projection status, consumed after the CPU borrow retires.
  iree_status_t status;
} loom_serve_text_media_job_t;

typedef struct loom_serve_text_media_cache_entry_t {
  // Placement-independent SHA-256 over image packets and preprocessing metadata.
  loom_sha256_t key;
  // Owned completed finite result retained by the owner-thread LRU cache.
  loom_service_finite_result_t* result;
  // Projection ordinal within |result|.
  uint32_t result_index;
} loom_serve_text_media_cache_entry_t;

typedef struct loom_serve_text_media_cache_t {
  // MRU-ordered entries (index 0 is most recently used).
  loom_serve_text_media_cache_entry_t* entries;
  // Number of populated entries.
  iree_host_size_t count;
  // Maximum entries; zero disables caching.
  iree_host_size_t max_entries;
  // Maximum distinct pinned output bytes across retained finite results.
  uint64_t max_bytes;
} loom_serve_text_media_cache_t;

typedef enum loom_serve_text_media_phase_e {
  MEDIA_GATHER = 0,
  MEDIA_PREPARING,
  MEDIA_PREPARED,
  MEDIA_BATCHING,
  MEDIA_SPECIALIZING,
  MEDIA_WAITING,
  MEDIA_RUNNING,
  MEDIA_COLLECTING,
  MEDIA_FAILED,
} loom_serve_text_media_phase_t;

struct loom_serve_text_media_projector_t {
  // Allocator owning this single bounded window allocation.
  iree_allocator_t host_allocator;
  // Borrowed component model; its owner excludes trim during these loans.
  loom_service_finite_model_t* model;
  // Independent publication channels, never serialized behind text readiness.
  loom_runtime_readiness_t readiness;
  // Finite preparation borrower, independent of accepted device readiness.
  loom_runtime_readiness_task_t cpu_task;
  // Captured producer execution frontier through result collection.
  loom_runtime_execution_wait_t device_wait;
  // Exclusive producer/VM phase.
  loom_serve_text_media_phase_t phase;
  // Maximum projections in one host preparation window.
  iree_host_size_t capacity;
  // Exact decoded packet bytes selected into the gathering window.
  iree_host_size_t packet_bytes;
  // Populated window extent, retaining holes until the window drains.
  iree_host_size_t count;
  // Stable projection records across source preparation and cohort execution.
  loom_serve_text_media_job_t* jobs;
  // Selected compatible cohort, or valid codec inputs during CPU preparation.
  loom_serve_text_media_job_t** cohort;
  // Number of selected source requests.
  iree_host_size_t cohort_count;
  // Owned running-cohort result, including unpublished cancelled peer rows.
  // Failed readiness retains it through the owner's normal retirement path.
  loom_service_finite_result_t* result;
  // Contiguous codec descriptors borrowing the selected jobs.
  loom_serve_media_image_request_t* requests;
  // Codec result buffers transferred into jobs after realization.
  iree_vm_buffer_t** packets;
  // Per-projection realization results transferred into jobs.
  iree_status_t* statuses;
  // Contiguous borrowed source arguments for the selected device cohort.
  loom_service_prepared_request_t* prepared;
  // Expected feature counts for the selected device cohort.
  iree_host_size_t* rows;
  // Owner-thread-only bounded LRU cache of completed projected feature results.
  loom_serve_text_media_cache_t cache;
};

static uint64_t loom_serve_text_media_cache_env_u64(const char* name,
                                                    uint64_t default_value) {
  const char* text = getenv(name);
  if (!text || text[0] < '0' || text[0] > '9') {
    return default_value;
  }
  errno = 0;
  char* end = NULL;
  const unsigned long long value = strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0') {
    return default_value;
  }
  return (uint64_t)value;
}

static void loom_serve_text_media_projection_cache_key(
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_media_projection_t* projection,
    loom_sha256_t* out_key) {
  const uint32_t header[] = {
      projection->image_count,
      projection->feature_count,
      projection->metadata_length,
  };
  uint8_t header_bytes[sizeof(header)];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(header); ++i) {
    iree_unaligned_store_le_u32(header_bytes + i * sizeof(uint32_t), header[i]);
  }
  loom_sha256_state_t hash;
  loom_sha256_initialize(&hash);
  loom_sha256_update(
      &hash, iree_make_const_byte_span(header_bytes, sizeof(header_bytes)));
  for (iree_host_size_t i = 0; i < projection->image_count; ++i) {
    const loom_serve_media_image_info_t* info =
        &chat->images.values[projection->image_begin + i].info;
    const uint32_t fields[] = {
        (uint32_t)info->format,
        info->width,
        info->height,
        info->display_width,
        info->display_height,
        info->orientation,
        (uint32_t)info->pixel_format,
    };
    uint8_t image_bytes[sizeof(fields)];
    for (iree_host_size_t f = 0; f < IREE_ARRAYSIZE(fields); ++f) {
      iree_unaligned_store_le_u32(image_bytes + f * sizeof(uint32_t),
                                  fields[f]);
    }
    loom_sha256_update(
        &hash, iree_make_const_byte_span(image_bytes, sizeof(image_bytes)));
    loom_sha256_update(&hash,
                       iree_make_const_byte_span(info->digest.bytes,
                                                 sizeof(info->digest.bytes)));
  }
  const iree_const_byte_span_t metadata =
      loom_serve_text_media_projection_metadata(chat, projection);
  if (metadata.data_length) {
    loom_sha256_update(&hash, metadata);
  }
  loom_sha256_finalize(&hash, out_key);
}

static uint64_t loom_serve_text_media_cache_pinned_bytes(
    const loom_serve_text_media_cache_t* cache) {
  uint64_t total = 0;
  for (iree_host_size_t i = 0; i < cache->count; ++i) {
    const loom_service_finite_result_t* result = cache->entries[i].result;
    bool duplicate = false;
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (cache->entries[j].result == result) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      total += loom_service_finite_result_output_length(result);
    }
  }
  return total;
}

static void loom_serve_text_media_cache_evict_lru(
    loom_serve_text_media_cache_t* cache) {
  if (!cache->count) {
    return;
  }
  loom_serve_text_media_cache_entry_t* entry = &cache->entries[--cache->count];
  loom_service_finite_result_release(entry->result);
  memset(entry, 0, sizeof(*entry));
}

static bool loom_serve_text_media_cache_lookup(
    loom_serve_text_media_cache_t* cache, const loom_sha256_t* key,
    loom_service_finite_result_t** out_result, uint32_t* out_index) {
  for (iree_host_size_t i = 0; i < cache->count; ++i) {
    if (!loom_sha256_equal(&cache->entries[i].key, key)) {
      continue;
    }
    const loom_serve_text_media_cache_entry_t found = cache->entries[i];
    if (i > 0) {
      memmove(&cache->entries[1], &cache->entries[0],
              i * sizeof(*cache->entries));
      cache->entries[0] = found;
    }
    *out_result = found.result;
    *out_index = found.result_index;
    return true;
  }
  return false;
}

static void loom_serve_text_media_cache_insert(
    loom_serve_text_media_cache_t* cache, const loom_sha256_t* key,
    loom_service_finite_result_t* result, uint32_t result_index) {
  if (!cache->max_entries || !cache->max_bytes || !result) {
    return;
  }
  const uint64_t result_bytes = loom_service_finite_result_output_length(result);
  if (result_bytes > cache->max_bytes) {
    return;
  }
  for (iree_host_size_t i = 0; i < cache->count; ++i) {
    if (loom_sha256_equal(&cache->entries[i].key, key)) {
      loom_service_finite_result_retain(result);
      loom_service_finite_result_release(cache->entries[i].result);
      const loom_serve_text_media_cache_entry_t updated = {
          .key = *key,
          .result = result,
          .result_index = result_index,
      };
      if (i > 0) {
        memmove(&cache->entries[1], &cache->entries[0],
                i * sizeof(*cache->entries));
      }
      cache->entries[0] = updated;
      while (cache->count > 1 &&
             loom_serve_text_media_cache_pinned_bytes(cache) >
                 cache->max_bytes) {
        loom_serve_text_media_cache_evict_lru(cache);
      }
      return;
    }
  }
  if (cache->count == cache->max_entries) {
    loom_serve_text_media_cache_evict_lru(cache);
  }
  if (cache->count > 0) {
    memmove(&cache->entries[1], &cache->entries[0],
            cache->count * sizeof(*cache->entries));
  }
  loom_service_finite_result_retain(result);
  cache->entries[0] = (loom_serve_text_media_cache_entry_t){
      .key = *key,
      .result = result,
      .result_index = result_index,
  };
  ++cache->count;
  while (cache->count > 1 &&
         loom_serve_text_media_cache_pinned_bytes(cache) > cache->max_bytes) {
    loom_serve_text_media_cache_evict_lru(cache);
  }
}

bool loom_serve_text_media_projector_clear_cache(
    loom_serve_text_media_projector_t* projector) {
  if (!projector || !projector->cache.count) {
    return false;
  }
  while (projector->cache.count) {
    loom_serve_text_media_cache_evict_lru(&projector->cache);
  }
  return true;
}

static void loom_serve_text_media_projector_cache_cohort(
    loom_serve_text_media_projector_t* projector) {
  if (!projector->cache.max_entries || !projector->cache.max_bytes ||
      !projector->result) {
    return;
  }
  for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
    const loom_serve_text_media_job_t* job = projector->cohort[i];
    if (!job->cacheable || projector->prepared[i].units != 0) {
      continue;
    }
    if (job->request && job->request->await_producer) {
      continue;
    }
    if (loom_service_finite_result_row_count(projector->result, i) !=
            job->rows ||
        !loom_service_finite_result_completes_request(projector->result, i)) {
      continue;
    }
    loom_serve_text_media_cache_insert(&projector->cache, &job->cache_key,
                                       projector->result, (uint32_t)i);
  }
}

iree_status_t loom_serve_text_media_projector_allocate(
    loom_service_finite_model_t* model, iree_host_size_t capacity,
    iree_task_executor_t* executor, iree_async_proactor_t* proactor,
    loom_runtime_wake_callback_t observer, iree_allocator_t host_allocator,
    loom_serve_text_media_projector_t** out_projector) {
  *out_projector = NULL;
  capacity = (iree_host_size_t)iree_min(
      capacity, loom_service_finite_model_batch_limit(model));
  capacity = iree_min(capacity, UINT32_MAX);
  uint64_t cache_entries = loom_serve_text_media_cache_env_u64(
      "LOOM_SERVE_MEDIA_FEATURE_CACHE_ENTRIES",
      LOOM_SERVE_MEDIA_FEATURE_CACHE_DEFAULT_ENTRIES);
  if (cache_entries > LOOM_SERVE_MEDIA_FEATURE_CACHE_MAX_ENTRIES) {
    cache_entries = LOOM_SERVE_MEDIA_FEATURE_CACHE_MAX_ENTRIES;
  }
  uint64_t cache_bytes = loom_serve_text_media_cache_env_u64(
      "LOOM_SERVE_MEDIA_FEATURE_CACHE_BYTES",
      LOOM_SERVE_MEDIA_FEATURE_CACHE_DEFAULT_BYTES);
  const uint64_t memory_limit = loom_service_finite_model_memory_limit(model);
  if (memory_limit != UINT64_MAX) {
    const uint64_t limit_cap = memory_limit / 8;
    if (cache_bytes > limit_cap) {
      cache_bytes = limit_cap;
    }
  }
  if (!cache_entries || !cache_bytes) {
    cache_entries = 0;
    cache_bytes = 0;
  }
  iree_host_size_t length = 0, jobs_offset = 0, cohort_offset = 0,
                   requests_offset = 0, packets_offset = 0, statuses_offset = 0,
                   prepared_offset = 0, rows_offset = 0,
                   cache_entries_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_serve_text_media_projector_t), &length,
      IREE_STRUCT_FIELD(capacity, loom_serve_text_media_job_t, &jobs_offset),
      IREE_STRUCT_FIELD(capacity, loom_serve_text_media_job_t*, &cohort_offset),
      IREE_STRUCT_FIELD(capacity, loom_serve_media_image_request_t,
                        &requests_offset),
      IREE_STRUCT_FIELD(capacity, iree_vm_buffer_t*, &packets_offset),
      IREE_STRUCT_FIELD(capacity, iree_status_t, &statuses_offset),
      IREE_STRUCT_FIELD(capacity, loom_service_prepared_request_t,
                        &prepared_offset),
      IREE_STRUCT_FIELD(capacity, iree_host_size_t, &rows_offset),
      IREE_STRUCT_FIELD((iree_host_size_t)cache_entries,
                        loom_serve_text_media_cache_entry_t,
                        &cache_entries_offset)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, length, iree_alignof(loom_serve_text_media_projector_t),
      0, (void**)&storage));
  loom_serve_text_media_projector_t* projector = (void*)storage;
  *projector = (loom_serve_text_media_projector_t){
      .host_allocator = host_allocator,
      .model = model,
      .capacity = capacity,
      .jobs = (void*)(storage + jobs_offset),
      .cohort = (void*)(storage + cohort_offset),
      .requests = (void*)(storage + requests_offset),
      .packets = (void*)(storage + packets_offset),
      .statuses = (void*)(storage + statuses_offset),
      .prepared = (void*)(storage + prepared_offset),
      .rows = (void*)(storage + rows_offset),
      .cache =
          {
              .entries = cache_entries
                             ? (void*)(storage + cache_entries_offset)
                             : NULL,
              .max_entries = (iree_host_size_t)cache_entries,
              .max_bytes = cache_bytes,
          },
  };
  loom_runtime_readiness_initialize(executor, proactor, &projector->readiness);
  loom_runtime_readiness_set_observer(&projector->readiness, observer);
  loom_service_finite_model_set_observer(model, observer);
  *out_projector = projector;
  return iree_ok_status();
}

bool loom_serve_text_media_projector_offer(
    loom_serve_text_media_projector_t* projector,
    loom_serve_text_media_request_t* request, uint64_t consumer_bytes) {
  if (!iree_status_is_ok(request->status)) {
    return true;
  }
  request->consumer_bytes = consumer_bytes;
  // Satisfy cached projections before checking projector->phase so cache hits
  // bypass a busy ViT completely.
  if (projector->cache.count) {
    bool has_missing = false;
    for (iree_host_size_t i = 0; i < request->input.span_count; ++i) {
      const uint32_t index = (uint32_t)(request->first_projection + i);
      loom_serve_text_media_projection_result_t* projected =
          &request->results[index];
      if (projected->result || projected->selected) {
        continue;
      }
      const loom_serve_text_media_projection_t* projection =
          &request->chat->projections.values[index];
      loom_sha256_t key;
      loom_serve_text_media_projection_cache_key(request->chat, projection,
                                                 &key);
      loom_service_finite_result_t* cached_result = NULL;
      uint32_t cached_index = 0;
      if (loom_serve_text_media_cache_lookup(&projector->cache, &key,
                                             &cached_result, &cached_index)) {
        loom_service_finite_result_retain(cached_result);
        projected->result = cached_result;
        projected->result_index = cached_index;
      } else {
        has_missing = true;
      }
    }
    if (!has_missing) {
      return true;
    }
  }
  if (projector->phase != MEDIA_GATHER) {
    return false;
  }
  const iree_host_size_t budget =
      loom_service_finite_model_input_capacity(projector->model);
  for (iree_host_size_t i = 0; i < request->input.span_count; ++i) {
    const uint32_t index = (uint32_t)(request->first_projection + i);
    loom_serve_text_media_projection_result_t* projected =
        &request->results[index];
    if (projected->result || projected->selected) {
      continue;
    }
    const loom_serve_text_media_projection_t* projection =
        &request->chat->projections.values[index];
    iree_host_size_t length = 0;
    iree_status_t status = loom_serve_media_image_request_size(
        projection->image_count,
        &request->chat->images.values[projection->image_begin].info,
        sizeof(*request->chat->images.values), projection->metadata_length,
        &length);
    if (!iree_status_is_ok(status)) {
      request->status = iree_status_join(request->status, status);
      return true;
    }
    if (projector->count == projector->capacity ||
        (projector->count && (projector->packet_bytes >= budget ||
                              length > budget - projector->packet_bytes))) {
      return false;
    }
    loom_sha256_t cache_key = {0};
    const bool cacheable =
        projector->cache.max_entries > 0 && projector->cache.max_bytes > 0;
    if (cacheable) {
      loom_serve_text_media_projection_cache_key(request->chat, projection,
                                                 &cache_key);
    }
    projector->jobs[projector->count++] = (loom_serve_text_media_job_t){
        .request = request,
        .projection_index = index,
        .rows = projection->feature_count,
        .cache_key = cache_key,
        .cacheable = cacheable,
    };
    projector->packet_bytes += length;
    projected->selected = true;
  }
  return true;
}

// Forecast the complete suffix, not just this bounded decode window. A later
// cohort can specialize different commands while earlier output roots remain
// live. The source consumes image headers and its own resize metadata; no
// pixels, device compilation, or parameter activation are needed here.
static iree_status_t loom_serve_text_media_request_forecast(
    loom_serve_text_media_request_t* request,
    loom_service_finite_model_t* model) {
  request->forecasted = true;
  const uint64_t limit = loom_service_finite_model_memory_limit(model);
  if (!loom_service_finite_model_has_memory_forecast(model)) {
    return limit == UINT64_MAX
               ? iree_ok_status()
               : iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                  "bounded image composition requires a source "
                                  "memory forecast");
  }
  const iree_host_size_t count = request->input.span_count;
  loom_service_prepared_request_t* descriptions = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(request->host_allocator,
                                                   count, sizeof(*descriptions),
                                                   (void**)&descriptions));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const loom_serve_text_media_projection_t* projection =
        &request->chat->projections.values[request->first_projection + i];
    status = loom_serve_media_image_request_describe(
        projection->image_count,
        &request->chat->images.values[projection->image_begin].info,
        sizeof(*request->chat->images.values),
        loom_serve_text_media_projection_metadata(request->chat, projection),
        projection->feature_count, request->host_allocator,
        &descriptions[i].bytes);
  }
  iree_vm_buffer_t* ranges = NULL;
  iree_vm_buffer_t* packed = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_service_prepared_requests_pack(
        count, descriptions, request->host_allocator, &ranges, &packed);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_finite_model_forecast_memory(model, ranges, packed,
                                                       &request->forecast);
  }
  iree_vm_buffer_release(ranges);
  iree_vm_buffer_release(packed);
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_service_prepared_request_release(&descriptions[i]);
  }
  iree_allocator_free(request->host_allocator, descriptions);
  if (iree_status_is_ok(status)) {
    // Reject impossible sequential phases before selecting publication order.
    // Their combined footprint permits overlap within this request; neither
    // check reserves completion credit against independent peer requests.
    const loom_service_finite_memory_forecast_t forecast = request->forecast;
    uint64_t available = limit;
    if (forecast.retained_bytes > available) {
      status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "retained image features exceed the serving memory limit");
    } else {
      available -= forecast.retained_bytes;
      if (forecast.private_peak_bytes > available ||
          forecast.expanded_bytes > available ||
          request->consumer_bytes > available - forecast.expanded_bytes) {
        status =
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                             "image producer or language continuation exceeds "
                             "the serving memory limit of %" PRIu64 " bytes",
                             limit);
      } else {
        request->await_producer =
            forecast.private_peak_bytes >
            available - forecast.expanded_bytes - request->consumer_bytes;
      }
    }
  }
  return status;
}

static iree_status_t loom_serve_text_media_projector_prepare(void* user_data) {
  loom_serve_text_media_projector_t* projector = user_data;
  iree_host_size_t input_capacity = 0;
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (!job->request) {
      continue;
    }
    if (!job->request->forecasted) {
      job->request->forecast_status = loom_serve_text_media_request_forecast(
          job->request, projector->model);
    }
    if (!iree_status_is_ok(job->request->forecast_status)) {
      continue;
    }
    const loom_serve_text_chat_t* chat = job->request->chat;
    const loom_serve_text_media_projection_t* projection =
        &chat->projections.values[job->projection_index];
    if (!iree_host_size_checked_add(input_capacity, projection->image_count,
                                    &input_capacity)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "image preparation window exceeds host storage");
    }
  }
  if (!input_capacity) {
    return iree_ok_status();
  }
  loom_serve_media_image_input_t* inputs = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array_uninitialized(
      projector->host_allocator, input_capacity, sizeof(*inputs),
      (void**)&inputs));
  iree_host_size_t input_count = 0;
  iree_host_size_t valid_count = 0;
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (!job->request || !iree_status_is_ok(job->request->forecast_status)) {
      continue;
    }
    const loom_serve_text_chat_t* chat = job->request->chat;
    const loom_serve_text_media_projection_t* projection =
        &chat->projections.values[job->projection_index];
    const iree_host_size_t input_begin = input_count;
    for (iree_host_size_t j = 0;
         j < projection->image_count && iree_status_is_ok(job->status); ++j) {
      const loom_serve_text_chat_image_t* image =
          &chat->images.values[projection->image_begin + j];
      if (image->input.encoded.data) {
        // Borrow compressed bytes already decoded during chat inspection;
        // leaving allocation NULL ensures cleanup skips freeing chat storage.
        inputs[input_count++] = (loom_serve_media_image_input_t){
            .info = image->input.info,
            .encoded = image->input.encoded,
        };
      } else {
        job->status = loom_serve_media_image_input_initialize(
            image->source, &chat->policy->images.limits,
            projector->host_allocator, &inputs[input_count++]);
      }
    }
    if (!iree_status_is_ok(job->status)) {
      continue;
    }
    projector->cohort[valid_count] = job;
    projector->requests[valid_count++] = (loom_serve_media_image_request_t){
        .image_count = projection->image_count,
        .images = &inputs[input_begin],
        .metadata = loom_serve_text_media_projection_metadata(chat, projection),
        .output_rows = projection->feature_count,
    };
  }
  iree_status_t status = loom_serve_media_image_request_create_batch(
      valid_count, projector->requests, projector->host_allocator,
      projector->packets, projector->statuses);
  // Failed inputs are zero-initialized by the codec facade. All successful
  // compressed storage retires after decode, including partial failed groups.
  for (iree_host_size_t i = 0; i < input_count; ++i) {
    loom_serve_media_image_input_deinitialize(&inputs[i]);
  }
  iree_allocator_free(projector->host_allocator, inputs);
  for (iree_host_size_t i = 0; i < valid_count; ++i) {
    loom_serve_text_media_job_t* job = projector->cohort[i];
    job->packet = projector->packets[i];
    job->status = projector->statuses[i];
    if (iree_status_is_ok(status) && iree_status_is_ok(job->status)) {
      iree_status_t rejection = iree_ok_status();
      status = loom_service_finite_model_prepare_request(
          projector->model, job->packet, &job->prepared, &rejection);
      if (iree_status_is_ok(status)) {
        job->status = rejection;
      } else {
        iree_status_free(rejection);
      }
    }
  }
  return status;
}

bool loom_serve_text_media_projector_start(
    loom_serve_text_media_projector_t* projector) {
  if (!projector || projector->phase != MEDIA_GATHER || !projector->count) {
    return false;
  }
  projector->phase = MEDIA_PREPARING;
  loom_runtime_readiness_schedule(&projector->readiness,
                                  loom_serve_text_media_projector_prepare,
                                  projector, &projector->cpu_task);
  return true;
}

bool loom_serve_text_media_projector_is_collecting(
    const loom_serve_text_media_projector_t* projector) {
  return !projector || projector->phase == MEDIA_GATHER;
}

bool loom_serve_text_media_projector_cancel(
    loom_serve_text_media_projector_t* projector,
    loom_serve_text_media_request_t* request) {
  if (!projector || !request) {
    return true;
  }
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (job->request != request) {
      continue;
    }
    if (projector->phase == MEDIA_PREPARING) {
      return false;
    }
    request->results[job->projection_index].selected = false;
    request->status = iree_status_join(request->status, job->status);
    job->status = iree_ok_status();
    job->request = NULL;
  }
  return true;
}

bool loom_serve_text_media_projector_borrows(
    const loom_serve_text_media_projector_t* projector,
    const loom_serve_text_media_request_t* request) {
  if (!projector || !request || projector->phase != MEDIA_PREPARING) {
    return false;
  }
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    if (projector->jobs[i].request == request) {
      return true;
    }
  }
  return false;
}

static void loom_serve_text_media_job_release(
    loom_serve_text_media_job_t* job) {
  if (job->request) {
    job->request->results[job->projection_index].selected = false;
    job->request->status = iree_status_join(job->request->status, job->status);
  }
  loom_service_prepared_request_release(&job->prepared);
  iree_vm_buffer_release(job->packet);
  memset(job, 0, sizeof(*job));
}

static iree_status_t loom_serve_text_media_projector_batch(void* user_data) {
  loom_serve_text_media_projector_t* projector = user_data;
  return loom_service_finite_model_prepare_batch(
      projector->model, projector->cohort_count, projector->prepared,
      projector->rows);
}

static iree_status_t loom_serve_text_media_projector_collect(void* user_data) {
  loom_serve_text_media_projector_t* projector = user_data;
  return loom_service_finite_model_collect_batch(
      projector->model, projector->cohort_count, projector->prepared,
      projector->result);
}

static void loom_serve_text_media_projector_select(
    loom_serve_text_media_projector_t* projector) {
  uint64_t remaining = loom_service_finite_model_batch_limit(projector->model);
  uint64_t tag = 0;
  loom_serve_text_media_request_t* first_request = NULL;
  bool shared = false;
  projector->cohort_count = 0;
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (!job->request || !iree_status_is_ok(job->request->status)) {
      loom_serve_text_media_job_release(job);
      continue;
    }
    if (!projector->cohort_count) {
      tag = job->prepared.tag;
      first_request = job->request;
    }
    if (job->prepared.tag != tag || job->prepared.units > remaining) {
      continue;
    }
    if (job->request != first_request &&
        (first_request->shared_cohort || job->request->shared_cohort)) {
      continue;
    }
    shared |= job->request != first_request;
    remaining -= job->prepared.units;
    const iree_host_size_t index = projector->cohort_count++;
    projector->cohort[index] = job;
    projector->prepared[index] = job->prepared;
    projector->rows[index] = job->rows;
  }
  if (projector->cohort_count) {
    // Commit sharing after selection so later projections of the same owners
    // remain eligible in this cohort. Cancellation cannot restore this credit:
    // a surviving peer may already retain the complete output root.
    if (shared) {
      for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
        projector->cohort[i]->request->shared_cohort = true;
      }
    }
    projector->phase = MEDIA_BATCHING;
    loom_runtime_readiness_schedule(&projector->readiness,
                                    loom_serve_text_media_projector_batch,
                                    projector, &projector->cpu_task);
  } else {
    projector->count = 0;
    projector->packet_bytes = 0;
    projector->phase = MEDIA_GATHER;
  }
}

static void loom_serve_text_media_projector_retire_cohort(
    loom_serve_text_media_projector_t* projector) {
  loom_service_finite_result_release(projector->result);
  projector->result = NULL;
  projector->cohort_count = 0;
  projector->phase = MEDIA_PREPARED;
}

static void loom_serve_text_media_projector_complete(
    loom_serve_text_media_projector_t* projector) {
  for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
    loom_serve_text_media_job_release(projector->cohort[i]);
  }
  loom_serve_text_media_projector_retire_cohort(projector);
}

static void loom_serve_text_media_projector_publish(
    loom_serve_text_media_projector_t* projector, bool completed) {
  for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
    loom_serve_text_media_job_t* job = projector->cohort[i];
    if (!job->request ||
        !loom_service_finite_result_row_count(projector->result, i) ||
        (job->request->await_producer && !completed)) {
      continue;
    }
    loom_serve_text_media_projection_result_t* projected =
        &job->request->results[job->projection_index];
    loom_service_finite_result_retain(projector->result);
    projected->result = projector->result;
    projected->result_index = (uint32_t)i;
    projected->selected = false;
    job->request = NULL;
  }
}

static iree_status_t loom_serve_text_media_projector_submit(
    loom_serve_text_media_projector_t* projector) {
  loom_runtime_execution_frontier_t ready;
  IREE_RETURN_IF_ERROR(loom_service_finite_model_submit(
      projector->model, &projector->result, &ready));
  loom_serve_text_media_projector_publish(projector, false);
  IREE_RETURN_IF_ERROR(loom_runtime_execution_await(
      &projector->readiness, &ready, &projector->device_wait));
  projector->phase = MEDIA_RUNNING;
  return iree_ok_status();
}

bool loom_serve_text_media_projector_is_pending(
    const loom_serve_text_media_projector_t* projector) {
  return projector && (projector->phase == MEDIA_PREPARING ||
                       projector->phase == MEDIA_BATCHING ||
                       projector->phase == MEDIA_SPECIALIZING ||
                       projector->phase == MEDIA_RUNNING ||
                       projector->phase == MEDIA_COLLECTING);
}

void loom_serve_text_media_projector_set_observer(
    loom_serve_text_media_projector_t* projector,
    loom_runtime_wake_callback_t observer) {
  if (projector) {
    loom_runtime_readiness_set_observer(&projector->readiness, observer);
    loom_service_finite_model_set_observer(projector->model, observer);
  }
}

const char* loom_serve_text_media_projector_phase(
    const loom_serve_text_media_projector_t* projector) {
  if (!projector || !projector->count) {
    return NULL;
  }
  static const char* const phases[] = {
      "image_gather",  "image_prepare",    "image_prepared",
      "image_batch",   "image_specialize", "image_wait",
      "image_execute", "image_collect",    "image_failed",
  };
  return phases[projector->phase];
}

// Request-owned input/source preparation failures do not poison the language
// model. A failure with no remaining requester still propagates to the owner.
static iree_status_t loom_serve_text_media_projector_reject(
    iree_host_size_t count, loom_serve_text_media_job_t* const* jobs,
    iree_status_t status) {
  loom_serve_text_media_request_t* first = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_text_media_request_t* request = jobs[i]->request;
    if (!request || request == first) {
      continue;
    }
    if (!first) {
      first = request;
    } else if (iree_status_is_ok(request->status)) {
      request->status = iree_status_clone(status);
    }
  }
  if (!first) {
    return status;
  }
  first->status = iree_status_join(first->status, status);
  return iree_ok_status();
}

iree_status_t loom_serve_text_media_projector_advance(
    loom_serve_text_media_projector_t* projector,
    loom_runtime_service_flags_t flags, bool* out_progress) {
  *out_progress = false;
  if (!projector || projector->phase == MEDIA_FAILED) {
    return iree_ok_status();
  }
  const bool stopping =
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  iree_status_t status = iree_ok_status();
  if (projector->phase == MEDIA_PREPARING ||
      projector->phase == MEDIA_BATCHING ||
      projector->phase == MEDIA_COLLECTING) {
    if (!loom_runtime_readiness_take(&projector->readiness,
                                     &projector->cpu_task.result, &status)) {
      return status;
    }
    *out_progress = true;
    if (projector->phase == MEDIA_COLLECTING) {
      if (iree_status_is_ok(status)) {
        loom_service_finite_model_complete(projector->model);
        loom_serve_text_media_projector_publish(projector, true);
        if (!stopping) {
          loom_serve_text_media_projector_cache_cohort(projector);
        }
        for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
          loom_serve_text_media_job_t* job = projector->cohort[i];
          job->prepared = projector->prepared[i];
          if (!job->request || !job->prepared.units) {
            loom_serve_text_media_job_release(job);
          }
        }
        loom_serve_text_media_projector_retire_cohort(projector);
      }
    } else if (projector->phase == MEDIA_PREPARING) {
      for (iree_host_size_t i = 0; i < projector->count; ++i) {
        loom_serve_text_media_request_t* request = projector->jobs[i].request;
        if (request) {
          request->status =
              iree_status_join(request->status, request->forecast_status);
          request->forecast_status = iree_ok_status();
          if (request->await_producer) {
            projector->jobs[i].cacheable = false;
          }
        }
      }
      if (!iree_status_is_ok(status)) {
        for (iree_host_size_t i = 0; i < projector->count; ++i) {
          projector->cohort[i] = &projector->jobs[i];
        }
        status = loom_serve_text_media_projector_reject(
            projector->count, projector->cohort, status);
      }
      // Establish each request's terminal input outcome before selecting any
      // of its sibling images into a device cohort.
      for (iree_host_size_t i = 0; i < projector->count; ++i) {
        if (!iree_status_is_ok(projector->jobs[i].status)) {
          loom_serve_text_media_job_release(&projector->jobs[i]);
        }
      }
      projector->phase = MEDIA_PREPARED;
    } else if (!iree_status_is_ok(status)) {
      status = loom_serve_text_media_projector_reject(
          projector->cohort_count, projector->cohort, status);
      loom_serve_text_media_projector_complete(projector);
    } else {
      projector->phase = MEDIA_SPECIALIZING;
    }
  } else if (projector->phase == MEDIA_RUNNING) {
    if (!loom_runtime_readiness_take(&projector->readiness,
                                     &projector->device_wait.wait.result,
                                     &status)) {
      return status;
    }
    *out_progress = true;
    if (iree_status_is_ok(status)) {
      projector->phase = MEDIA_COLLECTING;
      loom_runtime_readiness_schedule(&projector->readiness,
                                      loom_serve_text_media_projector_collect,
                                      projector, &projector->cpu_task);
    }
  }
  if (!iree_status_is_ok(status)) {
    projector->phase = MEDIA_FAILED;
    return status;
  }
  if (projector->phase == MEDIA_SPECIALIZING) {
    bool live = false;
    for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
      live |= projector->cohort[i]->request != NULL;
    }
    const bool cancel = stopping || !live;
    loom_service_specialization_result_t result;
    const loom_service_specialization_flags_t specialization_flags =
        cancel ? LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL
               : LOOM_SERVICE_SPECIALIZATION_FLAG_NONE;
    status = loom_service_finite_model_advance_batch(
        projector->model, specialization_flags, &result);
    if (!iree_status_is_ok(status)) {
      loom_service_finite_model_release_batch(projector->model);
      projector->phase = MEDIA_FAILED;
      *out_progress = true;
    } else if (!iree_status_is_ok(result.rejection)) {
      loom_service_finite_model_release_batch(projector->model);
      status = loom_serve_text_media_projector_reject(
          projector->cohort_count, projector->cohort, result.rejection);
      loom_serve_text_media_projector_complete(projector);
      *out_progress = true;
    } else if (result.complete) {
      if (cancel) {
        loom_service_finite_model_release_batch(projector->model);
        loom_serve_text_media_projector_complete(projector);
      } else {
        projector->phase = MEDIA_WAITING;
      }
      *out_progress = true;
    }
  }
  if (iree_status_is_ok(status) && projector->phase == MEDIA_WAITING) {
    bool live = false;
    for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
      live |= projector->cohort[i]->request != NULL;
    }
    if (stopping || !live) {
      loom_runtime_residency_cancel_admission(
          loom_service_finite_model_residency(projector->model));
      loom_service_finite_model_release_batch(projector->model);
      loom_serve_text_media_projector_complete(projector);
      *out_progress = true;
    } else {
      loom_runtime_residency_admission_t admission;
      status = loom_runtime_residency_try_admit(
          loom_service_finite_model_residency(projector->model), &admission);
      if (iree_status_is_ok(status) &&
          admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
        status = loom_serve_text_media_projector_submit(projector);
        *out_progress = true;
      } else if (iree_status_is_ok(status) &&
                 admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
        if (loom_serve_text_media_projector_clear_cache(projector)) {
          status = loom_runtime_residency_try_admit(
              loom_service_finite_model_residency(projector->model),
              &admission);
        }
        if (iree_status_is_ok(status) &&
            admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
          status = loom_serve_text_media_projector_submit(projector);
          *out_progress = true;
        } else if (iree_status_is_ok(status) &&
                   admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
          for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
            loom_serve_text_media_job_t* job = projector->cohort[i];
            if (job->request) {
              job->status =
                  iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                   "image parameters exceed available capacity");
            }
          }
          loom_runtime_residency_cancel_admission(
              loom_service_finite_model_residency(projector->model));
          loom_service_finite_model_release_batch(projector->model);
          loom_serve_text_media_projector_complete(projector);
          *out_progress = true;
        }
      }
    }
  }
  if (!iree_status_is_ok(status)) {
    projector->phase = MEDIA_FAILED;
  } else if (stopping &&
             !loom_serve_text_media_projector_is_pending(projector)) {
    for (iree_host_size_t i = 0; i < projector->count; ++i) {
      loom_serve_text_media_job_release(&projector->jobs[i]);
    }
    projector->count = 0;
    projector->phase = MEDIA_GATHER;
  } else if (projector->phase == MEDIA_PREPARED) {
    loom_serve_text_media_projector_select(projector);
    *out_progress = true;
  }
  return status;
}

void loom_serve_text_media_projector_free(
    loom_serve_text_media_projector_t* projector) {
  if (!projector) {
    return;
  }
  loom_service_finite_model_set_observer(projector->model,
                                         (loom_runtime_wake_callback_t){0});
  loom_serve_text_media_projector_clear_cache(projector);
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_release(&projector->jobs[i]);
  }
  loom_runtime_readiness_deinitialize(&projector->readiness);
  loom_service_finite_result_release(projector->result);
  iree_allocator_free_aligned(projector->host_allocator, projector);
}
