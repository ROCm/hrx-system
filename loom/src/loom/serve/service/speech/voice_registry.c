// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/voice_registry.h"

iree_status_t loom_serve_speech_voice_registry_initialize(
    iree_allocator_t allocator, void* model, void (*release)(void*, void*),
    iree_host_size_t legacy_capacity,
    loom_serve_speech_voice_registry_t* out_registry) {
  *out_registry = (loom_serve_speech_voice_registry_t){
      .host_allocator = allocator, .model = model, .release = release};
  if (legacy_capacity) {
    out_registry->legacy_ordinals.bit_count = legacy_capacity;
    return iree_allocator_malloc_array(
        allocator, iree_bitmap_calculate_words(legacy_capacity),
        sizeof(*out_registry->legacy_ordinals.words),
        (void**)&out_registry->legacy_ordinals.words);
  }
  return iree_ok_status();
}

static void loom_serve_speech_voice_release(
    loom_serve_speech_voice_registry_t* registry,
    loom_serve_speech_voice_t* voice) {
  if (--voice->references) {
    return;
  }
  if (voice->prepared) {
    registry->release(registry->model, voice->prepared);
  }
  if (registry->legacy_ordinals.bit_count) {
    iree_bitmap_reset(registry->legacy_ordinals, voice->legacy_ordinal);
  }
  iree_allocator_free(registry->host_allocator, voice);
}

void loom_serve_speech_voice_registry_deinitialize(
    loom_serve_speech_voice_registry_t* registry) {
  for (iree_host_size_t i = 0; i < registry->count; ++i) {
    loom_serve_speech_voice_release(registry, registry->names[i]);
  }
  iree_allocator_free(registry->host_allocator, registry->names);
  iree_allocator_free(registry->host_allocator,
                      registry->legacy_ordinals.words);
}

static bool loom_serve_speech_voice_registry_find(
    const loom_serve_speech_voice_registry_t* registry, iree_string_view_t id,
    iree_host_size_t* out_index) {
  iree_host_size_t lo = 0, hi = registry->count;
  while (lo < hi) {
    iree_host_size_t mid = lo + (hi - lo) / 2;
    if (iree_string_view_compare(registry->names[mid]->id, id) < 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  *out_index = lo;
  return lo < registry->count &&
         iree_string_view_equal(registry->names[lo]->id, id);
}

iree_status_t loom_serve_speech_voice_registry_reserve(
    loom_serve_speech_voice_registry_t* registry, iree_string_view_t id,
    loom_serve_speech_voice_t** out_voice) {
  *out_voice = NULL;
  if (!registry->release) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "this model does not support voice uploads");
  }
  iree_host_size_t index = 0;
  if (loom_serve_speech_voice_registry_find(registry, id, &index)) {
    return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                            "voice '%.*s' is already registered or preparing",
                            (int)id.size, id.data);
  }
  iree_host_size_t ordinal = 0;
  if (registry->legacy_ordinals.bit_count) {
    ordinal = iree_bitmap_find_first_unset(registry->legacy_ordinals, 0);
    if (ordinal == registry->legacy_ordinals.bit_count) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "all voice slots are occupied; remove an unused voice");
    }
  }
  if (registry->count == registry->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        registry->host_allocator, registry->count + 1, sizeof(*registry->names),
        &registry->capacity, (void**)&registry->names));
  }
  iree_host_size_t size = 0;
  if (!iree_host_size_checked_add(sizeof(loom_serve_speech_voice_t), id.size,
                                  &size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "voice name is too long");
  }
  loom_serve_speech_voice_t* voice = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(registry->host_allocator, size, (void**)&voice));
  char* name = (char*)(voice + 1);
  memcpy(name, id.data, id.size);
  voice->id = iree_make_string_view(name, id.size);
  voice->references = 2;  // The published name and its enrollment job.
  voice->legacy_ordinal = ordinal;
  if (registry->legacy_ordinals.bit_count) {
    iree_bitmap_set(registry->legacy_ordinals, ordinal);
  }
  memmove(registry->names + index + 1, registry->names + index,
          (registry->count - index) * sizeof(*registry->names));
  registry->names[index] = voice;
  ++registry->count;
  *out_voice = voice;
  return iree_ok_status();
}

iree_status_t loom_serve_speech_voice_registry_capture(
    loom_serve_speech_voice_registry_t* registry, iree_string_view_t id,
    loom_serve_speech_voice_t** out_voice) {
  *out_voice = NULL;
  if (!registry->release || iree_string_view_is_empty(id)) {
    return iree_ok_status();
  }
  iree_host_size_t index = 0;
  if (!loom_serve_speech_voice_registry_find(registry, id, &index) ||
      !registry->names[index]->ready) {
    return iree_make_status(
        IREE_STATUS_NOT_FOUND,
        "voice '%.*s' is not registered; upload a recording first",
        (int)id.size, id.data);
  }
  loom_serve_speech_voice_t* voice = registry->names[index];
  ++voice->references;
  *out_voice = voice;
  return iree_ok_status();
}

iree_status_t loom_serve_speech_voice_registry_capture_all(
    loom_serve_speech_voice_registry_t* registry,
    const loom_serve_speech_voice_ids_t* ids,
    loom_serve_speech_voice_captures_t* out_captures) {
  *out_captures = (loom_serve_speech_voice_captures_t){0};
  if (!registry->release || !ids->count) {
    return iree_ok_status();
  }
  if (ids->count > 1) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        registry->host_allocator, ids->count, sizeof(*out_captures->entries),
        (void**)&out_captures->entries));
  }
  out_captures->count = ids->count;
  loom_serve_speech_voice_t** entries =
      ids->count == 1 ? &out_captures->single : out_captures->entries;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < ids->count && iree_status_is_ok(status);
       ++i) {
    status = loom_serve_speech_voice_registry_capture(
        registry, loom_serve_speech_voice_id(ids, i), &entries[i]);
    if (!iree_status_is_ok(status) && ids->count > 1) {
      status = iree_status_annotate_f(status, "voice at index %zu", i);
    }
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_voice_registry_release_all(registry, out_captures);
  }
  return status;
}

void loom_serve_speech_voice_registry_release_all(
    loom_serve_speech_voice_registry_t* registry,
    loom_serve_speech_voice_captures_t* captures) {
  if (captures->count == 1) {
    loom_serve_speech_voice_registry_release(registry, captures->single);
  } else if (captures->count > 1) {
    for (iree_host_size_t i = 0; i < captures->count; ++i) {
      loom_serve_speech_voice_registry_release(registry, captures->entries[i]);
    }
    iree_allocator_free(registry->host_allocator, captures->entries);
  }
  *captures = (loom_serve_speech_voice_captures_t){0};
}

static void loom_serve_speech_voice_registry_erase(
    loom_serve_speech_voice_registry_t* registry, iree_host_size_t index) {
  loom_serve_speech_voice_t* voice = registry->names[index];
  --registry->count;
  memmove(registry->names + index, registry->names + index + 1,
          (registry->count - index) * sizeof(*registry->names));
  loom_serve_speech_voice_release(registry, voice);
}

void loom_serve_speech_voice_registry_release(
    loom_serve_speech_voice_registry_t* registry,
    loom_serve_speech_voice_t* voice) {
  if (!voice) {
    return;
  }
  if (!voice->ready) {
    // Only the upload can capture an unpublished name. Its cancellation is
    // the unique owner of the corresponding withdrawal.
    iree_host_size_t index = 0;
    bool found =
        loom_serve_speech_voice_registry_find(registry, voice->id, &index);
    IREE_ASSERT(found && registry->names[index] == voice);
    (void)found;
    loom_serve_speech_voice_registry_erase(registry, index);
  }
  loom_serve_speech_voice_release(registry, voice);
}

iree_status_t loom_serve_speech_voice_registry_remove(
    loom_serve_speech_voice_registry_t* registry, iree_string_view_t id) {
  iree_host_size_t index = 0;
  if (!loom_serve_speech_voice_registry_find(registry, id, &index) ||
      !registry->names[index]->ready) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "voice is not registered");
  }
  loom_serve_speech_voice_registry_erase(registry, index);
  return iree_ok_status();
}
