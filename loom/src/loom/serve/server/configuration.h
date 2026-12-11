// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_CONFIGURATION_H_
#define LOOM_SERVE_SERVER_CONFIGURATION_H_

#include "loom/runtime/device/pool.h"
#include "loom/runtime/program/sources.h"
#include "loom/runtime/program/variant_pool.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/service/kind.h"

#ifdef __cplusplus
extern "C" {
#endif

// Optional model-owned finite computation with independent preparation and
// parameter residency. The enclosing deployment supplies the source package,
// provider catalog, local path base, and device. Presence is established by a
// selected card contract or an authored prepare path. Options are owned; direct
// declarations also own their program and asset locators.
typedef struct loom_serve_finite_component_configuration_t {
  // Borrowed role contract owned by sources.card; NULL for direct programs.
  const loom_model_component_t* contract;
  // Owned cold VM program declaring component stages and parameter domains.
  iree_string_view_t prepare;
  // Owned warm VM program implementing the finite invocation contract.
  iree_string_view_t control;
  // Owned asset directory passed to the component's prepare function.
  iree_string_view_t assets;
  // Owned source-defined JSON object; omission becomes an empty object.
  iree_string_view_t options;
  // Idle request-code reuse, independent of checkpoint residency capacity.
  loom_runtime_variant_cache_options_t specialization_cache;
} loom_serve_finite_component_configuration_t;

// Share of host memory parked K/V may occupy before the oldest parks move to
// the spill directory, when spill_ram_percent is not authored.
#define LOOM_SERVE_TEXT_SPILL_RAM_PERCENT_DEFAULT 25

// Share of the spill directory's file system parked K/V files may occupy when
// spill_disk_percent is not authored.
#define LOOM_SERVE_TEXT_SPILL_DISK_PERCENT_DEFAULT 50

typedef struct loom_serve_text_configuration_t {
  // Owned checkpoint file path.
  iree_string_view_t weights;
  // Owned tokenizer JSON file path; empty for known-token sequence models.
  iree_string_view_t tokenizer;
  // Owned JSON array of tokenizer-special tokens that decoded output keeps as
  // text, such as chat message markers; empty for none. Resolved against the
  // tokenizer vocabulary when the model links.
  iree_string_view_t nonspecial_tokens;
  // Optional finite image component, prepared by media demand or explicit
  // component activation, independently of primary text preparation.
  loom_serve_finite_component_configuration_t image;
  // Initial resident directory capacity, capped by max_sessions when set.
  iree_host_size_t rows;
  // Maximum resident session owners; zero leaves concurrency memory-limited.
  iree_host_size_t max_sessions;
  // Successful overtakes per blocked oldest text request; zero is FIFO.
  iree_host_size_t admission_overtakes;
  // Logical context ceiling per row, not eagerly committed storage.
  iree_host_size_t context_capacity;
  // Largest automatically specialized packed token shape.
  iree_host_size_t prefill_capacity;
  // Explicit pinned endpoint slots, independent of active rows.
  iree_host_size_t checkpoint_capacity;
  // Evictable idle endpoints beyond resident rows; zero disables and
  // IREE_HOST_SIZE_MAX requests automatic sizing. A nonzero resolved count
  // requires one additional native endpoint for an admission exchange.
  iree_host_size_t session_cache_capacity;
  // Shared intermediate prefixes; zero disables and IREE_HOST_SIZE_MAX
  // requests automatic sizing, independently of the detached-history cache.
  iree_host_size_t prefix_cache_capacity;
  // Owned existing writable directory for parked K/V files, or empty to keep
  // every parked snapshot in host memory. A process owns the files of its
  // prefix and shard there, and a later process of the same prefix recovers
  // them.
  iree_string_view_t spill_directory;
  // Owned prefix of this deployment's spill file names, or empty for the
  // deployment name.
  iree_string_view_t spill_file_prefix;
  // Percent of the spill directory's file system (0-100) this deployment's
  // files may occupy. Ignored when spill_disk_bytes_set.
  iree_host_size_t spill_disk_percent;
  // Explicit disk budget in bytes; overrides spill_disk_percent when set.
  uint64_t spill_disk_bytes;
  bool spill_disk_bytes_set;
  // Percent of host memory (0-100) parked K/V may occupy in RAM before the
  // oldest parks are written to spill_directory. Ignored when
  // spill_ram_bytes_set.
  iree_host_size_t spill_ram_percent;
  // Explicit RAM budget in bytes; overrides spill_ram_percent when set.
  uint64_t spill_ram_bytes;
  bool spill_ram_bytes_set;
  // Soft additional initial storage target for automatic counts, in bytes.
  // IREE_HOST_SIZE_MAX selects the default from the configured device budget.
  // Zero disables automatic counts without altering explicit endpoint counts.
  iree_host_size_t cache_target_bytes;
  // Default output limit when a request omits max_tokens.
  iree_host_size_t max_tokens;
  // Proposed tokens after each anchor (0-7), validated by the model source.
  iree_host_size_t draft_depth;
  // Device-fed epochs per scheduling turn, one or two.
  iree_host_size_t continuation_epochs;
} loom_serve_text_configuration_t;

typedef struct loom_serve_image_configuration_t {
  // Owned checkpoint asset directory, interpreted by the source bootstrap.
  iree_string_view_t checkpoint;
  // Optional owned adapter asset path; empty means no adapter.
  iree_string_view_t adapter;
  // Fixed output pixel width, validated for the architecture by its source.
  uint32_t width;
  // Fixed output pixel height, validated for the architecture by its source.
  uint32_t height;
  // Text capacity requested from the source; its meaning is model-defined.
  uint32_t text_tokens;
  // Soft command-count target for barrier-aligned image submissions; zero is
  // one whole-program submission. This is not a wall-clock latency bound.
  uint32_t command_quantum;
} loom_serve_image_configuration_t;

// One source-defined deployment. Entries have independent logical state and
// admission capacity; the executable supplies their device group. Authored
// paths are retained unchanged, with a separate local directory base.
typedef struct loom_serve_model_configuration_t {
  // Allocator owning decoded strings, retained when this declaration is moved.
  iree_allocator_t host_allocator;
  // Selects the native modality contract and the configuration union member.
  loom_service_kind_t kind;
  // Owned visible ASCII identifier used in JSON and HTTP header selectors.
  iree_string_view_t name;
  // Owned machine-local device key; empty until singleton admission resolves
  // it.
  iree_string_view_t device;
  // Resolved group ordinal, assigned once by registry admission. Not authored.
  iree_host_size_t device_index;
  // Owned machine-local pool key; independent of execution placement.
  iree_string_view_t pool;
  // Resolved storage owner ordinal, assigned once by registry admission.
  iree_host_size_t pool_index;
  // Owned machine-local key of the fixed pool holding a text or sequence
  // deployment's mutable state: its K/V pages, recurrent slots and row and
  // epoch state. pool then holds only weights and command workspace, and
  // nothing moves memory between the two.
  iree_string_view_t state_pool;
  // Resolved state pool ordinal, assigned once by registry admission.
  iree_host_size_t state_pool_index;
  // Owned machine-local key of the shard set holding this ring's exchange
  // regions, or empty to hold them in the storage owner above.
  //
  // The two sets answer opposite questions and sizing them together is what
  // forces an impossible configuration. A card's bulk - weights, caches,
  // workspace - is read only by the card that owns it, while the partial a
  // shard publishes is read by its successor across the link. Peer visibility
  // is a property of the allocating scope, not of the read, so a pool whose
  // devices list a peer is bound into that peer's address space in whole:
  // every byte of it, not the bytes a peer touches. Naming one pool for both
  // therefore makes the entire model bulk peer-visible to buy a peer read of
  // tens of megabytes, and a peer binding is charged against the importing
  // card's aperture rather than its device memory. On a machine whose aperture
  // is half of host RAM, a model that fits device memory twice over does not
  // fit, and the import fails as RESOURCE_EXHAUSTED on a card that has already
  // uploaded its weights. Separating them lets the storage owner name one card
  // and stay local while only the small exchange set spans the ring.
  //
  // Keyed '<prefix>.<index>' like the storage set, because each region has to
  // live in its own publisher's memory for a successor's read to cross the
  // link at all. Empty is the whole of the compatibility contract: the ring
  // then resolves its exchange set from pool above and behaves as it did
  // before this field existed.
  iree_string_view_t ring_pool;
  // Tensor-parallel card count this deployment is one shard of. Zero and one
  // both describe a whole-model deployment and leave every sharded code path
  // inert. Not a device or pool selector: the shards of one model are separate
  // deployments, each naming its own device and storage owner.
  iree_host_size_t shard_count;
  // Zero-based index of the shard this deployment computes, below shard_count.
  iree_host_size_t shard_index;
  // Deployment assertion that its sampling decomposes over a vocabulary split.
  // Absent is false, and false keeps the output head whole on every card.
  bool sampling_decomposable;
  // Owned program paths, provider array/strings, local directory base, and
  // retained source package when registration supplied one.
  loom_runtime_sources_t sources;
  // Owned namespace after cold card resolution; sources borrows this value.
  // NULL while a local card reference is pending or for direct declarations.
  loom_runtime_sources_t* resolved_sources;
  // Owned restart declaration, including the original source namespace. Cold
  // card resolution and catalog export consume the same authored overrides.
  iree_string_view_t document;
  // Owned JSON object interpreted by the source prepare program.
  iree_string_view_t options;
  // Bounded host request credit. Text/speech/recognition exclude active model
  // requests; finite vector services include the active cohort. Image service
  // shares this credit plus its first request across queued and active items.
  iree_host_size_t pending_requests;
  // Retained execution choices, including original/pending/failed attempts.
  // Zero disables reconfiguration independently of modality admission.
  iree_host_size_t variant_capacity;
  // Idle source-selected request executables for finite vector/image
  // deployments.
  loom_runtime_variant_cache_options_t specialization_cache;
  // Register metadata without preparing the model until admission opens.
  bool start_drained;
  // Only the member selected by kind is initialized and owned.
  union {
    // Retained text or known-token sequence capacity and checkpoint inputs.
    loom_serve_text_configuration_t text;
    // Finite image deployment geometry and checkpoint inputs.
    loom_serve_image_configuration_t image;
    // Owned source asset directory for vector, speech, and recognition models.
    iree_string_view_t assets;
  };
} loom_serve_model_configuration_t;

// Parses a deployment with name, definition, optional model reference, device,
// admission, and base_directory. A model reference selects a local portable
// card. Its definition supplies kind and deployment overrides; cold resolution
// supplies the program and asset closure and canonical preset defaults.
// Direct definitions supply their own prepare/control paths, sources array,
// modality-specific inputs/capacities, and source-owned options.
// Unknown, duplicate, wrong-kind and invalid fields reject before any model
// I/O. Admission defaults to "open"; "drained" defers preparation. Device
// selection is an application device key; membership is resolved separately.
// sampling_decomposable is 0 or 1 and requires shards. It asserts that this
// deployment only ever samples in modes whose result survives a vocabulary
// split, which lets a sharded source slice its output head. Omission is the
// safe default and is not published at all.
// shards and shard declare a tensor-parallel identity: shards is the total
// card count and shard this deployment's zero-based index below it. Declaring
// shard requires shards, and omitting both is a whole-model deployment. The
// identity is published to the source prepare program as the reserved
// 'loom.shards' and 'loom.shard' members of its options object, so a
// deployment that also authors those keys is rejected - whether or not it
// declared shards, since authoring them without shards would hand the model
// program a ring the service never built. A count the model program does not
// implement is diagnosed by that program, not here.
// state_pool names the fixed, sized pool holding the mutable state of a text or
// sequence deployment and is rejected for other kinds. It must differ from
// pool.
// ring_pool optionally names a second shard set holding only the ring's
// exchange regions, keyed like pool and requiring shards. Omitting it keeps
// those regions in pool, exactly as before the field existed.
// document_directory supplies the local base for file input; a relative
// base_directory resolves within it. HTTP passes an empty document directory:
// relative filesystem references then require an explicit absolute base.
// An absolute base_directory overrides the document directory.
// package, when present, supplies a separate namespace for relative source and
// metadata references; parameter checkpoints remain filesystem references.
// All strings are copied and package is retained through deinitialization.
// Failure releases partial state and zeros the output.
iree_status_t loom_serve_model_configuration_initialize(
    iree_string_view_t json, iree_string_view_t document_directory,
    loom_runtime_package_t* package, iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model);
void loom_serve_model_configuration_deinitialize(
    loom_serve_model_configuration_t* model);

// Resolves a pending local card on a preparation worker, then reapplies the
// authored deployment over its canonical execution defaults. Returns a wholly
// independent declaration. The original remains owned by its registration.
// Device and pool bindings are preserved; no native resources are created here.
iree_status_t loom_serve_model_configuration_resolve(
    const loom_serve_model_configuration_t* model,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model);

// Reads a model card or deployment document. A card uses its model identity as
// the routing alias and its selected preset's canonical hosting defaults.
// preset chooses among a card's named presets; empty requires an unambiguous
// selection. Deployments own their selectors and reject a nonempty preset.
// This cold file-I/O entry belongs on a startup thread or preparation worker,
// never on the HTTP owner. No program or parameter payload is read here.
iree_status_t loom_serve_model_configuration_load(
    iree_string_view_t path, iree_string_view_t preset,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model);

// Reads a versioned catalog of managed deployment declarations. Success
// transfers the array and its entries to the caller. On failure both outputs
// are empty. The file and referenced model assets are read-only inputs.
iree_status_t loom_serve_model_catalog_load(
    iree_string_view_t path, iree_host_size_t capacity,
    iree_allocator_t allocator, iree_host_size_t* out_count,
    loom_serve_model_configuration_t** out_entries);

// Resolves this deployment's device against the caller's immutable group keys.
// Omission is accepted only with exactly one device. Both explicit and implied
// bindings must name an available device. Does not mutate the declaration or
// access source files/devices. Call once at admission, before publishing a
// model.
iree_status_t loom_serve_model_configuration_resolve_device(
    const loom_serve_model_configuration_t* model,
    iree_string_view_list_t device_names, iree_host_size_t* out_device_index);

// Resolves storage independently, then verifies that its declared consumers
// include the already-resolved execution device. Omission requires one pool
// that is not a state region. A state region is never a storage owner.
iree_status_t loom_serve_model_configuration_resolve_pool(
    const loom_serve_model_configuration_t* model, iree_host_size_t pool_count,
    const loom_runtime_pool_binding_t* pools, iree_host_size_t device_index,
    iree_host_size_t* out_pool_index);

// Resolves the state region of a text or sequence deployment. Omission
// requires exactly one region including the execution device. Other kinds
// resolve to IREE_HOST_SIZE_MAX.
iree_status_t loom_serve_model_configuration_resolve_state_pool(
    const loom_serve_model_configuration_t* model, iree_host_size_t pool_count,
    const loom_runtime_pool_binding_t* pools, iree_host_size_t device_index,
    iree_host_size_t* out_pool_index);

// Resolves a text deployment's spill settings into the options of its snapshot
// store, with identity naming the files its model loads from. Without
// spill_directory the result is empty and nothing is checked.
// Otherwise requires the directory to exist and be writable, and sets the RAM
// budget to spill_ram_bytes when authored, else spill_ram_percent of
// host_memory_bytes, which the caller reads from the operating system once and
// may leave zero when spill_ram_bytes is authored. Call at registration.
iree_status_t loom_serve_text_configuration_resolve_spill(
    const loom_serve_text_configuration_t* text, iree_string_view_t name,
    iree_host_size_t shard_index, uint64_t host_memory_bytes, uint64_t identity,
    loom_runtime_snapshot_store_options_t* out_options);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVER_CONFIGURATION_H_
