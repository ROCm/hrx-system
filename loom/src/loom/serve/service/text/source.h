// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SOURCE_H_
#define LOOM_SERVE_SERVICE_TEXT_SOURCE_H_

#include "iree/hal/vm/types.h"
#include "iree/vm/buffer.h"
#include "iree/vm/environment.h"
#include "iree/vm/module.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/tokenizer_cache.h"
#include "loom/serve/service/text/abi_v1.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/storage.h"
#include "loomc/target.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_runtime_jit_t loom_runtime_jit_t;

// Optional service role names for masked token selection. Resolved through
// loom_runtime_program_service_names on card-backed packages.
#define LOOM_SERVE_TEXT_ROLE_ENCODE_EPOCH_MASKED "encode_epoch_masked"
#define LOOM_SERVE_TEXT_ROLE_MODEL_VOCAB_SIZE "model_vocab_size"

// Source-owned preparation, independent of device bindings and invocation.
// Private construction may run on a shared worker; the model retains this
// representation and its descriptor tables through all warm program consumers.
typedef struct loom_serve_text_source_t {
  // Service contract selected before control and stage compilation.
  loom_serve_text_mode_t mode;
  // Individual rows submit and complete packed epochs when pooled or drafted.
  bool packed_rows;
  // Allocation policy for source-owned metadata and bytecode.
  iree_allocator_t host_allocator;
  // Construction registry for canonical VM/HAL reference descriptors.
  iree_vm_environment_t* environment;
  // Resolved byte-buffer reference descriptors.
  iree_vm_ref_types_t vm_types;
  // Resolved HAL reference descriptors, without device capabilities.
  iree_hal_vm_types_t types;
  // Compatibility data owned only by released version 1 text/sequence services.
  loom_serve_text_v1_t* v1;
  // Owned source declarations and parameter policies.
  loom_runtime_preparation_t* preparation;
  // Owned immutable checkpoint indexes shared by resident and demand reads.
  loom_runtime_parameter_sources_t* parameter_sources;
  // Compiled control bytecode awaiting native capability linking.
  iree_vm_module_t* module;
  // Opaque source state retained independently of the bootstrap invocation.
  iree_vm_buffer_t* control_state;
  // Owned deployment JSON shared with bootstrap and cold request policy.
  iree_vm_buffer_t* options;
  // Owned parsed vocabulary reused across requests and tokenizer borrowers.
  loom_runtime_tokenizer_t* tokenizer;
  // Source terminal marker retained until independent tokenizer construction.
  iree_vm_buffer_t* terminal_marker;
  // Source terminal marker resolved once against the tokenizer.
  int32_t eos_token;
  // Per-span speculative verification-stop capacity negotiated from the
  // package contract. Zero selects the released encode_epoch role.
  iree_host_size_t verification_stop_capacity;
  // Effective prefill capacity selected by source preparation.
  iree_host_size_t prefill_capacity;
  // Leading direct-row stages sharing one immutable parameter placement.
  // An epoch handling every row may declare zero.
  iree_host_size_t shared_stage_count;
  // Source-resolved cache addressability in token positions.
  iree_host_size_t pool_capacity;
  // Minimum permanent device bytes for the initial elastic pool layout.
  uint64_t initial_device_bytes;
  // Resolved service caches and exact cold storage sizing evidence.
  loom_serve_text_cache_selection_t cache;
} loom_serve_text_source_t;

// Consumes validated model options and produces preparation metadata plus the
// caller-owned storage description. Control compilation is independent once
// this returns. Both outputs retain partial ownership on failure and must be
// deinitialized by their owners. No device memory, queue submission, or shared
// pool mutation occurs. elastic_limit_bytes bounds initial device storage
// before parameter sources are opened. Use UINT64_MAX for fixed backing.
// Source state may retain copies of option views borrowed through this call.
// jit supplies the source grammar, model-local report, and immutable VM cache.
iree_status_t loom_serve_text_source_initialize(
    loom_runtime_jit_t* jit, const loom_serve_text_options_t* options,
    uint64_t elastic_limit_bytes, iree_allocator_t host_allocator,
    loom_serve_text_source_t* out_source,
    loom_serve_text_storage_t* out_storage);

// Compiles control bytecode after source initialization. Native compilation and
// parameter preparation may run in parallel; linking and source destruction
// require this call to retire first. Only module is written. Partial outputs
// remain owned by source on failure. Options and jit are borrowed through
// return.
iree_status_t loom_serve_text_source_compile_control(
    loom_runtime_jit_t* jit, const loom_serve_text_options_t* options,
    loom_serve_text_source_t* source);

// Resolves source terminal semantics after the model owner joins tokenizer
// construction and transfers the tokenizer into source. No device work occurs.
iree_status_t loom_serve_text_source_resolve_tokenizer(
    loom_serve_text_source_t* source);

// Releases partial or complete construction after all native model/program
// consumers have retired. Storage returned by initialize has its own owner.
void loom_serve_text_source_deinitialize(loom_serve_text_source_t* source);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_TEXT_SOURCE_H_
