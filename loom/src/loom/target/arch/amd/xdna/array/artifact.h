// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_ARTIFACT_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_ARTIFACT_H_

#include "loom/analysis/symbol_facts.h"
#include "loom/target/arch/amd/xdna/device/deployment.h"
#include "loom/target/function_version.h"
#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_xdna_entry_t {
  // Retained Low definition in export ordinal order.
  const loom_op_t* function_op;
  // Stable name in the image directory.
  iree_string_view_t name;
  // Instruction contract selected for this entry.
  const loom_target_bundle_t* contract;
} loom_xdna_entry_t;

typedef struct loom_xdna_sources_t {
  // Shared target resolution cache for entries and their referenced workers.
  loom_symbol_fact_table_t symbols;
  // Indexed compiler versions for the invocation.
  loom_target_function_version_snapshot_t versions;
  // Most specific compatible deployment selected across retained entries.
  const loom_xdna_deployment_t* deployment;
  // Entries selected from this module.
  loom_xdna_entry_t* entries;
  // Number of populated entries.
  iree_host_size_t count;
} loom_xdna_sources_t;

typedef struct loom_xdna_artifact_backend_t {
  // Entry contracts accepted by this backend. The first names the emitted
  // array program when the caller retains its target bundle.
  const loom_target_bundle_t* const* contracts;
  // Number of accepted entry contracts.
  iree_host_size_t contract_count;
  // Canonical deployment constraint, or NULL for a generic entry.
  const loom_xdna_deployment_t* (*deployment)(const loom_target_facts_t* facts);
  // Builds one artifact, borrowing the invocation and its indexed workers.
  iree_status_t (*compile)(const loom_target_emit_request_t* request,
                           loom_xdna_sources_t* sources, bool* out_emitted,
                           iree_byte_sequence_t** out_contents);
  // Target-neutral artifact format of the emitted contents; zero denotes the
  // historical ELF format used by AIE2P/AIE4 backends.
  loom_target_artifact_format_t artifact_format;
} loom_xdna_artifact_backend_t;

// Resolves entries and their owning backend in the same pass over the module.
// All retained entries in one product must use the same native protocol.
iree_status_t loom_xdna_emit_artifact(
    const loom_target_emit_request_t* request,
    const loom_xdna_artifact_backend_t* const* backends,
    iree_host_size_t backend_count, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_ARTIFACT_H_
