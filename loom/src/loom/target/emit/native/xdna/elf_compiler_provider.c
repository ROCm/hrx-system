// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/native/xdna/elf_compiler_provider.h"

#include "loom/target/arch/amd/xdna/array/artifact.h"
#if LOOM_XDNA_HAVE_AIE2
#include "loom/target/arch/amd/xdna/aie2/emit/artifact.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/arch/amd/xdna/aie2/provider.h"
#endif  // LOOM_XDNA_HAVE_AIE2
#if LOOM_XDNA_HAVE_AIE4
#include "loom/target/arch/amd/xdna/aie4/artifact.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/aie4/provider.h"
#endif  // LOOM_XDNA_HAVE_AIE4
#if LOOM_XDNA_HAVE_AIE2P
#include "loom/target/arch/amd/xdna/aie2p/emit/artifact.h"
#include "loom/target/arch/amd/xdna/aie2p/facts.h"
#include "loom/target/arch/amd/xdna/aie2p/profile.h"
#include "loom/target/arch/amd/xdna/aie2p/provider.h"
#endif  // LOOM_XDNA_HAVE_AIE2P

static iree_status_t loom_xdna_emit_elf(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  static const loom_xdna_artifact_backend_t* const kBackends[] = {
#if LOOM_XDNA_HAVE_AIE2P
      &loom_aie2p_artifact_backend,
#endif  // LOOM_XDNA_HAVE_AIE2P
#if LOOM_XDNA_HAVE_AIE4
      &loom_aie4_artifact_backend,
#endif  // LOOM_XDNA_HAVE_AIE4
  };
  return loom_xdna_emit_artifact(request, kBackends, IREE_ARRAYSIZE(kBackends),
                                 out_emitted, out_artifact);
}

#if LOOM_XDNA_HAVE_AIE2
static iree_status_t loom_xdna_emit_transaction(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  static const loom_xdna_artifact_backend_t* const kBackends[] = {
      &loom_aie2_artifact_backend,
  };
  return loom_xdna_emit_artifact(request, kBackends, IREE_ARRAYSIZE(kBackends),
                                 out_emitted, out_artifact);
}
#endif  // LOOM_XDNA_HAVE_AIE2

static const loom_target_emitter_t kEmitter = {
    .name = IREE_SVL("xdna"),
    .public_artifact_format = IREE_SVL("xdna"),
    .default_identifier = IREE_SVL("module.xdna"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_ELF,
    .emit = loom_xdna_emit_elf,
};
static const loom_target_emitter_t* const kElfEmitters[] = {&kEmitter};

#if LOOM_XDNA_HAVE_AIE2
static const loom_target_emitter_t kTransactionEmitter = {
    .name = IREE_SVL("xdna-transaction"),
    .public_artifact_format = IREE_SVL("xdna_transaction"),
    .default_identifier = IREE_SVL("module.xdna_transaction"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION,
    .emit = loom_xdna_emit_transaction,
};
static const loom_target_emitter_t* const kTransactionEmitters[] = {
    &kTransactionEmitter};

const loom_target_provider_t loom_aie2_xdna_artifact_provider = {
    .emitter_list =
        {
            .values = kTransactionEmitters,
            .count = IREE_ARRAYSIZE(kTransactionEmitters),
        },
    .canonical_kernel_emitter = &kTransactionEmitter,
    .canonical_kernel_fact_type = &loom_aie2_target_fact_type,
};
#endif  // LOOM_XDNA_HAVE_AIE2

#if LOOM_XDNA_HAVE_AIE2P
const loom_target_provider_t loom_aie2p_xdna_artifact_provider = {
    .emitter_list =
        {
            .values = kElfEmitters,
            .count = IREE_ARRAYSIZE(kElfEmitters),
        },
    .canonical_kernel_emitter = &kEmitter,
    .canonical_kernel_fact_type = &loom_aie2p_target_fact_type,
};
#endif  // LOOM_XDNA_HAVE_AIE2P

#if LOOM_XDNA_HAVE_AIE4
const loom_target_provider_t loom_aie4_xdna_artifact_provider = {
    .emitter_list =
        {
            .values = kElfEmitters,
            .count = IREE_ARRAYSIZE(kElfEmitters),
        },
    .canonical_kernel_emitter = &kEmitter,
    .canonical_kernel_fact_type = &loom_aie4_target_fact_type,
};
#endif  // LOOM_XDNA_HAVE_AIE4

static const loom_target_provider_t* const kXdnaCompilerProviders[] = {
#if LOOM_XDNA_HAVE_AIE2
    &loom_aie2_target_provider,  &loom_aie2_xdna_artifact_provider,
#endif  // LOOM_XDNA_HAVE_AIE2
#if LOOM_XDNA_HAVE_AIE2P
    &loom_aie2p_target_provider, &loom_aie2p_xdna_artifact_provider,
#endif  // LOOM_XDNA_HAVE_AIE2P
#if LOOM_XDNA_HAVE_AIE4
    &loom_aie4_target_provider,  &loom_aie4_xdna_artifact_provider,
#endif  // LOOM_XDNA_HAVE_AIE4
};

const loom_target_provider_set_t loom_xdna_compiler_provider_set = {
    .providers = kXdnaCompilerProviders,
    .provider_count = IREE_ARRAYSIZE(kXdnaCompilerProviders),
};

static const loom_xdna_target_profile_t* loom_xdna_lookup_profile(
    iree_string_view_t key) {
#if LOOM_XDNA_HAVE_AIE4
  if (iree_string_view_consume_prefix(&key, IREE_SV("amd.xdna.aie4:"))) {
    return loom_aie4_lookup_profile(key);
  }
#endif  // LOOM_XDNA_HAVE_AIE4
#if LOOM_XDNA_HAVE_AIE2P
  const loom_xdna_target_profile_t* aie2p_profile =
      loom_aie2p_lookup_profile(key);
  if (aie2p_profile != NULL) {
    return aie2p_profile;
  }
#endif  // LOOM_XDNA_HAVE_AIE2P
#if LOOM_XDNA_HAVE_AIE2
  return loom_aie2_lookup_profile(key);
#else
  return NULL;
#endif  // LOOM_XDNA_HAVE_AIE2
}

iree_status_t loom_xdna_select_profile(
    iree_string_view_t key, const loom_target_profile_t** out_profile) {
  *out_profile = NULL;
  const loom_xdna_target_profile_t* profile =
      loom_xdna_lookup_profile(iree_string_view_trim(key));
  if (!profile) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown XDNA target '%.*s'", (int)key.size,
                            key.data);
  }
  *out_profile = &profile->base;
  return iree_ok_status();
}

static const loom_xdna_deployment_t* loom_xdna_profile_deployment(
    const loom_target_profile_t* profile) {
  static const loom_target_profile_type_t* const kTypes[] = {
#if LOOM_XDNA_HAVE_AIE2
      &loom_aie2_target_profile_type,
#endif  // LOOM_XDNA_HAVE_AIE2
#if LOOM_XDNA_HAVE_AIE2P
      &loom_aie2p_target_profile_type,
#endif  // LOOM_XDNA_HAVE_AIE2P
#if LOOM_XDNA_HAVE_AIE4
      &loom_aie4_target_profile_type,
#endif  // LOOM_XDNA_HAVE_AIE4
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kTypes); ++i) {
    if (profile->type == kTypes[i]) {
      return ((const loom_xdna_target_profile_t*)profile)->deployment;
    }
  }
  return NULL;
}

iree_string_view_t loom_xdna_deployment_key(
    const loom_target_profile_t* profile) {
  const loom_xdna_deployment_t* deployment =
      loom_xdna_profile_deployment(profile);
  return deployment ? deployment->key : iree_string_view_empty();
}

const loom_target_profile_t* loom_xdna_match_partition(
    iree_string_view_t key, const loom_target_profile_t* requirement) {
  const loom_xdna_target_profile_t* candidate = loom_xdna_lookup_profile(key);
  if (!candidate || !candidate->deployment ||
      !candidate->deployment->partition) {
    return NULL;
  }
  if (requirement) {
    if (requirement->type != candidate->base.type) {
      return NULL;
    }
    const loom_xdna_deployment_t* required =
        ((const loom_xdna_target_profile_t*)requirement)->deployment;
    if (!required ||
        !loom_xdna_deployment_satisfies(candidate->deployment, required)) {
      return NULL;
    }
    if (candidate->deployment == required) {
      return requirement;
    }
  }
  return &candidate->base;
}
