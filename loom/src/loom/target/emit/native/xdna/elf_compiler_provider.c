// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/native/xdna/elf_compiler_provider.h"

#include "loom/target/arch/amd/xdna/array/artifact.h"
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

static iree_status_t loom_xdna_emit(const loom_target_emit_request_t* request,
                                    bool* out_emitted,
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

static const loom_target_emitter_t kEmitter = {
    .name = IREE_SVL("xdna"),
    .public_artifact_format = IREE_SVL("xdna"),
    .default_identifier = IREE_SVL("module.xdna"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_ELF,
    .emit = loom_xdna_emit,
};
static const loom_target_emitter_t* const kEmitters[] = {&kEmitter};

#if LOOM_XDNA_HAVE_AIE2P
const loom_target_provider_t loom_aie2p_xdna_artifact_provider = {
    .emitter_list = {.values = kEmitters, .count = IREE_ARRAYSIZE(kEmitters)},
    .canonical_kernel_emitter = &kEmitter,
    .canonical_kernel_fact_type = &loom_aie2p_target_fact_type,
};
#endif  // LOOM_XDNA_HAVE_AIE2P

#if LOOM_XDNA_HAVE_AIE4
const loom_target_provider_t loom_aie4_xdna_artifact_provider = {
    .emitter_list = {.values = kEmitters, .count = IREE_ARRAYSIZE(kEmitters)},
    .canonical_kernel_emitter = &kEmitter,
    .canonical_kernel_fact_type = &loom_aie4_target_fact_type,
};
#endif  // LOOM_XDNA_HAVE_AIE4

static const loom_target_provider_t* const kXdnaCompilerProviders[] = {
#if LOOM_XDNA_HAVE_AIE2P
    &loom_aie2p_target_provider,
    &loom_aie2p_xdna_artifact_provider,
#endif  // LOOM_XDNA_HAVE_AIE2P
#if LOOM_XDNA_HAVE_AIE4
    &loom_aie4_target_provider,
    &loom_aie4_xdna_artifact_provider,
#endif  // LOOM_XDNA_HAVE_AIE4
};

const loom_target_provider_set_t loom_xdna_compiler_provider_set = {
    .providers = kXdnaCompilerProviders,
    .provider_count = IREE_ARRAYSIZE(kXdnaCompilerProviders),
};

iree_status_t loom_xdna_select_profile(
    iree_string_view_t key, const loom_target_profile_t** out_profile) {
  *out_profile = NULL;
#if LOOM_XDNA_HAVE_AIE4
  if (iree_string_view_consume_prefix(&key, IREE_SV("amd.xdna.aie4:"))) {
    return loom_aie4_select_profile(key, out_profile);
  }
#endif  // LOOM_XDNA_HAVE_AIE4
#if LOOM_XDNA_HAVE_AIE2P
  const loom_aie2p_target_profile_t* profile = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2p_target_profile_select(key, &profile));
  *out_profile = &profile->base;
  return iree_ok_status();
#else
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown XDNA target '%.*s'", (int)key.size,
                          key.data);
#endif  // LOOM_XDNA_HAVE_AIE2P
}

iree_string_view_t loom_xdna_deployment_key(
    const loom_target_profile_t* profile) {
#if LOOM_XDNA_HAVE_AIE4
  if (profile->type == &loom_aie4_target_profile_type) {
    return ((const loom_aie4_target_profile_t*)profile)->key;
  }
#endif  // LOOM_XDNA_HAVE_AIE4
#if LOOM_XDNA_HAVE_AIE2P
  const loom_aie2p_target_profile_t* aie2p =
      loom_aie2p_target_profile_cast(profile);
  if (aie2p && aie2p->kind == LOOM_AIE2P_TARGET_KIND_ARRAY &&
      aie2p->device_profile) {
    return iree_make_cstring_view(aie2p->device_profile->key);
  }
#endif  // LOOM_XDNA_HAVE_AIE2P
  return iree_string_view_empty();
}
