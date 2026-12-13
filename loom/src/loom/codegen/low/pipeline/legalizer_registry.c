// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/pipeline/legalizer_registry.h"

#include "loom/transforms/buffer/target_legalization.h"
#include "loom/transforms/conversion/target_legalization.h"
#include "loom/transforms/index/target_legalization.h"
#include "loom/transforms/kernel/target_legalization.h"
#include "loom/transforms/math/legalize.h"
#include "loom/transforms/scalar/target_legalization.h"
#include "loom/transforms/scalar/wide_division_legalization.h"
#include "loom/transforms/scf/lookup.h"
#include "loom/transforms/vector/coordinate_legalization.h"
#include "loom/transforms/vector/grouped_packet_legalization.h"
#include "loom/transforms/vector/target_legalization.h"
#include "loom/transforms/view/target_legalization.h"

iree_status_t loom_low_legalizer_registry_storage_initialize(
    loom_target_legalizer_provider_list_t target_provider_list,
    iree_allocator_t allocator,
    loom_target_legalizer_registry_storage_t* out_storage) {
  const loom_target_legalizer_provider_t* generic_providers[] = {
      // Rejected wide pairs share quotient/remainder arithmetic before the
      // generic index/scalar providers split them into separate operations.
      loom_scalar_wide_division_legalizer_provider(),
      loom_buffer_target_legalizer_provider(),
      loom_conversion_target_legalizer_provider(),
      loom_index_target_legalizer_provider(),
      loom_kernel_target_legalizer_provider(),
      // Grouped results must share packet boundaries before the reference
      // math provider expands a wide operation into independent primitives.
      loom_vector_grouped_packet_legalizer_provider(),
      loom_math_target_legalizer_provider(),
      loom_scalar_target_legalizer_provider(),
      loom_scf_lookup_legalizer_provider(),
      loom_vector_coordinate_legalizer_provider(),
      loom_vector_target_legalizer_provider(),
      loom_view_target_legalizer_provider(),
  };
  const loom_target_legalizer_provider_list_t provider_lists[] = {
      target_provider_list,
      loom_target_legalizer_provider_list_make(
          generic_providers, IREE_ARRAYSIZE(generic_providers)),
  };
  return loom_target_legalizer_registry_storage_initialize(
      provider_lists, IREE_ARRAYSIZE(provider_lists), allocator, out_storage);
}
