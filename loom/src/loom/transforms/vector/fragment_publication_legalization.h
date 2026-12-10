// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared target-capability legalization for matrix-fragment publication.

#ifndef LOOM_TRANSFORMS_VECTOR_FRAGMENT_PUBLICATION_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_FRAGMENT_PUBLICATION_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the shared target-strategy provider for fragment publication. It is
// composed after target-owned providers so direct logical-coordinate stores
// win before staged publication through an admitted full-fragment store.
const loom_target_legalizer_provider_t*
loom_vector_fragment_publication_legalizer_provider(void);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_FRAGMENT_PUBLICATION_LEGALIZATION_H_
