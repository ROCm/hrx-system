// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_VM_REF_PROVIDER_H_
#define IREE_VM_REF_PROVIDER_H_

#include "iree/vm/ref.h"

// Private to the core provider. Consumers resolve the registered table in
// their environment so separately linked code uses the same type identities.
extern const iree_vm_ref_type_table_t iree_vm_core_ref_table;
extern const iree_vm_ref_type_descriptor_t iree_vm_buffer_descriptor;
extern const iree_vm_ref_type_descriptor_t iree_vm_error_descriptor;

#endif  // IREE_VM_REF_PROVIDER_H_
