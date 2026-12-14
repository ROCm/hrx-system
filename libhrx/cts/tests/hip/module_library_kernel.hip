// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

extern "C" __attribute__((device, managed)) unsigned int hrx_managed_value = 19;

// Constant allocations are image storage, independent of the per-kernel
// resource attributes used to calculate occupancy.
extern "C" __attribute__((constant, used, visibility("default"))) unsigned int
    hrx_attribute_constants[32] = {17, 29};
extern "C" __attribute__((constant, used, visibility("default"))) unsigned char
    hrx_attribute_unused_constants[129] = {};

// The host registration survives even on targets where the specialization
// has no body. Place it after the assembler's executable padding.
extern "C" __attribute__((global, section(".text.unreachable"))) void
hrx_unreachable(unsigned int*) {
  __builtin_unreachable();
}

extern "C" __attribute__((global)) void hrx_load_attribute_constant(
    unsigned int* output, unsigned int index) {
  if (__builtin_amdgcn_workgroup_id_x() == 0 &&
      __builtin_amdgcn_workitem_id_x() == 0) {
    output[0] = hrx_attribute_constants[index & 31];
  }
}

// HIP device compilation marks this kernel as requiring uniform workgroups.
// The extended launch API must reject a partial final workgroup before it can
// write |output|.
extern "C" __attribute__((global)) void hrx_uniform_store_output(
    unsigned int* output, unsigned int value) {
  output[0] = value;
}

// Return the full address. LLVM may fold an alignment check in the kernel
// using the very ABI guarantee the host is testing.
extern "C" __attribute__((global)) void hrx_store_kernarg_address(
    unsigned long long* output) {
  *output = (unsigned long long)__builtin_amdgcn_kernarg_segment_ptr();
}

extern "C" __attribute__((global)) void hrx_increment_managed_value(
    unsigned int increment, unsigned int* observed_value) {
  if (__builtin_amdgcn_workgroup_id_x() == 0 &&
      __builtin_amdgcn_workitem_id_x() == 0) {
    hrx_managed_value += increment;
    observed_value[0] = hrx_managed_value;
  }
}
