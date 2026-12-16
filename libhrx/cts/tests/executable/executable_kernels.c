// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#define HRX_CTS_TEST_ATTRIBUTE_KERNEL \
  [[clang::amdgpu_kernel, gnu::visibility("protected")]]

HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_noop(void) {}

// Finite arithmetic for measuring copies on another stream. Keep the
// accumulator in registers so the workload does not stream through memory.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_fma_repeated(float* output,
                                                    unsigned int iterations) {
  const unsigned int index =
      __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() +
      __builtin_amdgcn_workitem_id_x();
  float value = 0.0f;
  for (unsigned int i = 0; i < iterations; ++i) {
    value = __builtin_fmaf(value, 0.9999f, 0.0001f);
  }
  output[index] = value;
}

typedef unsigned int hrx_read_vector_t __attribute__((ext_vector_type(4)));

// Grid-stride reads repeated over the same allocation, with a unique output
// per work-item so host validation can check the complete reduction.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_read_repeated(
    const hrx_read_vector_t* restrict input, unsigned long element_count,
    unsigned int passes, unsigned int* restrict output) {
  const unsigned long stride = __builtin_amdgcn_grid_size_x();
  const unsigned long index =
      __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() +
      __builtin_amdgcn_workitem_id_x();
  unsigned int accumulator = 0;
  for (unsigned int pass = 0; pass < passes; ++pass) {
    for (unsigned long i = index; i < element_count; i += stride) {
      hrx_read_vector_t value = input[i];
      accumulator ^= value.x + value.y + value.z + value.w + pass;
    }
  }
  output[index] = accumulator;
}

HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_store_output(unsigned int* output,
                                                    unsigned int value) {
  output[0] = value;
}

// The leading 16-bit scalar forces native ABI padding before the first
// pointer. Metadata queries and argument-array launches must agree on that
// padded layout.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_transform_padded_parameters(
    unsigned short bias, unsigned int* input, unsigned int scale,
    unsigned int* output) {
  output[0] = input[0] * scale + bias;
}

// Records every work-item instantiated by an exact-size dispatch. A launch of
// 100 work-items with a local size of 64 proves that the final workgroup has 36
// active lanes instead of being rejected or rounded up to 128 lanes.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_store_exact_workitem_indices(
    unsigned int local_size, unsigned int* output) {
  const unsigned int index = __builtin_amdgcn_workgroup_id_x() * local_size +
                             __builtin_amdgcn_workitem_id_x();
  output[index] = index + 1;
}

// Reports the packet geometry so callers can distinguish an exact partial
// workgroup from a launch whose requested workgroup size was silently reduced.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_report_dispatch_size(
    unsigned int* output) {
  if (__builtin_amdgcn_workgroup_id_x() == 0 &&
      __builtin_amdgcn_workitem_id_x() == 0) {
    output[0] = __builtin_amdgcn_grid_size_x();
    output[1] = __builtin_amdgcn_workgroup_size_x();
  }
}

[[gnu::used, gnu::visibility("protected")]] unsigned int hrx_device_global = 17;

typedef struct hrx_launch_gate_t {
  // Set once the gated kernel begins execution.
  unsigned int entered;
  // Set by the host to allow the gated kernel to finish.
  unsigned int released;
} hrx_launch_gate_t;

// Marks entry through coherent host memory and remains active until the host
// releases the launch. System-scope atomics make the gate observable across the
// host and every participating device.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_gated_store_output(
    hrx_launch_gate_t* gate, unsigned int* output, unsigned int value) {
  __atomic_store_n(&gate->entered, 1, __ATOMIC_RELEASE);
  while (!__atomic_load_n(&gate->released, __ATOMIC_ACQUIRE)) {
    __builtin_amdgcn_s_sleep(1);
  }
  output[0] = value;
}

typedef struct hrx_stream_overlap_probe_t {
  // Entry publication for each participating stream.
  unsigned int entered[2];
  // Whether each stream observed its peer before its finite probe retired.
  unsigned int observed_peer[2];
} hrx_stream_overlap_probe_t;

// Proves that two finite stream kernels can be resident concurrently without
// using host timing as an oracle. A shared FIFO queue runs the first probe to
// its finite bound before starting the second, leaving one observation clear.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_probe_stream_overlap(
    hrx_stream_overlap_probe_t* probe, unsigned int stream_index,
    unsigned int probe_iteration_count) {
  const unsigned int peer_index = stream_index ^ 1u;
  __atomic_store_n(&probe->entered[stream_index], 1, __ATOMIC_RELEASE);
  unsigned int observed_peer = 0;
  for (unsigned int i = 0; i < probe_iteration_count; ++i) {
    if (__atomic_load_n(&probe->entered[peer_index], __ATOMIC_ACQUIRE)) {
      observed_peer = 1;
      break;
    }
    __builtin_amdgcn_s_sleep(1);
  }
  __atomic_store_n(&probe->observed_peer[stream_index], observed_peer,
                   __ATOMIC_RELEASE);
}

typedef struct hrx_nested_pointer_arguments_t {
  unsigned int* input;
  unsigned int* output;
} hrx_nested_pointer_arguments_t;

// Exercises HIP's native argument packing with device pointers nested inside
// one by-value kernel argument.
HRX_CTS_TEST_ATTRIBUTE_KERNEL void hrx_transform_nested_pointers(
    hrx_nested_pointer_arguments_t pointers, unsigned int scale,
    unsigned int offset) {
  for (unsigned int i = 0; i < 4; ++i) {
    pointers.output[i] = pointers.input[i] * scale + offset;
  }
}
