// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Capability detection for io_uring proactor.
//
// This module probes the kernel for supported io_uring features and opcodes
// to determine what capabilities are available at runtime. The probing happens
// once during proactor creation and the results are cached.

#include <errno.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "iree/async/platform/io_uring/defs.h"
#include "iree/async/platform/io_uring/uring.h"
#include "iree/async/proactor.h"

//===----------------------------------------------------------------------===//
// Capability detection
//===----------------------------------------------------------------------===//

// Maximum opcode we need to probe. SEND_ZC is 47, SENDMSG_ZC is 48.
// Round up to 64 for a clean uint64_t bitmask.
#define IREE_IO_URING_PROBE_OPCODE_COUNT 64

iree_status_t iree_async_proactor_io_uring_probe_worker_affinity(
    iree_io_uring_ring_t* ring) {
  // Registration opcodes have no capability query. A non-null address outside
  // userspace reaches the mask-copy check without ever installing a mask on
  // the creating task's io-wq (which may already serve other rings). Supported
  // kernels return EFAULT; older kernels or syscall policy reject the opcode.
  int result = iree_io_uring_ring_register(ring, IREE_IORING_REGISTER_IOWQ_AFF,
                                           (void*)(uintptr_t)UINTPTR_MAX, 1);
  if (result == -EFAULT) {
    return iree_ok_status();
  }
  if (result == -EINVAL || result == -ENOSYS || result == -EOPNOTSUPP ||
      result == -EPERM || result == -EACCES) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "io_uring worker affinity is unavailable: %s",
                            strerror(-result));
  }
  return iree_make_status(
      result < 0 ? iree_status_code_from_errno(-result) : IREE_STATUS_INTERNAL,
      "io_uring worker affinity probe failed (%d)", result);
}

iree_status_t iree_async_proactor_io_uring_probe_buffer_ring(
    iree_io_uring_ring_t* ring, void* probe_page, bool* out_supported) {
  *out_supported = false;
  iree_io_uring_buf_reg_t registration = {0};
  registration.ring_addr = (uint64_t)(uintptr_t)probe_page;
  registration.ring_entries = 1;
  int result = iree_io_uring_ring_register(ring, IREE_IORING_REGISTER_PBUF_RING,
                                           &registration, 1);
  // This known-valid geometry distinguishes an unavailable optional mechanism
  // from errors in later caller registrations. Opcode availability alone does
  // not cover kernel backports or syscall policy restrictions.
  if (result == -EINVAL || result == -ENOSYS || result == -EOPNOTSUPP ||
      result == -EPERM || result == -EACCES) {
    return iree_ok_status();
  }
  if (result < 0) {
    return iree_make_status(iree_status_code_from_errno(-result),
                            "provided-buffer ring probe failed: %s",
                            strerror(-result));
  }
  memset(&registration, 0, sizeof(registration));
  result = iree_io_uring_ring_register(ring, IREE_IORING_UNREGISTER_PBUF_RING,
                                       &registration, 1);
  if (result < 0) {
    return iree_make_status(iree_status_code_from_errno(-result),
                            "provided-buffer ring probe retirement failed: %s",
                            strerror(-result));
  }
  *out_supported = true;
  return iree_ok_status();
}

// Tagged resource removal posts its CQE synchronously when no I/O borrows it.
// This observes the actual replacement contract without binding an R_DISABLED
// ring to this thread or submitting any I/O during construction.
static int iree_async_proactor_io_uring_probe_clone_suffix(
    iree_io_uring_ring_t* ring, int source_fd, void* probe_page,
    uint32_t table_capacity, bool* out_preserved) {
  *out_preserved = false;
  const uint64_t retirement_tag = UINT64_MAX;
  struct iovec buffer = {probe_page, 1};
  iree_io_uring_rsrc_update2_t update = {
      .offset = table_capacity - 1,
      .data = (uint64_t)(uintptr_t)&buffer,
      .tags = (uint64_t)(uintptr_t)&retirement_tag,
      .nr = 1,
  };
  int result = iree_io_uring_ring_register(
      ring, IREE_IORING_REGISTER_BUFFERS_UPDATE, &update, sizeof(update));
  if (result < 0) {
    return result;
  }
  iree_io_uring_clone_buffers_t clone = {
      .src_fd = (uint32_t)source_fd,
      .flags = IREE_IORING_REGISTER_DST_REPLACE,
      .nr = 1,
  };
  result = iree_io_uring_ring_register(ring, IREE_IORING_REGISTER_CLONE_BUFFERS,
                                       &clone, 1);
  if (result < 0) {
    return result;
  }
  *out_preserved = !iree_io_uring_ring_cq_ready(ring);

  // Both kernel behaviors now produce exactly one retirement notification:
  // during the clone if its suffix was lost, or during this explicit clear.
  memset(&buffer, 0, sizeof(buffer));
  update.tags = 0;
  result = iree_io_uring_ring_register(
      ring, IREE_IORING_REGISTER_BUFFERS_UPDATE, &update, sizeof(update));
  if (result < 0) {
    return result;
  }
  iree_io_uring_cqe_t* completion = iree_io_uring_ring_peek_cqe(ring);
  if (!completion || completion->user_data != retirement_tag ||
      completion->res != 0) {
    return -EIO;
  }
  iree_io_uring_ring_cq_advance(ring, 1);
  return 0;
}

iree_status_t iree_async_proactor_io_uring_probe_buffer_clone(
    iree_io_uring_ring_t* ring, void* probe_page, uint16_t table_capacity,
    bool* out_supported) {
  *out_supported = false;
  // Match the caller-side pin owner: no mapped SQ/CQ or SINGLE_ISSUER binding.
  iree_io_uring_params_t parameters = {0};
  int source_fd = 0;
  do {
    source_fd = (int)syscall(IREE_IO_URING_SYSCALL_SETUP, 1, &parameters);
  } while (source_fd < 0 && errno == EINTR);
  int result = source_fd < 0 ? -errno : 0;
  iree_io_uring_rsrc_register_t registration = {
      .nr = 1,
      .flags = IREE_IORING_RSRC_REGISTER_SPARSE,
  };
  if (source_fd >= 0) {
    do {
      result = (int)syscall(IREE_IO_URING_SYSCALL_REGISTER, source_fd,
                            IREE_IORING_REGISTER_BUFFERS2, &registration,
                            sizeof(registration));
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
      result = -errno;
    }
  }
  if (result >= 0) {
    iree_io_uring_clone_buffers_t clone = {
        .src_fd = (uint32_t)source_fd,
        .flags = IREE_IORING_REGISTER_DST_REPLACE,
        .nr = 1,
    };
    result = iree_io_uring_ring_register(
        ring, IREE_IORING_REGISTER_CLONE_BUFFERS, &clone, 1);
  }
  // Linux 6.12 supports CLONE_BUFFERS but returns EBUSY when the destination
  // already has the sparse table this probe intentionally replaces. Native
  // destination replacement is therefore unavailable on those kernels.
  const bool unavailable = result == -EINVAL || result == -ENOSYS ||
                           result == -EOPNOTSUPP || result == -EPERM ||
                           result == -EACCES || result == -EBUSY;
  if (result >= 0) {
    bool preserves_suffix = false;
    result = iree_async_proactor_io_uring_probe_clone_suffix(
        ring, source_fd, probe_page, table_capacity, &preserves_suffix);
    if (result >= 0 && !preserves_suffix) {
      // Reuse the probe's empty ring for metadata-only composition. Fixed
      // kernels need neither the descriptor nor additional attachment calls.
      ring->registration.buffer_clone_capacity = table_capacity;
      ring->registration.buffer_clone_scratch_fd = source_fd;
      source_fd = -1;
    }
  }
  if (source_fd >= 0) {
    close(source_fd);
  }
  if (unavailable) {
    return iree_ok_status();
  }
  if (result < 0) {
    return iree_make_status(iree_status_code_from_errno(-result),
                            "buffer clone probe failed: %s", strerror(-result));
  }
  *out_supported = true;
  return iree_ok_status();
}

// Probes the kernel for supported io_uring opcodes.
// Returns a bitmask where bit N is set if opcode N is supported.
// This is used to detect kernel features that don't have feature flags.
//
// The probe is performed via IORING_REGISTER_PROBE which requires an
// active ring (so this must be called after io_uring_setup succeeds).
static iree_status_t iree_async_proactor_io_uring_probe_opcodes(
    iree_io_uring_ring_t* ring, uint64_t* out_supported_opcodes) {
  *out_supported_opcodes = 0;

  // Stack-allocate the probe structure with space for opcodes.
  // We use a union to ensure proper alignment for the probe struct while
  // providing enough space for the flexible array member.
  union {
    iree_io_uring_probe_t probe;
    uint8_t storage[sizeof(iree_io_uring_probe_t) +
                    IREE_IO_URING_PROBE_OPCODE_COUNT *
                        sizeof(iree_io_uring_probe_op_t)];
  } probe_buffer;
  memset(&probe_buffer, 0, sizeof(probe_buffer));

  iree_io_uring_probe_t* probe = &probe_buffer.probe;

  int result =
      iree_io_uring_ring_register(ring, IREE_IORING_REGISTER_PROBE, probe,
                                  IREE_IO_URING_PROBE_OPCODE_COUNT);
  if (result < 0) {
    int error_number = -result;
    return iree_make_status(iree_status_code_from_errno(error_number),
                            "io_uring_register PROBE failed (%d)",
                            error_number);
  }

  // Build the bitmask from probe results.
  uint64_t mask = 0;
  uint8_t ops_count = probe->ops_len;
  if (ops_count > IREE_IO_URING_PROBE_OPCODE_COUNT) {
    ops_count = IREE_IO_URING_PROBE_OPCODE_COUNT;
  }
  for (uint8_t i = 0; i < ops_count; ++i) {
    if (probe->ops[i].flags & IREE_IO_URING_OP_SUPPORTED) {
      uint8_t opcode = probe->ops[i].op;
      if (opcode < 64) {
        mask |= (1ULL << opcode);
      }
    }
  }

  *out_supported_opcodes = mask;
  return iree_ok_status();
}

// Minimum kernel feature requirements and capability detection.
//
// Baseline: kernel 5.7+ (IORING_FEAT_FAST_POLL)
// This baseline provides:
//   - Linked SQEs (IOSQE_IO_LINK, 5.3+)
//   - Absolute timeouts (IORING_TIMEOUT_ABS, 5.4+)
//   - Fast poll for efficient POLL_ADD (5.7+)
//   - Fixed files via IORING_REGISTER_FILES (5.1+)
//   - Registered buffers via IORING_REGISTER_BUFFERS (5.1+)
//
// Conditional capabilities (probed via io_uring_register PROBE):
//   - MULTISHOT: SOCKET opcode (45) present → kernel 5.19+
//   - ZERO_COPY_SEND: SEND_ZC opcode (47) present → kernel 6.0+
//
// When bumping the baseline to 6.0+, move MULTISHOT and ZERO_COPY_SEND
// to the unconditional set and optionally remove the probe logic.
//
// Returns IREE_STATUS_UNAVAILABLE if the kernel is too old.
iree_status_t iree_async_proactor_io_uring_detect_capabilities(
    iree_io_uring_ring_t* ring, uint32_t ring_features,
    iree_async_proactor_capabilities_t* out_capabilities) {
  *out_capabilities = IREE_ASYNC_PROACTOR_CAPABILITY_NONE;

  // Require kernel 5.7+ for baseline io_uring stability.
  // IORING_FEAT_FAST_POLL was added in 5.7 and is our minimum requirement.
  if (!iree_any_bit_set(ring_features, IREE_IORING_FEAT_FAST_POLL)) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "io_uring requires Linux kernel 5.7 or later; this kernel lacks "
        "IORING_FEAT_FAST_POLL (features=0x%08x). On older kernels, IREE "
        "falls back to the portable threaded backend. See "
        "https://iree.dev/guides/deployment/linux-kernel-requirements",
        ring_features);
  }

  // Baseline capabilities (5.7+): always present when we get here.
  *out_capabilities = IREE_ASYNC_PROACTOR_CAPABILITY_ABSOLUTE_TIMEOUT |
                      IREE_ASYNC_PROACTOR_CAPABILITY_LINKED_OPERATIONS |
                      IREE_ASYNC_PROACTOR_CAPABILITY_FIXED_FILES |
                      IREE_ASYNC_PROACTOR_CAPABILITY_REGISTERED_BUFFERS |
                      IREE_ASYNC_PROACTOR_CAPABILITY_DMABUF |
                      IREE_ASYNC_PROACTOR_CAPABILITY_DEVICE_FENCE;

  // Probe for newer capabilities that require specific opcodes.
  uint64_t supported_opcodes = 0;
  IREE_RETURN_IF_ERROR(
      iree_async_proactor_io_uring_probe_opcodes(ring, &supported_opcodes));

  // MULTISHOT: available since 5.19 with ACCEPT.
  // We detect 5.19+ by checking for SOCKET opcode (45), added in 5.19.
  if (supported_opcodes & (1ULL << IREE_IORING_OP_SOCKET)) {
    *out_capabilities |= IREE_ASYNC_PROACTOR_CAPABILITY_MULTISHOT;
  }

  // ZERO_COPY_SEND: available since 6.0.
  // Check for SEND_ZC opcode (47) directly.
  if (supported_opcodes & (1ULL << IREE_IORING_OP_SEND_ZC)) {
    *out_capabilities |= IREE_ASYNC_PROACTOR_CAPABILITY_ZERO_COPY_SEND;
  }

  // FUTEX_OPERATIONS: available since 6.7.
  // Check for FUTEX_WAIT opcode (51) directly.
  if (supported_opcodes & (1ULL << IREE_IORING_OP_FUTEX_WAIT)) {
    *out_capabilities |= IREE_ASYNC_PROACTOR_CAPABILITY_FUTEX_OPERATIONS;
  }

  // PROACTOR_MESSAGING: available since 5.18.
  // Check for MSG_RING opcode (40) directly.
  if (supported_opcodes & (1ULL << IREE_IORING_OP_MSG_RING)) {
    *out_capabilities |= IREE_ASYNC_PROACTOR_CAPABILITY_PROACTOR_MESSAGING;
  }

  return iree_ok_status();
}
