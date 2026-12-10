// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_XDNA_UMD_DRM_CONTROLLER_QUEUE_H_
#define AMDF_SRC_XDNA_UMD_DRM_CONTROLLER_QUEUE_H_

#include <stdint.h>

// Version 1 of amdxdna's aie4_host_queue.h. CREATE_HWCTX initializes this
// header in the supplied BO when the kernel publishes into a shared queue.
// libamdf reads the header. Packet construction and the doorbell stay in the
// driver, including when the controller uses indirect descriptors.
typedef struct amdf_linux_xdna_controller_header_t {
  // Exclusive firmware read frontier, also advanced by driver cancellation.
  uint64_t read_index;
  // Major layout version.
  uint16_t major;
  // Compatible minor layout version.
  uint16_t minor;
  // Number of native 64-byte packet slots.
  uint32_t capacity;
  // Separates the firmware and driver indices onto distinct cache lines.
  uint64_t reserved_read[6];
  // Exclusive driver publication frontier.
  uint64_t write_index;
  // Reserved portion of the producer cache line.
  uint64_t reserved_write[6];
  // Firmware address of the first packet immediately after this header.
  uint64_t data_address;
} amdf_linux_xdna_controller_header_t;

// Reserve the larger of the two version 1 layouts. At level 2 each slot
// has a 64-byte packet, an 8-byte header, and up to 36 indirect addresses
// and their 32-byte payloads. The driver chooses the layout and capacity.
enum {
  AMDF_LINUX_XDNA_CONTROLLER_QUEUE_BYTES =
      sizeof(amdf_linux_xdna_controller_header_t) +
      32 * (64 + 8 + 36 * (8 + 32)),
};

#endif  // AMDF_SRC_XDNA_UMD_DRM_CONTROLLER_QUEUE_H_
