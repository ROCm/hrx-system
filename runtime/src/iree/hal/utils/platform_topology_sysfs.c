// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/platform_topology.h"

#if defined(IREE_PLATFORM_LINUX) && !defined(IREE_PLATFORM_WASM)

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/sysfs.h"

//===----------------------------------------------------------------------===//
// NUMA topology (Linux sysfs)
//===----------------------------------------------------------------------===//

iree_host_size_t iree_hal_platform_query_numa_node_count_impl(void) {
  // Read /sys/devices/system/node/online to get the list of online NUMA nodes.
  // Format: "0-3" (4 nodes) or "0" (single node) or "0,2-4" (nodes 0,2,3,4).
  char path[256];
  iree_snprintf(path, sizeof(path), "%s/node/online",
                iree_sysfs_get_root_path());

  char buffer[256];
  iree_host_size_t length = 0;
  if (!iree_sysfs_try_read_small_file(path, buffer, sizeof(buffer), &length)) {
    // Fallback: assume single NUMA node if sysfs file doesn't exist.
    return 1;
  }

  // Count the maximum node ID in the online list.
  uint32_t max_node_id = 0;
  iree_string_view_t text = iree_make_string_view(buffer, length);
  text = iree_string_view_trim(text);

  // Parse CPU list format (same format as CPU online).
  // We'll count the max ID seen.
  iree_host_size_t offset = 0;
  while (offset < text.size) {
    iree_host_size_t comma_pos = iree_string_view_find_char(text, ',', offset);
    iree_host_size_t segment_end =
        (comma_pos == IREE_STRING_VIEW_NPOS) ? text.size : comma_pos;
    iree_string_view_t segment =
        iree_string_view_substr(text, offset, segment_end - offset);
    segment = iree_string_view_trim(segment);

    if (!iree_string_view_is_empty(segment)) {
      iree_host_size_t dash_pos = iree_string_view_find_char(segment, '-', 0);
      if (dash_pos == IREE_STRING_VIEW_NPOS) {
        // Single node: "N".
        uint32_t node_id;
        if (iree_string_view_atoi_uint32(segment, &node_id)) {
          if (node_id > max_node_id) {
            max_node_id = node_id;
          }
        }
      } else {
        // Range: "N-M".
        iree_string_view_t end_str =
            iree_string_view_substr(segment, dash_pos + 1, IREE_HOST_SIZE_MAX);
        uint32_t end_node_id;
        if (iree_string_view_atoi_uint32(end_str, &end_node_id)) {
          if (end_node_id > max_node_id) {
            max_node_id = end_node_id;
          }
        }
      }
    }

    offset = (comma_pos == IREE_STRING_VIEW_NPOS) ? text.size : comma_pos + 1;
  }

  // Node count is max_id + 1.
  return (iree_host_size_t)(max_node_id + 1);
}

bool iree_hal_platform_try_query_numa_distance_impl(uint8_t node_a,
                                                    uint8_t node_b,
                                                    uint8_t* out_distance) {
  IREE_ASSERT_ARGUMENT(out_distance);
  *out_distance = 10;  // Default: same node.

  // Validate node IDs.
  iree_host_size_t node_count = iree_hal_platform_query_numa_node_count_impl();
  if (node_a >= node_count || node_b >= node_count) {
    return false;
  }

  // Same node: distance is 10 (standard NUMA distance for local node).
  if (node_a == node_b) {
    *out_distance = 10;
    return true;
  }

  // Read distance from /sys/devices/system/node/node<A>/distance.
  // Format: space-separated list of distances from node A to all other nodes.
  // Example (4-node system): "10 20 20 20" (node 0 distances to 0,1,2,3).
  char path[256];
  iree_snprintf(path, sizeof(path), "%s/node/node%u/distance",
                iree_sysfs_get_root_path(), node_a);

  char buffer[1024];
  iree_host_size_t length = 0;
  if (!iree_sysfs_try_read_small_file(path, buffer, sizeof(buffer), &length)) {
    // Distance file doesn't exist: assume default cross-node distance.
    *out_distance = 20;  // Default: one hop away.
    return true;
  }

  // Parse space-separated list of distances.
  iree_string_view_t text = iree_make_string_view(buffer, length);
  text = iree_string_view_trim(text);

  uint32_t current_node = 0;
  iree_host_size_t offset = 0;
  while (offset < text.size && current_node <= node_b) {
    // Skip leading whitespace.
    while (offset < text.size &&
           (text.data[offset] == ' ' || text.data[offset] == '\t')) {
      offset++;
    }

    if (offset >= text.size) {
      break;
    }

    // Find end of current number.
    iree_host_size_t number_start = offset;
    while (offset < text.size && text.data[offset] >= '0' &&
           text.data[offset] <= '9') {
      offset++;
    }

    iree_string_view_t number_str =
        iree_string_view_substr(text, number_start, offset - number_start);

    if (current_node == node_b) {
      // This is the distance we're looking for.
      uint32_t distance_value;
      if (iree_string_view_atoi_uint32(number_str, &distance_value)) {
        // Clamp to uint8_t range.
        *out_distance = (uint8_t)iree_min(distance_value, 255u);
        return true;
      } else {
        // Parse error: use default.
        *out_distance = 20;
        return true;
      }
    }

    current_node++;
  }

  // Didn't find node_b in the distance list: use default.
  *out_distance = 20;
  return true;
}

iree_status_t iree_hal_platform_query_numa_distance_impl(
    uint8_t node_a, uint8_t node_b, uint8_t* out_distance) {
  IREE_ASSERT_ARGUMENT(out_distance);
  if (!iree_hal_platform_try_query_numa_distance_impl(node_a, node_b,
                                                      out_distance)) {
    iree_host_size_t node_count =
        iree_hal_platform_query_numa_node_count_impl();
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "NUMA node out of range (node_a=%u, node_b=%u, "
                            "node_count=%zu)",
                            node_a, node_b, node_count);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// PCIe topology (Linux sysfs)
//===----------------------------------------------------------------------===//

// Queries the PCIe root port for a given BDF by following symbolic links.
// Returns a hash of the root port path for same-root comparison.
static void iree_hal_platform_query_pcie_root_hash(
    iree_hal_platform_pcie_bdf_t bdf, uint64_t* out_hash) {
  IREE_ASSERT_ARGUMENT(out_hash);
  *out_hash = 0;

  // Construct path: /sys/bus/pci/devices/<domain>:<bus>:<dev>.<func>/
  char device_path[256];
  iree_snprintf(device_path, sizeof(device_path),
                "/sys/bus/pci/devices/%04x:%02x:%02x.%x",
                iree_hal_platform_pcie_bdf_domain(bdf),
                iree_hal_platform_pcie_bdf_bus(bdf),
                iree_hal_platform_pcie_bdf_device(bdf),
                iree_hal_platform_pcie_bdf_function(bdf));

  // Read the device link to find the root complex.
  // We'll use domain+bus as a simple hash.
  // A more robust implementation would follow ../ links to find the actual
  // root complex, but domain+bus is sufficient for most systems.

  // For simplicity, hash domain and bus number. Devices under the same root
  // complex will have bus numbers allocated from the same root within a domain.
  // This is a heuristic: true root detection requires traversing PCI hierarchy.
  *out_hash = ((uint64_t)iree_hal_platform_pcie_bdf_domain(bdf) << 32) |
              (uint64_t)iree_hal_platform_pcie_bdf_bus(bdf);
}

bool iree_hal_platform_query_pcie_same_root_impl(
    iree_hal_platform_pcie_bdf_t bdf_a, iree_hal_platform_pcie_bdf_t bdf_b) {
  // Simple heuristic: devices in the same domain with similar bus numbers are
  // likely under the same root complex.
  // This is a conservative approximation. A full implementation would traverse
  // the PCI hierarchy via sysfs symbolic links.

  uint64_t hash_a = 0;
  uint64_t hash_b = 0;
  iree_hal_platform_query_pcie_root_hash(bdf_a, &hash_a);
  iree_hal_platform_query_pcie_root_hash(bdf_b, &hash_b);

  // Same bus implies same root (heuristic).
  return hash_a == hash_b;
}

// Reads one complete field from a newline-delimited sysfs attribute.
// The returned view borrows |buffer| until the next read.
static iree_status_t iree_hal_platform_read_pcie_field(
    const char* path, iree_string_view_t prefix, char* buffer,
    iree_host_size_t capacity, iree_string_view_t* out_value) {
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_sysfs_read_small_file(path, buffer, capacity, &length));
  iree_string_view_t remaining = iree_make_string_view(buffer, length);
  iree_host_size_t count = 0;
  while (!iree_string_view_is_empty(remaining)) {
    iree_string_view_t line;
    iree_string_view_split(remaining, '\n', &line, &remaining);
    if (iree_string_view_consume_prefix(&line, prefix)) {
      *out_value = line;
      ++count;
    }
  }
  if (count != 1) {
    return iree_make_status(
        count ? IREE_STATUS_DATA_LOSS : IREE_STATUS_NOT_FOUND,
        "expected a single '%.*s' field in %s", (int)prefix.size, prefix.data,
        path);
  }
  return iree_ok_status();
}

// A PCI_SLOT_NAME has the form DDDD:BB:DD.F. Validate the whole spelling
// before packing so an oversized coordinate cannot alias a different device.
static bool iree_hal_platform_parse_pcie_slot(
    iree_string_view_t slot, iree_hal_platform_pcie_bdf_t* out_bdf) {
  uint8_t domain[2], bus, device;
  if (slot.size != 12 || slot.data[4] != ':' || slot.data[7] != ':' ||
      slot.data[10] != '.' || slot.data[11] < '0' || slot.data[11] > '7' ||
      !iree_string_view_parse_hex_bytes(iree_string_view_substr(slot, 0, 4), 2,
                                        domain) ||
      !iree_string_view_parse_hex_bytes(iree_string_view_substr(slot, 5, 2), 1,
                                        &bus) ||
      !iree_string_view_parse_hex_bytes(iree_string_view_substr(slot, 8, 2), 1,
                                        &device) ||
      device > 31) {
    return false;
  }
  *out_bdf = iree_hal_platform_make_pcie_bdf(
      (uint16_t)((domain[0] << 8) | domain[1]), bus, device,
      (uint8_t)(slot.data[11] - '0'));
  return true;
}

iree_status_t iree_hal_platform_query_pcie_bdf_from_path_impl(
    const char* device_path, iree_hal_platform_pcie_bdf_t* out_bdf) {
  // Resolve class symlinks and aliases before identifying the sysfs mount.
  char path[PATH_MAX];
  if (!realpath(device_path, path)) {
    const int error = errno;
    return iree_make_status(iree_status_code_from_errno(error),
                            "cannot resolve device path %s (errno %d)",
                            device_path, error);
  }
  const iree_host_size_t length = strlen(path);
  iree_string_view_t parent = iree_make_string_view(
      path, (iree_host_size_t)(strrchr(path, '/') - path));
  iree_string_view_t mount = parent;
  const bool is_kfd =
      iree_string_view_consume_suffix(
          &mount, IREE_SV("/devices/virtual/kfd/kfd/topology/nodes")) ||
      iree_string_view_consume_suffix(&mount,
                                      IREE_SV("/class/kfd/kfd/topology/nodes"));
  const char* attribute = "/uevent";
  if (is_kfd) {
    attribute = "/properties";
  } else if (iree_string_view_ends_with(parent, IREE_SV("/drm"))) {
    attribute = "/device/uevent";
  }
  const iree_host_size_t attribute_length = strlen(attribute);
  if (attribute_length >= sizeof(path) - length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "sysfs path too long");
  }
  memcpy(path + length, attribute, attribute_length + 1);

  char buffer[4096];
  iree_string_view_t value;
  if (is_kfd) {
    // KFD can encode a partition ID in location_id. Follow the render
    // minor's device link to get the physical PCI function on this mount.
    IREE_RETURN_IF_ERROR(iree_hal_platform_read_pcie_field(
        path, IREE_SV("drm_render_minor "), buffer, sizeof(buffer), &value));
    uint32_t minor;
    if (!iree_string_view_atoi_uint32_base(value, 10, &minor)) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "invalid DRM render minor in %s", path);
    }
    if (!minor) {
      return iree_make_status(IREE_STATUS_NOT_FOUND,
                              "KFD node has no render device: %s", device_path);
    }
    const iree_host_size_t capacity = sizeof(path) - mount.size;
    const int written =
        iree_snprintf(path + mount.size, capacity,
                      "/class/drm/renderD%u/device/uevent", minor);
    if (written < 0 || (iree_host_size_t)written >= capacity) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "sysfs path too long");
    }
  }

  IREE_RETURN_IF_ERROR(iree_hal_platform_read_pcie_field(
      path, IREE_SV("PCI_SLOT_NAME="), buffer, sizeof(buffer), &value));
  if (!iree_hal_platform_parse_pcie_slot(value, out_bdf)) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "invalid PCI slot name in %s", path);
  }
  return iree_ok_status();
}

#endif  // IREE_PLATFORM_LINUX && !IREE_PLATFORM_WASM
