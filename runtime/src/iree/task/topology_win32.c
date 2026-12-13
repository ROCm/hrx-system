// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/math.h"
#include "iree/task/topology.h"

#if defined(IREE_PLATFORM_WINDOWS)

// Windows returns variable-sized records for the entire machine, even when
// selecting only one worker. Each query owns its snapshot until selection ends.
typedef struct iree_task_win32_relationships_t {
  // First record in the allocation owned by the query's host allocator.
  SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* begin;
  // One past the last byte returned by Windows.
  SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* end;
} iree_task_win32_relationships_t;

static inline const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*
iree_task_win32_next_relationship(
    const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* relationship) {
  const uint8_t* next = (const uint8_t*)relationship + relationship->Size;
  return (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)next;
}

static iree_status_t iree_task_win32_query_relationships(
    LOGICAL_PROCESSOR_RELATIONSHIP type, iree_allocator_t host_allocator,
    iree_task_win32_relationships_t* out_relationships) {
  memset(out_relationships, 0, sizeof(*out_relationships));
  SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* buffer = NULL;
  DWORD size = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         !GetLogicalProcessorInformationEx(type, buffer, &size)) {
    const DWORD error = GetLastError();
    iree_allocator_free(host_allocator, buffer);
    buffer = NULL;
    if (error == ERROR_INSUFFICIENT_BUFFER) {
      // Also handles a processor arriving between sizing and reading.
      status = iree_allocator_malloc_uninitialized(host_allocator, size,
                                                   (void**)&buffer);
    } else {
      status = iree_make_status(iree_status_code_from_win32_error(error),
                                "GetLogicalProcessorInformationEx failed (%u)",
                                (unsigned)error);
    }
  }
  if (iree_status_is_ok(status)) {
    out_relationships->begin = buffer;
    out_relationships->end =
        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)((uint8_t*)buffer + size);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// NUMA queries
//===----------------------------------------------------------------------===//

void iree_task_topology_query_default_caches(
    iree_allocator_t host_allocator, iree_task_topology_caches_t* out_caches) {
  memset(out_caches, 0, sizeof(*out_caches));
  // Query all cache relationships and extract sizes for the first data/unified
  // cache at each level. Since this is used for unpinned groups any
  // representative sample of the hardware is sufficient.
  iree_task_win32_relationships_t relationships;
  iree_status_t status = iree_task_win32_query_relationships(
      RelationCache, host_allocator, &relationships);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return;
  }
  for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* p = relationships.begin;
       p < relationships.end; p = iree_task_win32_next_relationship(p)) {
    if (p->Relationship != RelationCache) {
      continue;
    }
    if (p->Cache.Type != CacheUnified && p->Cache.Type != CacheData) {
      continue;
    }
    switch (p->Cache.Level) {
      case 1:
        if (!out_caches->l1_data) {
          out_caches->l1_data = p->Cache.CacheSize;
        }
        break;
      case 2:
        if (!out_caches->l2_data) {
          out_caches->l2_data = p->Cache.CacheSize;
        }
        break;
      case 3:
        if (!out_caches->l3_data) {
          out_caches->l3_data = p->Cache.CacheSize;
        }
        break;
      default:
        break;
    }
    // Stop once we have all levels.
    if (out_caches->l1_data && out_caches->l2_data && out_caches->l3_data) {
      break;
    }
  }
  iree_allocator_free(host_allocator, relationships.begin);
}

iree_host_size_t iree_task_topology_query_node_count(void) {
  ULONG highest_number = 0;
  return GetNumaHighestNodeNumber(&highest_number)
             ? (iree_host_size_t)(highest_number + 1)
             : 1;
}

iree_task_topology_node_id_t iree_task_topology_query_current_node(void) {
  PROCESSOR_NUMBER processor_number;
  GetCurrentProcessorNumberEx(&processor_number);
  USHORT node_number = 0;
  GetNumaProcessorNodeEx(&processor_number, &node_number);
  return (iree_task_topology_node_id_t)node_number;
}

iree_numa_node_id_t iree_task_topology_query_numa_node(
    const iree_task_topology_t* topology) {
  iree_numa_node_id_t common_node = IREE_NUMA_NODE_ANY;
  for (iree_host_size_t i = 0; i < topology->group_count; ++i) {
    iree_thread_affinity_t affinity = topology->groups[i].ideal_thread_affinity;
    if (iree_thread_affinity_is_unspecified(affinity)) {
      return IREE_NUMA_NODE_ANY;
    }
    for (uint32_t cpu = 0; cpu < (affinity.group_any ? 1u : 1u + affinity.smt);
         ++cpu) {
      iree_numa_node_id_t node = affinity.group;
      if (!affinity.group_any) {
        if (affinity.group > UINT16_MAX || affinity.id + cpu >= 64) {
          return IREE_NUMA_NODE_ANY;
        }
        PROCESSOR_NUMBER processor = {0};
        processor.Group = (WORD)affinity.group;
        processor.Number = (BYTE)(affinity.id + cpu);
        USHORT resolved_node = 0;
        if (!GetNumaProcessorNodeEx(&processor, &resolved_node) ||
            resolved_node == UINT16_MAX) {
          return IREE_NUMA_NODE_ANY;
        }
        node = resolved_node;
      }
      if (common_node == IREE_NUMA_NODE_ANY) {
        common_node = node;
      } else if (common_node != node) {
        return IREE_NUMA_NODE_ANY;
      }
    }
  }
  return common_node;
}

//===----------------------------------------------------------------------===//
// Topology initialization helpers
//===----------------------------------------------------------------------===//

static inline int iree_task_count_trailing_zeros_kaffinity(
    KAFFINITY affinity_mask) {
#if defined(_WIN64)
  return iree_math_count_trailing_zeros_u64(affinity_mask);
#else
  return iree_math_count_trailing_zeros_u32(affinity_mask);
#endif  // _WIN64
}

// Uses |group_mask| to assign |cache| information to select topology groups.
// The `1ull << .id` patterns below test membership in a Windows KAFFINITY mask,
// which is always 64-bit (one per processor group). These are not
// iree_task_affinity_set_t operations — .id is bounded by the Windows
// processor group size (max 64).
static void iree_task_topology_assign_cache_info(
    iree_task_topology_t* topology, GROUP_AFFINITY group_mask,
    const CACHE_RELATIONSHIP* cache) {
  iree_task_topology_caches_t caches = {0};
  if (cache->Type == CacheUnified || cache->Type == CacheData) {
    switch (cache->Level) {
      case 1:
        caches.l1_data = cache->CacheSize;
        break;
      case 2:
        caches.l2_data = cache->CacheSize;
        break;
      case 3:
        caches.l3_data = cache->CacheSize;
        break;
      default:
        break;  // not yet used
    }
  }
  for (iree_host_size_t group_i = 0; group_i < topology->group_count;
       ++group_i) {
    iree_task_topology_group_t* group = &topology->groups[group_i];
    if (group->ideal_thread_affinity.group == group_mask.Group &&
        (group_mask.Mask & (1ull << group->ideal_thread_affinity.id))) {
      if (caches.l1_data) {
        group->caches.l1_data = caches.l1_data;
      }
      if (caches.l2_data) {
        group->caches.l2_data = caches.l2_data;
      }
      if (caches.l3_data) {
        group->caches.l3_data = caches.l3_data;
      }
    }
  }
}

// Uses |group_mask| to assign constructive sharing masks to all topology groups
// that constructively share some level of the cache hierarchy.
static void iree_task_topology_assign_constructive_sharing(
    iree_task_topology_t* topology, GROUP_AFFINITY group_mask) {
  // NOTE: O(n^2) but should always be small (~number of NUMA nodes).
  for (iree_host_size_t group_i = 0; group_i < topology->group_count;
       ++group_i) {
    iree_task_topology_group_t* group = &topology->groups[group_i];
    if (group->ideal_thread_affinity.group == group_mask.Group &&
        (group_mask.Mask & (1ull << group->ideal_thread_affinity.id))) {
      for (iree_host_size_t group_j = 0; group_j < topology->group_count;
           ++group_j) {
        iree_task_topology_group_t* other = &topology->groups[group_j];
        if (other->ideal_thread_affinity.group == group_mask.Group &&
            (group_mask.Mask & (1ull << other->ideal_thread_affinity.id))) {
          iree_task_affinity_set_set_index(&group->constructive_sharing_mask,
                                           group_j);
        }
      }
    }
  }
}

// Assigns constructive sharing masks to each topology group. These indicate
// which other topology groups share L3 caches (if any).
static void
iree_task_topology_fixup_constructive_sharing_masks_from_relationships(
    iree_task_win32_relationships_t relationships,
    iree_task_topology_t* topology) {
  for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* p = relationships.begin;
       p < relationships.end; p = iree_task_win32_next_relationship(p)) {
    if (p->Relationship == RelationCache) {
      if (p->Cache.GroupCount == 0) {
        iree_task_topology_assign_cache_info(topology, p->Cache.GroupMask,
                                             &p->Cache);
      } else {
        for (WORD i = 0; i < p->Cache.GroupCount; ++i) {
          iree_task_topology_assign_cache_info(topology, p->Cache.GroupMasks[i],
                                               &p->Cache);
        }
      }
      if (p->Cache.Level == 3 &&
          (p->Cache.Type == CacheUnified || p->Cache.Type == CacheData)) {
        if (p->Cache.GroupCount == 0) {
          iree_task_topology_assign_constructive_sharing(topology,
                                                         p->Cache.GroupMask);
        } else {
          for (WORD i = 0; i < p->Cache.GroupCount; ++i) {
            iree_task_topology_assign_constructive_sharing(
                topology, p->Cache.GroupMasks[i]);
          }
        }
      }
    }
  }
}

iree_status_t iree_task_topology_fixup_constructive_sharing_masks(
    iree_allocator_t host_allocator, iree_task_topology_t* topology) {
  iree_task_win32_relationships_t relationships;
  IREE_RETURN_IF_ERROR(iree_task_win32_query_relationships(
      RelationCache, host_allocator, &relationships));
  iree_task_topology_fixup_constructive_sharing_masks_from_relationships(
      relationships, topology);
  iree_allocator_free(host_allocator, relationships.begin);
  return iree_ok_status();
}

static iree_status_t iree_task_win32_select_logical_processors(
    iree_task_win32_relationships_t relationships, iree_host_size_t cpu_count,
    const uint32_t* cpu_ids, iree_task_topology_t* out_topology) {
  // Windows numbers a logical CPU by group * 64 + bit. Core records are
  // variable-sized and their enumeration order does not define a CPU ID.
  const GROUP_RELATIONSHIP* groups = NULL;
  for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* p = relationships.begin;
       p < relationships.end; p = iree_task_win32_next_relationship(p)) {
    if (p->Relationship == RelationGroup) {
      groups = &p->Group;
      break;
    }
  }
  if (!groups) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "Windows reported no processor groups");
  }
  for (iree_host_size_t i = 0; i < cpu_count; ++i) {
    const uint32_t cpu_id = cpu_ids[i];
    const uint32_t group_number = cpu_id / 64;
    const uint32_t bit = cpu_id % 64;
    if (group_number >= groups->ActiveGroupCount ||
        bit >= sizeof(KAFFINITY) * 8 ||
        !(groups->GroupInfo[group_number].ActiveProcessorMask &
          ((KAFFINITY)1 << bit))) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "cpu_ids[%" PRIhsz "] %u is not active", i,
                              cpu_id);
    }
    iree_task_topology_group_t* group = &out_topology->groups[i];
    iree_task_topology_group_initialize((uint8_t)i, group);
    group->processor_index = cpu_id;
    group->ideal_thread_affinity.group = group_number;
    group->ideal_thread_affinity.id_assigned = 1;
    group->ideal_thread_affinity.id = bit;
    group->constructive_sharing_mask = iree_task_affinity_set_empty();
  }
  out_topology->group_count = cpu_count;
  iree_task_topology_fixup_constructive_sharing_masks_from_relationships(
      relationships, out_topology);
  return iree_ok_status();
}

iree_status_t iree_task_topology_initialize_from_logical_cpu_set(
    iree_host_size_t cpu_count, const uint32_t* cpu_ids,
    iree_allocator_t host_allocator, iree_task_topology_t* out_topology) {
  // Today we have a fixed limit on the number of groups within a particular
  // topology.
  if (cpu_count > IREE_TASK_TOPOLOGY_MAX_GROUP_COUNT) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many CPUs specified (%" PRIhsz
                            " provided for a max capacity of %d)",
                            cpu_count, IREE_TASK_TOPOLOGY_MAX_GROUP_COUNT);
  }

  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)cpu_count);

  iree_task_topology_initialize(out_topology);

  iree_task_win32_relationships_t relationships;
  iree_status_t status = iree_task_win32_query_relationships(
      RelationAll, host_allocator, &relationships);
  if (iree_status_is_ok(status)) {
    status = iree_task_win32_select_logical_processors(relationships, cpu_count,
                                                       cpu_ids, out_topology);
    iree_allocator_free(host_allocator, relationships.begin);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static bool iree_task_topology_core_is_selected(
    bool has_heterogeneous_cores,
    iree_task_topology_performance_level_t performance_level,
    const PROCESSOR_RELATIONSHIP* core) {
  if (!has_heterogeneous_cores) {
    return true;
  }
  switch (performance_level) {
    default:
    case IREE_TASK_TOPOLOGY_PERFORMANCE_LEVEL_ANY:
      // Not filtering on efficiency class.
      return true;
    case IREE_TASK_TOPOLOGY_PERFORMANCE_LEVEL_LOW:
      // Lowest efficiency only today - we could make the enum 0-N but all
      // current processors just have low/high (aka little/big aka
      // efficiency/performance).
      return core->EfficiencyClass == 0;
    case IREE_TASK_TOPOLOGY_PERFORMANCE_LEVEL_HIGH:
      return core->EfficiencyClass != 0;
  }
}

static iree_status_t iree_task_win32_select_physical_cores(
    iree_task_win32_relationships_t relationships,
    iree_task_topology_node_id_t node_id,
    iree_task_topology_performance_level_t performance_level,
    iree_host_size_t max_core_count,
    const iree_thread_affinity_set_t* processor_set,
    iree_allocator_t host_allocator, iree_task_topology_t* out_topology) {
  iree_host_size_t max_group_count = 0;
  iree_host_size_t total_core_count = 0;
  bool has_heterogeneous_cores = false;
  for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* p = relationships.begin;
       p < relationships.end; p = iree_task_win32_next_relationship(p)) {
    if (p->Relationship == RelationGroup) {
      max_group_count += p->Group.MaximumGroupCount;
    } else if (p->Relationship == RelationProcessorCore) {
      ++total_core_count;
      if (p->Processor.EfficiencyClass != 0) {
        has_heterogeneous_cores = true;
      }
    }
  }

  // Index allowed CPUs by native group and core records by ordinal.
  iree_host_size_t scratch_size = 0, cores_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &scratch_size, IREE_STRUCT_FIELD(max_group_count, KAFFINITY, NULL),
      IREE_STRUCT_FIELD(total_core_count, const PROCESSOR_RELATIONSHIP*,
                        &cores_offset)));
  KAFFINITY* permitted_masks = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, scratch_size, (void**)&permitted_masks));
  memset(permitted_masks, 0, max_group_count * sizeof(*permitted_masks));
  const PROCESSOR_RELATIONSHIP** all_cores =
      (const PROCESSOR_RELATIONSHIP**)((uint8_t*)permitted_masks +
                                       cores_offset);

  // Filter out groups selected by the NUMA node filter and populate the group
  // table with information.
  for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* p = relationships.begin;
       p < relationships.end; p = iree_task_win32_next_relationship(p)) {
    if (p->Relationship == RelationNumaNode ||
        p->Relationship == RelationNumaNodeEx) {
      if (node_id == IREE_TASK_TOPOLOGY_NODE_ID_ANY ||
          p->NumaNode.NodeNumber == node_id) {
        if (p->NumaNode.GroupCount == 0) {
          permitted_masks[p->NumaNode.GroupMask.Group] |=
              p->NumaNode.GroupMask.Mask;
        } else {
          for (WORD i = 0; i < p->NumaNode.GroupCount; ++i) {
            permitted_masks[p->NumaNode.GroupMasks[i].Group] |=
                p->NumaNode.GroupMasks[i].Mask;
          }
        }
      }
    }
  }

  if (processor_set) {
    for (iree_host_size_t group = 0; group < max_group_count; ++group) {
      KAFFINITY budget_mask = 0;
      for (iree_host_size_t bit = 0; bit < sizeof(KAFFINITY) * 8; ++bit) {
        const iree_host_size_t processor = group * 64 + bit;
        if (iree_thread_affinity_set_test(processor_set, processor)) {
          budget_mask |= (KAFFINITY)1 << bit;
        }
      }
      permitted_masks[group] &= budget_mask;
    }
  }

  // Rotate past the calling core when it is among the allowed processors.
  PROCESSOR_NUMBER base_processor;
  GetCurrentProcessorNumberEx(&base_processor);
  iree_host_size_t base_core_index = SIZE_MAX;
  iree_host_size_t global_core_index = 0;
  iree_host_size_t selected_core_count = 0;
  for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* p = relationships.begin;
       p < relationships.end; p = iree_task_win32_next_relationship(p)) {
    if (p->Relationship == RelationProcessorCore) {
      assert(p->Processor.GroupCount == 1);
      all_cores[global_core_index++] = &p->Processor;
      const GROUP_AFFINITY affinity = p->Processor.GroupMask[0];
      const KAFFINITY permitted_mask =
          affinity.Mask & permitted_masks[affinity.Group];
      if (!permitted_mask) {
        // This core has no CPUs satisfying the node and budget filters.
        continue;
      } else if (!iree_task_topology_core_is_selected(has_heterogeneous_cores,
                                                      performance_level,
                                                      &p->Processor)) {
        // Core filtered based on performance level setting.
        continue;
      }
      if (affinity.Group == base_processor.Group &&
          (permitted_mask & (1ull << base_processor.Number))) {
        base_core_index = global_core_index - 1;
      }
      ++selected_core_count;
    }
  }
  if (!selected_core_count) {
    iree_allocator_free(host_allocator, permitted_masks);
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no processors satisfy NUMA node ID %u and the "
                            "processor budget",
                            node_id);
  }

  // Clamp the total number of cores available to the max provided.
  // This is the number of topology groups we'll create.
  iree_host_size_t used_core_count =
      iree_min(selected_core_count,
               iree_min(max_core_count, IREE_TASK_TOPOLOGY_MAX_GROUP_COUNT));

  // TODO(benvanik): round up to the next cache aligned chunk of cores instead
  // of wherever the current base_core_index is. Today if there's 0,1,2,3 and
  // 4,5,6,7 and the base_core_index is 2 we'll split things if the user asks
  // for 4 workers: 3 + 4,5,6. Ideally we'd jump up to 4 and return 4,5,6,7
  // instead. How much this matters needs to be measured but it'd at least make
  // sense vs being random as it is now.

  // Initialize all topology groups from the selected cores.
  for (iree_host_size_t core_offset = 0;
       core_offset < total_core_count &&
       out_topology->group_count < used_core_count;
       ++core_offset) {
    iree_host_size_t adjusted_core_index = core_offset;
    if (base_core_index != SIZE_MAX) {
      // Rotate the starting core index by the base core such that we only use
      // the base core if all other available cores are utilized.
      adjusted_core_index =
          (((base_core_index + 1) % total_core_count) + core_offset) %
          total_core_count;
    }

    const PROCESSOR_RELATIONSHIP* core = all_cores[adjusted_core_index];
    const KAFFINITY permitted_mask =
        core->GroupMask[0].Mask & permitted_masks[core->GroupMask[0].Group];
    if (!permitted_mask ||
        !iree_task_topology_core_is_selected(has_heterogeneous_cores,
                                             performance_level, core)) {
      // Every inspected core advances the search, including filtered cores.
      continue;
    }

    uint8_t group_index = (uint8_t)out_topology->group_count++;
    iree_task_topology_group_t* group = &out_topology->groups[group_index];
    iree_task_topology_group_initialize(group_index, group);
    group->processor_index = (uint32_t)adjusted_core_index;
    group->constructive_sharing_mask =
        iree_task_affinity_set_empty();  // set below
    iree_thread_affinity_t* affinity = &group->ideal_thread_affinity;
    affinity->group = core->GroupMask[0].Group;
    affinity->id_assigned = 1;
    affinity->id = iree_task_count_trailing_zeros_kaffinity(permitted_mask);
    // The compact affinity value can include an adjacent SMT sibling only
    // when that CPU belongs to this core and remains inside the budget.
    affinity->smt = affinity->id + 1 < sizeof(KAFFINITY) * 8 &&
                    (permitted_mask & ((KAFFINITY)1 << (affinity->id + 1)));
  }

  // Assign constructive sharing masks to each topology group.
  iree_task_topology_fixup_constructive_sharing_masks_from_relationships(
      relationships, out_topology);
  iree_allocator_free(host_allocator, permitted_masks);
  return iree_ok_status();
}

iree_status_t iree_task_topology_initialize_from_physical_cores(
    iree_task_topology_node_id_t node_id,
    iree_task_topology_performance_level_t performance_level,
    iree_task_topology_distribution_t distribution,
    iree_host_size_t max_core_count,
    const iree_thread_affinity_set_t* processor_set,
    iree_allocator_t host_allocator, iree_task_topology_t* out_topology) {
  iree_task_topology_initialize(out_topology);
  if (processor_set && iree_thread_affinity_set_is_empty(processor_set)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "processor budget contains no CPUs");
  }
  // NOTE: win32 implementation doesn't currently support cache-domain-aware
  // distribution strategies. The distribution parameter is accepted for API
  // compatibility but ignored.
  (void)distribution;

  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)node_id);

  iree_task_win32_relationships_t relationships;
  iree_status_t status = iree_task_win32_query_relationships(
      RelationAll, host_allocator, &relationships);
  if (iree_status_is_ok(status)) {
    status = iree_task_win32_select_physical_cores(
        relationships, node_id, performance_level, max_core_count,
        processor_set, host_allocator, out_topology);
    iree_allocator_free(host_allocator, relationships.begin);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

#endif  // IREE_PLATFORM_WINDOWS
