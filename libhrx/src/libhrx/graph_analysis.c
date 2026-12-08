// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "graph_analysis.h"

#include "iree/base/internal/math.h"

// Bound recording size and amortize the extra command buffers/semaphores needed
// by independent workstreams. These bounds affect recording, never graph size.
#define HRX_GRAPH_MAX_PARTITION_SIZE 2048
#define HRX_GRAPH_MIN_PARTITION_SIZE_FOR_STREAMS 16
#define HRX_GRAPH_MIN_NODES_PER_STREAM 32
#define HRX_GRAPH_MAX_FAN_IN 8

iree_status_t hrx_graph_analysis_initialize(
    iree_host_size_t node_count, iree_arena_allocator_t* arena,
    hrx_graph_analysis_t* out_analysis) {
  memset(out_analysis, 0, sizeof(*out_analysis));
  if (!node_count) {
    return iree_ok_status();
  }
  iree_host_size_t allocation_size = 0;
  if (node_count > UINT32_MAX ||
      !iree_host_size_checked_mul(
          node_count, sizeof(void*) + 2 * sizeof(uint32_t) + sizeof(uint8_t),
          &allocation_size) ||
      !iree_host_size_checked_add(allocation_size, sizeof(uint32_t),
                                  &allocation_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "graph node tables exceed addressable storage");
  }
  void** sources = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, allocation_size, (void**)&sources));
  uint32_t* offsets = (uint32_t*)(sources + node_count);
  uint32_t* order = offsets + node_count + 1;
  uint8_t* flags = (uint8_t*)(order + node_count);
  memset(offsets, 0, (node_count + 1) * sizeof(*offsets));
  *out_analysis = (hrx_graph_analysis_t){
      .node_count = (uint32_t)node_count,
      .sources = sources,
      .offsets = offsets,
      .order = order,
      .flags = flags,
  };
  return iree_ok_status();
}

iree_status_t hrx_graph_analysis_allocate_dependencies(
    hrx_graph_analysis_t* analysis, iree_arena_allocator_t* arena) {
  if (!analysis->node_count) {
    return iree_ok_status();
  }
  uint64_t edge_count = 0;
  for (uint32_t i = 0; i < analysis->node_count; ++i) {
    uint32_t count = analysis->offsets[i + 1];
    analysis->offsets[i] = (uint32_t)edge_count;
    analysis->order[i] = (uint32_t)edge_count;
    edge_count += count;
  }
  iree_host_size_t allocation_size = 0;
  if (edge_count > UINT32_MAX ||
      !iree_host_size_checked_mul((iree_host_size_t)edge_count,
                                  sizeof(uint32_t), &allocation_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "graph dependencies exceed addressable storage");
  }
  analysis->offsets[analysis->node_count] = (uint32_t)edge_count;
  if (allocation_size) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, allocation_size,
                                             (void**)&analysis->dependencies));
  }
  return iree_ok_status();
}

// Builds reverse CSR adjacency only when creation order is not topological.
// order doubles as adjacency fill cursors and then the FIFO ready queue. After
// the sort, pending becomes the source-to-sorted inverse map.
static iree_status_t hrx_graph_topological_sort(hrx_graph_analysis_t* analysis,
                                                iree_arena_allocator_t* arena,
                                                const uint32_t** out_ranks) {
  const uint32_t count = analysis->node_count;
  if (analysis->is_topologically_ordered) {
    for (uint32_t node = 0; node < count; ++node) {
      analysis->order[node] = node;
    }
    *out_ranks = analysis->order;
    return iree_ok_status();
  }

  const uint32_t edge_count = analysis->offsets[count];
  iree_host_size_t word_count = (iree_host_size_t)count * 2 + 1 + edge_count;
  iree_host_size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(word_count, sizeof(uint32_t),
                                  &allocation_size)) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "graph reverse adjacency exceeds addressable storage");
  }
  uint32_t* outgoing_offsets = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, allocation_size, (void**)&outgoing_offsets));
  uint32_t* pending = outgoing_offsets + count + 1;
  uint32_t* outgoing = pending + count;
  memset(outgoing_offsets, 0, ((iree_host_size_t)count + 1) * sizeof(uint32_t));
  for (uint32_t e = 0; e < edge_count; ++e) {
    ++outgoing_offsets[analysis->dependencies[e] + 1];
  }
  for (uint32_t node = 0; node < count; ++node) {
    outgoing_offsets[node + 1] += outgoing_offsets[node];
    analysis->order[node] = outgoing_offsets[node];
    pending[node] = analysis->offsets[node + 1] - analysis->offsets[node];
  }
  for (uint32_t node = 0; node < count; ++node) {
    for (uint32_t e = analysis->offsets[node]; e < analysis->offsets[node + 1];
         ++e) {
      const uint32_t predecessor = analysis->dependencies[e];
      outgoing[analysis->order[predecessor]++] = node;
    }
  }
  uint32_t head = 0;
  uint32_t tail = 0;
  for (uint32_t node = 0; node < count; ++node) {
    if (!pending[node]) {
      analysis->order[tail++] = node;
    }
  }
  while (head < tail) {
    const uint32_t node = analysis->order[head++];
    for (uint32_t e = outgoing_offsets[node]; e < outgoing_offsets[node + 1];
         ++e) {
      const uint32_t successor = outgoing[e];
      if (!--pending[successor]) {
        analysis->order[tail++] = successor;
      }
    }
  }
  if (tail != count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "graph contains cycles (%u of %u nodes ordered)",
                            tail, count);
  }
  for (uint32_t position = 0; position < count; ++position) {
    pending[analysis->order[position]] = position;
  }
  *out_ranks = pending;
  return iree_ok_status();
}

// Empty nodes carry dependencies but no operation. Keep their topological
// positions so they still separate recording ranges; the existing join between
// those ranges orders every transitive predecessor without an empty submission.
static uint32_t hrx_graph_partition_begin(const hrx_graph_analysis_t* analysis,
                                          uint32_t start) {
  while (start < analysis->node_count &&
         (analysis->flags[analysis->order[start]] &
          HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) == HRX_GRAPH_ANALYSIS_NODE_EMPTY) {
    ++start;
  }
  return start;
}

static uint32_t hrx_graph_partition_end(const hrx_graph_analysis_t* analysis,
                                        uint32_t start) {
  uint32_t end = start + 1;
  if ((analysis->flags[analysis->order[start]] &
       HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) ==
      HRX_GRAPH_ANALYSIS_NODE_RECORDABLE) {
    const uint32_t limit = start + iree_min(analysis->node_count - start,
                                            HRX_GRAPH_MAX_PARTITION_SIZE);
    while (end < limit && (analysis->flags[analysis->order[end]] &
                           HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) !=
                              HRX_GRAPH_ANALYSIS_NODE_ISOLATED) {
      ++end;
    }
    while (end > start + 1 && (analysis->flags[analysis->order[end - 1]] &
                               HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) ==
                                  HRX_GRAPH_ANALYSIS_NODE_EMPTY) {
      --end;
    }
  }
  return end;
}

// Splits a contiguous recordable range [range_start, range_end) (which may
// contain folded EMPTY nodes) into one or more partitions. Deep forks (>= 2
// independent branches with >= 2 nodes each, where at least one branch has >= 3
// recordable nodes with internal dependencies) split cleanly around fork roots
// and joins so parallel multi-kernel chains execute concurrently on separate
// queues without paying cross-queue semaphore overhead for single-node ops.
static bool hrx_graph_has_deep_fork(uint32_t stream_count,
                                    const uint32_t* stream_len,
                                    const bool* stream_has_dep) {
  if (stream_count < 2) {
    return false;
  }
  bool has_deep = false;
  uint32_t multi_node_streams = 0;
  for (uint32_t k = 0; k < stream_count; ++k) {
    if (stream_len[k] >= 2) {
      ++multi_node_streams;
    }
    if (stream_has_dep[k] && stream_len[k] >= 3) {
      has_deep = true;
    }
  }
  return has_deep && multi_node_streams >= 2;
}

static iree_status_t hrx_graph_partition_recordable_range(
    hrx_graph_analysis_t* analysis, const uint32_t* ranks, uint32_t range_start,
    uint32_t range_end, iree_arena_allocator_t* arena,
    hrx_graph_partition_t* partitions, uint32_t* inout_partition_count,
    uint32_t* inout_block_count) {
  const uint32_t range_len = range_end - range_start;
  iree_arena_checkpoint_t checkpoint = iree_arena_checkpoint_save(arena);
  uint32_t* frontiers = NULL;
  uint32_t* in_range_indegree = NULL;
  uint32_t* connected_masks = NULL;
  uint8_t* scratch_bytes = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, (iree_host_size_t)range_len * sizeof(uint32_t),
                          (void**)&frontiers));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, (iree_host_size_t)range_len * sizeof(uint32_t),
                          (void**)&in_range_indegree));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, (iree_host_size_t)range_len * sizeof(uint32_t),
                          (void**)&connected_masks));
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, (iree_host_size_t)range_len * 5u, (void**)&scratch_bytes));
  memset(in_range_indegree, 0, (iree_host_size_t)range_len * sizeof(uint32_t));
  memset(connected_masks, 0, (iree_host_size_t)range_len * sizeof(uint32_t));
  memset(scratch_bytes, 0, (iree_host_size_t)range_len * 5u);
  uint8_t* child_count = scratch_bytes;
  uint8_t* chain_depth = scratch_bytes + range_len;
  uint8_t* is_deep_fork_root = scratch_bytes + 2u * range_len;
  uint8_t* assigned_stream = scratch_bytes + 3u * range_len;
  uint8_t* node_is_empty = scratch_bytes + 4u * range_len;

  for (uint32_t pos = range_start; pos < range_end; ++pos) {
    const uint32_t node = analysis->order[pos];
    node_is_empty[pos - range_start] =
        ((analysis->flags[node] & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) ==
         HRX_GRAPH_ANALYSIS_NODE_EMPTY)
            ? 1
            : 0;
  }

  for (uint32_t pos = range_start; pos < range_end; ++pos) {
    if (node_is_empty[pos - range_start]) {
      continue;
    }
    const uint32_t node = analysis->order[pos];
    for (uint32_t e = analysis->offsets[node]; e < analysis->offsets[node + 1];
         ++e) {
      const uint32_t pred = analysis->dependencies[e];
      const uint32_t rank = ranks[pred];
      if (rank >= range_start && rank < range_end &&
          !node_is_empty[rank - range_start]) {
        ++in_range_indegree[pos - range_start];
        if (child_count[rank - range_start] < 2) {
          ++child_count[rank - range_start];
        }
      }
    }
  }
  for (uint32_t i = range_len; i > 0; --i) {
    const uint32_t pos = range_start + i - 1;
    if (node_is_empty[pos - range_start]) {
      continue;
    }
    if (chain_depth[pos - range_start] == 0) {
      chain_depth[pos - range_start] = 1;
    }
    if (in_range_indegree[pos - range_start] != 1) {
      continue;
    }
    const uint32_t node = analysis->order[pos];
    for (uint32_t e = analysis->offsets[node]; e < analysis->offsets[node + 1];
         ++e) {
      const uint32_t pred = analysis->dependencies[e];
      const uint32_t rank = ranks[pred];
      if (rank >= range_start && rank < range_end &&
          !node_is_empty[rank - range_start]) {
        uint8_t next_depth = chain_depth[pos - range_start];
        if (next_depth < 255) {
          ++next_depth;
        }
        if (next_depth > chain_depth[rank - range_start]) {
          chain_depth[rank - range_start] = next_depth;
        }
        break;
      }
    }
  }
  for (uint32_t pos = range_start; pos < range_end; ++pos) {
    if (chain_depth[pos - range_start] < 3) {
      continue;
    }
    const uint32_t node = analysis->order[pos];
    for (uint32_t e = analysis->offsets[node]; e < analysis->offsets[node + 1];
         ++e) {
      const uint32_t pred = analysis->dependencies[e];
      const uint32_t rank = ranks[pred];
      if (rank >= range_start && rank < range_end &&
          child_count[rank - range_start] >= 2) {
        is_deep_fork_root[rank - range_start] = 1;
      }
    }
  }

  uint32_t p_start = range_start;
  while (p_start < range_end) {
    while (p_start < range_end && node_is_empty[p_start - range_start]) {
      ++p_start;
    }
    if (p_start >= range_end) {
      break;
    }
    uint32_t stream_count = 0;
    uint32_t recordable_count = 0;
    uint32_t stream_len[HRX_GRAPH_MAX_WORKSTREAMS] = {0};
    bool stream_has_dep[HRX_GRAPH_MAX_WORKSTREAMS] = {0};
    uint32_t command_mask = 0;
    uint32_t p_end = range_end;
    for (uint32_t pos = p_start; pos < range_end; ++pos) {
      const uint32_t node = analysis->order[pos];
      const bool is_empty = node_is_empty[pos - range_start] != 0;
      uint32_t connected = 0;
      uint32_t frontier = p_start;
      for (uint32_t e = analysis->offsets[node];
           e < analysis->offsets[node + 1]; ++e) {
        const uint32_t pred = analysis->dependencies[e];
        const uint32_t rank = ranks[pred];
        if (rank >= p_start) {
          const bool pred_empty = node_is_empty[rank - range_start] != 0;
          frontier = iree_max(
              frontier, pred_empty ? frontiers[rank - p_start] : (rank + 1));
          connected |= connected_masks[rank - p_start];
        }
      }
      if (is_empty) {
        if (iree_math_count_ones_u32(connected) > 1) {
          if (hrx_graph_has_deep_fork(stream_count, stream_len,
                                      stream_has_dep) ||
              recordable_count > HRX_GRAPH_MIN_PARTITION_SIZE_FOR_STREAMS) {
            p_end = pos;
            break;
          }
          for (uint32_t k = p_start; k < pos; ++k) {
            assigned_stream[k - p_start] = 0;
            if (connected_masks[k - p_start] != 0) {
              connected_masks[k - p_start] = 1u;
            }
          }
          stream_count = 1;
          memset(stream_len, 0, sizeof(stream_len));
          memset(stream_has_dep, 0, sizeof(stream_has_dep));
          stream_len[0] = (pos - p_start) + 1;
          stream_has_dep[0] = true;
          connected = 1u;
        }
        assigned_stream[pos - p_start] =
            connected ? (uint8_t)iree_math_count_trailing_zeros_u32(connected)
                      : 0;
        connected_masks[pos - p_start] = connected;
        frontiers[pos - p_start] = frontier;
        continue;
      }
      ++recordable_count;
      if (!connected) {
        const uint32_t s =
            stream_count < HRX_GRAPH_MAX_WORKSTREAMS ? stream_count++ : 0;
        assigned_stream[pos - p_start] = (uint8_t)s;
        connected_masks[pos - p_start] = 1u << s;
        stream_len[s]++;
        frontiers[pos - p_start] = frontier;
        command_mask |= 1u << (analysis->flags[node] >>
                               HRX_GRAPH_ANALYSIS_NODE_COMMAND_SHIFT);
        if (stream_count == 1 && is_deep_fork_root[pos - range_start] &&
            pos + 1 < range_end) {
          p_end = pos + 1;
          break;
        }
      } else if (iree_math_count_ones_u32(connected) == 1) {
        const uint32_t s = iree_math_count_trailing_zeros_u32(connected);
        assigned_stream[pos - p_start] = (uint8_t)s;
        connected_masks[pos - p_start] = 1u << s;
        stream_len[s]++;
        frontiers[pos - p_start] = frontier;
        stream_has_dep[s] = true;
        command_mask |= 1u << (analysis->flags[node] >>
                               HRX_GRAPH_ANALYSIS_NODE_COMMAND_SHIFT);
        if (stream_count == 1 && is_deep_fork_root[pos - range_start] &&
            pos + 1 < range_end) {
          p_end = pos + 1;
          break;
        }
      } else {
        if (hrx_graph_has_deep_fork(stream_count, stream_len, stream_has_dep)) {
          p_end = pos;
          break;
        }
        for (uint32_t k = p_start; k < pos; ++k) {
          assigned_stream[k - p_start] = 0;
          if (connected_masks[k - p_start] != 0) {
            connected_masks[k - p_start] = 1u;
          }
        }
        stream_count = 1;
        memset(stream_len, 0, sizeof(stream_len));
        memset(stream_has_dep, 0, sizeof(stream_has_dep));
        stream_len[0] = (pos - p_start) + 1;
        stream_has_dep[0] = true;
        assigned_stream[pos - p_start] = 0;
        connected_masks[pos - p_start] = 1u;
        frontiers[pos - p_start] = frontier;
        command_mask |= 1u << (analysis->flags[node] >>
                               HRX_GRAPH_ANALYSIS_NODE_COMMAND_SHIFT);
        if (is_deep_fork_root[pos - range_start] && pos + 1 < range_end) {
          p_end = pos + 1;
          break;
        }
      }
    }

    while (p_end > p_start && node_is_empty[p_end - 1 - range_start]) {
      --p_end;
    }

    if (stream_count == 0) {
      stream_count = 1;
    } else if (stream_count >= 2 &&
               !hrx_graph_has_deep_fork(stream_count, stream_len,
                                        stream_has_dep)) {
      if ((p_end - p_start) <= HRX_GRAPH_MIN_PARTITION_SIZE_FOR_STREAMS) {
        for (uint32_t k = p_start; k < p_end; ++k) {
          assigned_stream[k - p_start] = 0;
        }
        stream_count = 1;
      } else {
        // Preserve multi-workstream splitting for wide independent root
        // partitions (> HRX_GRAPH_MIN_PARTITION_SIZE_FOR_STREAMS) while still
        // collapsing small shallow forks above.
        uint32_t collapsed_end = p_start;
        stream_count = 1;
        for (uint32_t pos = p_start; pos < p_end; ++pos) {
          const uint32_t node = analysis->order[pos];
          const bool is_empty = node_is_empty[pos - range_start] != 0;
          uint32_t connected = 0;
          for (uint32_t e = analysis->offsets[node];
               e < analysis->offsets[node + 1]; ++e) {
            const uint32_t pred = analysis->dependencies[e];
            const uint32_t rank = ranks[pred];
            if (rank >= p_start) {
              if (node_is_empty[rank - range_start]) {
                connected |=
                    (rank < collapsed_end && connected_masks[rank - p_start])
                        ? 1u
                        : connected_masks[rank - p_start];
              } else {
                const uint32_t pred_stream =
                    rank < collapsed_end ? 0 : assigned_stream[rank - p_start];
                connected |= 1u << pred_stream;
              }
            }
          }
          if (is_empty) {
            if (iree_math_count_ones_u32(connected) > 1) {
              collapsed_end = pos;
              stream_count = 1;
              connected = 1u;
            }
            connected_masks[pos - p_start] = connected;
            assigned_stream[pos - p_start] =
                connected
                    ? (uint8_t)iree_math_count_trailing_zeros_u32(connected)
                    : 0;
            continue;
          }
          uint32_t s = 0;
          const bool parallel =
              (pos - p_start) >= HRX_GRAPH_MIN_PARTITION_SIZE_FOR_STREAMS;
          if (parallel && !connected &&
              stream_count < HRX_GRAPH_MAX_WORKSTREAMS) {
            if (HRX_GRAPH_MAX_PARTITION_SIZE - (pos - p_start) >=
                HRX_GRAPH_MIN_NODES_PER_STREAM) {
              s = stream_count++;
            }
          } else if (parallel && iree_math_count_ones_u32(connected) == 1) {
            s = iree_math_count_trailing_zeros_u32(connected);
          } else if (!parallel || iree_math_count_ones_u32(connected) > 1 ||
                     analysis->offsets[node + 1] - analysis->offsets[node] >
                         HRX_GRAPH_MAX_FAN_IN) {
            collapsed_end = pos;
            stream_count = 1;
          }
          assigned_stream[pos - p_start] = (uint8_t)s;
          connected_masks[pos - p_start] = 1u << s;
        }
        for (uint32_t pos = p_start; pos < collapsed_end; ++pos) {
          assigned_stream[pos - p_start] = 0;
        }
      }
    }

    uint32_t boundaries[HRX_GRAPH_MAX_WORKSTREAMS];
    for (uint32_t k = 0; k < stream_count; ++k) {
      boundaries[k] = p_start;
    }
    for (uint32_t pos = p_start; pos < p_end; ++pos) {
      const uint32_t node = analysis->order[pos];
      const bool is_empty = node_is_empty[pos - range_start] != 0;
      const uint32_t s = assigned_stream[pos - p_start];
      uint8_t flags = (uint8_t)((s << HRX_GRAPH_ANALYSIS_NODE_STREAM_SHIFT) |
                                (is_empty ? HRX_GRAPH_ANALYSIS_NODE_EMPTY : 0));
      if (!is_empty && frontiers[pos - p_start] > boundaries[s]) {
        flags |= HRX_GRAPH_ANALYSIS_NODE_BARRIER_BEFORE;
        boundaries[s] = pos;
      }
      analysis->flags[node] = flags;
    }

    partitions[(*inout_partition_count)++] = (hrx_graph_partition_t){
        .start_index = p_start,
        .count = p_end - p_start,
        .stream_count = stream_count,
        .command_mask = command_mask,
    };
    *inout_block_count += stream_count;
    p_start = p_end;
  }

  iree_arena_checkpoint_restore(&checkpoint);
  return iree_ok_status();
}

iree_status_t hrx_graph_analyze(hrx_graph_analysis_t* analysis,
                                iree_arena_allocator_t* arena,
                                hrx_graph_schedule_t* out_schedule) {
  memset(out_schedule, 0, sizeof(*out_schedule));
  if (!analysis->node_count) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  const uint32_t* ranks = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, hrx_graph_topological_sort(analysis, arena, &ranks));

  hrx_graph_partition_t* partitions = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_arena_allocate(
          arena, (iree_host_size_t)analysis->node_count * sizeof(*partitions),
          (void**)&partitions));

  uint32_t partition_count = 0;
  uint32_t block_count = 0;
  uint32_t start = hrx_graph_partition_begin(analysis, 0);
  while (start < analysis->node_count) {
    const uint32_t end = hrx_graph_partition_end(analysis, start);
    if ((analysis->flags[analysis->order[start]] &
         HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) ==
        HRX_GRAPH_ANALYSIS_NODE_RECORDABLE) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, hrx_graph_partition_recordable_range(
                  analysis, ranks, start, end, arena, partitions,
                  &partition_count, &block_count));
    } else {
      partitions[partition_count++] = (hrx_graph_partition_t){
          .start_index = start,
          .count = end - start,
          .stream_count = 1,
      };
      block_count += 1;
    }
    start = hrx_graph_partition_begin(analysis, end);
  }
  *out_schedule = (hrx_graph_schedule_t){
      .node_count = analysis->node_count,
      .partition_count = partition_count,
      .block_count = block_count,
      .sources = analysis->sources,
      .order = analysis->order,
      .flags = analysis->flags,
      .partitions = partition_count ? partitions : NULL,
  };
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}
