// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "iree/base/internal/json.h"
#include "loom/serve/service/text/grammar_internal.h"

#if defined(__clang__)
#define LOOM_JS_COLD_OPT __attribute__((minsize))
#elif defined(__GNUC__)
#define LOOM_JS_COLD_OPT __attribute__((optimize("Os")))
#else
#define LOOM_JS_COLD_OPT
#endif

// Compile resource limits enforced per schema compilation.
enum {
  LOOM_JS_CAP_SCHEMA_BYTES = 65536u,
  LOOM_JS_CAP_AST_NODES = 2048u,
  LOOM_JS_CAP_COMPILED_STATES = 8192u,
  LOOM_JS_CAP_ENUM_LITERALS = 512u,
  LOOM_JS_CAP_OBJECT_PROPS = 128u,
  LOOM_JS_MAX_ACTIVE_STATES = 64u,
  LOOM_JS_MAX_REGEX_REPEAT = 256u,
  LOOM_JS_MAX_REGEX_DEPTH = 64u,
  LOOM_JS_MAX_COMPILE_DEPTH = 128u,
  LOOM_JS_CAP_ANYOF_PRODUCT = 256u,
  LOOM_JS_CAP_ANYOF_ATTEMPTS = 1024u,
  LOOM_JS_CAP_DFA_WORK = 2097152u,
  LOOM_JS_CAP_DISJOINT_WORK = 65536u,
  LOOM_JS_CAP_COMPILE_FUEL = 262144u,
  LOOM_JS_MAX_CLASS_RAW_RANGES = 65533u,
  LOOM_JS_CAP_SCRATCH_BYTES = 8u * 1024u * 1024u,
  LOOM_JS_DEC_MAX_INT = 20u,
  LOOM_JS_DEC_MAX_FRAC = 16u,
  LOOM_JS_MAX_NUM_DIGITS = 32u,
  LOOM_JS_NO_DFA = 0xFFFFu,
  LOOM_JS_NO_TRIE = 0xFFFFu,
  LOOM_JS_NO_NODE = 0xFFFFu,
};

typedef enum loom_js_num_fmt_e {
  LOOM_JS_NFMT_NONE = 0,
  LOOM_JS_NFMT_INT32,
  LOOM_JS_NFMT_INT64,
  LOOM_JS_NFMT_FLOAT,
  LOOM_JS_NFMT_DOUBLE,
} loom_js_num_fmt_t;

// Normalized fixed-point decimal bound (20 int digits + 16 fractional digits).
typedef struct loom_js_dec_t {
  bool neg;
  uint8_t int_len;
  uint8_t frac_len;
  uint8_t int_d[LOOM_JS_DEC_MAX_INT];
  uint8_t frac_d[LOOM_JS_DEC_MAX_FRAC];
} loom_js_dec_t;

static LOOM_JS_COLD_OPT IREE_ATTRIBUTE_COLD iree_status_t
loom_js_invalid(const char* msg) {
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", msg);
}

// Signals semantic unsatisfiability (prunable inside anyOf/oneOf intersections;
// mapped to INVALID_ARGUMENT if unsatisfiable at root).
static LOOM_JS_COLD_OPT IREE_ATTRIBUTE_COLD iree_status_t
loom_js_unsat(const char* msg) {
  return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "%s", msg);
}

// Bitmask for JSON Schema types.
enum {
  LOOM_JS_TYPE_OBJ = 1u << 0,
  LOOM_JS_TYPE_ARR = 1u << 1,
  LOOM_JS_TYPE_STR = 1u << 2,
  LOOM_JS_TYPE_NUM = 1u << 3,
  LOOM_JS_TYPE_INT = 1u << 4,
  LOOM_JS_TYPE_BOOL = 1u << 5,
  LOOM_JS_TYPE_NULL = 1u << 6,
  LOOM_JS_TYPE_ALL = 0x7Fu,
};

typedef enum loom_js_add_mode_e {
  LOOM_JS_ADD_UNSET = 0,
  LOOM_JS_ADD_FALSE = 1,
  LOOM_JS_ADD_TRUE = 2,
  LOOM_JS_ADD_SCHEMA = 3,
} loom_js_add_mode_t;

typedef enum loom_js_node_kind_e {
  LOOM_JS_NODE_UNINIT = 0,
  LOOM_JS_NODE_REF,
  LOOM_JS_NODE_ANY,
  LOOM_JS_NODE_NULL,
  LOOM_JS_NODE_BOOL,
  LOOM_JS_NODE_NUMBER,
  LOOM_JS_NODE_INT_UNBOUNDED,
  LOOM_JS_NODE_INT_DFA,
  LOOM_JS_NODE_STRING,
  LOOM_JS_NODE_ENUM,
  LOOM_JS_NODE_ARRAY,
  LOOM_JS_NODE_OBJECT,
  LOOM_JS_NODE_ANYOF,
} loom_js_node_kind_t;

//===----------------------------------------------------------------------===//
// Compiled DFA, Trie, and Schema Program Types
//===----------------------------------------------------------------------===//

typedef struct loom_js_dfa_edge_t {
  uint32_t lo;
  uint32_t hi;
  uint16_t target;
} loom_js_dfa_edge_t;

typedef struct loom_js_dfa_state_t {
  uint32_t edge_offset;
  uint16_t edge_count;
  uint8_t accepting;
  uint8_t reserved;
} loom_js_dfa_state_t;

typedef struct loom_js_dfa_t {
  uint16_t state_count;
  uint16_t start_state;
  bool is_codepoint;
  const loom_js_dfa_state_t* states;
  const loom_js_dfa_edge_t* edges;
} loom_js_dfa_t;

typedef struct loom_js_key_trie_edge_t {
  uint8_t byte;
  uint8_t pad[3];
  uint16_t target;
} loom_js_key_trie_edge_t;

typedef struct loom_js_key_trie_node_t {
  uint64_t prop_mask[2];
  uint32_t edge_offset;
  uint16_t edge_count;
  uint16_t leaf_prop;
} loom_js_key_trie_node_t;

typedef struct loom_js_prop_t {
  uint16_t val_node;
  bool required;
} loom_js_prop_t;

typedef struct loom_js_node_t {
  loom_js_node_kind_t kind;
  union {
    struct {
      uint16_t target_node;
    } ref;
    struct {
      uint16_t dfa_id;
      bool string_only;
    } dfa_leaf;
    struct {
      uint32_t min_length;
      uint32_t max_length;
      uint16_t dfa_id;
    } string;
    struct {
      uint32_t min_items;
      uint32_t max_items;
      uint16_t prefix_count;
      const uint16_t* prefix_nodes;
      bool has_rest;
      uint16_t rest_node;
    } array;
    struct {
      uint16_t prop_count;
      const loom_js_prop_t* props;
      uint64_t required_mask[2];
      uint16_t next_required[LOOM_JS_CAP_OBJECT_PROPS + 1];
      uint16_t key_trie_root;
      loom_js_add_mode_t add_mode;
      uint16_t add_node;
    } object;
    struct {
      uint16_t count;
      const uint16_t* branches;
    } anyof;
  } u;
} loom_js_node_t;

typedef struct loom_js_program_t {
  uint16_t root_node;
  uint16_t node_count;
  const loom_js_node_t* nodes;
  uint16_t dfa_count;
  const loom_js_dfa_t* dfas;
  uint32_t trie_node_count;
  const loom_js_key_trie_node_t* trie_nodes;
  const loom_js_key_trie_edge_t* trie_edges;
} loom_js_program_t;

//===----------------------------------------------------------------------===//
// AST & Compiler State
//===----------------------------------------------------------------------===//

typedef struct loom_js_ast_prop_t {
  iree_string_view_t unescaped_key;
  iree_string_view_t raw_value;
} loom_js_ast_prop_t;

typedef struct loom_js_ast_t {
  iree_string_view_t raw_slice;
  bool is_bool;
  bool bool_val;

  bool has_type;
  uint8_t type_mask;

  bool has_ref;
  iree_string_view_t ref_str;
  struct loom_js_ast_t* resolved_ref_ast;

  uint16_t all_of_count;
  iree_string_view_t* all_of_raw;
  uint16_t any_of_count;
  iree_string_view_t* any_of_raw;
  uint16_t one_of_count;
  iree_string_view_t* one_of_raw;

  bool has_enum;
  uint16_t enum_count;
  iree_string_view_t* enum_canon;  // Canonical compact JSON literals.
  uint8_t* enum_type_masks;

  // Object keywords.
  bool has_properties;
  uint16_t prop_count;
  loom_js_ast_prop_t* props;
  uint16_t required_count;
  iree_string_view_t* required_keys;
  loom_js_add_mode_t add_mode;
  iree_string_view_t add_raw;

  // Array keywords.
  bool has_items;
  bool items_is_bool;
  bool items_bool;
  iree_string_view_t items_raw;
  bool has_prefix_items;
  uint16_t prefix_count;
  iree_string_view_t* prefix_raw;
  bool has_min_items;
  uint32_t min_items;
  bool has_max_items;
  uint32_t max_items;

  // String keywords.
  bool has_min_length;
  uint32_t min_length;
  bool has_max_length;
  uint32_t max_length;
  bool has_pattern;
  uint16_t pattern_dfa_id;  // LOOM_JS_NO_DFA if unsupported fallback.
  bool has_format;
  uint16_t format_dfa_id;  // LOOM_JS_NO_DFA if unsupported annotation.

  // Numeric keywords.
  bool has_min_num;
  iree_string_view_t min_num_raw;
  bool has_max_num;
  iree_string_view_t max_num_raw;
  bool has_excl_min_num;
  iree_string_view_t excl_min_num_raw;
  bool has_excl_max_num;
  iree_string_view_t excl_max_num_raw;
  loom_js_num_fmt_t num_fmt;
} loom_js_ast_t;

typedef struct loom_js_ast_cache_entry_t {
  const char* raw_ptr;
  iree_host_size_t raw_size;
  loom_js_ast_t* ast;
} loom_js_ast_cache_entry_t;

typedef struct loom_js_node_cache_entry_t {
  const loom_js_ast_t* ast;
  uint16_t node_id;
} loom_js_node_cache_entry_t;

typedef struct loom_js_compile_frame_t {
  const loom_js_ast_t* ast;
  bool crossed_container;
} loom_js_compile_frame_t;

typedef struct loom_js_enum_dfs_frame_t {
  uint16_t state;
  uint16_t edge_idx;
  uint16_t len;
} loom_js_enum_dfs_frame_t;

typedef struct loom_js_dfa_cache_entry_t {
  iree_string_view_t pattern;
  uint16_t dfa_id;
} loom_js_dfa_cache_entry_t;

typedef struct loom_js_disjoint_memo_entry_t {
  uint32_t key_plus1;  // (((uint32_t)lo << 16) | hi) + 1; 0 = empty.
  uint8_t status;      // 1 = disjoint, 2 = not disjoint (at <= fail_depth).
  uint8_t fail_depth;
} loom_js_disjoint_memo_entry_t;

typedef struct loom_js_compiler_t {
  bool strict;
  bool* out_cap_exceeded;
  iree_string_view_t root_json;
  iree_allocator_t host_allocator;
  iree_arena_block_pool_t block_pool;
  iree_arena_allocator_t scratch;
  iree_arena_allocator_t runtime;

  uint32_t ast_count;
  uint32_t compiled_states;
  iree_host_size_t scratch_bytes;
  uint32_t anyof_attempts;
  uint32_t dfa_work;
  uint32_t compile_depth;
  uint32_t compile_fuel;

  loom_js_ast_cache_entry_t* ast_cache;
  uint32_t ast_cache_count;
  uint32_t ast_cache_cap;

  loom_js_node_cache_entry_t* node_cache;
  uint32_t node_cache_count;
  uint32_t node_cache_cap;

  loom_js_compile_frame_t* stack;
  uint32_t stack_depth;
  uint32_t stack_cap;

  loom_js_node_t* nodes;
  uint32_t node_cap;
  uint16_t node_count;
  // Per-node scratch property key slices (populated for OBJECT nodes for oneOf
  // pairwise disjointness checking without retaining keys at runtime).
  iree_string_view_t** obj_prop_keys;
  uint32_t obj_prop_keys_cap;

  loom_js_dfa_t* dfas;
  uint32_t dfa_cap;
  uint16_t dfa_count;

  loom_js_key_trie_node_t* trie_nodes;
  uint32_t trie_node_count;
  uint32_t trie_node_cap;

  loom_js_key_trie_edge_t* trie_edges;
  uint32_t trie_edge_count;
  uint32_t trie_edge_cap;

  loom_js_dfa_cache_entry_t* pattern_dfa_cache;
  uint32_t pattern_dfa_cache_count;
  uint32_t pattern_dfa_cache_cap;

  loom_js_disjoint_memo_entry_t* disjoint_memo;
  uint32_t disjoint_memo_cap;
  uint32_t disjoint_work;
  bool disjoint_work_exhausted;
  char* enum_dfs_buf;
  loom_js_enum_dfs_frame_t* enum_dfs_frames;
  void* dfa_disj_q;
  uint32_t dfa_disj_q_cap;
  uint32_t* dfa_disj_ht;
  uint32_t dfa_disj_ht_cap;
  char* lit_unesc_buf;
  iree_host_size_t lit_unesc_cap;
} loom_js_compiler_t;

static LOOM_JS_COLD_OPT IREE_ATTRIBUTE_COLD iree_status_t
loom_js_fail_cap(loom_js_compiler_t* c, const char* msg) {
  if (c->out_cap_exceeded) {
    *c->out_cap_exceeded = true;
  }
  return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "%s", msg);
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_charge_fuel(loom_js_compiler_t* c,
                                                          uint32_t steps) {
  if (steps > LOOM_JS_CAP_COMPILE_FUEL - c->compile_fuel) {
    return loom_js_fail_cap(c, "json_schema compilation exceeds work budget");
  }
  c->compile_fuel += steps;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_count_state(loom_js_compiler_t* c,
                                                          uint32_t n) {
  if (n > LOOM_JS_CAP_COMPILED_STATES - c->compiled_states) {
    return loom_js_fail_cap(c, "json_schema exceeds compiled state cap (8192)");
  }
  c->compiled_states += n;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_scratch_alloc(
    loom_js_compiler_t* c, iree_host_size_t size, void** out_ptr) {
  const iree_host_size_t alloc_size = size ? size : 1u;
  if (alloc_size > LOOM_JS_CAP_SCRATCH_BYTES - c->scratch_bytes) {
    return loom_js_fail_cap(
        c, "json_schema compilation exceeds 8 MiB scratch budget");
  }
  c->scratch_bytes += alloc_size;
  return iree_arena_allocate(&c->scratch, alloc_size, out_ptr);
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_runtime_alloc(
    loom_js_compiler_t* c, iree_host_size_t size, void** out_ptr) {
  return iree_arena_allocate(&c->runtime, size ? size : 1u, out_ptr);
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_grow_scratch(loom_js_compiler_t* c, void** ptr, uint32_t count,
                     uint32_t* cap, iree_host_size_t elem_size) {
  if (count < *cap) {
    return iree_ok_status();
  }
  const uint32_t next_cap = *cap ? (*cap * 2u) : 16u;
  void* next = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, next_cap * elem_size, &next));
  if (*ptr && count) {
    memcpy(next, *ptr, count * elem_size);
  }
  *ptr = next;
  *cap = next_cap;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_unescape_to_scratch(loom_js_compiler_t* c, iree_string_view_t raw,
                            iree_string_view_t* out_view) {
  iree_host_size_t needed = 0;
  iree_status_t st = iree_json_unescape_string(raw, 0, NULL, &needed);
  if (!iree_status_is_ok(st) && !iree_status_is_resource_exhausted(st)) {
    return st;
  }
  iree_status_ignore(st);
  if (needed == 0) {
    *out_view = iree_string_view_empty();
    return iree_ok_status();
  }
  char* buf = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, needed, (void**)&buf));
  iree_host_size_t actual = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, needed, buf, &actual));
  *out_view = iree_make_string_view(buf, actual);
  return iree_ok_status();
}

static inline iree_status_t loom_js_append_byte(iree_string_builder_t* out,
                                                char ch) {
  return iree_string_builder_append_string(out, iree_make_string_view(&ch, 1));
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_encode_json_string(
    iree_string_view_t text, iree_string_builder_t* out) {
  IREE_RETURN_IF_ERROR(loom_js_append_byte(out, '"'));
  for (iree_host_size_t i = 0; i < text.size; ++i) {
    const uint8_t b = (uint8_t)text.data[i];
    const char* esc = NULL;
    switch (b) {
      case '"':
        esc = "\\\"";
        break;
      case '\\':
        esc = "\\\\";
        break;
      case '\b':
        esc = "\\b";
        break;
      case '\f':
        esc = "\\f";
        break;
      case '\n':
        esc = "\\n";
        break;
      case '\r':
        esc = "\\r";
        break;
      case '\t':
        esc = "\\t";
        break;
      default:
        break;
    }
    if (esc) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out, esc));
    } else if (b < 0x20u) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_format(out, "\\u%04x", (unsigned)b));
    } else {
      IREE_RETURN_IF_ERROR(loom_js_append_byte(out, (char)b));
    }
  }
  return loom_js_append_byte(out, '"');
}

//===----------------------------------------------------------------------===//
// Interval & NFA -> DFA Engine
//===----------------------------------------------------------------------===//

typedef struct loom_js_cp_range_t {
  uint32_t lo;
  uint32_t hi;
} loom_js_cp_range_t;

typedef struct loom_js_nfa_edge_t {
  bool is_epsilon;
  uint16_t target;
  uint16_t range_count;
  const loom_js_cp_range_t* ranges;
  int32_t next_edge;
} loom_js_nfa_edge_t;

typedef struct loom_js_nfa_builder_t {
  loom_js_compiler_t* c;
  int32_t* head_edge;
  uint32_t node_count;
  uint32_t node_cap;
  loom_js_nfa_edge_t* edges;
  uint32_t edge_count;
  uint32_t edge_cap;
} loom_js_nfa_builder_t;

static LOOM_JS_COLD_OPT int loom_js_cmp_range(const void* a, const void* b) {
  const loom_js_cp_range_t* ra = (const loom_js_cp_range_t*)a;
  const loom_js_cp_range_t* rb = (const loom_js_cp_range_t*)b;
  if (ra->lo != rb->lo) {
    return ra->lo < rb->lo ? -1 : 1;
  }
  if (ra->hi != rb->hi) {
    return ra->hi < rb->hi ? -1 : 1;
  }
  return 0;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_normalize_ranges(
    loom_js_compiler_t* c, loom_js_cp_range_t* in_ranges, uint16_t in_count,
    const loom_js_cp_range_t** out_ptr, uint16_t* out_count) {
  *out_ptr = NULL;
  *out_count = 0;
  if (!in_count) {
    return iree_ok_status();
  }
  qsort(in_ranges, in_count, sizeof(*in_ranges), loom_js_cmp_range);
  loom_js_cp_range_t* tmp = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, (in_count + 2u) * sizeof(*tmp), (void**)&tmp));
  uint16_t n = 0;
  for (uint16_t i = 0; i < in_count; ++i) {
    uint32_t lo = in_ranges[i].lo;
    uint32_t hi = in_ranges[i].hi;
    if (lo > hi || hi > 0x10FFFFu) {
      continue;
    }
    // Strip UTF-16 surrogate gap [0xD800..0xDFFF] so complement/'.' stays
    // strictly within Unicode scalar values.
    if (lo <= 0xD7FFu && hi >= 0xE000u) {
      loom_js_cp_range_t left = {lo, 0xD7FFu};
      loom_js_cp_range_t right = {0xE000u, hi};
      if (n > 0 && left.lo <= tmp[n - 1].hi + 1u) {
        if (left.hi > tmp[n - 1].hi) {
          tmp[n - 1].hi = left.hi;
        }
      } else {
        tmp[n++] = left;
      }
      if (n > 0 && right.lo <= tmp[n - 1].hi + 1u) {
        if (right.hi > tmp[n - 1].hi) {
          tmp[n - 1].hi = right.hi;
        }
      } else {
        tmp[n++] = right;
      }
      continue;
    }
    if (lo >= 0xD800u && hi <= 0xDFFFu) {
      continue;
    }
    if (lo >= 0xD800u && lo <= 0xDFFFu) {
      lo = 0xE000u;
    }
    if (hi >= 0xD800u && hi <= 0xDFFFu) {
      hi = 0xD7FFu;
    }
    if (lo > hi) {
      continue;
    }
    if (n > 0 && lo <= tmp[n - 1].hi + 1u) {
      if (hi > tmp[n - 1].hi) {
        tmp[n - 1].hi = hi;
      }
    } else {
      tmp[n++] = (loom_js_cp_range_t){lo, hi};
    }
  }
  *out_ptr = tmp;
  *out_count = n;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_complement_ranges(
    loom_js_compiler_t* c, const loom_js_cp_range_t* sorted, uint16_t count,
    const loom_js_cp_range_t** out_ptr, uint16_t* out_count) {
  loom_js_cp_range_t* buf = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, (count + 3u) * sizeof(*buf), (void**)&buf));
  uint16_t n = 0;
  uint32_t cur = 0;
  for (uint16_t i = 0; i < count; ++i) {
    if (cur < sorted[i].lo) {
      buf[n++] = (loom_js_cp_range_t){cur, sorted[i].lo - 1u};
    }
    cur = sorted[i].hi + 1u;
  }
  if (cur <= 0x10FFFFu) {
    buf[n++] = (loom_js_cp_range_t){cur, 0x10FFFFu};
  }
  return loom_js_normalize_ranges(c, buf, n, out_ptr, out_count);
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_nfa_node(loom_js_nfa_builder_t* b,
                                                       uint16_t* out_id) {
  if (b->node_count >= 2048u) {
    return loom_js_fail_cap(b->c, "NFA state limit exceeded");
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(b->c, (void**)&b->head_edge,
                                            b->node_count, &b->node_cap,
                                            sizeof(*b->head_edge)));
  const uint16_t id = (uint16_t)b->node_count++;
  b->head_edge[id] = -1;
  *out_id = id;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_nfa_eps(loom_js_nfa_builder_t* b,
                                                      uint16_t from,
                                                      uint16_t to) {
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      b->c, (void**)&b->edges, b->edge_count, &b->edge_cap, sizeof(*b->edges)));
  const int32_t idx = (int32_t)b->edge_count++;
  b->edges[idx] = (loom_js_nfa_edge_t){
      .is_epsilon = true,
      .target = to,
      .range_count = 0,
      .ranges = NULL,
      .next_edge = b->head_edge[from],
  };
  b->head_edge[from] = idx;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_nfa_ranges(loom_js_nfa_builder_t* b, uint16_t from, uint16_t to,
                   const loom_js_cp_range_t* ranges, uint16_t range_count) {
  if (!range_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      b->c, (void**)&b->edges, b->edge_count, &b->edge_cap, sizeof(*b->edges)));
  const int32_t idx = (int32_t)b->edge_count++;
  b->edges[idx] = (loom_js_nfa_edge_t){
      .is_epsilon = false,
      .target = to,
      .range_count = range_count,
      .ranges = ranges,
      .next_edge = b->head_edge[from],
  };
  b->head_edge[from] = idx;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_nfa_single(loom_js_nfa_builder_t* b, uint16_t from, uint16_t to,
                   uint32_t lo, uint32_t hi) {
  loom_js_cp_range_t* r = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(b->c, sizeof(*r), (void**)&r));
  *r = (loom_js_cp_range_t){lo, hi};
  return loom_js_nfa_ranges(b, from, to, r, 1);
}

typedef struct loom_js_raw_dfa_state_t {
  uint32_t offset;
  uint16_t count;
  bool accepting;
} loom_js_raw_dfa_state_t;

static LOOM_JS_COLD_OPT int loom_js_cmp_u32(const void* a, const void* b) {
  const uint32_t ua = *(const uint32_t*)a;
  const uint32_t ub = *(const uint32_t*)b;
  return (ua < ub) ? -1 : (ua > ub ? 1 : 0);
}

static LOOM_JS_COLD_OPT bool loom_js_ranges_contain(
    const loom_js_cp_range_t* ranges, uint16_t count, uint32_t cp) {
  uint16_t lo = 0, hi = count;
  while (lo < hi) {
    uint16_t mid = (uint16_t)(lo + (hi - lo) / 2u);
    if (cp < ranges[mid].lo) {
      hi = mid;
    } else if (cp > ranges[mid].hi) {
      lo = (uint16_t)(mid + 1u);
    } else {
      return true;
    }
  }
  return false;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_emit_live_dfa(
    loom_js_compiler_t* c, const loom_js_raw_dfa_state_t* raw_states,
    uint32_t state_count, const loom_js_dfa_edge_t* raw_edges,
    bool is_codepoint, const char* empty_msg, uint16_t* out_dfa_id) {
  bool* live = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, state_count * sizeof(bool), (void**)&live));
  memset(live, 0, state_count * sizeof(bool));
  for (uint32_t s = 0; s < state_count; ++s) {
    if (raw_states[s].accepting) {
      live[s] = true;
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (uint32_t s = 0; s < state_count; ++s) {
      if (live[s]) {
        continue;
      }
      for (uint16_t k = 0; k < raw_states[s].count; ++k) {
        if (live[raw_edges[raw_states[s].offset + k].target]) {
          live[s] = true;
          changed = true;
          break;
        }
      }
    }
  }
  if (!live[0]) {
    return loom_js_unsat(empty_msg);
  }
  uint32_t live_edge_count = 0;
  for (uint32_t s = 0; s < state_count; ++s) {
    if (!live[s]) {
      continue;
    }
    for (uint16_t k = 0; k < raw_states[s].count; ++k) {
      if (live[raw_edges[raw_states[s].offset + k].target]) {
        ++live_edge_count;
      }
    }
  }
  loom_js_dfa_state_t* out_states = NULL;
  loom_js_dfa_edge_t* out_edges = NULL;
  IREE_RETURN_IF_ERROR(loom_js_runtime_alloc(
      c, state_count * sizeof(*out_states), (void**)&out_states));
  IREE_RETURN_IF_ERROR(loom_js_runtime_alloc(
      c, (live_edge_count ? live_edge_count : 1u) * sizeof(*out_edges),
      (void**)&out_edges));
  uint32_t ew = 0;
  for (uint32_t s = 0; s < state_count; ++s) {
    out_states[s] = (loom_js_dfa_state_t){
        .edge_offset = ew,
        .edge_count = 0,
        .accepting = raw_states[s].accepting ? 1u : 0u,
        .reserved = 0,
    };
    if (!live[s]) {
      continue;
    }
    for (uint16_t k = 0; k < raw_states[s].count; ++k) {
      const loom_js_dfa_edge_t e = raw_edges[raw_states[s].offset + k];
      if (live[e.target]) {
        out_edges[ew++] = e;
      }
    }
    out_states[s].edge_count = (uint16_t)(ew - out_states[s].edge_offset);
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&c->dfas, c->dfa_count,
                                            &c->dfa_cap, sizeof(*c->dfas)));
  const uint16_t dfa_id = c->dfa_count++;
  c->dfas[dfa_id] = (loom_js_dfa_t){
      .state_count = (uint16_t)state_count,
      .start_state = 0,
      .is_codepoint = is_codepoint,
      .states = out_states,
      .edges = out_edges,
  };
  *out_dfa_id = dfa_id;
  return iree_ok_status();
}

static inline iree_status_t loom_js_count_dfa_work(loom_js_compiler_t* c,
                                                   uint32_t steps) {
  if (steps > LOOM_JS_CAP_DFA_WORK - c->dfa_work) {
    c->dfa_work = LOOM_JS_CAP_DFA_WORK;
    return loom_js_fail_cap(c, "json_schema DFA construction exceeds work cap");
  }
  c->dfa_work += steps;
  return iree_ok_status();
}

static inline uint64_t loom_js_pair_hash(uint16_t a, uint16_t b) {
  uint64_t x = ((uint64_t)a << 16) | b;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccduLL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53uLL;
  x ^= x >> 33;
  return x;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_dfa_from_nfa(
    loom_js_compiler_t* c, const loom_js_nfa_builder_t* nfa, uint16_t start_nfa,
    uint16_t accept_nfa, bool is_codepoint, uint16_t* out_dfa_id) {
  const uint32_t n = nfa->node_count;
  const uint32_t words = (n + 63u) / 64u;
  const uint32_t max_dfa =
      (uint32_t)(LOOM_JS_CAP_COMPILED_STATES - c->compiled_states + 1u);

  uint64_t* sets = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, 64u * words * sizeof(uint64_t), (void**)&sets));
  uint32_t sets_cap = 64u;
  uint32_t state_count = 0;

  uint32_t ht_cap = 256u;
  uint32_t* ht = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, ht_cap * sizeof(uint32_t), (void**)&ht));
  memset(ht, 0xFF, ht_cap * sizeof(uint32_t));

  loom_js_raw_dfa_state_t* raw_states = NULL;
  uint32_t raw_state_cap = 64u;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, raw_state_cap * sizeof(*raw_states), (void**)&raw_states));
  loom_js_dfa_edge_t* raw_edges = NULL;
  uint32_t raw_edge_count = 0;
  uint32_t raw_edge_cap = 256u;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, raw_edge_cap * sizeof(*raw_edges), (void**)&raw_edges));

  uint16_t* bfs = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, n * sizeof(uint16_t), (void**)&bfs));
  uint64_t* tgt_set = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, words * sizeof(uint64_t), (void**)&tgt_set));

  uint32_t* pts = NULL;
  uint32_t pts_cap = 256u;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, pts_cap * sizeof(uint32_t), (void**)&pts));

  // Initial epsilon closure of start_nfa.
  memset(tgt_set, 0, words * sizeof(uint64_t));
  uint32_t qh = 0, qt = 0;
  tgt_set[start_nfa >> 6] |= (1ull << (start_nfa & 63u));
  bfs[qt++] = start_nfa;
  while (qh < qt) {
    uint16_t u = bfs[qh++];
    for (int32_t e = nfa->head_edge[u]; e >= 0; e = nfa->edges[e].next_edge) {
      if (nfa->edges[e].is_epsilon) {
        uint16_t v = nfa->edges[e].target;
        if (!(tgt_set[v >> 6] & (1ull << (v & 63u)))) {
          tgt_set[v >> 6] |= (1ull << (v & 63u));
          bfs[qt++] = v;
        }
      }
    }
  }
  IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));
  memcpy(sets, tgt_set, words * sizeof(uint64_t));
  raw_states[0] = (loom_js_raw_dfa_state_t){
      .offset = 0,
      .count = 0,
      .accepting =
          (tgt_set[accept_nfa >> 6] & (1ull << (accept_nfa & 63u))) != 0,
  };
  ht[(uint32_t)(loom_grammar_fnv1a(sets, words * sizeof(uint64_t)) &
                (ht_cap - 1u))] = 0;
  state_count = 1;

  for (uint32_t cur_state = 0; cur_state < state_count; ++cur_state) {
    const uint64_t* active = sets + cur_state * words;
    uint32_t pts_count = 0;
    for (uint32_t u = 0; u < n; ++u) {
      if (!(active[u >> 6] & (1ull << (u & 63u)))) {
        continue;
      }
      for (int32_t e = nfa->head_edge[u]; e >= 0; e = nfa->edges[e].next_edge) {
        if (nfa->edges[e].is_epsilon) {
          continue;
        }
        const loom_js_nfa_edge_t* ne = &nfa->edges[e];
        for (uint16_t r = 0; r < ne->range_count; ++r) {
          if (pts_count + 2u >= pts_cap) {
            IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
                c, (void**)&pts, pts_count, &pts_cap, sizeof(*pts)));
          }
          pts[pts_count++] = ne->ranges[r].lo;
          pts[pts_count++] = ne->ranges[r].hi + 1u;
        }
      }
    }
    raw_states[cur_state].offset = raw_edge_count;
    if (pts_count < 2u) {
      raw_states[cur_state].count = 0;
      continue;
    }
    qsort(pts, pts_count, sizeof(uint32_t), loom_js_cmp_u32);
    uint32_t uniq = 0;
    for (uint32_t i = 0; i < pts_count; ++i) {
      if (i == 0 || pts[i] != pts[uniq - 1]) {
        pts[uniq++] = pts[i];
      }
    }

    const uint32_t begin_edges = raw_edge_count;
    for (uint32_t p = 0; p + 1 < uniq; ++p) {
      IREE_RETURN_IF_ERROR(loom_js_count_dfa_work(c, 1));
      const uint32_t iv_lo = pts[p];
      const uint32_t iv_hi = pts[p + 1] - 1u;
      if (iv_lo > iv_hi) {
        continue;
      }
      memset(tgt_set, 0, words * sizeof(uint64_t));
      qh = 0;
      qt = 0;
      bool any = false;
      for (uint32_t u = 0; u < n; ++u) {
        if (!(active[u >> 6] & (1ull << (u & 63u)))) {
          continue;
        }
        for (int32_t e = nfa->head_edge[u]; e >= 0;
             e = nfa->edges[e].next_edge) {
          IREE_RETURN_IF_ERROR(loom_js_count_dfa_work(c, 1));
          const loom_js_nfa_edge_t* ne = &nfa->edges[e];
          if (ne->is_epsilon ||
              !loom_js_ranges_contain(ne->ranges, ne->range_count, iv_lo)) {
            continue;
          }
          any = true;
          uint16_t v = ne->target;
          if (!(tgt_set[v >> 6] & (1ull << (v & 63u)))) {
            tgt_set[v >> 6] |= (1ull << (v & 63u));
            bfs[qt++] = v;
          }
        }
      }
      if (!any) {
        continue;
      }
      while (qh < qt) {
        uint16_t u = bfs[qh++];
        for (int32_t e = nfa->head_edge[u]; e >= 0;
             e = nfa->edges[e].next_edge) {
          if (nfa->edges[e].is_epsilon) {
            uint16_t v = nfa->edges[e].target;
            if (!(tgt_set[v >> 6] & (1ull << (v & 63u)))) {
              tgt_set[v >> 6] |= (1ull << (v & 63u));
              bfs[qt++] = v;
            }
          }
        }
      }
      const uint64_t h = loom_grammar_fnv1a(tgt_set, words * sizeof(uint64_t));
      uint32_t mask = ht_cap - 1u;
      uint32_t slot = (uint32_t)(h & mask);
      uint32_t found = UINT32_MAX;
      while (ht[slot] != UINT32_MAX) {
        const uint32_t cand = ht[slot];
        if (memcmp(sets + cand * words, tgt_set, words * sizeof(uint64_t)) ==
            0) {
          found = cand;
          break;
        }
        slot = (slot + 1u) & mask;
      }
      if (found == UINT32_MAX) {
        if (state_count >= max_dfa) {
          return loom_js_fail_cap(
              c, "json_schema DFA exceeds compiled state cap (8192)");
        }
        IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));
        if (state_count == sets_cap) {
          uint32_t next_cap = sets_cap * 2u;
          uint64_t* next_sets = NULL;
          IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
              c, next_cap * words * sizeof(uint64_t), (void**)&next_sets));
          memcpy(next_sets, sets, state_count * words * sizeof(uint64_t));
          sets = next_sets;
          loom_js_raw_dfa_state_t* next_rs = NULL;
          IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
              c, next_cap * sizeof(*next_rs), (void**)&next_rs));
          memcpy(next_rs, raw_states, state_count * sizeof(*next_rs));
          raw_states = next_rs;
          sets_cap = next_cap;
          raw_state_cap = next_cap;
        }
        found = state_count++;
        memcpy(sets + found * words, tgt_set, words * sizeof(uint64_t));
        raw_states[found] = (loom_js_raw_dfa_state_t){
            .offset = 0,
            .count = 0,
            .accepting =
                (tgt_set[accept_nfa >> 6] & (1ull << (accept_nfa & 63u))) != 0,
        };
        if (state_count * 2u >= ht_cap) {
          const uint32_t new_ht_cap = ht_cap * 2u;
          uint32_t* new_ht = NULL;
          IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
              c, new_ht_cap * sizeof(uint32_t), (void**)&new_ht));
          memset(new_ht, 0xFF, new_ht_cap * sizeof(uint32_t));
          const uint32_t new_mask = new_ht_cap - 1u;
          for (uint32_t s = 0; s < state_count; ++s) {
            const uint64_t sh =
                loom_grammar_fnv1a(sets + s * words, words * sizeof(uint64_t));
            uint32_t ns = (uint32_t)(sh & new_mask);
            while (new_ht[ns] != UINT32_MAX) {
              ns = (ns + 1u) & new_mask;
            }
            new_ht[ns] = s;
          }
          ht = new_ht;
          ht_cap = new_ht_cap;
        } else {
          ht[slot] = found;
        }
      }
      if (raw_edge_count > begin_edges &&
          raw_edges[raw_edge_count - 1].target == (uint16_t)found &&
          raw_edges[raw_edge_count - 1].hi + 1u == iv_lo) {
        raw_edges[raw_edge_count - 1].hi = iv_hi;
      } else {
        if (raw_edge_count == raw_edge_cap) {
          IREE_RETURN_IF_ERROR(
              loom_js_grow_scratch(c, (void**)&raw_edges, raw_edge_count,
                                   &raw_edge_cap, sizeof(*raw_edges)));
        }
        raw_edges[raw_edge_count++] = (loom_js_dfa_edge_t){
            .lo = iv_lo, .hi = iv_hi, .target = (uint16_t)found};
      }
    }
    raw_states[cur_state].count = (uint16_t)(raw_edge_count - begin_edges);
  }

  return loom_js_emit_live_dfa(
      c, raw_states, state_count, raw_edges, is_codepoint,
      "compiled schema DFA has empty language", out_dfa_id);
}

// DFA product intersection (used when allOf combines pattern/format).
static LOOM_JS_COLD_OPT iree_status_t loom_js_dfa_intersect(
    loom_js_compiler_t* c, uint16_t id_a, uint16_t id_b, uint16_t* out_id) {
  const loom_js_dfa_t* a = &c->dfas[id_a];
  const loom_js_dfa_t* b = &c->dfas[id_b];
  typedef struct prod_pair_t {
    uint16_t sa;
    uint16_t sb;
  } prod_pair_t;

  const uint32_t max_st =
      (uint32_t)(LOOM_JS_CAP_COMPILED_STATES - c->compiled_states + 1u);
  prod_pair_t* pairs = NULL;
  uint32_t pairs_cap = 64u;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, pairs_cap * sizeof(*pairs), (void**)&pairs));
  uint32_t ht_cap = 256u;
  uint32_t* ht = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, ht_cap * sizeof(uint32_t), (void**)&ht));
  memset(ht, 0xFF, ht_cap * sizeof(uint32_t));
  loom_js_raw_dfa_state_t* raw_states = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, pairs_cap * sizeof(*raw_states),
                                             (void**)&raw_states));
  loom_js_dfa_edge_t* raw_edges = NULL;
  uint32_t raw_edge_count = 0;
  uint32_t raw_edge_cap = 256u;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, raw_edge_cap * sizeof(*raw_edges), (void**)&raw_edges));

  IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));
  pairs[0] = (prod_pair_t){a->start_state, b->start_state};
  ht[(uint32_t)(loom_js_pair_hash(a->start_state, b->start_state) &
                (ht_cap - 1u))] = 0;
  raw_states[0] = (loom_js_raw_dfa_state_t){
      .offset = 0,
      .count = 0,
      .accepting = a->states[a->start_state].accepting &&
                   b->states[b->start_state].accepting,
  };
  uint32_t state_count = 1;

  for (uint32_t idx = 0; idx < state_count; ++idx) {
    const loom_js_dfa_state_t* sa = &a->states[pairs[idx].sa];
    const loom_js_dfa_state_t* sb = &b->states[pairs[idx].sb];
    const uint32_t begin = raw_edge_count;
    uint16_t ia = 0, ib = 0;
    while (ia < sa->edge_count && ib < sb->edge_count) {
      IREE_RETURN_IF_ERROR(loom_js_count_dfa_work(c, 1));
      const loom_js_dfa_edge_t ea = a->edges[sa->edge_offset + ia];
      const loom_js_dfa_edge_t eb = b->edges[sb->edge_offset + ib];
      const uint32_t lo = ea.lo > eb.lo ? ea.lo : eb.lo;
      const uint32_t hi = ea.hi < eb.hi ? ea.hi : eb.hi;
      if (lo <= hi) {
        const uint64_t h = loom_js_pair_hash(ea.target, eb.target);
        uint32_t mask = ht_cap - 1u;
        uint32_t slot = (uint32_t)(h & mask);
        uint32_t found = UINT32_MAX;
        while (ht[slot] != UINT32_MAX) {
          const uint32_t cand = ht[slot];
          if (pairs[cand].sa == ea.target && pairs[cand].sb == eb.target) {
            found = cand;
            break;
          }
          slot = (slot + 1u) & mask;
        }
        if (found == UINT32_MAX) {
          if (state_count >= max_st) {
            return loom_js_fail_cap(
                c, "json_schema intersected DFA exceeds compiled state cap");
          }
          IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));
          if (state_count == pairs_cap) {
            uint32_t nc = pairs_cap * 2u;
            prod_pair_t* np = NULL;
            IREE_RETURN_IF_ERROR(
                loom_js_scratch_alloc(c, nc * sizeof(*np), (void**)&np));
            memcpy(np, pairs, state_count * sizeof(*np));
            pairs = np;
            loom_js_raw_dfa_state_t* nrs = NULL;
            IREE_RETURN_IF_ERROR(
                loom_js_scratch_alloc(c, nc * sizeof(*nrs), (void**)&nrs));
            memcpy(nrs, raw_states, state_count * sizeof(*nrs));
            raw_states = nrs;
            pairs_cap = nc;
          }
          found = state_count++;
          pairs[found] = (prod_pair_t){ea.target, eb.target};
          raw_states[found] = (loom_js_raw_dfa_state_t){
              .offset = 0,
              .count = 0,
              .accepting = a->states[ea.target].accepting &&
                           b->states[eb.target].accepting,
          };
          if (state_count * 2u >= ht_cap) {
            const uint32_t new_ht_cap = ht_cap * 2u;
            uint32_t* new_ht = NULL;
            IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
                c, new_ht_cap * sizeof(uint32_t), (void**)&new_ht));
            memset(new_ht, 0xFF, new_ht_cap * sizeof(uint32_t));
            const uint32_t new_mask = new_ht_cap - 1u;
            for (uint32_t s = 0; s < state_count; ++s) {
              const uint64_t sh = loom_js_pair_hash(pairs[s].sa, pairs[s].sb);
              uint32_t ns = (uint32_t)(sh & new_mask);
              while (new_ht[ns] != UINT32_MAX) {
                ns = (ns + 1u) & new_mask;
              }
              new_ht[ns] = s;
            }
            ht = new_ht;
            ht_cap = new_ht_cap;
          } else {
            ht[slot] = found;
          }
        }
        if (raw_edge_count > begin &&
            raw_edges[raw_edge_count - 1].target == (uint16_t)found &&
            raw_edges[raw_edge_count - 1].hi + 1u == lo) {
          raw_edges[raw_edge_count - 1].hi = hi;
        } else {
          IREE_RETURN_IF_ERROR(
              loom_js_grow_scratch(c, (void**)&raw_edges, raw_edge_count,
                                   &raw_edge_cap, sizeof(*raw_edges)));
          raw_edges[raw_edge_count++] = (loom_js_dfa_edge_t){
              .lo = lo, .hi = hi, .target = (uint16_t)found};
        }
      }
      if (ea.hi < eb.hi) {
        ++ia;
      } else {
        ++ib;
      }
    }
    raw_states[idx].offset = begin;
    raw_states[idx].count = (uint16_t)(raw_edge_count - begin);
  }

  return loom_js_emit_live_dfa(
      c, raw_states, state_count, raw_edges, a->is_codepoint,
      "allOf string pattern/format constraints have empty intersection",
      out_id);
}

//===----------------------------------------------------------------------===//
// Anchored ^...$ Regex Parser -> NFA
//===----------------------------------------------------------------------===//

typedef enum loom_js_rx_kind_e {
  RX_EMPTY = 0,
  RX_CLASS,
  RX_CONCAT,
  RX_ALT,
  RX_REPEAT,
  RX_ANCHOR_START,
  RX_ANCHOR_END,
  RX_GROUP,
} loom_js_rx_kind_t;

typedef struct loom_js_rx_node_t loom_js_rx_node_t;
struct loom_js_rx_node_t {
  loom_js_rx_kind_t kind;
  union {
    struct {
      const loom_js_cp_range_t* ranges;
      uint16_t count;
    } cls;
    struct {
      loom_js_rx_node_t** items;
      uint16_t count;
    } list;
    struct {
      loom_js_rx_node_t* child;
      uint16_t min;
      int32_t max;  // -1 = unbounded.
    } rep;
    struct {
      loom_js_rx_node_t* child;
    } group;
  } u;
};

typedef struct loom_js_rx_parser_t {
  loom_js_compiler_t* c;
  const uint8_t* p;
  const uint8_t* end;
  bool unsupported_valid;
  uint32_t rx_nodes;
  uint32_t depth;
} loom_js_rx_parser_t;

static LOOM_JS_COLD_OPT iree_status_t loom_js_rx_alloc(
    loom_js_rx_parser_t* rx, loom_js_rx_kind_t kind, loom_js_rx_node_t** out) {
  if (++rx->rx_nodes > LOOM_JS_CAP_AST_NODES) {
    return loom_js_fail_cap(rx->c, "regex AST exceeds node cap");
  }
  loom_js_rx_node_t* node = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(rx->c, sizeof(*node), (void**)&node));
  memset(node, 0, sizeof(*node));
  node->kind = kind;
  *out = node;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_decode_utf8(loom_js_rx_parser_t* rx, uint32_t* out_cp) {
  if (rx->p >= rx->end) {
    return loom_js_invalid("unexpected end of pattern");
  }
  const uint8_t b0 = *rx->p++;
  if (b0 < 0x80u) {
    *out_cp = b0;
    return iree_ok_status();
  }
  uint8_t st = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, b0);
  if (st == LOOM_JSON_UTF8_REJECT) {
    return loom_js_invalid("invalid UTF-8 in regex pattern");
  }
  uint32_t cp = 0;
  int extra = 0;
  if (b0 <= 0xDFu) {
    cp = b0 & 0x1Fu;
    extra = 1;
  } else if (b0 <= 0xEFu) {
    cp = b0 & 0x0Fu;
    extra = 2;
  } else {
    cp = b0 & 0x07u;
    extra = 3;
  }
  for (int i = 0; i < extra; ++i) {
    if (rx->p >= rx->end) {
      return loom_js_invalid("truncated UTF-8 in regex pattern");
    }
    const uint8_t bi = *rx->p++;
    st = loom_json_utf8_step(st, bi);
    if (st == LOOM_JSON_UTF8_REJECT) {
      return loom_js_invalid("invalid UTF-8 sequence in regex pattern");
    }
    cp = (cp << 6) | (bi & 0x3Fu);
  }
  if (st != LOOM_JSON_UTF8_ACCEPT) {
    return loom_js_invalid("incomplete UTF-8 sequence in regex pattern");
  }
  *out_cp = cp;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_rx_builtin_class(
    loom_js_compiler_t* c, uint8_t code, const loom_js_cp_range_t** out_ranges,
    uint16_t* out_count) {
  if (code == 'd' || code == 'D') {
    loom_js_cp_range_t base[1] = {{'0', '9'}};
    const loom_js_cp_range_t* norm = NULL;
    uint16_t nc = 0;
    IREE_RETURN_IF_ERROR(loom_js_normalize_ranges(c, base, 1, &norm, &nc));
    if (code == 'd') {
      *out_ranges = norm;
      *out_count = nc;
      return iree_ok_status();
    }
    return loom_js_complement_ranges(c, norm, nc, out_ranges, out_count);
  }
  if (code == 'w' || code == 'W') {
    loom_js_cp_range_t base[4] = {
        {'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}};
    const loom_js_cp_range_t* norm = NULL;
    uint16_t nc = 0;
    IREE_RETURN_IF_ERROR(loom_js_normalize_ranges(c, base, 4, &norm, &nc));
    if (code == 'w') {
      *out_ranges = norm;
      *out_count = nc;
      return iree_ok_status();
    }
    return loom_js_complement_ranges(c, norm, nc, out_ranges, out_count);
  }
  // \s / \S
  loom_js_cp_range_t base[2] = {{0x09u, 0x0Du}, {' ', ' '}};
  const loom_js_cp_range_t* norm = NULL;
  uint16_t nc = 0;
  IREE_RETURN_IF_ERROR(loom_js_normalize_ranges(c, base, 2, &norm, &nc));
  if (code == 's') {
    *out_ranges = norm;
    *out_count = nc;
    return iree_ok_status();
  }
  return loom_js_complement_ranges(c, norm, nc, out_ranges, out_count);
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_rx_parse_escape(
    loom_js_rx_parser_t* rx, bool in_class, bool* out_is_class,
    const loom_js_cp_range_t** out_ranges, uint16_t* out_count,
    uint32_t* out_cp) {
  *out_is_class = false;
  if (rx->p >= rx->end) {
    return loom_js_invalid("trailing backslash in regex pattern");
  }
  const uint8_t c = *rx->p++;
  switch (c) {
    case 'd':
    case 'D':
    case 'w':
    case 'W':
    case 's':
    case 'S':
      *out_is_class = true;
      return loom_js_rx_builtin_class(rx->c, c, out_ranges, out_count);
    case 'b':
    case 'B':
      if (in_class && c == 'b') {
        *out_cp = '\b';
        return iree_ok_status();
      }
      rx->unsupported_valid = true;
      *out_cp = c;
      return iree_ok_status();
    case 'n':
      *out_cp = '\n';
      return iree_ok_status();
    case 'r':
      *out_cp = '\r';
      return iree_ok_status();
    case 't':
      *out_cp = '\t';
      return iree_ok_status();
    case 'f':
      *out_cp = '\f';
      return iree_ok_status();
    case 'v':
      *out_cp = '\v';
      return iree_ok_status();
    case 'x': {
      uint16_t h0 = 0, h1 = 0;
      if (rx->end - rx->p < 2 || !loom_json_hex_digit(rx->p[0], &h0) ||
          !loom_json_hex_digit(rx->p[1], &h1)) {
        return loom_js_invalid("invalid \\xHH escape in regex");
      }
      rx->p += 2;
      *out_cp = ((uint32_t)h0 << 4) | h1;
      return iree_ok_status();
    }
    case 'u': {
      if (rx->p < rx->end && *rx->p == '{') {
        ++rx->p;
        uint32_t val = 0;
        int digits = 0;
        while (rx->p < rx->end && *rx->p != '}') {
          uint16_t h = 0;
          if (!loom_json_hex_digit(*rx->p++, &h) || digits >= 6) {
            return loom_js_invalid("invalid \\u{...} escape in regex");
          }
          val = (val << 4) | h;
          ++digits;
        }
        if (rx->p >= rx->end || *rx->p != '}' || !digits || val > 0x10FFFFu) {
          return loom_js_invalid("invalid \\u{...} escape in regex");
        }
        ++rx->p;
        *out_cp = val;
        return iree_ok_status();
      }
      uint32_t val = 0;
      if (rx->end - rx->p < 4) {
        return loom_js_invalid("invalid \\uHHHH escape in regex");
      }
      for (int i = 0; i < 4; ++i) {
        uint16_t h = 0;
        if (!loom_json_hex_digit(rx->p[i], &h)) {
          return loom_js_invalid("invalid \\uHHHH hex digit in regex");
        }
        val = (val << 4) | h;
      }
      rx->p += 4;
      *out_cp = val;
      return iree_ok_status();
    }
    case 'k':
      if (!in_class) {
        rx->unsupported_valid = true;
        if (rx->p < rx->end && *rx->p == '<') {
          ++rx->p;
          while (rx->p < rx->end && *rx->p != '>') {
            ++rx->p;
          }
          if (rx->p >= rx->end) {
            return loom_js_invalid("unclosed \\k<...> backreference");
          }
          ++rx->p;
        }
        *out_cp = 'k';
        return iree_ok_status();
      }
      *out_cp = c;
      return iree_ok_status();
    default:
      if (!in_class && c >= '1' && c <= '9') {
        while (rx->p < rx->end && *rx->p >= '0' && *rx->p <= '9') {
          ++rx->p;
        }
        rx->unsupported_valid = true;
        *out_cp = c;
        return iree_ok_status();
      }
      if (c >= 0x80u) {
        --rx->p;
        return loom_js_rx_decode_utf8(rx, out_cp);
      }
      *out_cp = c;
      return iree_ok_status();
  }
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_rx_push_range(
    loom_js_compiler_t* c, loom_js_cp_range_t** raw, uint32_t* count,
    uint32_t* cap, uint32_t lo, uint32_t hi) {
  if (*count >= LOOM_JS_MAX_CLASS_RAW_RANGES) {
    return loom_js_fail_cap(c,
                            "regex character class exceeds 65533 raw ranges");
  }
  IREE_RETURN_IF_ERROR(
      loom_js_grow_scratch(c, (void**)raw, *count, cap, sizeof(**raw)));
  (*raw)[(*count)++] = (loom_js_cp_range_t){lo, hi};
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_parse_class(loom_js_rx_parser_t* rx, loom_js_rx_node_t** out) {
  bool negated = false;
  if (rx->p < rx->end && *rx->p == '^') {
    negated = true;
    ++rx->p;
  }
  loom_js_cp_range_t* raw = NULL;
  uint32_t raw_count = 0;
  uint32_t raw_cap = 16u;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(rx->c, raw_cap * sizeof(*raw), (void**)&raw));

  bool first = true;
  bool have_pending = false;
  uint32_t pending_cp = 0;
  bool pending_can_range = false;

  while (rx->p < rx->end) {
    if (*rx->p == ']' && !first) {
      ++rx->p;
      if (have_pending) {
        IREE_RETURN_IF_ERROR(loom_js_rx_push_range(
            rx->c, &raw, &raw_count, &raw_cap, pending_cp, pending_cp));
      }
      const loom_js_cp_range_t* norm = NULL;
      uint16_t nc = 0;
      IREE_RETURN_IF_ERROR(loom_js_normalize_ranges(
          rx->c, raw, (uint16_t)raw_count, &norm, &nc));
      if (negated) {
        IREE_RETURN_IF_ERROR(
            loom_js_complement_ranges(rx->c, norm, nc, &norm, &nc));
      }
      IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_CLASS, out));
      (*out)->u.cls.ranges = norm;
      (*out)->u.cls.count = nc;
      return iree_ok_status();
    }
    first = false;

    if (have_pending && pending_can_range && *rx->p == '-' &&
        rx->p + 1 < rx->end && rx->p[1] != ']') {
      ++rx->p;  // consume '-'
      bool rhs_class = false;
      const loom_js_cp_range_t* rhs_r = NULL;
      uint16_t rhs_rc = 0;
      uint32_t rhs_cp = 0;
      if (*rx->p == '\\') {
        ++rx->p;
        IREE_RETURN_IF_ERROR(loom_js_rx_parse_escape(rx, true, &rhs_class,
                                                     &rhs_r, &rhs_rc, &rhs_cp));
        if (rhs_class) {
          return loom_js_invalid(
              "invalid character range with shorthand class");
        }
      } else {
        IREE_RETURN_IF_ERROR(loom_js_rx_decode_utf8(rx, &rhs_cp));
      }
      if (pending_cp > rhs_cp) {
        return loom_js_invalid("out-of-order character class range in regex");
      }
      IREE_RETURN_IF_ERROR(loom_js_rx_push_range(rx->c, &raw, &raw_count,
                                                 &raw_cap, pending_cp, rhs_cp));
      have_pending = false;
      continue;
    }

    if (have_pending) {
      IREE_RETURN_IF_ERROR(loom_js_rx_push_range(
          rx->c, &raw, &raw_count, &raw_cap, pending_cp, pending_cp));
      have_pending = false;
    }

    if (*rx->p == '\\') {
      ++rx->p;
      bool is_cls = false;
      const loom_js_cp_range_t* cls_r = NULL;
      uint16_t cls_rc = 0;
      uint32_t cp = 0;
      IREE_RETURN_IF_ERROR(
          loom_js_rx_parse_escape(rx, true, &is_cls, &cls_r, &cls_rc, &cp));
      if (is_cls) {
        for (uint16_t i = 0; i < cls_rc; ++i) {
          IREE_RETURN_IF_ERROR(loom_js_rx_push_range(
              rx->c, &raw, &raw_count, &raw_cap, cls_r[i].lo, cls_r[i].hi));
        }
        pending_can_range = false;
      } else {
        have_pending = true;
        pending_cp = cp;
        pending_can_range = true;
      }
    } else {
      uint32_t cp = 0;
      IREE_RETURN_IF_ERROR(loom_js_rx_decode_utf8(rx, &cp));
      have_pending = true;
      pending_cp = cp;
      pending_can_range = true;
    }
  }
  return loom_js_invalid("unclosed '[' character class in regex");
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_parse_alt(loom_js_rx_parser_t* rx, loom_js_rx_node_t** out);

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_parse_atom(loom_js_rx_parser_t* rx, loom_js_rx_node_t** out) {
  if (rx->p >= rx->end) {
    return loom_js_invalid("unexpected end of regex atom");
  }
  const uint8_t ch = *rx->p++;
  if (ch == '*' || ch == '+' || ch == '?' || ch == '}') {
    return loom_js_invalid("dangling quantifier in regex pattern");
  }
  if (ch == '^') {
    return loom_js_rx_alloc(rx, RX_ANCHOR_START, out);
  }
  if (ch == '$') {
    return loom_js_rx_alloc(rx, RX_ANCHOR_END, out);
  }
  if (ch == '.') {
    // Standard regex '.' matches everything except '\n' and '\r'.
    loom_js_cp_range_t dot3[3] = {
        {0x00u, 0x09u}, {0x0Bu, 0x0Cu}, {0x0Eu, 0x10FFFFu}};
    const loom_js_cp_range_t* norm = NULL;
    uint16_t nc = 0;
    IREE_RETURN_IF_ERROR(loom_js_normalize_ranges(rx->c, dot3, 3, &norm, &nc));
    IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_CLASS, out));
    (*out)->u.cls.ranges = norm;
    (*out)->u.cls.count = nc;
    return iree_ok_status();
  }
  if (ch == '[') {
    return loom_js_rx_parse_class(rx, out);
  }
  if (ch == '(') {
    if (rx->p < rx->end && *rx->p == '?') {
      ++rx->p;
      if (rx->p >= rx->end) {
        return loom_js_invalid("incomplete '(?' group in regex");
      }
      if (*rx->p == ':') {
        ++rx->p;
      } else if (*rx->p == '=' || *rx->p == '!') {
        ++rx->p;
        rx->unsupported_valid = true;
      } else if (*rx->p == '<') {
        ++rx->p;
        if (rx->p < rx->end && (*rx->p == '=' || *rx->p == '!')) {
          ++rx->p;
          rx->unsupported_valid = true;
        } else {
          while (rx->p < rx->end && *rx->p != '>') {
            ++rx->p;
          }
          if (rx->p >= rx->end) {
            return loom_js_invalid("unclosed named group '(?<' in regex");
          }
          ++rx->p;
        }
      } else if (*rx->p == '>') {
        ++rx->p;
        rx->unsupported_valid = true;
      } else {
        while (rx->p < rx->end &&
               ((*rx->p >= 'a' && *rx->p <= 'z') || *rx->p == '-')) {
          ++rx->p;
        }
        rx->unsupported_valid = true;
        if (rx->p < rx->end && *rx->p == ':') {
          ++rx->p;
        } else if (rx->p < rx->end && *rx->p == ')') {
          ++rx->p;
          return loom_js_rx_alloc(rx, RX_EMPTY, out);
        } else {
          return loom_js_invalid("invalid '(?' extension in regex");
        }
      }
    }
    if (rx->depth >= LOOM_JS_MAX_REGEX_DEPTH) {
      return loom_js_invalid("regex group nesting exceeds max depth (64)");
    }
    ++rx->depth;
    loom_js_rx_node_t* inner = NULL;
    iree_status_t st = loom_js_rx_parse_alt(rx, &inner);
    --rx->depth;
    IREE_RETURN_IF_ERROR(st);
    if (rx->p >= rx->end || *rx->p != ')') {
      return loom_js_invalid("unclosed '(' group in regex");
    }
    ++rx->p;
    IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_GROUP, out));
    (*out)->u.group.child = inner;
    return iree_ok_status();
  }
  if (ch == '{') {
    return loom_js_invalid("dangling '{' quantifier in regex");
  }
  if (ch == '\\') {
    bool is_cls = false;
    const loom_js_cp_range_t* cls_r = NULL;
    uint16_t cls_rc = 0;
    uint32_t cp = 0;
    IREE_RETURN_IF_ERROR(
        loom_js_rx_parse_escape(rx, false, &is_cls, &cls_r, &cls_rc, &cp));
    IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_CLASS, out));
    if (is_cls) {
      (*out)->u.cls.ranges = cls_r;
      (*out)->u.cls.count = cls_rc;
    } else {
      loom_js_cp_range_t single = {cp, cp};
      IREE_RETURN_IF_ERROR(loom_js_normalize_ranges(
          rx->c, &single, 1, &(*out)->u.cls.ranges, &(*out)->u.cls.count));
    }
    return iree_ok_status();
  }
  --rx->p;
  uint32_t cp = 0;
  IREE_RETURN_IF_ERROR(loom_js_rx_decode_utf8(rx, &cp));
  loom_js_cp_range_t single = {cp, cp};
  IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_CLASS, out));
  return loom_js_normalize_ranges(rx->c, &single, 1, &(*out)->u.cls.ranges,
                                  &(*out)->u.cls.count);
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_parse_quantified(loom_js_rx_parser_t* rx, loom_js_rx_node_t** out) {
  loom_js_rx_node_t* atom = NULL;
  IREE_RETURN_IF_ERROR(loom_js_rx_parse_atom(rx, &atom));
  if (rx->p < rx->end) {
    uint16_t min = 0;
    int32_t max = -1;
    bool has_rep = false;
    const uint8_t q = *rx->p;
    if (q == '*') {
      min = 0;
      max = -1;
      has_rep = true;
      ++rx->p;
    } else if (q == '+') {
      min = 1;
      max = -1;
      has_rep = true;
      ++rx->p;
    } else if (q == '?') {
      min = 0;
      max = 1;
      has_rep = true;
      ++rx->p;
    } else if (q == '{') {
      ++rx->p;
      uint32_t lo = 0;
      bool any_d = false;
      while (rx->p < rx->end && *rx->p >= '0' && *rx->p <= '9') {
        any_d = true;
        if (lo <= LOOM_JS_MAX_REGEX_REPEAT) {
          lo = lo * 10u + (uint32_t)(*rx->p - '0');
        }
        ++rx->p;
      }
      if (!any_d || rx->p >= rx->end) {
        return loom_js_invalid("malformed {m,n} quantifier in regex");
      }
      if (*rx->p == '}') {
        ++rx->p;
        min =
            (uint16_t)(lo > LOOM_JS_MAX_REGEX_REPEAT ? LOOM_JS_MAX_REGEX_REPEAT
                                                     : lo);
        max = (int32_t)min;
        if (lo > LOOM_JS_MAX_REGEX_REPEAT) {
          return loom_js_fail_cap(rx->c, "regex quantifier exceeds cap");
        }
      } else if (*rx->p == ',') {
        ++rx->p;
        if (lo > LOOM_JS_MAX_REGEX_REPEAT) {
          return loom_js_fail_cap(rx->c, "regex quantifier exceeds cap");
        }
        min = (uint16_t)lo;
        if (rx->p < rx->end && *rx->p == '}') {
          ++rx->p;
          max = -1;
        } else {
          uint32_t hi = 0;
          bool any_hi = false;
          while (rx->p < rx->end && *rx->p >= '0' && *rx->p <= '9') {
            any_hi = true;
            if (hi <= LOOM_JS_MAX_REGEX_REPEAT) {
              hi = hi * 10u + (uint32_t)(*rx->p - '0');
            }
            ++rx->p;
          }
          if (!any_hi || rx->p >= rx->end || *rx->p != '}' || hi < lo) {
            return loom_js_invalid("malformed {m,n} bounds in regex");
          }
          ++rx->p;
          if (hi > LOOM_JS_MAX_REGEX_REPEAT) {
            return loom_js_fail_cap(rx->c, "regex quantifier exceeds cap");
          }
          max = (int32_t)hi;
        }
      } else {
        return loom_js_invalid("malformed {m,n} quantifier in regex");
      }
      has_rep = true;
    }
    if (has_rep) {
      if (atom->kind == RX_ANCHOR_START || atom->kind == RX_ANCHOR_END) {
        return loom_js_invalid("quantifier applied to regex anchor");
      }
      // Optional lazy '?' marker recognizes the exact same language.
      if (rx->p < rx->end && *rx->p == '?') {
        ++rx->p;
      }
      if (rx->p < rx->end &&
          (*rx->p == '*' || *rx->p == '+' || *rx->p == '?' || *rx->p == '{')) {
        return loom_js_invalid("stacked quantifiers in regex");
      }
      loom_js_rx_node_t* rep = NULL;
      IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_REPEAT, &rep));
      rep->u.rep.child = atom;
      rep->u.rep.min = min;
      rep->u.rep.max = max;
      *out = rep;
      return iree_ok_status();
    }
  }
  *out = atom;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_parse_concat(loom_js_rx_parser_t* rx, loom_js_rx_node_t** out) {
  loom_js_rx_node_t** items = NULL;
  uint32_t count = 0;
  uint32_t cap = 8u;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(rx->c, cap * sizeof(*items), (void**)&items));
  while (rx->p < rx->end && *rx->p != '|' && *rx->p != ')') {
    loom_js_rx_node_t* item = NULL;
    IREE_RETURN_IF_ERROR(loom_js_rx_parse_quantified(rx, &item));
    IREE_RETURN_IF_ERROR(loom_js_grow_scratch(rx->c, (void**)&items, count,
                                              &cap, sizeof(*items)));
    items[count++] = item;
  }
  if (count == 0) {
    return loom_js_rx_alloc(rx, RX_EMPTY, out);
  }
  if (count == 1) {
    *out = items[0];
    return iree_ok_status();
  }
  loom_js_rx_node_t* node = NULL;
  IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_CONCAT, &node));
  node->u.list.items = items;
  node->u.list.count = (uint16_t)count;
  *out = node;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_parse_alt(loom_js_rx_parser_t* rx, loom_js_rx_node_t** out) {
  loom_js_rx_node_t** items = NULL;
  uint32_t count = 0;
  uint32_t cap = 4u;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(rx->c, cap * sizeof(*items), (void**)&items));
  while (true) {
    loom_js_rx_node_t* branch = NULL;
    IREE_RETURN_IF_ERROR(loom_js_rx_parse_concat(rx, &branch));
    IREE_RETURN_IF_ERROR(loom_js_grow_scratch(rx->c, (void**)&items, count,
                                              &cap, sizeof(*items)));
    items[count++] = branch;
    if (rx->p >= rx->end || *rx->p != '|') {
      break;
    }
    ++rx->p;
  }
  if (count == 1) {
    *out = items[0];
    return iree_ok_status();
  }
  loom_js_rx_node_t* node = NULL;
  IREE_RETURN_IF_ERROR(loom_js_rx_alloc(rx, RX_ALT, &node));
  node->u.list.items = items;
  node->u.list.count = (uint16_t)count;
  *out = node;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT bool loom_js_rx_has_inner_anchor(
    const loom_js_rx_node_t* n) {
  switch (n->kind) {
    case RX_ANCHOR_START:
    case RX_ANCHOR_END:
      return true;
    case RX_GROUP:
      return loom_js_rx_has_inner_anchor(n->u.group.child);
    case RX_REPEAT:
      return loom_js_rx_has_inner_anchor(n->u.rep.child);
    case RX_CONCAT:
    case RX_ALT:
      for (uint16_t i = 0; i < n->u.list.count; ++i) {
        if (loom_js_rx_has_inner_anchor(n->u.list.items[i])) {
          return true;
        }
      }
      return false;
    default:
      return false;
  }
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_emit_nfa(loom_js_nfa_builder_t* b, const loom_js_rx_node_t* n,
                    uint16_t from, uint16_t to);

static LOOM_JS_COLD_OPT iree_status_t loom_js_rx_emit_top_nfa(
    loom_js_compiler_t* c, loom_js_nfa_builder_t* b, loom_js_rx_node_t* n,
    uint16_t global_start, uint16_t global_accept) {
  if (n->kind == RX_ALT) {
    for (uint16_t i = 0; i < n->u.list.count; ++i) {
      IREE_RETURN_IF_ERROR(loom_js_rx_emit_top_nfa(
          c, b, n->u.list.items[i], global_start, global_accept));
    }
    return iree_ok_status();
  }
  bool has_start = false;
  bool has_end = false;
  loom_js_rx_node_t* body = n;
  if (n->kind == RX_ANCHOR_START) {
    has_start = true;
    IREE_RETURN_IF_ERROR(
        loom_js_scratch_alloc(c, sizeof(*body), (void**)&body));
    memset(body, 0, sizeof(*body));
    body->kind = RX_EMPTY;
  } else if (n->kind == RX_ANCHOR_END) {
    has_end = true;
    IREE_RETURN_IF_ERROR(
        loom_js_scratch_alloc(c, sizeof(*body), (void**)&body));
    memset(body, 0, sizeof(*body));
    body->kind = RX_EMPTY;
  } else if (n->kind == RX_CONCAT && n->u.list.count >= 1) {
    uint16_t start_idx = 0;
    uint16_t end_idx = n->u.list.count;
    if (n->u.list.items[0]->kind == RX_ANCHOR_START) {
      has_start = true;
      ++start_idx;
    }
    if (end_idx > start_idx &&
        n->u.list.items[end_idx - 1u]->kind == RX_ANCHOR_END) {
      has_end = true;
      --end_idx;
    }
    for (uint16_t i = start_idx; i < end_idx; ++i) {
      if (loom_js_rx_has_inner_anchor(n->u.list.items[i])) {
        return loom_js_invalid(
            "pattern contains unsupported inner regex anchors");
      }
    }
    if (end_idx == start_idx) {
      IREE_RETURN_IF_ERROR(
          loom_js_scratch_alloc(c, sizeof(*body), (void**)&body));
      memset(body, 0, sizeof(*body));
      body->kind = RX_EMPTY;
    } else if (end_idx == start_idx + 1u) {
      body = n->u.list.items[start_idx];
    } else {
      IREE_RETURN_IF_ERROR(
          loom_js_scratch_alloc(c, sizeof(*body), (void**)&body));
      memset(body, 0, sizeof(*body));
      body->kind = RX_CONCAT;
      body->u.list.items = n->u.list.items + start_idx;
      body->u.list.count = (uint16_t)(end_idx - start_idx);
    }
  } else if (loom_js_rx_has_inner_anchor(n)) {
    return loom_js_invalid("pattern contains unsupported inner regex anchors");
  }

  static const loom_js_cp_range_t kAnyScalar[2] = {{0x0000u, 0xD7FFu},
                                                   {0xE000u, 0x10FFFFu}};
  uint16_t body_from = global_start;
  uint16_t body_to = global_accept;
  if (!has_start) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &body_from));
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, global_start, body_from));
    IREE_RETURN_IF_ERROR(
        loom_js_nfa_ranges(b, body_from, body_from, kAnyScalar, 2));
  }
  if (!has_end) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &body_to));
    IREE_RETURN_IF_ERROR(
        loom_js_nfa_ranges(b, body_to, body_to, kAnyScalar, 2));
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, body_to, global_accept));
  }
  return loom_js_rx_emit_nfa(b, body, body_from, body_to);
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_rx_emit_nfa(loom_js_nfa_builder_t* b, const loom_js_rx_node_t* n,
                    uint16_t from, uint16_t to) {
  switch (n->kind) {
    case RX_EMPTY:
      return loom_js_nfa_eps(b, from, to);
    case RX_GROUP:
      return loom_js_rx_emit_nfa(b, n->u.group.child, from, to);
    case RX_CLASS:
      return loom_js_nfa_ranges(b, from, to, n->u.cls.ranges, n->u.cls.count);
    case RX_CONCAT: {
      uint16_t cur = from;
      for (uint16_t i = 0; i < n->u.list.count; ++i) {
        uint16_t nxt = to;
        if (i + 1 < n->u.list.count) {
          IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &nxt));
        }
        IREE_RETURN_IF_ERROR(
            loom_js_rx_emit_nfa(b, n->u.list.items[i], cur, nxt));
        cur = nxt;
      }
      return iree_ok_status();
    }
    case RX_ALT:
      for (uint16_t i = 0; i < n->u.list.count; ++i) {
        uint16_t s = 0, e = 0;
        IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &s));
        IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &e));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, from, s));
        IREE_RETURN_IF_ERROR(loom_js_rx_emit_nfa(b, n->u.list.items[i], s, e));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, e, to));
      }
      return iree_ok_status();
    case RX_REPEAT: {
      uint16_t cur = from;
      for (uint16_t i = 0; i < n->u.rep.min; ++i) {
        uint16_t nxt = 0;
        IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &nxt));
        IREE_RETURN_IF_ERROR(loom_js_rx_emit_nfa(b, n->u.rep.child, cur, nxt));
        cur = nxt;
      }
      if (n->u.rep.max < 0) {
        uint16_t ls = 0, le = 0;
        IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &ls));
        IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &le));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, to));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, ls));
        IREE_RETURN_IF_ERROR(loom_js_rx_emit_nfa(b, n->u.rep.child, ls, le));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, le, ls));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, le, to));
        return iree_ok_status();
      }
      uint16_t opt = (uint16_t)((uint32_t)n->u.rep.max - n->u.rep.min);
      for (uint16_t i = 0; i < opt; ++i) {
        uint16_t nxt = 0;
        IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &nxt));
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, to));
        IREE_RETURN_IF_ERROR(loom_js_rx_emit_nfa(b, n->u.rep.child, cur, nxt));
        cur = nxt;
      }
      return loom_js_nfa_eps(b, cur, to);
    }
    default:
      return loom_js_invalid("unexpected anchor in regex NFA");
  }
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_pattern_dfa(
    loom_js_compiler_t* c, iree_string_view_t pattern, uint16_t* out_dfa_id) {
  *out_dfa_id = LOOM_JS_NO_DFA;
  for (uint32_t i = 0; i < c->pattern_dfa_cache_count; ++i) {
    if (iree_string_view_equal(c->pattern_dfa_cache[i].pattern, pattern)) {
      *out_dfa_id = c->pattern_dfa_cache[i].dfa_id;
      return iree_ok_status();
    }
  }
  loom_js_rx_parser_t rx = {
      .c = c,
      .p = (const uint8_t*)pattern.data,
      .end = (const uint8_t*)pattern.data + pattern.size,
  };
  loom_js_rx_node_t* root = NULL;
  IREE_RETURN_IF_ERROR(loom_js_rx_parse_alt(&rx, &root));
  if (rx.p != rx.end) {
    return loom_js_invalid("unmatched ')' in regex pattern");
  }
  if (rx.unsupported_valid) {
    return loom_js_invalid(
        "pattern uses unsupported regex lookaround or backreference feature");
  }
  loom_js_nfa_builder_t nfa = {.c = c};
  uint16_t start = 0, accept = 0;
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &start));
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &accept));
  IREE_RETURN_IF_ERROR(loom_js_rx_emit_top_nfa(c, &nfa, root, start, accept));
  IREE_RETURN_IF_ERROR(
      loom_js_dfa_from_nfa(c, &nfa, start, accept, true, out_dfa_id));

  iree_string_view_t cached_pat = iree_string_view_empty();
  if (pattern.size > 0) {
    char* copy = NULL;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, pattern.size, (void**)&copy));
    memcpy(copy, pattern.data, pattern.size);
    cached_pat = iree_make_string_view(copy, pattern.size);
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      c, (void**)&c->pattern_dfa_cache, c->pattern_dfa_cache_count,
      &c->pattern_dfa_cache_cap, sizeof(*c->pattern_dfa_cache)));
  c->pattern_dfa_cache[c->pattern_dfa_cache_count++] =
      (loom_js_dfa_cache_entry_t){.pattern = cached_pat, .dfa_id = *out_dfa_id};
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Format (RFC/OpenAPI suite) & Decimal/Int64 Range DFA Builders
//===----------------------------------------------------------------------===//

#define LOOM_JS_DATE_BODY_RX                                           \
  "(?:[0-9]{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[" \
  "469]|11)-(?:0[1-9]|[12][0-9]|30)|02-(?:0[1-9]|1[0-9]|2[0-8]))|(?:(" \
  "?:[02468][048]|[13579][26])00|[0-9]{2}(?:0[48]|[2468][048]|[13579]" \
  "[26]))-02-29)"

#define LOOM_JS_TIME_BODY_RX                                         \
  "(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\\.[0-9]{1,9})?(?:[" \
  "Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"

#define LOOM_JS_DURATION_BODY_RX                                           \
  "P(?:[0-9]+W|(?:[0-9]+Y(?:[0-9]+M)?(?:[0-9]+D)?|[0-9]+M(?:[0-9]+D)?|[0-" \
  "9]+D)(?:T(?:[0-9]+H(?:[0-9]+M)?(?:[0-9]+(?:[.,][0-9]+)?S)?|[0-9]+M(?:[" \
  "0-9]+(?:[.,][0-9]+)?S)?|[0-9]+(?:[.,][0-9]+)?S))?|T(?:[0-9]+H(?:[0-9]+" \
  "M)?(?:[0-9]+(?:[.,][0-9]+)?S)?|[0-9]+M(?:[0-9]+(?:[.,][0-9]+)?S)?|[0-"  \
  "9]+(?:[.,][0-9]+)?S))"

#define LOOM_JS_IPV4_OCTET_RX "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"

#define LOOM_JS_IPV4_BODY_RX                        \
  LOOM_JS_IPV4_OCTET_RX "\\." LOOM_JS_IPV4_OCTET_RX \
                        "\\." LOOM_JS_IPV4_OCTET_RX \
                        "\\." LOOM_JS_IPV4_OCTET_RX

#define LOOM_JS_H16_RX "[0-9A-Fa-f]{1,4}"
#define LOOM_JS_LS32_RX \
  "(?:" LOOM_JS_H16_RX ":" LOOM_JS_H16_RX "|" LOOM_JS_IPV4_BODY_RX ")"

#define LOOM_JS_IPV6_BODY_RX                                                \
  "(?:(?:" LOOM_JS_H16_RX ":){6}" LOOM_JS_LS32_RX "|::(?:" LOOM_JS_H16_RX   \
  ":){5}" LOOM_JS_LS32_RX "|(?:" LOOM_JS_H16_RX ")?::(?:" LOOM_JS_H16_RX    \
  ":){4}" LOOM_JS_LS32_RX "|(?:(?:" LOOM_JS_H16_RX ":){0,1}" LOOM_JS_H16_RX \
  ")?::(?:" LOOM_JS_H16_RX ":){3}" LOOM_JS_LS32_RX "|(?:(?:" LOOM_JS_H16_RX \
  ":){0,2}" LOOM_JS_H16_RX ")?::(?:" LOOM_JS_H16_RX ":){2}" LOOM_JS_LS32_RX \
  "|(?:(?:" LOOM_JS_H16_RX ":){0,3}" LOOM_JS_H16_RX ")?::" LOOM_JS_H16_RX   \
  ":" LOOM_JS_LS32_RX "|(?:(?:" LOOM_JS_H16_RX ":){0,4}" LOOM_JS_H16_RX     \
  ")?::" LOOM_JS_LS32_RX "|(?:(?:" LOOM_JS_H16_RX ":){0,5}" LOOM_JS_H16_RX  \
  ")?::" LOOM_JS_H16_RX "|(?:(?:" LOOM_JS_H16_RX ":){0,6}" LOOM_JS_H16_RX   \
  ")?::)"

#define LOOM_JS_HOST_LABEL_RX "[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
#define LOOM_JS_URI_BODY_RX \
  "(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?\\[\\]-]|%[0-9A-Fa-f]{2})*"

static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_format_dfa(
    loom_js_compiler_t* c, iree_string_view_t fmt, uint16_t* out_dfa_id,
    loom_js_num_fmt_t* out_num_fmt) {
  *out_dfa_id = LOOM_JS_NO_DFA;
  *out_num_fmt = LOOM_JS_NFMT_NONE;
  const char* pattern = NULL;
  char uuid_buf[96];
  if (iree_string_view_equal(fmt, IREE_SV("date"))) {
    pattern = "^" LOOM_JS_DATE_BODY_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("time"))) {
    pattern = "^" LOOM_JS_TIME_BODY_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("date-time"))) {
    pattern = "^" LOOM_JS_DATE_BODY_RX "[Tt]" LOOM_JS_TIME_BODY_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("duration"))) {
    pattern = "^" LOOM_JS_DURATION_BODY_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("uuid"))) {
    pattern =
        "^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
        "[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$";
  } else if (fmt.size == 5 &&
             iree_string_view_starts_with(fmt, IREE_SV("uuid")) &&
             fmt.data[4] >= '1' && fmt.data[4] <= '5') {
    snprintf(uuid_buf, sizeof(uuid_buf),
             "^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-%c[0-9A-Fa-f]{3}-"
             "[89ABab][0-9A-Fa-f]{3}-[0-9A-Fa-f]{12}$",
             fmt.data[4]);
    pattern = uuid_buf;
  } else if (iree_string_view_equal(fmt, IREE_SV("email"))) {
    pattern =
        "^[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\\.[A-Za-z0-9!#$%&'*+/"
        "=?^_`{|}~-]+)*@"
        "(?:" LOOM_JS_HOST_LABEL_RX "\\.)+" LOOM_JS_HOST_LABEL_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("hostname"))) {
    pattern = "^" LOOM_JS_HOST_LABEL_RX "(?:\\." LOOM_JS_HOST_LABEL_RX ")*$";
  } else if (iree_string_view_equal(fmt, IREE_SV("ipv4"))) {
    pattern = "^" LOOM_JS_IPV4_BODY_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("ipv6"))) {
    pattern = "^" LOOM_JS_IPV6_BODY_RX "$";
  } else if (iree_string_view_equal(fmt, IREE_SV("uri"))) {
    pattern = "^[A-Za-z][A-Za-z0-9+.-]*:" LOOM_JS_URI_BODY_RX
              "(?:#" LOOM_JS_URI_BODY_RX ")?$";
  } else if (iree_string_view_equal(fmt, IREE_SV("uri-reference"))) {
    pattern = "^" LOOM_JS_URI_BODY_RX "(?:#" LOOM_JS_URI_BODY_RX ")?$";
  } else if (iree_string_view_equal(fmt, IREE_SV("byte"))) {
    pattern =
        "^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$";
  } else if (iree_string_view_equal(fmt, IREE_SV("password"))) {
    return iree_ok_status();
  } else if (iree_string_view_equal(fmt, IREE_SV("int32"))) {
    *out_num_fmt = LOOM_JS_NFMT_INT32;
    return iree_ok_status();
  } else if (iree_string_view_equal(fmt, IREE_SV("int64"))) {
    *out_num_fmt = LOOM_JS_NFMT_INT64;
    return iree_ok_status();
  } else if (iree_string_view_equal(fmt, IREE_SV("float"))) {
    *out_num_fmt = LOOM_JS_NFMT_FLOAT;
    return iree_ok_status();
  } else if (iree_string_view_equal(fmt, IREE_SV("double"))) {
    *out_num_fmt = LOOM_JS_NFMT_DOUBLE;
    return iree_ok_status();
  }
  if (pattern) {
    return loom_js_compile_pattern_dfa(c, iree_make_cstring_view(pattern),
                                       out_dfa_id);
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported schema format '%.*s'", (int)fmt.size,
                          fmt.data);
}

// Emits unsigned integer magnitudes [A, B] (1 <= A <= B) into NFA from->to.
static LOOM_JS_COLD_OPT iree_status_t
loom_js_nfa_emit_uint_range(loom_js_nfa_builder_t* b, uint16_t from,
                            uint16_t to, uint64_t A, uint64_t B) {
  char sa[24], sb[24];
  int la = snprintf(sa, sizeof(sa), "%llu", (unsigned long long)A);
  int lb = snprintf(sb, sizeof(sb), "%llu", (unsigned long long)B);
  for (int L = la; L <= lb; ++L) {
    if (L > la && L < lb) {
      // Full open range [10^(L-1) .. 10^L - 1]. Build only once below!
      continue;
    }
    char lo_d[24], hi_d[24];
    if (L == la) {
      memcpy(lo_d, sa, (size_t)L);
    } else {
      lo_d[0] = '1';
      for (int i = 1; i < L; ++i) {
        lo_d[i] = '0';
      }
    }
    if (L == lb) {
      memcpy(hi_d, sb, (size_t)L);
    } else {
      for (int i = 0; i < L; ++i) {
        hi_d[i] = '9';
      }
    }
    // At most 4 DP states (tight_lo, tight_hi) per position 0..L-1.
    uint16_t st[2][2];
    memset(st, 0, sizeof(st));
    for (int pos = 0; pos < L; ++pos) {
      uint16_t next[2][2];
      memset(next, 0, sizeof(next));
      if (pos + 1 == L) {
        next[0][0] = next[0][1] = next[1][0] = next[1][1] = to;
      }
      for (int tl = 0; tl < 2; ++tl) {
        for (int th = 0; th < 2; ++th) {
          uint16_t src =
              (pos == 0) ? ((tl == 1 && th == 1) ? from : 0) : st[tl][th];
          if (!src && !(pos == 0 && tl == 1 && th == 1)) {
            continue;
          }
          int dlo = tl ? (lo_d[pos] - '0') : (pos == 0 ? 1 : 0);
          int dhi = th ? (hi_d[pos] - '0') : 9;
          for (int d = dlo; d <= dhi; ++d) {
            int ntl = tl && (d == dlo);
            int nth = th && (d == dhi);
            uint16_t dst = next[ntl][nth];
            if (!dst) {
              IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &dst));
              next[ntl][nth] = dst;
            }
            IREE_RETURN_IF_ERROR(loom_js_nfa_single(
                b, src, dst, (uint8_t)('0' + d), (uint8_t)('0' + d)));
          }
        }
      }
      memcpy(st, next, sizeof(st));
    }
  }
  if (lb - la >= 2) {
    // Emit shared chain for ALL middle lengths (la+1 .. lb-1): [1-9][0-9]*!
    int mid_min = la + 1;
    int mid_max = lb - 1;
    uint16_t cur = 0;
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &cur));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, from, cur, '1', '9'));
    for (int i = 1; i < mid_max; ++i) {
      if (i >= mid_min) {
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, to));
      }
      uint16_t nxt = 0;
      IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &nxt));
      IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, cur, nxt, '0', '9'));
      cur = nxt;
    }
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, to));
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_nfa_emit_uint_range(loom_js_nfa_builder_t* b, uint16_t from,
                            uint16_t to, uint64_t A, uint64_t B);

static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_int_range_dfa(
    loom_js_compiler_t* c, int64_t lo, int64_t hi, uint16_t* out_dfa_id) {
  loom_js_nfa_builder_t nfa = {.c = c};
  uint16_t start = 0, accept = 0;
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &start));
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &accept));

  if (lo < 0) {
    int64_t nh = hi < 0 ? hi : -1;
    uint64_t mag_a = (uint64_t)0 - (uint64_t)nh;
    uint64_t mag_b = (uint64_t)0 - (uint64_t)lo;
    uint16_t neg_s = 0;
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &neg_s));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, start, neg_s, '-', '-'));
    IREE_RETURN_IF_ERROR(
        loom_js_nfa_emit_uint_range(&nfa, neg_s, accept, mag_a, mag_b));
  }
  if (lo <= 0 && hi >= 0) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, start, accept, '0', '0'));
  }
  if (hi > 0) {
    uint64_t pa = lo > 0 ? (uint64_t)lo : 1ULL;
    IREE_RETURN_IF_ERROR(
        loom_js_nfa_emit_uint_range(&nfa, start, accept, pa, (uint64_t)hi));
  }
  return loom_js_dfa_from_nfa(c, &nfa, start, accept, false, out_dfa_id);
}

static LOOM_JS_COLD_OPT IREE_ATTRIBUTE_COLD iree_status_t
loom_js_invalid_num_bound(const char* kw, const char* detail) {
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s numeric bound %s",
                          kw, detail);
}

// Parses a finite decimal JSON number literal into normalized fixed-point
// representation (up to 20 integer and 16 fractional digits).
static LOOM_JS_COLD_OPT iree_status_t loom_js_parse_decimal(
    iree_string_view_t raw, const char* kw, loom_js_dec_t* out) {
  memset(out, 0, sizeof(*out));
  const char* p = raw.data;
  const char* end = raw.data + raw.size;
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
    ++p;
  }
  while (end > p && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' ||
                     end[-1] == '\n')) {
    --end;
  }
  if (p >= end) {
    return loom_js_invalid_num_bound(kw, "is empty");
  }
  bool neg = false;
  if (*p == '-') {
    neg = true;
    ++p;
  } else if (*p == '+') {
    ++p;
  }
  uint8_t sig[64];
  int32_t sig_len = 0;
  int32_t int_total = 0;
  bool seen_nonzero = false;
  bool any_digit = false;
  while (p < end && *p >= '0' && *p <= '9') {
    any_digit = true;
    const uint8_t d = (uint8_t)(*p++);
    if (d != '0') {
      seen_nonzero = true;
    }
    if (seen_nonzero) {
      if (sig_len < (int32_t)sizeof(sig)) {
        sig[sig_len++] = d;
      } else if (d != '0') {
        return loom_js_invalid_num_bound(kw,
                                         "exceeds 64-digit decimal precision");
      }
      ++int_total;
    }
  }
  int32_t leading_frac_zeros = 0;
  if (p < end && *p == '.') {
    ++p;
    if (p >= end || *p < '0' || *p > '9') {
      return loom_js_invalid_num_bound(kw, "has malformed fraction");
    }
    while (p < end && *p >= '0' && *p <= '9') {
      any_digit = true;
      const uint8_t d = (uint8_t)(*p++);
      if (d != '0') {
        seen_nonzero = true;
      }
      if (!seen_nonzero) {
        ++leading_frac_zeros;
      } else {
        if (sig_len < (int32_t)sizeof(sig)) {
          sig[sig_len++] = d;
        } else if (d != '0') {
          return loom_js_invalid_num_bound(
              kw, "exceeds 64-digit decimal precision");
        }
      }
    }
  }
  if (!any_digit) {
    return loom_js_invalid_num_bound(kw, "is invalid");
  }
  int64_t exp_val = 0;
  if (p < end && (*p == 'e' || *p == 'E')) {
    ++p;
    bool eneg = false;
    if (p < end && (*p == '-' || *p == '+')) {
      eneg = (*p == '-');
      ++p;
    }
    if (p >= end || *p < '0' || *p > '9') {
      return loom_js_invalid_num_bound(kw, "has malformed exponent");
    }
    while (p < end && *p >= '0' && *p <= '9') {
      if (exp_val < 1000000) {
        exp_val = exp_val * 10 + (*p - '0');
      }
      ++p;
    }
    if (eneg) {
      exp_val = -exp_val;
    }
  }
  if (p != end) {
    return loom_js_invalid_num_bound(kw, "has trailing characters");
  }
  while (sig_len > 0 && sig[sig_len - 1] == '0') {
    --sig_len;
  }
  if (sig_len == 0) {
    out->neg = false;
    out->int_len = 1;
    out->int_d[0] = '0';
    out->frac_len = 0;
    return iree_ok_status();
  }
  const int64_t base_pow = (int_total > 0) ? ((int64_t)int_total - 1)
                                           : -((int64_t)leading_frac_zeros + 1);
  const int64_t top_pow10 = base_pow + exp_val;
  const int64_t low_pow10 = top_pow10 - (sig_len - 1);
  if (top_pow10 + 1 > (int64_t)LOOM_JS_DEC_MAX_INT) {
    return loom_js_invalid_num_bound(kw, "exceeds 20-digit integer range");
  }
  if (low_pow10 < -(int64_t)LOOM_JS_DEC_MAX_FRAC) {
    return loom_js_invalid_num_bound(kw,
                                     "exceeds 16-digit fractional precision");
  }
  out->neg = neg;
  if (top_pow10 >= 0) {
    out->int_len = (uint8_t)(top_pow10 + 1);
    memset(out->int_d, '0', out->int_len);
  } else {
    out->int_len = 1;
    out->int_d[0] = '0';
  }
  if (low_pow10 < 0) {
    out->frac_len = (uint8_t)(-low_pow10);
    memset(out->frac_d, '0', out->frac_len);
  } else {
    out->frac_len = 0;
  }
  for (int32_t i = 0; i < sig_len; ++i) {
    const int64_t pow10 = top_pow10 - i;
    if (pow10 >= 0) {
      out->int_d[(size_t)(top_pow10 - pow10)] = sig[i];
    } else {
      out->frac_d[(size_t)(-pow10 - 1)] = sig[i];
    }
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT int loom_js_dec_cmp(const loom_js_dec_t* a,
                                            const loom_js_dec_t* b) {
  if (a->neg != b->neg) {
    return a->neg ? -1 : 1;
  }
  int cmp = 0;
  if (a->int_len != b->int_len) {
    cmp = (a->int_len < b->int_len) ? -1 : 1;
  } else {
    cmp = memcmp(a->int_d, b->int_d, a->int_len);
    if (cmp == 0) {
      const uint8_t mfl = a->frac_len > b->frac_len ? a->frac_len : b->frac_len;
      for (uint8_t i = 0; i < mfl; ++i) {
        const uint8_t da = i < a->frac_len ? a->frac_d[i] : '0';
        const uint8_t db = i < b->frac_len ? b->frac_d[i] : '0';
        if (da != db) {
          cmp = (da < db) ? -1 : 1;
          break;
        }
      }
    }
  }
  return a->neg ? -cmp : cmp;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_nfa_emit_dec_frac(
    loom_js_nfa_builder_t* b, uint16_t from, uint16_t to, bool tl, bool th,
    const loom_js_dec_t* a, bool a_excl, const loom_js_dec_t* b_dec,
    bool b_excl, bool allow_empty, const uint16_t* free_frac_tail,
    uint16_t free_dot) {
  const bool empty_a_ok = !tl || (a->frac_len == 0 && !a_excl);
  const bool empty_b_ok = !th || (b_dec->frac_len == 0 && !b_excl);
  if (allow_empty && empty_a_ok && empty_b_ok) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, from, to));
  }
  if (!tl && !th) {
    return loom_js_nfa_eps(b, from, free_dot);
  }
  if (th && b_dec->frac_len == 0 && b_excl) {
    return iree_ok_status();
  }
  uint16_t dot_st = 0;
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &dot_st));
  IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, from, dot_st, '.', '.'));

  uint16_t st[2][2];
  memset(st, 0xFF, sizeof(st));
  st[tl ? 1 : 0][th ? 1 : 0] = dot_st;

  for (int p = 0; p < (int)LOOM_JS_DEC_MAX_FRAC; ++p) {
    uint16_t next[2][2];
    memset(next, 0xFF, sizeof(next));
    bool any_active = false;
    for (int cl = 0; cl < 2; ++cl) {
      for (int ch = 0; ch < 2; ++ch) {
        if (!cl && !ch) {
          continue;
        }
        uint16_t src = st[cl][ch];
        if (src == LOOM_JS_NO_NODE) {
          continue;
        }
        int dlo = cl ? ((p < a->frac_len) ? (a->frac_d[p] - '0') : 0) : 0;
        int dhi =
            ch ? ((p < b_dec->frac_len) ? (b_dec->frac_d[p] - '0') : 0) : 9;
        for (int d = dlo; d <= dhi; ++d) {
          const uint8_t ch_b = (uint8_t)('0' + d);
          const int ntl = cl && (d == dlo);
          const int nth = ch && (d == dhi);
          if (!ntl && !nth) {
            IREE_RETURN_IF_ERROR(
                loom_js_nfa_single(b, src, free_frac_tail[p + 1], ch_b, ch_b));
            continue;
          }
          uint16_t dst = next[ntl][nth];
          if (dst == LOOM_JS_NO_NODE) {
            IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &dst));
            next[ntl][nth] = dst;
            const bool a_ok = !ntl || (p + 1 >= (int)a->frac_len && !a_excl);
            const bool b_ok = !nth || (p + 1 < (int)b_dec->frac_len || !b_excl);
            if (a_ok && b_ok) {
              IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, dst, to));
            }
          }
          IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, src, dst, ch_b, ch_b));
          any_active = true;
        }
      }
    }
    if (!any_active) {
      break;
    }
    memcpy(st, next, sizeof(st));
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_nfa_emit_pos_dec_range(
    loom_js_nfa_builder_t* b, uint16_t from, uint16_t to,
    const loom_js_dec_t* a, bool a_excl, bool has_b, const loom_js_dec_t* b_dec,
    bool b_excl, const uint16_t* free_frac_tail, uint16_t free_dot,
    const uint16_t* free_int_tail, uint16_t free_num_end) {
  const int la = (a->int_len == 1 && a->int_d[0] == '0') ? 0 : (int)a->int_len;
  const int lb = has_b ? ((b_dec->int_len == 1 && b_dec->int_d[0] == '0')
                              ? 0
                              : (int)b_dec->int_len)
                       : (int)LOOM_JS_DEC_MAX_INT;
  if (la > lb) {
    return iree_ok_status();
  }

  // Case 1: 0.frac values when a < 1.
  if (la == 0) {
    uint16_t z = 0;
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &z));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, from, z, '0', '0'));
    IREE_RETURN_IF_ERROR(loom_js_nfa_emit_dec_frac(
        b, z, to, true, has_b && lb == 0, a, a_excl, b_dec, b_excl, false,
        free_frac_tail, free_dot));
  }

  // Case 2: Positive integer prefix lengths matching boundary la and/or lb.
  for (int pass = 0; pass < 2; ++pass) {
    int L = 0;
    bool tl_init = false;
    bool th_init = false;
    if (pass == 0) {
      if (la == 0) {
        continue;
      }
      L = la;
      tl_init = true;
      th_init = (has_b && lb == la);
    } else {
      if (!has_b || lb == 0 || lb == la) {
        continue;
      }
      L = lb;
      tl_init = false;
      th_init = true;
    }
    uint16_t st[2][2];
    memset(st, 0xFF, sizeof(st));
    st[tl_init ? 1 : 0][th_init ? 1 : 0] = from;
    for (int pos = 0; pos < L; ++pos) {
      uint16_t next[2][2];
      memset(next, 0xFF, sizeof(next));
      for (int cl = 0; cl < 2; ++cl) {
        for (int ch = 0; ch < 2; ++ch) {
          if (!cl && !ch) {
            continue;
          }
          uint16_t src = st[cl][ch];
          if (src == LOOM_JS_NO_NODE) {
            continue;
          }
          int dlo = cl ? (a->int_d[pos] - '0') : (pos == 0 ? 1 : 0);
          int dhi = ch ? (b_dec->int_d[pos] - '0') : 9;
          for (int d = dlo; d <= dhi; ++d) {
            const uint8_t ch_b = (uint8_t)('0' + d);
            const int ntl = cl && (d == dlo);
            const int nth = ch && (d == dhi);
            if (!ntl && !nth) {
              IREE_RETURN_IF_ERROR(loom_js_nfa_single(
                  b, src, free_int_tail[L - 1 - pos], ch_b, ch_b));
              continue;
            }
            uint16_t dst = next[ntl][nth];
            if (dst == LOOM_JS_NO_NODE) {
              IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &dst));
              next[ntl][nth] = dst;
            }
            IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, src, dst, ch_b, ch_b));
          }
        }
      }
      memcpy(st, next, sizeof(st));
    }
    for (int cl = 0; cl < 2; ++cl) {
      for (int ch = 0; ch < 2; ++ch) {
        if ((cl || ch) && st[cl][ch] != LOOM_JS_NO_NODE) {
          IREE_RETURN_IF_ERROR(loom_js_nfa_emit_dec_frac(
              b, st[cl][ch], to, cl != 0, ch != 0, a, a_excl, b_dec, b_excl,
              true, free_frac_tail, free_dot));
        }
      }
    }
  }

  // Case 3: Strictly interior positive integer lengths [mid_min .. mid_max].
  const int mid_min = la + 1;
  const int mid_max = has_b ? (lb - 1) : (int)LOOM_JS_DEC_MAX_INT;
  if (mid_min <= mid_max) {
    uint16_t cur = 0;
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &cur));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, from, cur, '1', '9'));
    for (int len = 1; len < mid_max; ++len) {
      if (len >= mid_min) {
        IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, free_num_end));
      }
      uint16_t nxt = 0;
      IREE_RETURN_IF_ERROR(loom_js_nfa_node(b, &nxt));
      IREE_RETURN_IF_ERROR(loom_js_nfa_single(b, cur, nxt, '0', '9'));
      cur = nxt;
    }
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(b, cur, free_num_end));
  }
  return iree_ok_status();
}

// Compiles exact finite fixed-point decimal range DFA for type "number".
static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_num_range_dfa(
    loom_js_compiler_t* c, bool has_lo, bool lo_excl, const loom_js_dec_t* lo,
    bool has_hi, bool hi_excl, const loom_js_dec_t* hi, uint16_t* out_dfa_id) {
  const loom_js_dec_t zero = {.neg = false, .int_len = 1, .int_d = {'0'}};
  loom_js_nfa_builder_t nfa = {.c = c};
  uint16_t start = 0, accept = 0;
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &start));
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &accept));

  // Shared tails for strictly interior fractional / integer suffixes.
  uint16_t free_frac_tail[LOOM_JS_DEC_MAX_FRAC + 1u];
  free_frac_tail[LOOM_JS_DEC_MAX_FRAC] = accept;
  for (int p = (int)LOOM_JS_DEC_MAX_FRAC - 1; p >= 1; --p) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &free_frac_tail[p]));
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(&nfa, free_frac_tail[p], accept));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, free_frac_tail[p],
                                            free_frac_tail[p + 1], '0', '9'));
  }
  uint16_t free_dot = 0, dot_d0 = 0;
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &free_dot));
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &dot_d0));
  IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, free_dot, dot_d0, '.', '.'));
  IREE_RETURN_IF_ERROR(
      loom_js_nfa_single(&nfa, dot_d0, free_frac_tail[1], '0', '9'));

  uint16_t free_num_end = 0;
  IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &free_num_end));
  IREE_RETURN_IF_ERROR(loom_js_nfa_eps(&nfa, free_num_end, accept));
  IREE_RETURN_IF_ERROR(loom_js_nfa_eps(&nfa, free_num_end, free_dot));

  uint16_t free_int_tail[LOOM_JS_DEC_MAX_INT + 1u];
  free_int_tail[0] = free_num_end;
  for (uint32_t k = 1; k <= LOOM_JS_DEC_MAX_INT; ++k) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &free_int_tail[k]));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, free_int_tail[k],
                                            free_int_tail[k - 1], '0', '9'));
  }

  const int cmp_lo_z = has_lo ? loom_js_dec_cmp(lo, &zero) : -1;
  const int cmp_hi_z = has_hi ? loom_js_dec_cmp(hi, &zero) : 1;
  const bool allow_neg = !has_lo || cmp_lo_z < 0;
  const bool allow_zero =
      (!has_lo || cmp_lo_z < 0 || (!lo_excl && cmp_lo_z == 0)) &&
      (!has_hi || cmp_hi_z > 0 || (!hi_excl && cmp_hi_z == 0));
  const bool allow_pos = !has_hi || cmp_hi_z > 0;

  uint16_t neg_s = 0;
  if (allow_neg || allow_zero) {
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &neg_s));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, start, neg_s, '-', '-'));
  }
  if (allow_neg) {
    loom_js_dec_t mag_a = zero;
    bool a_excl = true;
    if (has_hi && cmp_hi_z < 0) {
      mag_a = *hi;
      mag_a.neg = false;
      a_excl = hi_excl;
    }
    loom_js_dec_t mag_b = zero;
    if (has_lo) {
      mag_b = *lo;
      mag_b.neg = false;
    }
    IREE_RETURN_IF_ERROR(loom_js_nfa_emit_pos_dec_range(
        &nfa, neg_s, accept, &mag_a, a_excl, has_lo, &mag_b, lo_excl,
        free_frac_tail, free_dot, free_int_tail, free_num_end));
  }
  if (allow_zero) {
    uint16_t z_acc = 0;
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &z_acc));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, start, z_acc, '0', '0'));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, neg_s, z_acc, '0', '0'));
    IREE_RETURN_IF_ERROR(loom_js_nfa_eps(&nfa, z_acc, accept));
    // Optional .0{1,16} for canonical decimal zero spellings.
    uint16_t zd = 0;
    IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &zd));
    IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, z_acc, zd, '.', '.'));
    uint16_t cur = zd;
    for (int p = 0; p < (int)LOOM_JS_DEC_MAX_FRAC; ++p) {
      uint16_t nxt = 0;
      IREE_RETURN_IF_ERROR(loom_js_nfa_node(&nfa, &nxt));
      IREE_RETURN_IF_ERROR(loom_js_nfa_single(&nfa, cur, nxt, '0', '0'));
      IREE_RETURN_IF_ERROR(loom_js_nfa_eps(&nfa, nxt, accept));
      cur = nxt;
    }
  }
  if (allow_pos) {
    loom_js_dec_t mag_a = zero;
    bool a_excl = true;
    if (has_lo && cmp_lo_z > 0) {
      mag_a = *lo;
      mag_a.neg = false;
      a_excl = lo_excl;
    }
    IREE_RETURN_IF_ERROR(loom_js_nfa_emit_pos_dec_range(
        &nfa, start, accept, &mag_a, a_excl, has_hi, hi, hi_excl,
        free_frac_tail, free_dot, free_int_tail, free_num_end));
  }
  return loom_js_dfa_from_nfa(c, &nfa, start, accept, false, out_dfa_id);
}

//===----------------------------------------------------------------------===//
// Enum Canonicalizer + Enum Trie DFA Builder
//===----------------------------------------------------------------------===//

static LOOM_JS_COLD_OPT int loom_js_cmp_str_ptr(const void* a, const void* b) {
  const iree_string_view_t* sa = (const iree_string_view_t*)a;
  const iree_string_view_t* sb = (const iree_string_view_t*)b;
  const iree_host_size_t min_len = sa->size < sb->size ? sa->size : sb->size;
  int r = min_len ? memcmp(sa->data, sb->data, min_len) : 0;
  if (r != 0) {
    return r;
  }
  return (sa->size < sb->size) ? -1 : (sa->size > sb->size ? 1 : 0);
}

typedef struct loom_js_enum_builder_t {
  loom_js_compiler_t* c;
  iree_string_builder_t sb;
  iree_json_value_type_t top_type;
} loom_js_enum_builder_t;

static LOOM_JS_COLD_OPT iree_status_t
loom_js_canon_value(loom_js_compiler_t* c, iree_json_value_type_t type,
                    iree_string_view_t val, iree_string_builder_t* sb);

static LOOM_JS_COLD_OPT iree_status_t
loom_js_canon_array_elem(void* user_data, iree_host_size_t index,
                         iree_json_value_type_t type, iree_string_view_t val) {
  loom_js_enum_builder_t* ctx = (loom_js_enum_builder_t*)user_data;
  if (index > 0) {
    IREE_RETURN_IF_ERROR(loom_js_append_byte(&ctx->sb, ','));
  }
  return loom_js_canon_value(ctx->c, type, val, &ctx->sb);
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_canon_obj_kv(void* user_data, iree_string_view_t key,
                     iree_json_value_type_t type, iree_string_view_t val) {
  loom_js_enum_builder_t* ctx = (loom_js_enum_builder_t*)user_data;
  if (iree_string_builder_size(&ctx->sb) > 0 &&
      ctx->sb.buffer[ctx->sb.size - 1] != '{') {
    IREE_RETURN_IF_ERROR(loom_js_append_byte(&ctx->sb, ','));
  }
  iree_string_view_t ukey = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, key, &ukey));
  IREE_RETURN_IF_ERROR(loom_js_encode_json_string(ukey, &ctx->sb));
  IREE_RETURN_IF_ERROR(loom_js_append_byte(&ctx->sb, ':'));
  return loom_js_canon_value(ctx->c, type, val, &ctx->sb);
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_canon_value(loom_js_compiler_t* c, iree_json_value_type_t type,
                    iree_string_view_t val, iree_string_builder_t* sb) {
  switch (type) {
    case IREE_JSON_VALUE_TYPE_STRING: {
      iree_string_view_t dec = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(c, val, &dec));
      return loom_js_encode_json_string(dec, sb);
    }
    case IREE_JSON_VALUE_TYPE_NUMBER:
      return iree_string_builder_append_string(sb, val);
    case IREE_JSON_VALUE_TYPE_TRUE:
      return iree_string_builder_append_cstring(sb, "true");
    case IREE_JSON_VALUE_TYPE_FALSE:
      return iree_string_builder_append_cstring(sb, "false");
    case IREE_JSON_VALUE_TYPE_NULL:
      return iree_string_builder_append_cstring(sb, "null");
    case IREE_JSON_VALUE_TYPE_ARRAY: {
      loom_js_enum_builder_t sub = {.c = c};
      iree_string_builder_initialize(c->host_allocator, &sub.sb);
      iree_status_t st = loom_js_append_byte(&sub.sb, '[');
      if (iree_status_is_ok(st)) {
        st = iree_json_enumerate_array_typed(val, loom_js_canon_array_elem,
                                             &sub);
      }
      if (iree_status_is_ok(st)) {
        st = loom_js_append_byte(&sub.sb, ']');
      }
      if (iree_status_is_ok(st)) {
        st = iree_string_builder_append_string(
            sb, iree_string_builder_view(&sub.sb));
      }
      iree_string_builder_deinitialize(&sub.sb);
      return st;
    }
    case IREE_JSON_VALUE_TYPE_OBJECT: {
      loom_js_enum_builder_t sub = {.c = c};
      iree_string_builder_initialize(c->host_allocator, &sub.sb);
      iree_status_t st = loom_js_append_byte(&sub.sb, '{');
      if (iree_status_is_ok(st)) {
        st = iree_json_enumerate_object_typed(val, loom_js_canon_obj_kv, &sub);
      }
      if (iree_status_is_ok(st)) {
        st = loom_js_append_byte(&sub.sb, '}');
      }
      if (iree_status_is_ok(st)) {
        st = iree_string_builder_append_string(
            sb, iree_string_builder_view(&sub.sb));
      }
      iree_string_builder_deinitialize(&sub.sb);
      return st;
    }
  }
  return loom_js_invalid("invalid JSON literal");
}

static LOOM_JS_COLD_OPT uint8_t loom_js_type_mask_for_json(
    iree_json_value_type_t type, iree_string_view_t raw_val) {
  switch (type) {
    case IREE_JSON_VALUE_TYPE_OBJECT:
      return LOOM_JS_TYPE_OBJ;
    case IREE_JSON_VALUE_TYPE_ARRAY:
      return LOOM_JS_TYPE_ARR;
    case IREE_JSON_VALUE_TYPE_STRING:
      return LOOM_JS_TYPE_STR;
    case IREE_JSON_VALUE_TYPE_TRUE:
    case IREE_JSON_VALUE_TYPE_FALSE:
      return LOOM_JS_TYPE_BOOL;
    case IREE_JSON_VALUE_TYPE_NULL:
      return LOOM_JS_TYPE_NULL;
    case IREE_JSON_VALUE_TYPE_NUMBER: {
      int64_t tmp = 0;
      iree_status_t int_st = iree_json_parse_int64(raw_val, &tmp);
      if (iree_status_is_ok(int_st)) {
        return LOOM_JS_TYPE_NUM | LOOM_JS_TYPE_INT;
      }
      iree_status_ignore(int_st);
      return LOOM_JS_TYPE_NUM;
    }
  }
  return 0;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_enum_dfa(
    loom_js_compiler_t* c, const iree_string_view_t* literals,
    uint16_t literal_count, uint16_t* out_dfa_id) {
  if (!literal_count) {
    return loom_js_invalid("enum literal set is empty");
  }
  iree_string_view_t* sorted = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, literal_count * sizeof(*sorted),
                                             (void**)&sorted));
  memcpy(sorted, literals, literal_count * sizeof(*sorted));
  qsort(sorted, literal_count, sizeof(*sorted), loom_js_cmp_str_ptr);
  uint16_t uniq = 0;
  for (uint16_t i = 0; i < literal_count; ++i) {
    if (uniq == 0 || !iree_string_view_equal(sorted[i], sorted[uniq - 1])) {
      sorted[uniq++] = sorted[i];
    }
  }

  // Build trie directly in scratch then materialize into runtime arena.
  typedef struct te_t {
    uint8_t b;
    uint16_t target;
    int32_t next;
  } te_t;
  typedef struct tn_t {
    int32_t first_edge;
    bool accept;
  } tn_t;

  tn_t* tnodes = NULL;
  uint32_t tnode_cap = 64u, tnode_cnt = 1u;
  te_t* tedges = NULL;
  uint32_t tedge_cap = 128u, tedge_cnt = 0;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, tnode_cap * sizeof(*tnodes), (void**)&tnodes));
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, tedge_cap * sizeof(*tedges), (void**)&tedges));
  tnodes[0] = (tn_t){.first_edge = -1, .accept = false};
  IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));

  for (uint16_t i = 0; i < uniq; ++i) {
    uint16_t cur = 0;
    for (iree_host_size_t j = 0; j < sorted[i].size; ++j) {
      const uint8_t b = (uint8_t)sorted[i].data[j];
      int32_t found = -1;
      for (int32_t e = tnodes[cur].first_edge; e >= 0; e = tedges[e].next) {
        if (tedges[e].b == b) {
          found = tedges[e].target;
          break;
        }
      }
      if (found < 0) {
        IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));
        IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&tnodes, tnode_cnt,
                                                  &tnode_cap, sizeof(*tnodes)));
        const uint16_t nn = (uint16_t)tnode_cnt++;
        tnodes[nn] = (tn_t){.first_edge = -1, .accept = false};
        IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&tedges, tedge_cnt,
                                                  &tedge_cap, sizeof(*tedges)));
        const int32_t ne = (int32_t)tedge_cnt++;
        tedges[ne] =
            (te_t){.b = b, .target = nn, .next = tnodes[cur].first_edge};
        tnodes[cur].first_edge = ne;
        cur = nn;
      } else {
        cur = (uint16_t)found;
      }
    }
    tnodes[cur].accept = true;
  }

  loom_js_dfa_state_t* out_states = NULL;
  loom_js_dfa_edge_t* out_edges = NULL;
  IREE_RETURN_IF_ERROR(loom_js_runtime_alloc(c, tnode_cnt * sizeof(*out_states),
                                             (void**)&out_states));
  IREE_RETURN_IF_ERROR(loom_js_runtime_alloc(
      c, (tedge_cnt ? tedge_cnt : 1u) * sizeof(*out_edges),
      (void**)&out_edges));
  uint32_t ew = 0;
  for (uint32_t s = 0; s < tnode_cnt; ++s) {
    const uint32_t begin = ew;
    for (int32_t e = tnodes[s].first_edge; e >= 0; e = tedges[e].next) {
      out_edges[ew++] = (loom_js_dfa_edge_t){
          .lo = tedges[e].b, .hi = tedges[e].b, .target = tedges[e].target};
    }
    // Sort edges by byte via simple insertion sort.
    for (uint32_t a = begin + 1; a < ew; ++a) {
      loom_js_dfa_edge_t key = out_edges[a];
      uint32_t b = a;
      while (b > begin && out_edges[b - 1].lo > key.lo) {
        out_edges[b] = out_edges[b - 1];
        --b;
      }
      out_edges[b] = key;
    }
    out_states[s] = (loom_js_dfa_state_t){
        .edge_offset = begin,
        .edge_count = (uint16_t)(ew - begin),
        .accepting = tnodes[s].accept ? 1u : 0u,
    };
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&c->dfas, c->dfa_count,
                                            &c->dfa_cap, sizeof(*c->dfas)));
  const uint16_t did = c->dfa_count++;
  c->dfas[did] = (loom_js_dfa_t){
      .state_count = (uint16_t)tnode_cnt,
      .start_state = 0,
      .is_codepoint = false,
      .states = out_states,
      .edges = out_edges,
  };
  *out_dfa_id = did;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// JSON Pointer & AST Parser
//===----------------------------------------------------------------------===//

static LOOM_JS_COLD_OPT iree_status_t
loom_js_resolve_pointer(loom_js_compiler_t* c, iree_string_view_t pointer,
                        iree_string_view_t* out_slice) {
  if (!iree_string_view_starts_with_char(pointer, '#')) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "external $ref URI is not supported: '%.*s'",
                            (int)pointer.size, pointer.data);
  }
  if (pointer.size == 1) {
    *out_slice = c->root_json;
    return iree_ok_status();
  }
  if (pointer.data[1] != '/') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid JSON Pointer in $ref: '%.*s'",
                            (int)pointer.size, pointer.data);
  }
  iree_string_view_t cur = c->root_json;
  iree_string_view_t rem = iree_string_view_remove_prefix(pointer, 2);
  while (true) {
    iree_host_size_t slash = iree_string_view_find_char(rem, '/', 0);
    iree_string_view_t raw_seg = (slash == IREE_STRING_VIEW_NPOS)
                                     ? rem
                                     : iree_string_view_substr(rem, 0, slash);
    char* seg_buf = NULL;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, raw_seg.size ? raw_seg.size : 1u, (void**)&seg_buf));
    iree_host_size_t seg_len = 0;
    for (iree_host_size_t i = 0; i < raw_seg.size; ++i) {
      if (raw_seg.data[i] == '~' && i + 1 < raw_seg.size) {
        if (raw_seg.data[i + 1] == '1') {
          seg_buf[seg_len++] = '/';
          ++i;
          continue;
        }
        if (raw_seg.data[i + 1] == '0') {
          seg_buf[seg_len++] = '~';
          ++i;
          continue;
        }
      }
      seg_buf[seg_len++] = raw_seg.data[i];
    }
    iree_string_view_t target_seg = iree_make_string_view(seg_buf, seg_len);

    IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cur));
    IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
    if (iree_string_view_starts_with_char(cur, '{')) {
      iree_string_view_t cursor = iree_string_view_remove_prefix(cur, 1);
      bool matched = false;
      iree_string_view_t next_val = iree_string_view_empty();
      while (true) {
        IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
        if (iree_string_view_starts_with_char(cursor, '}')) {
          break;
        }
        IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
        iree_string_view_t raw_key = iree_string_view_empty();
        IREE_RETURN_IF_ERROR(iree_json_consume_string(&cursor, &raw_key));
        IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
        if (!iree_string_view_consume_prefix(&cursor, IREE_SV(":"))) {
          return loom_js_invalid("invalid schema JSON during $ref resolution");
        }
        IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
        iree_string_view_t raw_val = iree_string_view_empty();
        IREE_RETURN_IF_ERROR(iree_json_consume_value(&cursor, &raw_val));
        bool key_matches = false;
        if (!raw_key.size || memchr(raw_key.data, '\\', raw_key.size) == NULL) {
          key_matches = iree_string_view_equal(raw_key, target_seg);
        } else if (raw_key.size >= target_seg.size) {
          iree_string_view_t ukey = iree_string_view_empty();
          IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(c, raw_key, &ukey));
          key_matches = iree_string_view_equal(ukey, target_seg);
        }
        if (key_matches) {
          matched = true;
          next_val = raw_val;
          break;
        }
        IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
        if (iree_string_view_consume_prefix(&cursor, IREE_SV(","))) {
          continue;
        }
        if (iree_string_view_starts_with_char(cursor, '}')) {
          break;
        }
        return loom_js_invalid("malformed schema object during $ref lookup");
      }
      if (!matched) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unresolvable $ref pointer '%.*s'",
                                (int)pointer.size, pointer.data);
      }
      cur = next_val;
    } else if (iree_string_view_starts_with_char(cur, '[')) {
      uint64_t idx = 0;
      iree_status_t idx_st =
          target_seg.size ? iree_json_parse_uint64(target_seg, &idx)
                          : iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
      if (!iree_status_is_ok(idx_st)) {
        iree_status_ignore(idx_st);
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid array index in $ref pointer '%.*s'",
                                (int)pointer.size, pointer.data);
      }
      iree_string_view_t elem = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(
          iree_json_array_get(cur, (iree_host_size_t)idx, &elem));
      cur = elem;
    } else {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unresolvable $ref segment into scalar '%.*s'",
                              (int)pointer.size, pointer.data);
    }

    if (slash == IREE_STRING_VIEW_NPOS) {
      break;
    }
    rem = iree_string_view_remove_prefix(rem, slash + 1);
  }
  *out_slice = cur;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_parse_ast(loom_js_compiler_t* c, iree_string_view_t raw_slice,
                  loom_js_ast_t** out_ast);

typedef struct loom_js_parse_ctx_t {
  loom_js_compiler_t* c;
  loom_js_ast_t* ast;
  uint32_t prop_cap;
  uint32_t req_cap;
  uint32_t allof_cap;
  uint32_t anyof_cap;
  uint32_t oneof_cap;
  uint32_t prefix_cap;
  iree_string_view_t const_raw;
  iree_json_value_type_t const_type;
  bool has_const;
  bool excl_min_bool_seen;
  bool excl_min_bool_val;
  bool excl_max_bool_seen;
  bool excl_max_bool_val;
} loom_js_parse_ctx_t;

static LOOM_JS_COLD_OPT iree_status_t
loom_js_visit_type_array(void* user_data, iree_host_size_t index,
                         iree_json_value_type_t type, iree_string_view_t val) {
  (void)index;
  loom_js_parse_ctx_t* ctx = (loom_js_parse_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return loom_js_invalid("schema type array elements must be strings");
  }
  iree_string_view_t s = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, val, &s));
  static const struct {
    const char* name;
    uint8_t mask;
  } kTypes[] = {
      {"object", LOOM_JS_TYPE_OBJ},  {"array", LOOM_JS_TYPE_ARR},
      {"string", LOOM_JS_TYPE_STR},  {"number", LOOM_JS_TYPE_NUM},
      {"integer", LOOM_JS_TYPE_INT}, {"boolean", LOOM_JS_TYPE_BOOL},
      {"null", LOOM_JS_TYPE_NULL},
  };
  for (size_t i = 0; i < IREE_ARRAYSIZE(kTypes); ++i) {
    if (iree_string_view_equal(s, iree_make_cstring_view(kTypes[i].name))) {
      ctx->ast->type_mask |= kTypes[i].mask;
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown JSON Schema type '%.*s'", (int)s.size,
                          s.data);
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_visit_required(void* user_data, iree_host_size_t index,
                       iree_json_value_type_t type, iree_string_view_t val) {
  (void)index;
  loom_js_parse_ctx_t* ctx = (loom_js_parse_ctx_t*)user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return loom_js_invalid("required entries must be strings");
  }
  iree_string_view_t s = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, val, &s));
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      ctx->c, (void**)&ctx->ast->required_keys, ctx->ast->required_count,
      &ctx->req_cap, sizeof(*ctx->ast->required_keys)));
  ctx->ast->required_keys[ctx->ast->required_count++] = s;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_visit_prop(void* user_data, iree_string_view_t key,
                   iree_json_value_type_t type, iree_string_view_t val) {
  loom_js_parse_ctx_t* ctx = (loom_js_parse_ctx_t*)user_data;
  if (ctx->ast->prop_count >= LOOM_JS_CAP_OBJECT_PROPS) {
    return loom_js_fail_cap(ctx->c,
                            "json_schema object exceeds 128 properties cap");
  }
  iree_string_view_t schema_slice = val;
  if (type == IREE_JSON_VALUE_TYPE_TRUE) {
    schema_slice = IREE_SV("true");
  } else if (type == IREE_JSON_VALUE_TYPE_FALSE) {
    schema_slice = IREE_SV("false");
  } else if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return loom_js_invalid("property schema must be an object or boolean");
  }
  iree_string_view_t ukey = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, key, &ukey));
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      ctx->c, (void**)&ctx->ast->props, ctx->ast->prop_count, &ctx->prop_cap,
      sizeof(*ctx->ast->props)));
  ctx->ast->props[ctx->ast->prop_count++] =
      (loom_js_ast_prop_t){.unescaped_key = ukey, .raw_value = schema_slice};
  return iree_ok_status();
}

typedef struct loom_js_raw_array_ctx_t {
  loom_js_compiler_t* c;
  iree_string_view_t** list;
  uint16_t* count;
  uint32_t* cap;
} loom_js_raw_array_ctx_t;

static LOOM_JS_COLD_OPT iree_status_t loom_js_visit_schema_array(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t val) {
  (void)index;
  loom_js_raw_array_ctx_t* ctx = (loom_js_raw_array_ctx_t*)user_data;
  iree_string_view_t slice = val;
  if (type == IREE_JSON_VALUE_TYPE_TRUE) {
    slice = IREE_SV("true");
  } else if (type == IREE_JSON_VALUE_TYPE_FALSE) {
    slice = IREE_SV("false");
  } else if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return loom_js_invalid("subschema array elements must be objects or bools");
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      ctx->c, (void**)ctx->list, *ctx->count, ctx->cap, sizeof(slice)));
  (*ctx->list)[(*ctx->count)++] = slice;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_visit_enum_elem(void* user_data, iree_host_size_t index,
                        iree_json_value_type_t type, iree_string_view_t val) {
  (void)index;
  loom_js_parse_ctx_t* ctx = (loom_js_parse_ctx_t*)user_data;
  if (ctx->ast->enum_count >= LOOM_JS_CAP_ENUM_LITERALS) {
    return loom_js_fail_cap(ctx->c,
                            "json_schema exceeds 512 enum literals cap");
  }
  iree_string_builder_t sb;
  iree_string_builder_initialize(ctx->c->host_allocator, &sb);
  iree_status_t st = loom_js_canon_value(ctx->c, type, val, &sb);
  iree_string_view_t canon = iree_string_view_empty();
  if (iree_status_is_ok(st)) {
    const iree_string_view_t v = iree_string_builder_view(&sb);
    char* copy = NULL;
    st = loom_js_scratch_alloc(ctx->c, v.size ? v.size : 1u, (void**)&copy);
    if (iree_status_is_ok(st)) {
      if (v.size) {
        memcpy(copy, v.data, v.size);
      }
      canon = iree_make_string_view(copy, v.size);
    }
  }
  iree_string_builder_deinitialize(&sb);
  IREE_RETURN_IF_ERROR(st);

  if (!ctx->ast->enum_canon) {
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        ctx->c, LOOM_JS_CAP_ENUM_LITERALS * sizeof(iree_string_view_t),
        (void**)&ctx->ast->enum_canon));
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        ctx->c, LOOM_JS_CAP_ENUM_LITERALS * sizeof(uint8_t),
        (void**)&ctx->ast->enum_type_masks));
  }
  const uint16_t idx = ctx->ast->enum_count++;
  ctx->ast->enum_canon[idx] = canon;
  ctx->ast->enum_type_masks[idx] = loom_js_type_mask_for_json(type, val);
  return iree_ok_status();
}

typedef enum loom_js_kw_tag_e {
  KW_META = 0,
  KW_DEFERRED,
  KW_REF,
  KW_TYPE,
  KW_PROPERTIES,
  KW_REQUIRED,
  KW_ADDITIONAL_PROPERTIES,
  KW_ENUM,
  KW_CONST,
  KW_ITEMS,
  KW_PREFIX_ITEMS,
  KW_ADDITIONAL_ITEMS,
  KW_MIN_ITEMS,
  KW_MAX_ITEMS,
  KW_MIN_LENGTH,
  KW_MAX_LENGTH,
  KW_PATTERN,
  KW_FORMAT,
  KW_ALL_OF,
  KW_ANY_OF,
  KW_ONE_OF,
  KW_MIN,
  KW_MAX,
  KW_EXCL_MIN,
  KW_EXCL_MAX,
  KW_MULTIPLE_OF,
  KW_UNKNOWN,
} loom_js_kw_tag_t;

static LOOM_JS_COLD_OPT loom_js_kw_tag_t
loom_js_lookup_kw(iree_string_view_t key) {
  if (iree_string_view_starts_with(key, IREE_SV("x-"))) {
    return KW_META;
  }
  static const struct {
    const char* name;
    uint8_t tag;
  } kKeywords[] = {
      {"title", KW_META},
      {"description", KW_META},
      {"default", KW_META},
      {"examples", KW_META},
      {"$comment", KW_META},
      {"$schema", KW_META},
      {"$id", KW_META},
      {"$anchor", KW_META},
      {"$vocabulary", KW_META},
      {"contentMediaType", KW_META},
      {"contentEncoding", KW_META},
      {"readOnly", KW_META},
      {"writeOnly", KW_META},
      {"deprecated", KW_META},
      {"discriminator", KW_META},
      {"$defs", KW_META},
      {"definitions", KW_META},
      {"not", KW_DEFERRED},
      {"uniqueItems", KW_DEFERRED},
      {"patternProperties", KW_DEFERRED},
      {"dependentRequired", KW_DEFERRED},
      {"dependentSchemas", KW_DEFERRED},
      {"dependencies", KW_DEFERRED},
      {"minProperties", KW_DEFERRED},
      {"maxProperties", KW_DEFERRED},
      {"propertyNames", KW_DEFERRED},
      {"contains", KW_DEFERRED},
      {"minContains", KW_DEFERRED},
      {"maxContains", KW_DEFERRED},
      {"if", KW_DEFERRED},
      {"then", KW_DEFERRED},
      {"else", KW_DEFERRED},
      {"unevaluatedProperties", KW_DEFERRED},
      {"unevaluatedItems", KW_DEFERRED},
      {"$ref", KW_REF},
      {"type", KW_TYPE},
      {"properties", KW_PROPERTIES},
      {"required", KW_REQUIRED},
      {"additionalProperties", KW_ADDITIONAL_PROPERTIES},
      {"enum", KW_ENUM},
      {"const", KW_CONST},
      {"items", KW_ITEMS},
      {"prefixItems", KW_PREFIX_ITEMS},
      {"additionalItems", KW_ADDITIONAL_ITEMS},
      {"minItems", KW_MIN_ITEMS},
      {"maxItems", KW_MAX_ITEMS},
      {"minLength", KW_MIN_LENGTH},
      {"maxLength", KW_MAX_LENGTH},
      {"pattern", KW_PATTERN},
      {"format", KW_FORMAT},
      {"allOf", KW_ALL_OF},
      {"anyOf", KW_ANY_OF},
      {"oneOf", KW_ONE_OF},
      {"minimum", KW_MIN},
      {"maximum", KW_MAX},
      {"exclusiveMinimum", KW_EXCL_MIN},
      {"exclusiveMaximum", KW_EXCL_MAX},
      {"multipleOf", KW_MULTIPLE_OF},
  };
  for (size_t i = 0; i < IREE_ARRAYSIZE(kKeywords); ++i) {
    if (iree_string_view_equal(key,
                               iree_make_cstring_view(kKeywords[i].name))) {
      return (loom_js_kw_tag_t)kKeywords[i].tag;
    }
  }
  return KW_UNKNOWN;
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_parse_nonneg_uint32(iree_json_value_type_t type, iree_string_view_t val,
                            const char* field, uint32_t* out) {
  if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s must be a non-negative integer", field);
  }
  uint64_t u = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(val, &u));
  *out = (u > UINT32_MAX - 1u) ? (UINT32_MAX - 1u) : (uint32_t)u;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_visit_schema_field(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t val) {
  loom_js_parse_ctx_t* ctx = (loom_js_parse_ctx_t*)user_data;
  loom_js_ast_t* a = ctx->ast;
  iree_string_view_t ukey = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, key, &ukey));
  const loom_js_kw_tag_t tag = loom_js_lookup_kw(ukey);
  switch (tag) {
    case KW_META:
      return iree_ok_status();
    case KW_REF:
      if (type != IREE_JSON_VALUE_TYPE_STRING) {
        return loom_js_invalid("$ref must be a string");
      }
      a->has_ref = true;
      return loom_js_unescape_to_scratch(ctx->c, val, &a->ref_str);
    case KW_TYPE:
      a->has_type = true;
      if (type == IREE_JSON_VALUE_TYPE_STRING) {
        IREE_RETURN_IF_ERROR(loom_js_visit_type_array(ctx, 0, type, val));
      } else if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
        IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
            val, loom_js_visit_type_array, ctx));
      } else {
        return loom_js_invalid("schema type must be a string or string array");
      }
      if (!a->type_mask) {
        return loom_js_invalid("schema type array must not be empty");
      }
      return iree_ok_status();
    case KW_PROPERTIES:
      if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
        return loom_js_invalid("properties must be an object");
      }
      a->has_properties = true;
      return iree_json_enumerate_object_typed(val, loom_js_visit_prop, ctx);
    case KW_REQUIRED:
      if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
        return loom_js_invalid("required must be an array");
      }
      return iree_json_enumerate_array_typed(val, loom_js_visit_required, ctx);
    case KW_ADDITIONAL_PROPERTIES:
      if (type == IREE_JSON_VALUE_TYPE_FALSE) {
        a->add_mode = LOOM_JS_ADD_FALSE;
      } else if (type == IREE_JSON_VALUE_TYPE_TRUE) {
        a->add_mode = LOOM_JS_ADD_TRUE;
        a->add_raw = IREE_SV("true");
      } else if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
        a->add_mode = LOOM_JS_ADD_SCHEMA;
        a->add_raw = val;
      } else {
        return loom_js_invalid("additionalProperties must be bool or object");
      }
      return iree_ok_status();
    case KW_ENUM:
      if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
        return loom_js_invalid("enum must be an array");
      }
      a->has_enum = true;
      IREE_RETURN_IF_ERROR(
          iree_json_enumerate_array_typed(val, loom_js_visit_enum_elem, ctx));
      if (!a->enum_count) {
        return loom_js_invalid("enum must contain at least one value");
      }
      return iree_ok_status();
    case KW_CONST:
      ctx->has_const = true;
      ctx->const_raw = val;
      ctx->const_type = type;
      return iree_ok_status();
    case KW_ITEMS:
      a->has_items = true;
      if (type == IREE_JSON_VALUE_TYPE_TRUE ||
          type == IREE_JSON_VALUE_TYPE_FALSE) {
        a->items_is_bool = true;
        a->items_bool = (type == IREE_JSON_VALUE_TYPE_TRUE);
        a->items_raw = a->items_bool ? IREE_SV("true") : IREE_SV("false");
        return iree_ok_status();
      }
      if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
        a->items_is_bool = false;
        a->items_raw = val;
        return iree_ok_status();
      }
      if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
        a->has_prefix_items = true;
        loom_js_raw_array_ctx_t rc = {ctx->c, &a->prefix_raw, &a->prefix_count,
                                      &ctx->prefix_cap};
        return iree_json_enumerate_array_typed(val, loom_js_visit_schema_array,
                                               &rc);
      }
      return loom_js_invalid("items must be schema object or boolean");
    case KW_PREFIX_ITEMS: {
      if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
        return loom_js_invalid("prefixItems must be an array");
      }
      a->has_prefix_items = true;
      loom_js_raw_array_ctx_t rc = {ctx->c, &a->prefix_raw, &a->prefix_count,
                                    &ctx->prefix_cap};
      return iree_json_enumerate_array_typed(val, loom_js_visit_schema_array,
                                             &rc);
    }
    case KW_ADDITIONAL_ITEMS:
      if (type == IREE_JSON_VALUE_TYPE_TRUE ||
          type == IREE_JSON_VALUE_TYPE_FALSE) {
        a->has_items = true;
        a->items_is_bool = true;
        a->items_bool = (type == IREE_JSON_VALUE_TYPE_TRUE);
        a->items_raw = a->items_bool ? IREE_SV("true") : IREE_SV("false");
        return iree_ok_status();
      }
      if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
        a->has_items = true;
        a->items_is_bool = false;
        a->items_raw = val;
        return iree_ok_status();
      }
      return loom_js_invalid("additionalItems must be bool or object");
    case KW_MIN_ITEMS:
      a->has_min_items = true;
      IREE_RETURN_IF_ERROR(
          loom_js_parse_nonneg_uint32(type, val, "minItems", &a->min_items));
      if (a->min_items > UINT16_MAX) {
        return loom_js_invalid(
            "minItems exceeds maximum supported bound (65535)");
      }
      return iree_ok_status();
    case KW_MAX_ITEMS:
      a->has_max_items = true;
      IREE_RETURN_IF_ERROR(
          loom_js_parse_nonneg_uint32(type, val, "maxItems", &a->max_items));
      if (a->max_items > UINT16_MAX) {
        return loom_js_invalid(
            "maxItems exceeds maximum supported bound (65535)");
      }
      return iree_ok_status();
    case KW_MIN_LENGTH:
      a->has_min_length = true;
      return loom_js_parse_nonneg_uint32(type, val, "minLength",
                                         &a->min_length);
    case KW_MAX_LENGTH:
      a->has_max_length = true;
      return loom_js_parse_nonneg_uint32(type, val, "maxLength",
                                         &a->max_length);
    case KW_PATTERN: {
      if (type != IREE_JSON_VALUE_TYPE_STRING) {
        return loom_js_invalid("pattern must be a string");
      }
      a->has_pattern = true;
      iree_string_view_t pat = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, val, &pat));
      a->pattern_dfa_id = LOOM_JS_NO_DFA;
      return loom_js_compile_pattern_dfa(ctx->c, pat, &a->pattern_dfa_id);
    }
    case KW_FORMAT: {
      if (type != IREE_JSON_VALUE_TYPE_STRING) {
        return loom_js_invalid("format must be a string");
      }
      iree_string_view_t fmt = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(loom_js_unescape_to_scratch(ctx->c, val, &fmt));
      uint16_t dfa_id = LOOM_JS_NO_DFA;
      loom_js_num_fmt_t nfmt = LOOM_JS_NFMT_NONE;
      IREE_RETURN_IF_ERROR(
          loom_js_compile_format_dfa(ctx->c, fmt, &dfa_id, &nfmt));
      a->has_format = true;
      a->format_dfa_id = dfa_id;
      if (nfmt != LOOM_JS_NFMT_NONE) {
        a->num_fmt = nfmt;
      }
      return iree_ok_status();
    }
    case KW_ALL_OF:
    case KW_ANY_OF:
    case KW_ONE_OF: {
      if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
        return loom_js_invalid("combinator schema keyword must be an array");
      }
      iree_string_view_t** list = &a->all_of_raw;
      uint16_t* cnt = &a->all_of_count;
      uint32_t* cap = &ctx->allof_cap;
      if (tag == KW_ANY_OF) {
        list = &a->any_of_raw;
        cnt = &a->any_of_count;
        cap = &ctx->anyof_cap;
      } else if (tag == KW_ONE_OF) {
        list = &a->one_of_raw;
        cnt = &a->one_of_count;
        cap = &ctx->oneof_cap;
      }
      loom_js_raw_array_ctx_t rc = {ctx->c, list, cnt, cap};
      IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
          val, loom_js_visit_schema_array, &rc));
      if (!*cnt) {
        return loom_js_invalid("combinator array must not be empty");
      }
      return iree_ok_status();
    }
    case KW_MIN:
    case KW_MAX:
    case KW_EXCL_MIN:
    case KW_EXCL_MAX: {
      if ((tag == KW_EXCL_MIN || tag == KW_EXCL_MAX) &&
          (type == IREE_JSON_VALUE_TYPE_TRUE ||
           type == IREE_JSON_VALUE_TYPE_FALSE)) {
        const bool bval = (type == IREE_JSON_VALUE_TYPE_TRUE);
        if (tag == KW_EXCL_MIN) {
          ctx->excl_min_bool_seen = true;
          ctx->excl_min_bool_val = bval;
        } else {
          ctx->excl_max_bool_seen = true;
          ctx->excl_max_bool_val = bval;
        }
        return iree_ok_status();
      }
      if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
        return loom_js_invalid("numeric bound must be a number");
      }
      if (tag == KW_MIN) {
        a->has_min_num = true;
        a->min_num_raw = val;
      } else if (tag == KW_MAX) {
        a->has_max_num = true;
        a->max_num_raw = val;
      } else if (tag == KW_EXCL_MIN) {
        a->has_excl_min_num = true;
        a->excl_min_num_raw = val;
      } else {
        a->has_excl_max_num = true;
        a->excl_max_num_raw = val;
      }
      return iree_ok_status();
    }
    case KW_MULTIPLE_OF:
      return loom_js_invalid("unsupported schema keyword 'multipleOf'");
    case KW_DEFERRED:
    case KW_UNKNOWN:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported schema keyword '%.*s'",
                              (int)ukey.size, ukey.data);
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_parse_ast(loom_js_compiler_t* c, iree_string_view_t raw_slice,
                  loom_js_ast_t** out_ast) {
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  for (uint32_t i = 0; i < c->ast_cache_count; ++i) {
    if (c->ast_cache[i].raw_ptr == raw_slice.data &&
        c->ast_cache[i].raw_size == raw_slice.size) {
      *out_ast = c->ast_cache[i].ast;
      return iree_ok_status();
    }
  }
  if (c->ast_count >= LOOM_JS_CAP_AST_NODES) {
    return loom_js_fail_cap(c, "json_schema exceeds 2048 AST nodes cap");
  }
  ++c->ast_count;
  loom_js_ast_t* a = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, sizeof(*a), (void**)&a));
  memset(a, 0, sizeof(*a));
  a->raw_slice = raw_slice;
  a->pattern_dfa_id = LOOM_JS_NO_DFA;
  a->format_dfa_id = LOOM_JS_NO_DFA;
  a->max_length = UINT32_MAX;
  a->max_items = UINT32_MAX;

  IREE_RETURN_IF_ERROR(
      loom_js_grow_scratch(c, (void**)&c->ast_cache, c->ast_cache_count,
                           &c->ast_cache_cap, sizeof(*c->ast_cache)));
  c->ast_cache[c->ast_cache_count++] = (loom_js_ast_cache_entry_t){
      .raw_ptr = raw_slice.data, .raw_size = raw_slice.size, .ast = a};

  iree_string_view_t trimmed = raw_slice;
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&trimmed));
  if (iree_string_view_equal(trimmed, IREE_SV("true"))) {
    a->is_bool = true;
    a->bool_val = true;
    *out_ast = a;
    return iree_ok_status();
  }
  if (iree_string_view_equal(trimmed, IREE_SV("false"))) {
    a->is_bool = true;
    a->bool_val = false;
    *out_ast = a;
    return iree_ok_status();
  }
  if (!iree_string_view_starts_with_char(trimmed, '{')) {
    return loom_js_invalid("JSON schema must be an object or boolean");
  }
  loom_js_parse_ctx_t ctx = {.c = c, .ast = a};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      trimmed, loom_js_visit_schema_field, &ctx));

  if (ctx.has_const) {
    // Intersect const with any sibling enum.
    iree_string_builder_t sb;
    iree_string_builder_initialize(c->host_allocator, &sb);
    iree_status_t st =
        loom_js_canon_value(c, ctx.const_type, ctx.const_raw, &sb);
    iree_string_view_t clit = iree_string_view_empty();
    if (iree_status_is_ok(st)) {
      const iree_string_view_t v = iree_string_builder_view(&sb);
      char* copy = NULL;
      st = loom_js_scratch_alloc(c, v.size ? v.size : 1u, (void**)&copy);
      if (iree_status_is_ok(st)) {
        if (v.size) {
          memcpy(copy, v.data, v.size);
        }
        clit = iree_make_string_view(copy, v.size);
      }
    }
    iree_string_builder_deinitialize(&sb);
    IREE_RETURN_IF_ERROR(st);
    const uint8_t cmask =
        loom_js_type_mask_for_json(ctx.const_type, ctx.const_raw);
    if (a->has_enum) {
      bool match = false;
      for (uint16_t i = 0; i < a->enum_count; ++i) {
        if (iree_string_view_equal(a->enum_canon[i], clit)) {
          match = true;
          break;
        }
      }
      if (!match) {
        return loom_js_unsat("const and enum have empty intersection");
      }
      a->enum_canon[0] = clit;
      a->enum_type_masks[0] = cmask;
      a->enum_count = 1;
    } else {
      a->has_enum = true;
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, sizeof(iree_string_view_t),
                                                 (void**)&a->enum_canon));
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, sizeof(uint8_t),
                                                 (void**)&a->enum_type_masks));
      a->enum_canon[0] = clit;
      a->enum_type_masks[0] = cmask;
      a->enum_count = 1;
    }
  }

  if (ctx.excl_min_bool_seen) {
    if (a->has_excl_min_num) {
      return loom_js_invalid("conflicting exclusiveMinimum specifications");
    }
    if (ctx.excl_min_bool_val) {
      if (!a->has_min_num) {
        return loom_js_invalid(
            "boolean exclusiveMinimum requires sibling 'minimum'");
      }
      a->has_excl_min_num = true;
      a->excl_min_num_raw = a->min_num_raw;
      a->has_min_num = false;
    }
  }
  if (ctx.excl_max_bool_seen) {
    if (a->has_excl_max_num) {
      return loom_js_invalid("conflicting exclusiveMaximum specifications");
    }
    if (ctx.excl_max_bool_val) {
      if (!a->has_max_num) {
        return loom_js_invalid(
            "boolean exclusiveMaximum requires sibling 'maximum'");
      }
      a->has_excl_max_num = true;
      a->excl_max_num_raw = a->max_num_raw;
      a->has_max_num = false;
    }
  }

  if (a->has_min_length && a->has_max_length && a->min_length > a->max_length) {
    return loom_js_unsat("minLength exceeds maxLength");
  }
  if (a->has_min_items && a->has_max_items && a->min_items > a->max_items) {
    return loom_js_unsat("minItems exceeds maxItems");
  }

  *out_ast = a;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Compiler: Flattening, allOf Merge, Key Trie, and Lowering
//===----------------------------------------------------------------------===//

typedef struct loom_js_merged_prop_t {
  iree_string_view_t key;
  iree_string_view_t* value_raws;
  uint16_t value_count;
  uint16_t value_cap;
  bool required;
} loom_js_merged_prop_t;

typedef struct loom_js_merged_t {
  bool is_false;
  uint8_t type_mask;
  bool has_explicit_type;

  bool has_enum;
  uint16_t enum_count;
  iree_string_view_t* enum_canon;
  uint8_t* enum_type_masks;

  bool has_properties;
  uint16_t prop_count;
  uint16_t prop_cap;
  loom_js_merged_prop_t* props;
  uint16_t required_count;
  uint16_t required_cap;
  iree_string_view_t* required_keys;
  loom_js_add_mode_t add_mode;
  iree_string_view_t* add_schemas;
  uint16_t add_schema_count;
  uint16_t add_schema_cap;

  bool has_items_kw;
  bool has_items_false;
  iree_string_view_t* items_schemas;
  uint16_t items_schema_count;
  uint16_t items_schema_cap;
  uint16_t prefix_count;
  iree_string_view_t** prefix_raws;
  uint16_t* prefix_raw_counts;
  uint32_t min_items;
  uint32_t max_items;

  bool has_string_kw;
  uint32_t min_length;
  uint32_t max_length;
  uint16_t string_dfa_id;

  bool has_num_kw;
  bool has_int_fmt;
  bool has_dec_lo;
  bool dec_lo_excl;
  loom_js_dec_t dec_lo;
  bool has_dec_hi;
  bool dec_hi_excl;
  loom_js_dec_t dec_hi;

  bool has_anyof_kw;
  iree_string_view_t** anyof_raws;  // List of anyOf/oneOf groups inside allOf.
  uint16_t* anyof_counts;
  bool* anyof_is_oneof;
  uint16_t anyof_group_count;

  const loom_js_ast_t** merged_asts;
  uint32_t merged_ast_count;
  uint32_t merged_ast_cap;
} loom_js_merged_t;

static LOOM_JS_COLD_OPT iree_status_t loom_js_apply_dec_bound_val(
    const loom_js_dec_t* cand, bool is_min, bool is_excl, bool* has_bound,
    bool* bound_excl, loom_js_dec_t* bound) {
  if (!*has_bound) {
    *has_bound = true;
    *bound_excl = is_excl;
    *bound = *cand;
    return iree_ok_status();
  }
  const int c = loom_js_dec_cmp(cand, bound);
  if (is_min) {
    if (c > 0 || (c == 0 && is_excl && !*bound_excl)) {
      *bound = *cand;
      *bound_excl = is_excl;
    }
  } else {
    if (c < 0 || (c == 0 && is_excl && !*bound_excl)) {
      *bound = *cand;
      *bound_excl = is_excl;
    }
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_apply_dec_bound(
    iree_string_view_t raw, const char* kw, bool is_min, bool is_excl,
    bool* has_bound, bool* bound_excl, loom_js_dec_t* bound) {
  loom_js_dec_t cand;
  IREE_RETURN_IF_ERROR(loom_js_parse_decimal(raw, kw, &cand));
  return loom_js_apply_dec_bound_val(&cand, is_min, is_excl, has_bound,
                                     bound_excl, bound);
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_dec_to_int64_bound(
    const loom_js_dec_t* d, bool is_min, bool is_excl, int64_t* out_bound) {
  uint64_t mag = 0;
  bool over_u64 = false;
  for (uint8_t i = 0; i < d->int_len; ++i) {
    const uint64_t digit = (uint64_t)(d->int_d[i] - '0');
    if (mag > (UINT64_MAX - digit) / 10ULL) {
      over_u64 = true;
      break;
    }
    mag = mag * 10ULL + digit;
  }
  const uint64_t kAbsInt64Min = 9223372036854775808ULL;
  if (!d->neg) {
    if (is_min) {
      const bool bump = (d->frac_len > 0) || is_excl;
      if (over_u64 || mag > (uint64_t)INT64_MAX ||
          (bump && mag == (uint64_t)INT64_MAX)) {
        return loom_js_unsat("integer lower bound exceeds int64 range");
      }
      *out_bound = (int64_t)(mag + (bump ? 1ULL : 0ULL));
    } else {
      if (d->frac_len == 0 && is_excl) {
        if (mag == 0) {
          *out_bound = -1;
          return iree_ok_status();
        }
        if (!over_u64) {
          --mag;
        }
      }
      *out_bound =
          (over_u64 || mag >= (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)mag;
    }
  } else {
    if (is_min) {
      if (d->frac_len == 0 && is_excl && !over_u64 && mag > 0) {
        --mag;
      }
      *out_bound =
          (over_u64 || mag >= kAbsInt64Min) ? INT64_MIN : -(int64_t)mag;
    } else {
      const bool bump = (d->frac_len > 0) || is_excl;
      if (over_u64 || mag > kAbsInt64Min || (bump && mag == kAbsInt64Min)) {
        return loom_js_unsat("integer upper bound below int64 range");
      }
      const uint64_t req = mag + (bump ? 1ULL : 0ULL);
      *out_bound = (req == kAbsInt64Min) ? INT64_MIN : -(int64_t)req;
    }
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_push_compile_frame(
    loom_js_compiler_t* c, const loom_js_ast_t* ast, bool* out_pushed) {
  *out_pushed = false;
  if (c->stack_depth >= LOOM_JS_MAX_COMPILE_DEPTH) {
    return loom_js_invalid(
        "json_schema recursion depth exceeds max limit (128)");
  }
  for (uint32_t i = 0; i < c->stack_depth; ++i) {
    if (c->stack[i].ast == ast) {
      if (!c->stack[i].crossed_container) {
        return loom_js_invalid("unguarded cyclic schema $ref/allOf");
      }
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
      c, (void**)&c->stack, c->stack_depth, &c->stack_cap, sizeof(*c->stack)));
  c->stack[c->stack_depth++] =
      (loom_js_compile_frame_t){.ast = ast, .crossed_container = false};
  *out_pushed = true;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_resolve_ref_ast(
    loom_js_compiler_t* c, loom_js_ast_t* ast, loom_js_ast_t** out_ast) {
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  if (!ast->resolved_ref_ast) {
    iree_string_view_t tgt_slice = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_js_resolve_pointer(c, ast->ref_str, &tgt_slice));
    IREE_RETURN_IF_ERROR(
        loom_js_parse_ast(c, tgt_slice, &ast->resolved_ref_ast));
  }
  *out_ast = ast->resolved_ref_ast;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_ast(
    loom_js_compiler_t* c, loom_js_ast_t* ast, uint16_t* out_node_id);

static LOOM_JS_COLD_OPT iree_status_t loom_js_merge_into(loom_js_compiler_t* c,
                                                         loom_js_ast_t* ast,
                                                         loom_js_merged_t* m) {
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  for (uint32_t i = 0; i < m->merged_ast_count; ++i) {
    if (m->merged_asts[i] == ast) {
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_js_grow_scratch(c, (void**)&m->merged_asts, m->merged_ast_count,
                           &m->merged_ast_cap, sizeof(*m->merged_asts)));
  m->merged_asts[m->merged_ast_count++] = ast;

  if (ast->is_bool) {
    if (!ast->bool_val) {
      m->is_false = true;
    }
    return iree_ok_status();
  }
  if (ast->has_ref) {
    loom_js_ast_t* tgt_ast = NULL;
    IREE_RETURN_IF_ERROR(loom_js_resolve_ref_ast(c, ast, &tgt_ast));
    bool pushed = false;
    IREE_RETURN_IF_ERROR(loom_js_push_compile_frame(c, tgt_ast, &pushed));
    iree_status_t st = loom_js_merge_into(c, tgt_ast, m);
    if (pushed) {
      --c->stack_depth;
    }
    IREE_RETURN_IF_ERROR(st);
  }
  for (uint16_t i = 0; i < ast->all_of_count; ++i) {
    loom_js_ast_t* sub = NULL;
    IREE_RETURN_IF_ERROR(loom_js_parse_ast(c, ast->all_of_raw[i], &sub));
    bool pushed = false;
    IREE_RETURN_IF_ERROR(loom_js_push_compile_frame(c, sub, &pushed));
    iree_status_t st = loom_js_merge_into(c, sub, m);
    if (pushed) {
      --c->stack_depth;
    }
    IREE_RETURN_IF_ERROR(st);
  }
  if (m->is_false) {
    return iree_ok_status();
  }
  if (ast->has_type) {
    // Remember in JSON Schema type: "number" encompasses "integer"!
    uint8_t tm = ast->type_mask;
    if (tm & LOOM_JS_TYPE_NUM) {
      tm |= LOOM_JS_TYPE_INT;
    }
    if (!m->has_explicit_type) {
      m->has_explicit_type = true;
      m->type_mask = tm;
    } else {
      uint8_t cur_tm = m->type_mask;
      if (cur_tm & LOOM_JS_TYPE_NUM) {
        cur_tm |= LOOM_JS_TYPE_INT;
      }
      m->type_mask = (uint8_t)(cur_tm & tm);
      // If INT was not explicitly requested separately, NUM|INT stays NUM.
      if ((ast->type_mask & LOOM_JS_TYPE_INT) &&
          !(ast->type_mask & LOOM_JS_TYPE_NUM) &&
          (m->type_mask & LOOM_JS_TYPE_INT)) {
        m->type_mask &= ~LOOM_JS_TYPE_NUM;
      }
      if (!m->type_mask) {
        return loom_js_unsat("contradictory schema type intersection");
      }
    }
  }
  if (ast->has_enum) {
    if (!m->has_enum) {
      m->has_enum = true;
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
          c, LOOM_JS_CAP_ENUM_LITERALS * sizeof(iree_string_view_t),
          (void**)&m->enum_canon));
      IREE_RETURN_IF_ERROR(
          loom_js_scratch_alloc(c, LOOM_JS_CAP_ENUM_LITERALS * sizeof(uint8_t),
                                (void**)&m->enum_type_masks));
      memcpy(m->enum_canon, ast->enum_canon,
             ast->enum_count * sizeof(iree_string_view_t));
      memcpy(m->enum_type_masks, ast->enum_type_masks,
             ast->enum_count * sizeof(uint8_t));
      m->enum_count = ast->enum_count;
    } else {
      uint16_t keep = 0;
      for (uint16_t i = 0; i < m->enum_count; ++i) {
        bool in_new = false;
        for (uint16_t j = 0; j < ast->enum_count; ++j) {
          if (iree_string_view_equal(m->enum_canon[i], ast->enum_canon[j])) {
            in_new = true;
            break;
          }
        }
        if (in_new) {
          m->enum_canon[keep] = m->enum_canon[i];
          m->enum_type_masks[keep] = m->enum_type_masks[i];
          ++keep;
        }
      }
      m->enum_count = keep;
      if (!m->enum_count) {
        return loom_js_unsat("allOf enum/const intersection is empty");
      }
    }
  }
  if (ast->has_properties) {
    m->has_properties = true;
    for (uint16_t i = 0; i < ast->prop_count; ++i) {
      int32_t found = -1;
      for (uint16_t p = 0; p < m->prop_count; ++p) {
        if (iree_string_view_equal(m->props[p].key,
                                   ast->props[i].unescaped_key)) {
          found = p;
          break;
        }
      }
      if (found < 0) {
        if (m->prop_count >= LOOM_JS_CAP_OBJECT_PROPS) {
          return loom_js_fail_cap(c,
                                  "merged object exceeds 128 properties cap");
        }
        if (m->prop_count >= m->prop_cap) {
          uint32_t cap = m->prop_cap;
          IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
              c, (void**)&m->props, m->prop_count, &cap, sizeof(*m->props)));
          m->prop_cap = (uint16_t)cap;
        }
        found = m->prop_count++;
        m->props[found] = (loom_js_merged_prop_t){
            .key = ast->props[i].unescaped_key,
            .value_cap = 2u,
        };
        IREE_RETURN_IF_ERROR(
            loom_js_scratch_alloc(c, 2u * sizeof(iree_string_view_t),
                                  (void**)&m->props[found].value_raws));
      }
      loom_js_merged_prop_t* mp = &m->props[found];
      if (mp->value_count >= mp->value_cap) {
        uint32_t nc = mp->value_cap ? (uint32_t)mp->value_cap : 1u;
        IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&mp->value_raws,
                                                  mp->value_count, &nc,
                                                  sizeof(*mp->value_raws)));
        mp->value_cap = (uint16_t)nc;
      }
      mp->value_raws[mp->value_count++] = ast->props[i].raw_value;
    }
  }
  for (uint16_t i = 0; i < ast->required_count; ++i) {
    bool dup = false;
    for (uint16_t j = 0; j < m->required_count; ++j) {
      if (iree_string_view_equal(m->required_keys[j], ast->required_keys[i])) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      if (m->required_count >= LOOM_JS_CAP_OBJECT_PROPS) {
        return loom_js_fail_cap(c, "required keys exceed 128 cap");
      }
      if (m->required_count >= m->required_cap) {
        uint32_t cap = m->required_cap;
        IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&m->required_keys,
                                                  m->required_count, &cap,
                                                  sizeof(iree_string_view_t)));
        m->required_cap = (uint16_t)cap;
      }
      m->required_keys[m->required_count++] = ast->required_keys[i];
    }
  }
  if (ast->add_mode != LOOM_JS_ADD_UNSET) {
    if (m->add_mode == LOOM_JS_ADD_UNSET) {
      m->add_mode = ast->add_mode;
      if (ast->add_mode == LOOM_JS_ADD_SCHEMA) {
        m->add_schema_cap = 4u;
        IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
            c, m->add_schema_cap * sizeof(iree_string_view_t),
            (void**)&m->add_schemas));
        m->add_schemas[m->add_schema_count++] = ast->add_raw;
      }
    } else if (m->add_mode == LOOM_JS_ADD_FALSE ||
               ast->add_mode == LOOM_JS_ADD_FALSE) {
      m->add_mode = LOOM_JS_ADD_FALSE;
    } else if (ast->add_mode == LOOM_JS_ADD_SCHEMA) {
      m->add_mode = LOOM_JS_ADD_SCHEMA;
      if (m->add_schema_count >= m->add_schema_cap &&
          m->add_schema_count < 16u) {
        uint32_t cap = m->add_schema_cap;
        IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&m->add_schemas,
                                                  m->add_schema_count, &cap,
                                                  sizeof(iree_string_view_t)));
        m->add_schema_cap = (uint16_t)cap;
      }
      if (m->add_schema_count < 16u) {
        m->add_schemas[m->add_schema_count++] = ast->add_raw;
      }
    }
  }
  if (ast->has_items || ast->has_prefix_items || ast->has_min_items ||
      ast->has_max_items) {
    m->has_items_kw = true;
    if (ast->has_items) {
      if (ast->items_is_bool && !ast->items_bool) {
        m->has_items_false = true;
      } else if (!ast->items_is_bool) {
        if (m->items_schema_count >= m->items_schema_cap &&
            m->items_schema_count < 16u) {
          uint32_t cap = m->items_schema_cap;
          IREE_RETURN_IF_ERROR(loom_js_grow_scratch(
              c, (void**)&m->items_schemas, m->items_schema_count, &cap,
              sizeof(iree_string_view_t)));
          m->items_schema_cap = (uint16_t)cap;
        }
        if (m->items_schema_count < 16u) {
          m->items_schemas[m->items_schema_count++] = ast->items_raw;
        }
      }
    }
    if (ast->has_prefix_items && ast->prefix_count > 0) {
      if (ast->prefix_count > m->prefix_count) {
        iree_string_view_t** npr = NULL;
        uint16_t* npc = NULL;
        IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
            c, ast->prefix_count * sizeof(*npr), (void**)&npr));
        IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
            c, ast->prefix_count * sizeof(*npc), (void**)&npc));
        memset(npr, 0, ast->prefix_count * sizeof(*npr));
        memset(npc, 0, ast->prefix_count * sizeof(*npc));
        if (m->prefix_count) {
          memcpy(npr, m->prefix_raws, m->prefix_count * sizeof(*npr));
          memcpy(npc, m->prefix_raw_counts, m->prefix_count * sizeof(*npc));
        }
        m->prefix_raws = npr;
        m->prefix_raw_counts = npc;
        m->prefix_count = ast->prefix_count;
      }
      for (uint16_t i = 0; i < ast->prefix_count; ++i) {
        if (!m->prefix_raws[i]) {
          IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
              c, 16u * sizeof(iree_string_view_t), (void**)&m->prefix_raws[i]));
        }
        if (m->prefix_raw_counts[i] < 16u) {
          m->prefix_raws[i][m->prefix_raw_counts[i]++] = ast->prefix_raw[i];
        }
      }
    }
    if (ast->has_min_items && ast->min_items > m->min_items) {
      m->min_items = ast->min_items;
    }
    if (ast->has_max_items && ast->max_items < m->max_items) {
      m->max_items = ast->max_items;
    }
  }
  if (ast->has_min_length || ast->has_max_length || ast->has_pattern ||
      (ast->has_format && ast->num_fmt == LOOM_JS_NFMT_NONE)) {
    m->has_string_kw = true;
    if (ast->has_min_length && ast->min_length > m->min_length) {
      m->min_length = ast->min_length;
    }
    if (ast->has_max_length && ast->max_length < m->max_length) {
      m->max_length = ast->max_length;
    }
    if (ast->has_pattern && ast->pattern_dfa_id != LOOM_JS_NO_DFA) {
      if (m->string_dfa_id == LOOM_JS_NO_DFA) {
        m->string_dfa_id = ast->pattern_dfa_id;
      } else {
        IREE_RETURN_IF_ERROR(loom_js_dfa_intersect(
            c, m->string_dfa_id, ast->pattern_dfa_id, &m->string_dfa_id));
      }
    }
    if (ast->has_format && ast->format_dfa_id != LOOM_JS_NO_DFA) {
      if (m->string_dfa_id == LOOM_JS_NO_DFA) {
        m->string_dfa_id = ast->format_dfa_id;
      } else {
        IREE_RETURN_IF_ERROR(loom_js_dfa_intersect(
            c, m->string_dfa_id, ast->format_dfa_id, &m->string_dfa_id));
      }
    }
  }
  if (ast->num_fmt != LOOM_JS_NFMT_NONE) {
    m->has_num_kw = true;
    if (ast->num_fmt == LOOM_JS_NFMT_INT32 ||
        ast->num_fmt == LOOM_JS_NFMT_INT64) {
      m->has_int_fmt = true;
      const char* lo_s = (ast->num_fmt == LOOM_JS_NFMT_INT32)
                             ? "-2147483648"
                             : "-9223372036854775808";
      const char* hi_s = (ast->num_fmt == LOOM_JS_NFMT_INT32)
                             ? "2147483647"
                             : "9223372036854775807";
      IREE_RETURN_IF_ERROR(loom_js_apply_dec_bound(
          iree_make_cstring_view(lo_s), "format", true, false, &m->has_dec_lo,
          &m->dec_lo_excl, &m->dec_lo));
      IREE_RETURN_IF_ERROR(loom_js_apply_dec_bound(
          iree_make_cstring_view(hi_s), "format", false, false, &m->has_dec_hi,
          &m->dec_hi_excl, &m->dec_hi));
    }
  }
  if (ast->has_min_num || ast->has_max_num || ast->has_excl_min_num ||
      ast->has_excl_max_num) {
    m->has_num_kw = true;
    if (ast->has_min_num) {
      IREE_RETURN_IF_ERROR(
          loom_js_apply_dec_bound(ast->min_num_raw, "minimum", true, false,
                                  &m->has_dec_lo, &m->dec_lo_excl, &m->dec_lo));
    }
    if (ast->has_excl_min_num) {
      IREE_RETURN_IF_ERROR(loom_js_apply_dec_bound(
          ast->excl_min_num_raw, "exclusiveMinimum", true, true, &m->has_dec_lo,
          &m->dec_lo_excl, &m->dec_lo));
    }
    if (ast->has_max_num) {
      IREE_RETURN_IF_ERROR(
          loom_js_apply_dec_bound(ast->max_num_raw, "maximum", false, false,
                                  &m->has_dec_hi, &m->dec_hi_excl, &m->dec_hi));
    }
    if (ast->has_excl_max_num) {
      IREE_RETURN_IF_ERROR(loom_js_apply_dec_bound(
          ast->excl_max_num_raw, "exclusiveMaximum", false, true,
          &m->has_dec_hi, &m->dec_hi_excl, &m->dec_hi));
    }
  }
  if (ast->any_of_count > 0 || ast->one_of_count > 0) {
    m->has_anyof_kw = true;
    if (!m->anyof_raws) {
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
          c, 16u * sizeof(iree_string_view_t*), (void**)&m->anyof_raws));
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, 16u * sizeof(uint16_t),
                                                 (void**)&m->anyof_counts));
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, 16u * sizeof(bool),
                                                 (void**)&m->anyof_is_oneof));
    }
    if (ast->any_of_count > 0) {
      if (m->anyof_group_count >= 16u) {
        return loom_js_fail_cap(c, "exceeded max combined anyOf/oneOf groups");
      }
      m->anyof_raws[m->anyof_group_count] = ast->any_of_raw;
      m->anyof_counts[m->anyof_group_count] = ast->any_of_count;
      m->anyof_is_oneof[m->anyof_group_count] = false;
      ++m->anyof_group_count;
    }
    if (ast->one_of_count > 0) {
      if (m->anyof_group_count >= 16u) {
        return loom_js_fail_cap(c, "exceeded max combined anyOf/oneOf groups");
      }
      m->anyof_raws[m->anyof_group_count] = ast->one_of_raw;
      m->anyof_counts[m->anyof_group_count] = ast->one_of_count;
      m->anyof_is_oneof[m->anyof_group_count] = true;
      ++m->anyof_group_count;
    }
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_alloc_node(loom_js_compiler_t* c,
                                                         uint16_t* out_id) {
  IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));
  IREE_RETURN_IF_ERROR(loom_js_grow_scratch(c, (void**)&c->nodes, c->node_count,
                                            &c->node_cap, sizeof(*c->nodes)));
  const uint16_t id = c->node_count++;
  memset(&c->nodes[id], 0, sizeof(c->nodes[id]));
  c->nodes[id].kind = LOOM_JS_NODE_UNINIT;
  *out_id = id;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_build_object_key_trie(
    loom_js_compiler_t* c, const iree_string_view_t* keys, uint16_t prop_count,
    uint16_t* out_root) {
  typedef struct te_t {
    uint8_t b;
    uint16_t tgt;
    int32_t next;
  } te_t;
  typedef struct tn_t {
    uint64_t mask[2];
    int32_t first_edge;
    uint16_t leaf_prop;
  } tn_t;

  tn_t* tnodes = NULL;
  uint32_t tn_cnt = 1, tn_cap = 32;
  te_t* tedges = NULL;
  uint32_t te_cnt = 0, te_cap = 64;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, tn_cap * sizeof(*tnodes), (void**)&tnodes));
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, te_cap * sizeof(*tedges), (void**)&tedges));
  tnodes[0] = (tn_t){.first_edge = -1, .leaf_prop = LOOM_JS_NO_NODE};
  IREE_RETURN_IF_ERROR(loom_js_count_state(c, 1));

  iree_string_builder_t sb;
  iree_string_builder_initialize(c->host_allocator, &sb);
  for (uint16_t i = 0; i < prop_count; ++i) {
    iree_string_builder_reset(&sb);
    iree_status_t st = loom_js_encode_json_string(keys[i], &sb);
    if (!iree_status_is_ok(st)) {
      iree_string_builder_deinitialize(&sb);
      return st;
    }
    iree_string_view_t q = iree_string_builder_view(&sb);
    // Strip outer quotes so trie operates inside "..." key body.
    iree_string_view_t wire = iree_string_view_substr(q, 1, q.size - 2);
    const uint32_t word = i >> 6;
    const uint64_t bit = 1ull << (i & 63u);
    uint16_t cur = 0;
    tnodes[cur].mask[word] |= bit;
    for (iree_host_size_t j = 0; j < wire.size; ++j) {
      const uint8_t b = (uint8_t)wire.data[j];
      int32_t found = -1;
      for (int32_t e = tnodes[cur].first_edge; e >= 0; e = tedges[e].next) {
        if (tedges[e].b == b) {
          found = tedges[e].tgt;
          break;
        }
      }
      if (found < 0) {
        st = loom_js_count_state(c, 1);
        if (iree_status_is_ok(st)) {
          st = loom_js_grow_scratch(c, (void**)&tnodes, tn_cnt, &tn_cap,
                                    sizeof(*tnodes));
        }
        if (!iree_status_is_ok(st)) {
          iree_string_builder_deinitialize(&sb);
          return st;
        }
        const uint16_t nn = (uint16_t)tn_cnt++;
        tnodes[nn] = (tn_t){.first_edge = -1, .leaf_prop = LOOM_JS_NO_NODE};
        st = loom_js_grow_scratch(c, (void**)&tedges, te_cnt, &te_cap,
                                  sizeof(*tedges));
        if (!iree_status_is_ok(st)) {
          iree_string_builder_deinitialize(&sb);
          return st;
        }
        const int32_t ne = (int32_t)te_cnt++;
        tedges[ne] = (te_t){.b = b, .tgt = nn, .next = tnodes[cur].first_edge};
        tnodes[cur].first_edge = ne;
        cur = nn;
      } else {
        cur = (uint16_t)found;
      }
      tnodes[cur].mask[word] |= bit;
    }
    tnodes[cur].leaf_prop = i;
  }
  iree_string_builder_deinitialize(&sb);

  const uint32_t base_node = c->trie_node_count;
  for (uint32_t i = 0; i < tn_cnt; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_js_grow_scratch(c, (void**)&c->trie_nodes, c->trie_node_count,
                             &c->trie_node_cap, sizeof(*c->trie_nodes)));
    const uint32_t ew = c->trie_edge_count;
    for (int32_t e = tnodes[i].first_edge; e >= 0; e = tedges[e].next) {
      IREE_RETURN_IF_ERROR(
          loom_js_grow_scratch(c, (void**)&c->trie_edges, c->trie_edge_count,
                               &c->trie_edge_cap, sizeof(*c->trie_edges)));
      c->trie_edges[c->trie_edge_count++] = (loom_js_key_trie_edge_t){
          .byte = tedges[e].b, .target = (uint16_t)(base_node + tedges[e].tgt)};
    }
    c->trie_nodes[c->trie_node_count++] = (loom_js_key_trie_node_t){
        .prop_mask = {tnodes[i].mask[0], tnodes[i].mask[1]},
        .edge_offset = ew,
        .edge_count = (uint16_t)(c->trie_edge_count - ew),
        .leaf_prop = tnodes[i].leaf_prop,
    };
  }
  *out_root = (uint16_t)base_node;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_record_obj_prop_keys(
    loom_js_compiler_t* c, uint16_t slot_id, iree_string_view_t* keys) {
  const uint32_t needed = (uint32_t)slot_id + 1u;
  if (needed > c->obj_prop_keys_cap) {
    const uint32_t old_cap = c->obj_prop_keys_cap;
    uint32_t next_cap = old_cap ? old_cap : 32u;
    while (next_cap < needed) {
      next_cap *= 2u;
    }
    iree_string_view_t** next_arr = NULL;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, next_cap * sizeof(*next_arr),
                                               (void**)&next_arr));
    memset(next_arr, 0, next_cap * sizeof(*next_arr));
    if (c->obj_prop_keys && old_cap) {
      memcpy(next_arr, c->obj_prop_keys, old_cap * sizeof(*next_arr));
    }
    c->obj_prop_keys = next_arr;
    c->obj_prop_keys_cap = next_cap;
  }
  c->obj_prop_keys[slot_id] = keys;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_compile_raw_list(loom_js_compiler_t* c, const iree_string_view_t* raws,
                         uint16_t count, uint16_t* out_node_id);

static LOOM_JS_COLD_OPT iree_status_t
loom_js_lower_merged_single(loom_js_compiler_t* c, const loom_js_merged_t* m,
                            uint8_t single_type, uint16_t slot_id) {
  loom_js_node_t* n = &c->nodes[slot_id];
  if (single_type == LOOM_JS_TYPE_NULL) {
    n->kind = LOOM_JS_NODE_NULL;
    return iree_ok_status();
  }
  if (single_type == LOOM_JS_TYPE_BOOL) {
    n->kind = LOOM_JS_NODE_BOOL;
    return iree_ok_status();
  }
  if (single_type == LOOM_JS_TYPE_STR) {
    if (m->min_length > m->max_length) {
      return loom_js_unsat("minLength exceeds maxLength");
    }
    n->kind = LOOM_JS_NODE_STRING;
    n->u.string.min_length = m->min_length;
    n->u.string.max_length = m->max_length;
    n->u.string.dfa_id = m->string_dfa_id;
    return iree_ok_status();
  }
  if (single_type == LOOM_JS_TYPE_INT) {
    if (m->has_dec_lo || m->has_dec_hi) {
      int64_t lo = INT64_MIN;
      int64_t hi = INT64_MAX;
      if (m->has_dec_lo) {
        IREE_RETURN_IF_ERROR(
            loom_js_dec_to_int64_bound(&m->dec_lo, true, m->dec_lo_excl, &lo));
      }
      if (m->has_dec_hi) {
        IREE_RETURN_IF_ERROR(
            loom_js_dec_to_int64_bound(&m->dec_hi, false, m->dec_hi_excl, &hi));
      }
      if (lo > hi) {
        return loom_js_unsat("integer bounds have empty range");
      }
      uint16_t dfa_id = LOOM_JS_NO_DFA;
      IREE_RETURN_IF_ERROR(loom_js_compile_int_range_dfa(c, lo, hi, &dfa_id));
      n->kind = LOOM_JS_NODE_INT_DFA;
      n->u.dfa_leaf.dfa_id = dfa_id;
    } else {
      n->kind = LOOM_JS_NODE_INT_UNBOUNDED;
    }
    return iree_ok_status();
  }
  if (single_type == LOOM_JS_TYPE_NUM) {
    if (m->has_dec_lo || m->has_dec_hi) {
      if (m->has_dec_lo && m->has_dec_hi) {
        const int cmp = loom_js_dec_cmp(&m->dec_lo, &m->dec_hi);
        if (cmp > 0 || (cmp == 0 && (m->dec_lo_excl || m->dec_hi_excl))) {
          return loom_js_unsat("number bounds have empty range");
        }
      }
      uint16_t dfa_id = LOOM_JS_NO_DFA;
      IREE_RETURN_IF_ERROR(loom_js_compile_num_range_dfa(
          c, m->has_dec_lo, m->dec_lo_excl, &m->dec_lo, m->has_dec_hi,
          m->dec_hi_excl, &m->dec_hi, &dfa_id));
      n->kind = LOOM_JS_NODE_INT_DFA;
      n->u.dfa_leaf.dfa_id = dfa_id;
    } else {
      n->kind = LOOM_JS_NODE_NUMBER;
    }
    return iree_ok_status();
  }
  if (single_type == LOOM_JS_TYPE_ARR) {
    if (m->min_items > m->max_items) {
      return loom_js_unsat("minItems exceeds maxItems");
    }
    const bool rest_forbidden =
        m->has_items_false && m->items_schema_count == 0;
    if (rest_forbidden && m->min_items > m->prefix_count) {
      return loom_js_unsat("minItems exceeds prefixItems when items:false");
    }
    // Mark active compile stack frames as having crossed a container boundary!
    for (uint32_t i = 0; i < c->stack_depth; ++i) {
      c->stack[i].crossed_container = true;
    }
    uint16_t* pnodes = NULL;
    if (m->prefix_count > 0) {
      IREE_RETURN_IF_ERROR(loom_js_runtime_alloc(
          c, m->prefix_count * sizeof(uint16_t), (void**)&pnodes));
      for (uint16_t i = 0; i < m->prefix_count; ++i) {
        IREE_RETURN_IF_ERROR(loom_js_compile_raw_list(
            c, m->prefix_raws[i], m->prefix_raw_counts[i], &pnodes[i]));
      }
    }
    bool has_rest = !rest_forbidden;
    uint16_t rest_node = LOOM_JS_NO_NODE;
    if (has_rest) {
      if (m->items_schema_count > 0) {
        IREE_RETURN_IF_ERROR(loom_js_compile_raw_list(
            c, m->items_schemas, m->items_schema_count, &rest_node));
      } else {
        IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &rest_node));
        c->nodes[rest_node].kind = LOOM_JS_NODE_ANY;
      }
    }
    n = &c->nodes[slot_id];
    n->kind = LOOM_JS_NODE_ARRAY;
    n->u.array.min_items = m->min_items;
    n->u.array.max_items = m->max_items;
    n->u.array.prefix_count = m->prefix_count;
    n->u.array.prefix_nodes = pnodes;
    n->u.array.has_rest = has_rest;
    n->u.array.rest_node = rest_node;
    return iree_ok_status();
  }
  if (single_type == LOOM_JS_TYPE_OBJ) {
    // Resolve additionalProperties policy before validating required keys so
    // required keys outside properties are allowed on open objects.
    loom_js_add_mode_t eff_add = m->add_mode;
    if (eff_add == LOOM_JS_ADD_UNSET) {
      if (c->strict) {
        if (!m->has_properties) {
          return loom_js_invalid(
              "strict object requires properties or "
              "additionalProperties:false");
        }
        eff_add = LOOM_JS_ADD_FALSE;
      } else {
        eff_add = m->has_properties ? LOOM_JS_ADD_FALSE : LOOM_JS_ADD_TRUE;
      }
    } else if (c->strict && eff_add != LOOM_JS_ADD_FALSE) {
      return loom_js_invalid(
          "strict object requires additionalProperties:false");
    }

    uint64_t req_mask[2] = {0, 0};
    uint16_t extra_req = 0;
    for (uint16_t r = 0; r < m->required_count; ++r) {
      int32_t found = -1;
      for (uint16_t p = 0; p < m->prop_count; ++p) {
        if (iree_string_view_equal(m->required_keys[r], m->props[p].key)) {
          found = p;
          break;
        }
      }
      if (found < 0) {
        if (c->strict) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "strict object required property '%.*s' is "
                                  "missing from properties",
                                  (int)m->required_keys[r].size,
                                  m->required_keys[r].data);
        }
        if (m->add_mode == LOOM_JS_ADD_FALSE) {
          return loom_js_unsat(
              "required property is forbidden by additionalProperties:false");
        }
        if (m->prop_count + extra_req >= LOOM_JS_CAP_OBJECT_PROPS) {
          return loom_js_fail_cap(
              c,
              "merged object with synthesized required keys exceeds 128 cap");
        }
        found = (int32_t)(m->prop_count + extra_req);
        ++extra_req;
      }
      req_mask[found >> 6] |= (1ull << (found & 63u));
    }

    const uint16_t total_props = (uint16_t)(m->prop_count + extra_req);
    for (uint32_t i = 0; i < c->stack_depth; ++i) {
      c->stack[i].crossed_container = true;
    }

    uint16_t add_node = LOOM_JS_NO_NODE;
    if (eff_add == LOOM_JS_ADD_SCHEMA) {
      IREE_RETURN_IF_ERROR(loom_js_compile_raw_list(
          c, m->add_schemas, m->add_schema_count, &add_node));
    } else if (eff_add == LOOM_JS_ADD_TRUE) {
      IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &add_node));
      c->nodes[add_node].kind = LOOM_JS_NODE_ANY;
    }

    uint16_t synth_val_node = add_node;
    if (extra_req > 0 && synth_val_node == LOOM_JS_NO_NODE) {
      IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &synth_val_node));
      c->nodes[synth_val_node].kind = LOOM_JS_NODE_ANY;
    }

    loom_js_prop_t* props_out = NULL;
    iree_string_view_t* keys_for_trie = NULL;
    if (total_props > 0) {
      IREE_RETURN_IF_ERROR(loom_js_runtime_alloc(
          c, total_props * sizeof(*props_out), (void**)&props_out));
      IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
          c, total_props * sizeof(*keys_for_trie), (void**)&keys_for_trie));
      for (uint16_t p = 0; p < m->prop_count; ++p) {
        keys_for_trie[p] = m->props[p].key;
        props_out[p].required = (req_mask[p >> 6] & (1ull << (p & 63u))) != 0;
        IREE_RETURN_IF_ERROR(loom_js_compile_raw_list(c, m->props[p].value_raws,
                                                      m->props[p].value_count,
                                                      &props_out[p].val_node));
      }
      uint16_t wp = m->prop_count;
      for (uint16_t r = 0; r < m->required_count; ++r) {
        bool in_props = false;
        for (uint16_t p = 0; p < m->prop_count; ++p) {
          if (iree_string_view_equal(m->required_keys[r], m->props[p].key)) {
            in_props = true;
            break;
          }
        }
        if (!in_props) {
          keys_for_trie[wp] = m->required_keys[r];
          props_out[wp].required = true;
          props_out[wp].val_node = synth_val_node;
          ++wp;
        }
      }
      IREE_RETURN_IF_ERROR(
          loom_js_record_obj_prop_keys(c, slot_id, keys_for_trie));
    }

    uint16_t trie_root = LOOM_JS_NO_TRIE;
    if (total_props > 0) {
      IREE_RETURN_IF_ERROR(loom_js_build_object_key_trie(
          c, keys_for_trie, total_props, &trie_root));
    }

    n = &c->nodes[slot_id];
    n->kind = LOOM_JS_NODE_OBJECT;
    n->u.object.prop_count = total_props;
    n->u.object.props = props_out;
    n->u.object.required_mask[0] = req_mask[0];
    n->u.object.required_mask[1] = req_mask[1];
    uint16_t nxt_req = total_props;
    n->u.object.next_required[total_props] = total_props;
    for (int32_t p = (int32_t)total_props - 1; p >= 0; --p) {
      if (props_out[p].required) {
        nxt_req = (uint16_t)p;
      }
      n->u.object.next_required[p] = nxt_req;
    }
    n->u.object.key_trie_root = trie_root;
    n->u.object.add_mode = eff_add;
    n->u.object.add_node = add_node;
    return iree_ok_status();
  }
  return loom_js_invalid("unsupported schema type");
}

static uint32_t loom_js_decode_utf8_last(const uint8_t* prefix, uint8_t plen,
                                         uint8_t last_b) {
  if (plen == 1) {
    return ((uint32_t)(prefix[0] & 0x1Fu) << 6) | (uint32_t)(last_b & 0x3Fu);
  }
  if (plen == 2) {
    return ((uint32_t)(prefix[0] & 0x0Fu) << 12) |
           ((uint32_t)(prefix[1] & 0x3Fu) << 6) | (uint32_t)(last_b & 0x3Fu);
  }
  if (plen == 3) {
    return ((uint32_t)(prefix[0] & 0x07u) << 18) |
           ((uint32_t)(prefix[1] & 0x3Fu) << 12) |
           ((uint32_t)(prefix[2] & 0x3Fu) << 6) | (uint32_t)(last_b & 0x3Fu);
  }
  return 0;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_string_literal_matches(
    loom_js_compiler_t* c, iree_string_view_t quoted_lit, uint32_t min_len,
    uint32_t max_len, uint16_t dfa_id, bool* out_matches) {
  *out_matches = false;
  if (quoted_lit.size < 2) {
    return iree_ok_status();
  }
  iree_string_view_t raw =
      iree_string_view_substr(quoted_lit, 1, quoted_lit.size - 2);
  iree_string_view_t unesc = raw;
  if (raw.size && memchr(raw.data, '\\', raw.size) != NULL) {
    iree_host_size_t needed = 0;
    iree_status_t st = iree_json_unescape_string(raw, 0, NULL, &needed);
    if (!iree_status_is_ok(st) && !iree_status_is_resource_exhausted(st)) {
      return st;
    }
    iree_status_ignore(st);
    if (needed == 0) {
      unesc = iree_string_view_empty();
    } else {
      if (needed > c->lit_unesc_cap) {
        const iree_host_size_t next_cap = needed > 256u ? needed : 256u;
        IREE_RETURN_IF_ERROR(
            loom_js_scratch_alloc(c, next_cap, (void**)&c->lit_unesc_buf));
        c->lit_unesc_cap = next_cap;
      }
      iree_host_size_t actual = 0;
      IREE_RETURN_IF_ERROR(
          iree_json_unescape_string(raw, needed, c->lit_unesc_buf, &actual));
      unesc = iree_make_string_view(c->lit_unesc_buf, actual);
    }
  }
  const loom_js_dfa_t* dfa =
      (dfa_id != LOOM_JS_NO_DFA) ? &c->dfas[dfa_id] : NULL;
  uint16_t state = dfa ? dfa->start_state : 0;
  uint32_t cp_count = 0;
  uint8_t utf8_state = LOOM_JSON_UTF8_ACCEPT;
  uint8_t utf8_buf[3] = {0, 0, 0};
  uint8_t utf8_len = 0;
  for (iree_host_size_t i = 0; i < unesc.size; ++i) {
    const uint8_t b = (uint8_t)unesc.data[i];
    uint32_t cp = 0;
    if (utf8_state == LOOM_JSON_UTF8_ACCEPT && b < 0x80u) {
      cp = b;
    } else {
      uint8_t nu = loom_json_utf8_step(utf8_state, b);
      if (nu == LOOM_JSON_UTF8_REJECT) {
        return iree_ok_status();
      }
      if (nu == LOOM_JSON_UTF8_ACCEPT) {
        cp = loom_js_decode_utf8_last(utf8_buf, utf8_len, b);
        utf8_state = LOOM_JSON_UTF8_ACCEPT;
        utf8_len = 0;
      } else {
        if (utf8_len >= 3) {
          return iree_ok_status();
        }
        utf8_buf[utf8_len++] = b;
        utf8_state = nu;
        continue;
      }
    }
    ++cp_count;
    if (cp_count > max_len) {
      return iree_ok_status();
    }
    if (dfa) {
      const loom_js_dfa_state_t* st_p = &dfa->states[state];
      const loom_js_dfa_edge_t* edges = dfa->edges + st_p->edge_offset;
      uint16_t lo = 0, hi = st_p->edge_count;
      bool found = false;
      while (lo < hi) {
        uint16_t mid = (uint16_t)(lo + (hi - lo) / 2u);
        if (cp < edges[mid].lo) {
          hi = mid;
        } else if (cp > edges[mid].hi) {
          lo = (uint16_t)(mid + 1u);
        } else {
          state = edges[mid].target;
          found = true;
          break;
        }
      }
      if (!found) {
        return iree_ok_status();
      }
    }
  }
  if (utf8_state != LOOM_JSON_UTF8_ACCEPT) {
    return iree_ok_status();
  }
  if (cp_count < min_len || cp_count > max_len) {
    return iree_ok_status();
  }
  *out_matches = (!dfa || dfa->states[state].accepting);
  return iree_ok_status();
}

// Deep-copies |src| into |dst| for anyOf/oneOf branch distribution, dropping
// group 0 and allocating exact-sized non-aliased copies of mutable arrays.
static LOOM_JS_COLD_OPT iree_status_t loom_js_clone_merged(
    loom_js_compiler_t* c, const loom_js_merged_t* src, loom_js_merged_t* dst) {
  *dst = *src;
  dst->merged_asts = NULL;
  dst->merged_ast_count = 0;
  dst->merged_ast_cap = 0;
  if (src->anyof_group_count > 1) {
    dst->has_anyof_kw = true;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, 16u * sizeof(iree_string_view_t*), (void**)&dst->anyof_raws));
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, 16u * sizeof(uint16_t),
                                               (void**)&dst->anyof_counts));
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, 16u * sizeof(bool),
                                               (void**)&dst->anyof_is_oneof));
    for (uint16_t gi = 1; gi < src->anyof_group_count; ++gi) {
      dst->anyof_raws[gi - 1u] = src->anyof_raws[gi];
      dst->anyof_counts[gi - 1u] = src->anyof_counts[gi];
      dst->anyof_is_oneof[gi - 1u] =
          src->anyof_is_oneof ? src->anyof_is_oneof[gi] : false;
    }
    dst->anyof_group_count = (uint16_t)(src->anyof_group_count - 1u);
  } else {
    dst->has_anyof_kw = false;
    dst->anyof_raws = NULL;
    dst->anyof_counts = NULL;
    dst->anyof_is_oneof = NULL;
    dst->anyof_group_count = 0;
  }
  if (src->has_enum && src->enum_count > 0) {
    IREE_RETURN_IF_ERROR(
        loom_js_scratch_alloc(c, src->enum_count * sizeof(iree_string_view_t),
                              (void**)&dst->enum_canon));
    memcpy(dst->enum_canon, src->enum_canon,
           src->enum_count * sizeof(iree_string_view_t));
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, src->enum_count * sizeof(uint8_t), (void**)&dst->enum_type_masks));
    memcpy(dst->enum_type_masks, src->enum_type_masks,
           src->enum_count * sizeof(uint8_t));
  } else {
    dst->enum_canon = NULL;
    dst->enum_type_masks = NULL;
    dst->enum_count = 0;
  }
  if (src->prop_count > 0) {
    dst->prop_cap = src->prop_count;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, src->prop_count * sizeof(*dst->props), (void**)&dst->props));
    memcpy(dst->props, src->props, src->prop_count * sizeof(*dst->props));
    for (uint16_t p = 0; p < src->prop_count; ++p) {
      const uint16_t vc = src->props[p].value_count;
      dst->props[p].value_cap = vc;
      if (vc > 0) {
        IREE_RETURN_IF_ERROR(
            loom_js_scratch_alloc(c, vc * sizeof(iree_string_view_t),
                                  (void**)&dst->props[p].value_raws));
        memcpy(dst->props[p].value_raws, src->props[p].value_raws,
               vc * sizeof(iree_string_view_t));
      } else {
        dst->props[p].value_raws = NULL;
      }
    }
  } else {
    dst->props = NULL;
    dst->prop_cap = 0;
  }
  if (src->required_count > 0) {
    dst->required_cap = src->required_count;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, src->required_count * sizeof(iree_string_view_t),
        (void**)&dst->required_keys));
    memcpy(dst->required_keys, src->required_keys,
           src->required_count * sizeof(iree_string_view_t));
  } else {
    dst->required_keys = NULL;
    dst->required_cap = 0;
  }
  if (src->add_schema_count > 0) {
    dst->add_schema_cap = src->add_schema_count;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, src->add_schema_count * sizeof(iree_string_view_t),
        (void**)&dst->add_schemas));
    memcpy(dst->add_schemas, src->add_schemas,
           src->add_schema_count * sizeof(iree_string_view_t));
  } else {
    dst->add_schemas = NULL;
    dst->add_schema_cap = 0;
  }
  if (src->items_schema_count > 0) {
    dst->items_schema_cap = src->items_schema_count;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, src->items_schema_count * sizeof(iree_string_view_t),
        (void**)&dst->items_schemas));
    memcpy(dst->items_schemas, src->items_schemas,
           src->items_schema_count * sizeof(iree_string_view_t));
  } else {
    dst->items_schemas = NULL;
    dst->items_schema_cap = 0;
  }
  if (src->prefix_count > 0) {
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, src->prefix_count * sizeof(iree_string_view_t*),
        (void**)&dst->prefix_raws));
    IREE_RETURN_IF_ERROR(
        loom_js_scratch_alloc(c, src->prefix_count * sizeof(uint16_t),
                              (void**)&dst->prefix_raw_counts));
    memcpy(dst->prefix_raw_counts, src->prefix_raw_counts,
           src->prefix_count * sizeof(uint16_t));
    for (uint16_t pi = 0; pi < src->prefix_count; ++pi) {
      if (src->prefix_raw_counts[pi] > 0) {
        IREE_RETURN_IF_ERROR(
            loom_js_scratch_alloc(c, 16u * sizeof(iree_string_view_t),
                                  (void**)&dst->prefix_raws[pi]));
        memcpy(dst->prefix_raws[pi], src->prefix_raws[pi],
               src->prefix_raw_counts[pi] * sizeof(iree_string_view_t));
      } else {
        dst->prefix_raws[pi] = NULL;
      }
    }
  } else {
    dst->prefix_raws = NULL;
    dst->prefix_raw_counts = NULL;
  }
  return iree_ok_status();
}

// Scratch-only DFA intersection emptiness check (does not consume runtime DFA
// slots or compiled state cap).
static LOOM_JS_COLD_OPT iree_status_t loom_js_dfas_disjoint(
    loom_js_compiler_t* c, uint16_t id_a, uint16_t id_b, bool* out_disjoint) {
  *out_disjoint = false;
  const loom_js_dfa_t* a = &c->dfas[id_a];
  const loom_js_dfa_t* b = &c->dfas[id_b];
  if (a->is_codepoint != b->is_codepoint) {
    return iree_ok_status();
  }
  if (a->states[a->start_state].accepting &&
      b->states[b->start_state].accepting) {
    return iree_ok_status();
  }
  typedef struct {
    uint16_t sa;
    uint16_t sb;
  } pair_t;
  if (!c->dfa_disj_q) {
    c->dfa_disj_q_cap = 64u;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, c->dfa_disj_q_cap * sizeof(pair_t), &c->dfa_disj_q));
    c->dfa_disj_ht_cap = 256u;
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, c->dfa_disj_ht_cap * sizeof(uint32_t), (void**)&c->dfa_disj_ht));
  }
  uint32_t q_cap = c->dfa_disj_q_cap;
  pair_t* q = (pair_t*)c->dfa_disj_q;
  uint32_t ht_cap = 256u;
  uint32_t* ht = c->dfa_disj_ht;
  memset(ht, 0xFF, ht_cap * sizeof(uint32_t));
  q[0] = (pair_t){a->start_state, b->start_state};
  ht[(uint32_t)(loom_js_pair_hash(a->start_state, b->start_state) &
                (ht_cap - 1u))] = 0;
  uint32_t q_cnt = 1u;
  for (uint32_t idx = 0; idx < q_cnt; ++idx) {
    const loom_js_dfa_state_t* sa = &a->states[q[idx].sa];
    const loom_js_dfa_state_t* sb = &b->states[q[idx].sb];
    uint16_t ia = 0, ib = 0;
    while (ia < sa->edge_count && ib < sb->edge_count) {
      IREE_RETURN_IF_ERROR(loom_js_count_dfa_work(c, 1));
      const loom_js_dfa_edge_t ea = a->edges[sa->edge_offset + ia];
      const loom_js_dfa_edge_t eb = b->edges[sb->edge_offset + ib];
      const uint32_t lo = ea.lo > eb.lo ? ea.lo : eb.lo;
      const uint32_t hi = ea.hi < eb.hi ? ea.hi : eb.hi;
      if (lo <= hi) {
        if (a->states[ea.target].accepting && b->states[eb.target].accepting) {
          *out_disjoint = false;
          return iree_ok_status();
        }
        const uint64_t h = loom_js_pair_hash(ea.target, eb.target);
        uint32_t mask = ht_cap - 1u;
        uint32_t slot = (uint32_t)(h & mask);
        bool seen = false;
        while (ht[slot] != UINT32_MAX) {
          const uint32_t cand = ht[slot];
          if (q[cand].sa == ea.target && q[cand].sb == eb.target) {
            seen = true;
            break;
          }
          slot = (slot + 1u) & mask;
        }
        if (!seen) {
          if (q_cnt >= 16384u) {
            *out_disjoint = false;
            return iree_ok_status();
          }
          if (q_cnt == q_cap) {
            uint32_t nc = q_cap * 2u;
            pair_t* nq = NULL;
            IREE_RETURN_IF_ERROR(
                loom_js_scratch_alloc(c, nc * sizeof(*nq), (void**)&nq));
            memcpy(nq, q, q_cnt * sizeof(*nq));
            c->dfa_disj_q = nq;
            c->dfa_disj_q_cap = nc;
            q = nq;
            q_cap = nc;
          }
          const uint32_t nid = q_cnt++;
          q[nid] = (pair_t){ea.target, eb.target};
          if (q_cnt * 2u >= ht_cap) {
            uint32_t new_ht_cap = ht_cap * 2u;
            uint32_t* new_ht = NULL;
            if (new_ht_cap > c->dfa_disj_ht_cap) {
              IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
                  c, new_ht_cap * sizeof(uint32_t), (void**)&new_ht));
              c->dfa_disj_ht = new_ht;
              c->dfa_disj_ht_cap = new_ht_cap;
            } else {
              new_ht = c->dfa_disj_ht;
            }
            memset(new_ht, 0xFF, new_ht_cap * sizeof(uint32_t));
            const uint32_t nmask = new_ht_cap - 1u;
            for (uint32_t s = 0; s < q_cnt; ++s) {
              const uint64_t sh = loom_js_pair_hash(q[s].sa, q[s].sb);
              uint32_t ns = (uint32_t)(sh & nmask);
              while (new_ht[ns] != UINT32_MAX) {
                ns = (ns + 1u) & nmask;
              }
              new_ht[ns] = s;
            }
            ht = new_ht;
            ht_cap = new_ht_cap;
          } else {
            ht[slot] = nid;
          }
        }
      }
      if (ea.hi < eb.hi) {
        ++ia;
      } else {
        ++ib;
      }
    }
  }
  *out_disjoint = true;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT uint16_t
loom_js_compiler_deref(const loom_js_compiler_t* c, uint16_t node_id) {
  for (uint32_t step = 0; step < c->node_count; ++step) {
    if (c->nodes[node_id].kind != LOOM_JS_NODE_REF) {
      return node_id;
    }
    node_id = c->nodes[node_id].u.ref.target_node;
  }
  return node_id;
}

static LOOM_JS_COLD_OPT bool loom_js_dfa_accepts_bytes_view(
    const loom_js_dfa_t* dfa, iree_string_view_t s) {
  uint16_t state = dfa->start_state;
  for (iree_host_size_t i = 0; i < s.size; ++i) {
    const uint8_t b = (uint8_t)s.data[i];
    const loom_js_dfa_state_t* st = &dfa->states[state];
    const loom_js_dfa_edge_t* edges = dfa->edges + st->edge_offset;
    uint16_t lo = 0, hi = st->edge_count;
    bool found = false;
    while (lo < hi) {
      uint16_t mid = (uint16_t)(lo + (hi - lo) / 2u);
      if (b < edges[mid].lo) {
        hi = mid;
      } else if (b > edges[mid].hi) {
        lo = (uint16_t)(mid + 1u);
      } else {
        state = edges[mid].target;
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return dfa->states[state].accepting != 0;
}

static LOOM_JS_COLD_OPT bool loom_js_try_parse_decimal(iree_string_view_t lit,
                                                       const char* label,
                                                       loom_js_dec_t* out) {
  iree_status_t st = loom_js_parse_decimal(lit, label, out);
  if (iree_status_is_ok(st)) {
    return true;
  }
  iree_status_ignore(st);
  return false;
}

// Checks whether a canonical JSON literal |lit| can match compiled node
// |other_id| (used for pairwise oneOf disjointness checks on enum branches).
static LOOM_JS_COLD_OPT iree_status_t
loom_js_lit_matches_node(loom_js_compiler_t* c, iree_string_view_t lit,
                         uint16_t other_id, uint32_t depth, bool* out_matches) {
  *out_matches = false;
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  if (depth >= 16u || ++c->disjoint_work > LOOM_JS_CAP_DISJOINT_WORK) {
    if (c->disjoint_work > LOOM_JS_CAP_DISJOINT_WORK) {
      c->disjoint_work_exhausted = true;
    }
    *out_matches = true;
    return iree_ok_status();
  }
  const uint16_t nid = loom_js_compiler_deref(c, other_id);
  const loom_js_node_t* nb = &c->nodes[nid];
  if (nb->kind == LOOM_JS_NODE_ANY) {
    *out_matches = true;
    return iree_ok_status();
  }
  if (nb->kind == LOOM_JS_NODE_ANYOF) {
    for (uint16_t i = 0; i < nb->u.anyof.count && !*out_matches; ++i) {
      IREE_RETURN_IF_ERROR(loom_js_lit_matches_node(
          c, lit, nb->u.anyof.branches[i], depth + 1u, out_matches));
    }
    return iree_ok_status();
  }
  if (nb->kind == LOOM_JS_NODE_ENUM) {
    *out_matches =
        loom_js_dfa_accepts_bytes_view(&c->dfas[nb->u.dfa_leaf.dfa_id], lit);
    return iree_ok_status();
  }
  const char c0 = lit.size ? lit.data[0] : '\0';
  if (c0 == 'n') {
    *out_matches = (nb->kind == LOOM_JS_NODE_NULL);
  } else if (c0 == 't' || c0 == 'f') {
    *out_matches = (nb->kind == LOOM_JS_NODE_BOOL);
  } else if (c0 == '"') {
    if (nb->kind == LOOM_JS_NODE_STRING) {
      IREE_RETURN_IF_ERROR(loom_js_string_literal_matches(
          c, lit, nb->u.string.min_length, nb->u.string.max_length,
          nb->u.string.dfa_id, out_matches));
    }
  } else if (c0 == '-' || (c0 >= '0' && c0 <= '9')) {
    if (nb->kind == LOOM_JS_NODE_NUMBER) {
      *out_matches = true;
    } else if (nb->kind == LOOM_JS_NODE_INT_UNBOUNDED) {
      loom_js_dec_t dv;
      if (loom_js_try_parse_decimal(lit, "enum", &dv)) {
        *out_matches = (dv.frac_len == 0);
      } else {
        *out_matches = true;
      }
    } else if (nb->kind == LOOM_JS_NODE_INT_DFA) {
      const loom_js_dfa_t* ndfa = &c->dfas[nb->u.dfa_leaf.dfa_id];
      if (loom_js_dfa_accepts_bytes_view(ndfa, lit)) {
        *out_matches = true;
      } else {
        loom_js_dec_t dv;
        if (loom_js_try_parse_decimal(lit, "enum", &dv) && dv.frac_len == 0) {
          char ibuf[32];
          size_t wp = 0;
          if (dv.neg && dv.int_len <= sizeof(ibuf) - 2u) {
            ibuf[wp++] = '-';
          }
          if (wp + dv.int_len <= sizeof(ibuf)) {
            memcpy(ibuf + wp, dv.int_d, dv.int_len);
            wp += dv.int_len;
            *out_matches = loom_js_dfa_accepts_bytes_view(
                ndfa, iree_make_string_view(ibuf, wp));
          }
        }
      }
    }
  } else if (c0 == '[') {
    *out_matches = (nb->kind == LOOM_JS_NODE_ARRAY);
  } else if (c0 == '{') {
    *out_matches = (nb->kind == LOOM_JS_NODE_OBJECT);
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_enum_dfs_overlaps(
    loom_js_compiler_t* c, const loom_js_dfa_t* enum_dfa, uint16_t other_id,
    uint32_t depth, bool* out_overlaps) {
  *out_overlaps = false;
  enum { LOOM_JS_ENUM_MAX_DEPTH = 4096u };
  if (!c->enum_dfs_buf) {
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(c, LOOM_JS_ENUM_MAX_DEPTH,
                                               (void**)&c->enum_dfs_buf));
  }
  if (!c->enum_dfs_frames) {
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, (LOOM_JS_ENUM_MAX_DEPTH + 1u) * sizeof(*c->enum_dfs_frames),
        (void**)&c->enum_dfs_frames));
  }
  char* buf = c->enum_dfs_buf;
  loom_js_enum_dfs_frame_t* frames = c->enum_dfs_frames;

  uint32_t visited_lits = 0;
  uint32_t sp = 0;
  if (enum_dfa->states[enum_dfa->start_state].accepting) {
    if (++visited_lits > LOOM_JS_CAP_ENUM_LITERALS) {
      *out_overlaps = true;
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_js_lit_matches_node(
        c, iree_string_view_empty(), other_id, depth, out_overlaps));
    if (*out_overlaps) {
      return iree_ok_status();
    }
  }
  frames[sp++] = (loom_js_enum_dfs_frame_t){
      .state = enum_dfa->start_state, .edge_idx = 0, .len = 0};
  while (sp > 0 && !*out_overlaps) {
    IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
    loom_js_enum_dfs_frame_t* top = &frames[sp - 1];
    const loom_js_dfa_state_t* st = &enum_dfa->states[top->state];
    if (top->edge_idx >= st->edge_count) {
      --sp;
      continue;
    }
    const loom_js_dfa_edge_t edge =
        enum_dfa->edges[st->edge_offset + top->edge_idx++];
    const uint16_t next_len = (uint16_t)(top->len + 1u);
    if (next_len > LOOM_JS_ENUM_MAX_DEPTH || edge.lo != edge.hi) {
      *out_overlaps = true;
      return iree_ok_status();
    }
    buf[top->len] = (char)edge.lo;
    if (enum_dfa->states[edge.target].accepting) {
      if (++visited_lits > LOOM_JS_CAP_ENUM_LITERALS) {
        *out_overlaps = true;
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(
          loom_js_lit_matches_node(c, iree_make_string_view(buf, next_len),
                                   other_id, depth, out_overlaps));
      if (*out_overlaps) {
        return iree_ok_status();
      }
    }
    frames[sp++] = (loom_js_enum_dfs_frame_t){
        .state = edge.target, .edge_idx = 0, .len = next_len};
  }
  return iree_ok_status();
}

// Maps a compiled node kind to its JSON Schema primitive type family mask.
static LOOM_JS_COLD_OPT uint8_t
loom_js_node_type_family(loom_js_node_kind_t k) {
  switch (k) {
    case LOOM_JS_NODE_NULL:
      return LOOM_JS_TYPE_NULL;
    case LOOM_JS_NODE_BOOL:
      return LOOM_JS_TYPE_BOOL;
    case LOOM_JS_NODE_STRING:
      return LOOM_JS_TYPE_STR;
    case LOOM_JS_NODE_INT_UNBOUNDED:
    case LOOM_JS_NODE_INT_DFA:
    case LOOM_JS_NODE_NUMBER:
      return LOOM_JS_TYPE_NUM;
    case LOOM_JS_NODE_ARRAY:
      return LOOM_JS_TYPE_ARR;
    case LOOM_JS_NODE_OBJECT:
      return LOOM_JS_TYPE_OBJ;
    default:
      return LOOM_JS_TYPE_ALL;
  }
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_nodes_provably_disjoint(
    loom_js_compiler_t* c, uint16_t id_a, uint16_t id_b, uint32_t depth,
    bool* out_disjoint);

static LOOM_JS_COLD_OPT iree_status_t loom_js_nodes_provably_disjoint_uncached(
    loom_js_compiler_t* c, uint16_t id_a, uint16_t id_b, uint32_t depth,
    bool* out_disjoint) {
  *out_disjoint = false;
  const loom_js_node_t* na = &c->nodes[id_a];
  const loom_js_node_t* nb = &c->nodes[id_b];

  if (na->kind == LOOM_JS_NODE_ANYOF) {
    for (uint16_t i = 0; i < na->u.anyof.count; ++i) {
      bool sub_dis = false;
      IREE_RETURN_IF_ERROR(loom_js_nodes_provably_disjoint(
          c, na->u.anyof.branches[i], id_b, depth + 1u, &sub_dis));
      if (!sub_dis) {
        return iree_ok_status();
      }
    }
    *out_disjoint = true;
    return iree_ok_status();
  }
  if (nb->kind == LOOM_JS_NODE_ANYOF) {
    for (uint16_t j = 0; j < nb->u.anyof.count; ++j) {
      bool sub_dis = false;
      IREE_RETURN_IF_ERROR(loom_js_nodes_provably_disjoint(
          c, id_a, nb->u.anyof.branches[j], depth + 1u, &sub_dis));
      if (!sub_dis) {
        return iree_ok_status();
      }
    }
    *out_disjoint = true;
    return iree_ok_status();
  }

  if (na->kind == LOOM_JS_NODE_ENUM && nb->kind == LOOM_JS_NODE_ENUM) {
    return loom_js_dfas_disjoint(c, na->u.dfa_leaf.dfa_id,
                                 nb->u.dfa_leaf.dfa_id, out_disjoint);
  }
  if (na->kind == LOOM_JS_NODE_ENUM || nb->kind == LOOM_JS_NODE_ENUM) {
    const uint16_t eid = (na->kind == LOOM_JS_NODE_ENUM)
                             ? na->u.dfa_leaf.dfa_id
                             : nb->u.dfa_leaf.dfa_id;
    const uint16_t oid = (na->kind == LOOM_JS_NODE_ENUM) ? id_b : id_a;
    bool overlaps = false;
    IREE_RETURN_IF_ERROR(loom_js_enum_dfs_overlaps(c, &c->dfas[eid], oid,
                                                   depth + 1u, &overlaps));
    *out_disjoint = !overlaps;
    return iree_ok_status();
  }

  if (na->kind == LOOM_JS_NODE_ANY || nb->kind == LOOM_JS_NODE_ANY) {
    return iree_ok_status();
  }

  const uint8_t ta = loom_js_node_type_family(na->kind);
  const uint8_t tb = loom_js_node_type_family(nb->kind);
  if ((ta & tb) == 0) {
    *out_disjoint = true;
    return iree_ok_status();
  }

  if (na->kind == LOOM_JS_NODE_STRING && nb->kind == LOOM_JS_NODE_STRING) {
    if (na->u.string.max_length < nb->u.string.min_length ||
        nb->u.string.max_length < na->u.string.min_length) {
      *out_disjoint = true;
      return iree_ok_status();
    }
    if (na->u.string.dfa_id != LOOM_JS_NO_DFA &&
        nb->u.string.dfa_id != LOOM_JS_NO_DFA) {
      return loom_js_dfas_disjoint(c, na->u.string.dfa_id, nb->u.string.dfa_id,
                                   out_disjoint);
    }
    return iree_ok_status();
  }

  if (na->kind == LOOM_JS_NODE_INT_DFA && nb->kind == LOOM_JS_NODE_INT_DFA) {
    return loom_js_dfas_disjoint(c, na->u.dfa_leaf.dfa_id,
                                 nb->u.dfa_leaf.dfa_id, out_disjoint);
  }

  if (na->kind == LOOM_JS_NODE_ARRAY && nb->kind == LOOM_JS_NODE_ARRAY) {
    const uint32_t max_a =
        na->u.array.has_rest ? na->u.array.max_items : na->u.array.prefix_count;
    const uint32_t max_b =
        nb->u.array.has_rest ? nb->u.array.max_items : nb->u.array.prefix_count;
    if (max_a < nb->u.array.min_items || max_b < na->u.array.min_items) {
      *out_disjoint = true;
      return iree_ok_status();
    }
    const uint32_t common_req = na->u.array.min_items < nb->u.array.min_items
                                    ? na->u.array.min_items
                                    : nb->u.array.min_items;
    const uint32_t limit = common_req < 16u ? common_req : 16u;
    for (uint32_t k = 0; k < limit; ++k) {
      uint16_t ea = LOOM_JS_NO_NODE;
      if (k < na->u.array.prefix_count) {
        ea = na->u.array.prefix_nodes[k];
      } else if (na->u.array.has_rest) {
        ea = na->u.array.rest_node;
      }
      uint16_t eb = LOOM_JS_NO_NODE;
      if (k < nb->u.array.prefix_count) {
        eb = nb->u.array.prefix_nodes[k];
      } else if (nb->u.array.has_rest) {
        eb = nb->u.array.rest_node;
      }
      if (ea != LOOM_JS_NO_NODE && eb != LOOM_JS_NO_NODE) {
        bool elem_dis = false;
        IREE_RETURN_IF_ERROR(
            loom_js_nodes_provably_disjoint(c, ea, eb, depth + 1u, &elem_dis));
        if (elem_dis) {
          *out_disjoint = true;
          return iree_ok_status();
        }
      }
    }
    return iree_ok_status();
  }

  if (na->kind == LOOM_JS_NODE_OBJECT && nb->kind == LOOM_JS_NODE_OBJECT) {
    const iree_string_view_t* ka =
        (id_a < c->obj_prop_keys_cap) ? c->obj_prop_keys[id_a] : NULL;
    const iree_string_view_t* kb =
        (id_b < c->obj_prop_keys_cap) ? c->obj_prop_keys[id_b] : NULL;
    if ((na->u.object.prop_count > 0 && !ka) ||
        (nb->u.object.prop_count > 0 && !kb)) {
      return iree_ok_status();
    }
    // Check 1: Closed object A missing a required key of B (or vice versa).
    if (na->u.object.add_mode == LOOM_JS_ADD_FALSE) {
      for (uint16_t j = 0; j < nb->u.object.prop_count; ++j) {
        if (!nb->u.object.props[j].required) {
          continue;
        }
        bool in_a = false;
        for (uint16_t i = 0; i < na->u.object.prop_count; ++i) {
          if (iree_string_view_equal(ka[i], kb[j])) {
            in_a = true;
            break;
          }
        }
        if (!in_a) {
          *out_disjoint = true;
          return iree_ok_status();
        }
      }
    }
    if (nb->u.object.add_mode == LOOM_JS_ADD_FALSE) {
      for (uint16_t i = 0; i < na->u.object.prop_count; ++i) {
        if (!na->u.object.props[i].required) {
          continue;
        }
        bool in_b = false;
        for (uint16_t j = 0; j < nb->u.object.prop_count; ++j) {
          if (iree_string_view_equal(ka[i], kb[j])) {
            in_b = true;
            break;
          }
        }
        if (!in_b) {
          *out_disjoint = true;
          return iree_ok_status();
        }
      }
    }
    // Check 2: Shared required property whose value schemas are disjoint.
    for (uint16_t i = 0; i < na->u.object.prop_count; ++i) {
      if (!na->u.object.props[i].required) {
        continue;
      }
      for (uint16_t j = 0; j < nb->u.object.prop_count; ++j) {
        if (!nb->u.object.props[j].required) {
          continue;
        }
        if (iree_string_view_equal(ka[i], kb[j])) {
          bool prop_dis = false;
          IREE_RETURN_IF_ERROR(loom_js_nodes_provably_disjoint(
              c, na->u.object.props[i].val_node, nb->u.object.props[j].val_node,
              depth + 1u, &prop_dis));
          if (prop_dis) {
            *out_disjoint = true;
            return iree_ok_status();
          }
        }
      }
    }
    return iree_ok_status();
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_nodes_provably_disjoint(
    loom_js_compiler_t* c, uint16_t id_a, uint16_t id_b, uint32_t depth,
    bool* out_disjoint) {
  *out_disjoint = false;
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  if (depth >= 16u || ++c->disjoint_work > LOOM_JS_CAP_DISJOINT_WORK) {
    if (c->disjoint_work > LOOM_JS_CAP_DISJOINT_WORK) {
      c->disjoint_work_exhausted = true;
    }
    return iree_ok_status();
  }
  id_a = loom_js_compiler_deref(c, id_a);
  id_b = loom_js_compiler_deref(c, id_b);
  if (id_a == id_b) {
    return iree_ok_status();
  }
  if (!c->disjoint_memo) {
    enum { LOOM_JS_DISJOINT_MEMO_CAP = 8192u };
    IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
        c, LOOM_JS_DISJOINT_MEMO_CAP * sizeof(*c->disjoint_memo),
        (void**)&c->disjoint_memo));
    memset(c->disjoint_memo, 0,
           LOOM_JS_DISJOINT_MEMO_CAP * sizeof(*c->disjoint_memo));
    c->disjoint_memo_cap = LOOM_JS_DISJOINT_MEMO_CAP;
  }
  const uint16_t lo = id_a < id_b ? id_a : id_b;
  const uint16_t hi = id_a < id_b ? id_b : id_a;
  const uint32_t key_plus1 = (((uint32_t)lo << 16) | (uint32_t)hi) + 1u;
  const uint32_t mask = c->disjoint_memo_cap - 1u;
  uint32_t slot = ((key_plus1 * 2654435761u) >> 19) & mask;
  for (uint32_t probe = 0; probe < c->disjoint_memo_cap; ++probe) {
    const loom_js_disjoint_memo_entry_t* e = &c->disjoint_memo[slot];
    if (e->key_plus1 == 0) {
      break;
    }
    if (e->key_plus1 == key_plus1) {
      if (e->status == 1u) {
        *out_disjoint = true;
        return iree_ok_status();
      }
      if (e->status == 2u && depth >= e->fail_depth) {
        return iree_ok_status();
      }
      break;
    }
    slot = (slot + 1u) & mask;
  }

  const bool prev_exhausted = c->disjoint_work_exhausted;
  c->disjoint_work_exhausted = false;
  bool result = false;
  iree_status_t st =
      loom_js_nodes_provably_disjoint_uncached(c, id_a, id_b, depth, &result);
  const bool hit_exhausted = c->disjoint_work_exhausted;
  c->disjoint_work_exhausted = prev_exhausted || hit_exhausted;
  IREE_RETURN_IF_ERROR(st);
  if (!hit_exhausted) {
    loom_js_disjoint_memo_entry_t* write_slot = NULL;
    uint32_t wslot = ((key_plus1 * 2654435761u) >> 19) & mask;
    for (uint32_t probe = 0; probe < c->disjoint_memo_cap; ++probe) {
      loom_js_disjoint_memo_entry_t* e = &c->disjoint_memo[wslot];
      if (e->key_plus1 == 0 || e->key_plus1 == key_plus1) {
        write_slot = e;
        break;
      }
      wslot = (wslot + 1u) & mask;
    }
    if (write_slot) {
      if (write_slot->key_plus1 != key_plus1) {
        write_slot->key_plus1 = key_plus1;
        write_slot->status = result ? 1u : 2u;
        write_slot->fail_depth = (uint8_t)depth;
      } else if (result) {
        write_slot->status = 1u;
      } else if (write_slot->status != 1u) {
        if (write_slot->status != 2u || depth < write_slot->fail_depth) {
          write_slot->fail_depth = (uint8_t)depth;
        }
        write_slot->status = 2u;
      }
    }
  }
  *out_disjoint = result;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_verify_oneof_disjoint(
    loom_js_compiler_t* c, const uint16_t* branches, uint16_t count) {
  c->disjoint_work_exhausted = false;
  for (uint16_t i = 0; i < count; ++i) {
    for (uint16_t j = (uint16_t)(i + 1u); j < count; ++j) {
      bool disjoint = false;
      IREE_RETURN_IF_ERROR(loom_js_nodes_provably_disjoint(
          c, branches[i], branches[j], 0, &disjoint));
      if (!disjoint) {
        if (c->disjoint_work_exhausted) {
          return loom_js_fail_cap(
              c, "oneOf pairwise disjointness check exceeds work budget");
        }
        return loom_js_invalid(
            "oneOf branches are not provably pairwise disjoint");
      }
    }
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_lower_merged_body(
    loom_js_compiler_t* c, loom_js_merged_t* m, uint16_t slot_id);

static LOOM_JS_COLD_OPT iree_status_t loom_js_lower_merged(
    loom_js_compiler_t* c, loom_js_merged_t* m, uint16_t slot_id) {
  if (c->compile_depth >= LOOM_JS_MAX_COMPILE_DEPTH) {
    return loom_js_invalid(
        "json_schema recursion depth exceeds max limit (128)");
  }
  ++c->compile_depth;
  iree_status_t st = loom_js_lower_merged_body(c, m, slot_id);
  --c->compile_depth;
  return st;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_lower_merged_body(
    loom_js_compiler_t* c, loom_js_merged_t* m, uint16_t slot_id) {
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  if (m->is_false) {
    return loom_js_unsat("unsatisfiable 'false' schema");
  }
  // Handle anyOf/oneOf before enum narrowing so branching + enum distribute.
  if (m->has_anyof_kw && m->anyof_group_count > 0) {
    uint64_t prod = 1;
    for (uint16_t gi = 0; gi < m->anyof_group_count; ++gi) {
      if (m->anyof_counts[gi] > LOOM_JS_MAX_ACTIVE_STATES) {
        return loom_js_invalid("anyOf/oneOf exceeds MAX_ACTIVE_STATES (64)");
      }
      prod *= (uint64_t)m->anyof_counts[gi];
      if (m->anyof_group_count > 1 && prod > LOOM_JS_CAP_ANYOF_PRODUCT) {
        return loom_js_fail_cap(
            c, "json_schema anyOf/allOf cross-product exceeds branch cap");
      }
    }
    const uint16_t g0_cnt = m->anyof_counts[0];
    const bool g0_is_oneof = m->anyof_is_oneof && m->anyof_is_oneof[0];
    bool has_extra = m->has_enum || m->has_explicit_type || m->has_properties ||
                     m->required_count > 0 ||
                     m->add_mode != LOOM_JS_ADD_UNSET || m->has_items_kw ||
                     m->has_string_kw || m->has_num_kw ||
                     m->anyof_group_count > 1;
    uint16_t* b_nodes = NULL;
    IREE_RETURN_IF_ERROR(
        loom_js_runtime_alloc(c, g0_cnt * sizeof(uint16_t), (void**)&b_nodes));
    uint16_t valid_cnt = 0;
    if (!has_extra) {
      for (uint16_t i = 0; i < g0_cnt; ++i) {
        loom_js_ast_t* bast = NULL;
        IREE_RETURN_IF_ERROR(loom_js_parse_ast(c, m->anyof_raws[0][i], &bast));
        uint16_t sub_id = LOOM_JS_NO_NODE;
        iree_status_t st = loom_js_compile_ast(c, bast, &sub_id);
        if (!iree_status_is_ok(st)) {
          if (iree_status_is_failed_precondition(st)) {
            iree_status_ignore(st);
            continue;
          }
          return st;
        }
        b_nodes[valid_cnt++] = sub_id;
      }
    } else {
      for (uint16_t i = 0; i < g0_cnt; ++i) {
        if (++c->anyof_attempts > LOOM_JS_CAP_ANYOF_ATTEMPTS) {
          return loom_js_fail_cap(
              c, "json_schema exceeds anyOf/allOf branch attempt cap");
        }
        loom_js_merged_t sub_m;
        IREE_RETURN_IF_ERROR(loom_js_clone_merged(c, m, &sub_m));
        loom_js_ast_t* bast = NULL;
        IREE_RETURN_IF_ERROR(loom_js_parse_ast(c, m->anyof_raws[0][i], &bast));
        bool pushed = false;
        IREE_RETURN_IF_ERROR(loom_js_push_compile_frame(c, bast, &pushed));
        iree_status_t st = loom_js_merge_into(c, bast, &sub_m);
        if (pushed) {
          --c->stack_depth;
        }
        if (!iree_status_is_ok(st)) {
          if (iree_status_is_failed_precondition(st)) {
            iree_status_ignore(st);
            continue;
          }
          return st;
        }
        uint16_t sub_id = LOOM_JS_NO_NODE;
        IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &sub_id));
        st = loom_js_lower_merged(c, &sub_m, sub_id);
        if (!iree_status_is_ok(st)) {
          if (iree_status_is_failed_precondition(st)) {
            iree_status_ignore(st);
            continue;
          }
          return st;
        }
        b_nodes[valid_cnt++] = sub_id;
      }
    }
    if (!valid_cnt) {
      return loom_js_unsat(
          "anyOf/oneOf/allOf intersection left zero satisfiable branches");
    }
    if (g0_is_oneof && valid_cnt >= 2) {
      IREE_RETURN_IF_ERROR(
          loom_js_verify_oneof_disjoint(c, b_nodes, valid_cnt));
    }
    if (valid_cnt == 1) {
      c->nodes[slot_id].kind = LOOM_JS_NODE_REF;
      c->nodes[slot_id].u.ref.target_node = b_nodes[0];
      return iree_ok_status();
    }
    c->nodes[slot_id].kind = LOOM_JS_NODE_ANYOF;
    c->nodes[slot_id].u.anyof.count = valid_cnt;
    c->nodes[slot_id].u.anyof.branches = b_nodes;
    return iree_ok_status();
  }

  if (m->has_enum) {
    uint8_t filter_tm = m->has_explicit_type ? m->type_mask : LOOM_JS_TYPE_ALL;
    uint16_t keep = 0;
    for (uint16_t i = 0; i < m->enum_count; ++i) {
      const uint8_t em = m->enum_type_masks[i];
      if ((em & filter_tm) == 0) {
        continue;
      }
      if ((em & (LOOM_JS_TYPE_INT | LOOM_JS_TYPE_NUM)) &&
          (m->has_dec_lo || m->has_dec_hi)) {
        loom_js_dec_t dv;
        iree_status_t st = loom_js_parse_decimal(m->enum_canon[i], "enum", &dv);
        if (!iree_status_is_ok(st)) {
          iree_status_ignore(st);
          continue;
        }
        if (m->has_dec_lo) {
          const int c_lo = loom_js_dec_cmp(&dv, &m->dec_lo);
          if (c_lo < 0 || (c_lo == 0 && m->dec_lo_excl)) {
            continue;
          }
        }
        if (m->has_dec_hi) {
          const int c_hi = loom_js_dec_cmp(&dv, &m->dec_hi);
          if (c_hi > 0 || (c_hi == 0 && m->dec_hi_excl)) {
            continue;
          }
        }
      }
      if ((em & LOOM_JS_TYPE_STR) && m->has_string_kw) {
        if (m->min_length > m->max_length) {
          continue;
        }
        bool str_match = false;
        IREE_RETURN_IF_ERROR(loom_js_string_literal_matches(
            c, m->enum_canon[i], m->min_length, m->max_length, m->string_dfa_id,
            &str_match));
        if (!str_match) {
          continue;
        }
      }
      m->enum_canon[keep] = m->enum_canon[i];
      m->enum_type_masks[keep] = em;
      ++keep;
    }
    if (!keep) {
      return loom_js_unsat(
          "enum values conflict with schema type or sibling bounds");
    }
    uint16_t dfa_id = LOOM_JS_NO_DFA;
    IREE_RETURN_IF_ERROR(
        loom_js_compile_enum_dfa(c, m->enum_canon, keep, &dfa_id));
    c->nodes[slot_id].kind = LOOM_JS_NODE_ENUM;
    c->nodes[slot_id].u.dfa_leaf.dfa_id = dfa_id;
    return iree_ok_status();
  }

  // Determine effective type_mask when "type" is explicit or inferred.
  uint8_t tm = m->type_mask;
  if (!m->has_explicit_type) {
    if (m->has_properties || m->required_count > 0 ||
        m->add_mode != LOOM_JS_ADD_UNSET) {
      tm = LOOM_JS_TYPE_OBJ;
    } else if (m->has_items_kw) {
      tm = LOOM_JS_TYPE_ARR;
    } else if (m->has_string_kw) {
      tm = LOOM_JS_TYPE_STR;
    } else if (m->has_num_kw) {
      tm = m->has_int_fmt ? LOOM_JS_TYPE_INT : LOOM_JS_TYPE_NUM;
    } else {
      c->nodes[slot_id].kind = LOOM_JS_NODE_ANY;
      return iree_ok_status();
    }
  }

  // Since NUMBER encompasses INTEGER, if both NUM and INT are set without
  // integer-specific DFA distinction needed when NUM is also permitted,
  // collapse INT into NUM.
  if ((tm & LOOM_JS_TYPE_NUM) && (tm & LOOM_JS_TYPE_INT)) {
    tm &= ~LOOM_JS_TYPE_INT;
  }

  uint8_t single_types[7];
  uint16_t type_cnt = 0;
  static const uint8_t kOrder[7] = {
      LOOM_JS_TYPE_OBJ, LOOM_JS_TYPE_ARR,  LOOM_JS_TYPE_STR, LOOM_JS_TYPE_INT,
      LOOM_JS_TYPE_NUM, LOOM_JS_TYPE_BOOL, LOOM_JS_TYPE_NULL};
  for (int i = 0; i < 7; ++i) {
    if (tm & kOrder[i]) {
      single_types[type_cnt++] = kOrder[i];
    }
  }
  if (type_cnt == 0) {
    return loom_js_unsat("empty JSON Schema type set");
  }
  if (type_cnt == 1) {
    return loom_js_lower_merged_single(c, m, single_types[0], slot_id);
  }
  uint16_t* branches = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_runtime_alloc(c, type_cnt * sizeof(uint16_t), (void**)&branches));
  uint16_t valid_cnt = 0;
  for (uint16_t i = 0; i < type_cnt; ++i) {
    uint16_t bslot = LOOM_JS_NO_NODE;
    IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &bslot));
    iree_status_t st =
        loom_js_lower_merged_single(c, m, single_types[i], bslot);
    if (!iree_status_is_ok(st)) {
      if (iree_status_is_failed_precondition(st)) {
        iree_status_ignore(st);
        continue;
      }
      return st;
    }
    branches[valid_cnt++] = bslot;
  }
  if (!valid_cnt) {
    return loom_js_unsat("no schema types remain satisfiable");
  }
  if (valid_cnt == 1) {
    c->nodes[slot_id].kind = LOOM_JS_NODE_REF;
    c->nodes[slot_id].u.ref.target_node = branches[0];
    return iree_ok_status();
  }
  c->nodes[slot_id].kind = LOOM_JS_NODE_ANYOF;
  c->nodes[slot_id].u.anyof.count = valid_cnt;
  c->nodes[slot_id].u.anyof.branches = branches;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_compile_raw_list(loom_js_compiler_t* c, const iree_string_view_t* raws,
                         uint16_t count, uint16_t* out_node_id) {
  if (count == 1) {
    loom_js_ast_t* a = NULL;
    IREE_RETURN_IF_ERROR(loom_js_parse_ast(c, raws[0], &a));
    return loom_js_compile_ast(c, a, out_node_id);
  }
  loom_js_merged_t m = {0};
  m.string_dfa_id = LOOM_JS_NO_DFA;
  m.max_length = UINT32_MAX;
  m.max_items = UINT32_MAX;
  for (uint16_t i = 0; i < count; ++i) {
    loom_js_ast_t* a = NULL;
    IREE_RETURN_IF_ERROR(loom_js_parse_ast(c, raws[i], &a));
    bool pushed = false;
    IREE_RETURN_IF_ERROR(loom_js_push_compile_frame(c, a, &pushed));
    iree_status_t st = loom_js_merge_into(c, a, &m);
    if (pushed) {
      --c->stack_depth;
    }
    IREE_RETURN_IF_ERROR(st);
  }
  uint16_t nid = LOOM_JS_NO_NODE;
  IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &nid));
  IREE_RETURN_IF_ERROR(loom_js_lower_merged(c, &m, nid));
  *out_node_id = nid;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_compile_ast(
    loom_js_compiler_t* c, loom_js_ast_t* ast, uint16_t* out_node_id) {
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  for (uint32_t i = 0; i < c->node_cache_count; ++i) {
    if (c->node_cache[i].ast == ast) {
      // If active on stack, verify container crossed!
      for (uint32_t j = 0; j < c->stack_depth; ++j) {
        if (c->stack[j].ast == ast && !c->stack[j].crossed_container) {
          return loom_js_invalid("unguarded cyclic schema $ref");
        }
      }
      *out_node_id = c->node_cache[i].node_id;
      return iree_ok_status();
    }
  }

  uint16_t slot = LOOM_JS_NO_NODE;
  IREE_RETURN_IF_ERROR(loom_js_alloc_node(c, &slot));
  IREE_RETURN_IF_ERROR(
      loom_js_grow_scratch(c, (void**)&c->node_cache, c->node_cache_count,
                           &c->node_cache_cap, sizeof(*c->node_cache)));
  const uint32_t cache_idx = c->node_cache_count++;
  c->node_cache[cache_idx] =
      (loom_js_node_cache_entry_t){.ast = ast, .node_id = slot};

  bool pushed = false;
  IREE_RETURN_IF_ERROR(loom_js_push_compile_frame(c, ast, &pushed));

  iree_status_t st = iree_ok_status();
  if (!ast->is_bool && ast->has_ref && !ast->all_of_count &&
      !ast->any_of_count && !ast->one_of_count && !ast->has_type &&
      !ast->has_properties && !ast->has_enum && !ast->has_items &&
      !ast->has_prefix_items && !ast->has_min_length && !ast->has_max_length &&
      !ast->has_pattern && !ast->has_format && !ast->has_min_num &&
      !ast->has_max_num && !ast->has_excl_min_num && !ast->has_excl_max_num &&
      ast->add_mode == LOOM_JS_ADD_UNSET && ast->required_count == 0) {
    // Pure $ref alias -> LOOM_JS_NODE_REF handles guarded recursive references!
    loom_js_ast_t* tgt_ast = NULL;
    st = loom_js_resolve_ref_ast(c, ast, &tgt_ast);
    uint16_t tgt_id = LOOM_JS_NO_NODE;
    if (iree_status_is_ok(st)) {
      st = loom_js_compile_ast(c, tgt_ast, &tgt_id);
    }
    if (iree_status_is_ok(st)) {
      c->nodes[slot].kind = LOOM_JS_NODE_REF;
      c->nodes[slot].u.ref.target_node = tgt_id;
    }
  } else {
    loom_js_merged_t m = {0};
    m.string_dfa_id = LOOM_JS_NO_DFA;
    m.max_length = UINT32_MAX;
    m.max_items = UINT32_MAX;
    st = loom_js_merge_into(c, ast, &m);
    if (iree_status_is_ok(st)) {
      st = loom_js_lower_merged(c, &m, slot);
    }
  }
  if (pushed) {
    --c->stack_depth;
  }
  if (!iree_status_is_ok(st)) {
    c->node_cache[cache_idx].ast = NULL;
    return st;
  }
  *out_node_id = slot;
  return iree_ok_status();
}

// Static program checks:
// 1. Bottom-up finite satisfiability & min_depth <=
// LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH
//    (rejects mandatory-recursion cycles with no base case).
// 2. Container-crossing and cyclic anyOf thread fanout bound
//    (<= LOOM_JS_MAX_ACTIVE_STATES), allowing pairwise-discriminated unions.
static LOOM_JS_COLD_OPT uint16_t
loom_js_deref_node_ro(const loom_js_program_t* p, uint16_t node_id) {
  for (uint32_t step = 0; step < p->node_count; ++step) {
    if (p->nodes[node_id].kind != LOOM_JS_NODE_REF) {
      return node_id;
    }
    node_id = p->nodes[node_id].u.ref.target_node;
  }
  return node_id;
}

static LOOM_JS_COLD_OPT bool loom_js_obj_prop0_keys_equal(
    const loom_js_program_t* p, uint16_t trie_a, uint16_t trie_b) {
  uint16_t ta = trie_a, tb = trie_b;
  for (uint32_t step = 0; step <= p->trie_node_count; ++step) {
    const loom_js_key_trie_node_t* na = &p->trie_nodes[ta];
    const loom_js_key_trie_node_t* nb = &p->trie_nodes[tb];
    bool has_a = false, has_b = false;
    uint8_t ba = 0, bb = 0;
    uint16_t next_a = 0, next_b = 0;
    for (uint16_t e = 0; e < na->edge_count; ++e) {
      const loom_js_key_trie_edge_t* ed = &p->trie_edges[na->edge_offset + e];
      if (p->trie_nodes[ed->target].prop_mask[0] & 1ull) {
        has_a = true;
        ba = ed->byte;
        next_a = ed->target;
        break;
      }
    }
    for (uint16_t e = 0; e < nb->edge_count; ++e) {
      const loom_js_key_trie_edge_t* ed = &p->trie_edges[nb->edge_offset + e];
      if (p->trie_nodes[ed->target].prop_mask[0] & 1ull) {
        has_b = true;
        bb = ed->byte;
        next_b = ed->target;
        break;
      }
    }
    if (!has_a && !has_b) {
      return na->leaf_prop == 0 && nb->leaf_prop == 0;
    }
    if (has_a != has_b || ba != bb) {
      return false;
    }
    ta = next_a;
    tb = next_b;
  }
  return false;
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_branches_discriminated(
    loom_js_compiler_t* c, const loom_js_program_t* p, const uint16_t* leaves,
    uint16_t count, bool* out_discriminated) {
  *out_discriminated = false;
  uint32_t arr_cnt = 0;
  for (uint16_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
    const loom_js_node_t* n = &p->nodes[leaves[i]];
    if (n->kind == LOOM_JS_NODE_ANY) {
      return iree_ok_status();
    }
    if (n->kind == LOOM_JS_NODE_ARRAY) {
      if (++arr_cnt > 1u) {
        return iree_ok_status();
      }
    } else if (n->kind == LOOM_JS_NODE_OBJECT) {
      if (n->u.object.prop_count == 0 || !n->u.object.props[0].required ||
          n->u.object.key_trie_root == LOOM_JS_NO_TRIE) {
        return iree_ok_status();
      }
    }
  }
  for (uint16_t i = 0; i < count; ++i) {
    const loom_js_node_t* ni = &p->nodes[leaves[i]];
    if (ni->kind != LOOM_JS_NODE_OBJECT) {
      continue;
    }
    for (uint16_t j = (uint16_t)(i + 1u); j < count; ++j) {
      IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
      const loom_js_node_t* nj = &p->nodes[leaves[j]];
      if (nj->kind != LOOM_JS_NODE_OBJECT) {
        continue;
      }
      if (!loom_js_obj_prop0_keys_equal(p, ni->u.object.key_trie_root,
                                        nj->u.object.key_trie_root)) {
        continue;
      }
      const loom_js_node_t* vi =
          &p->nodes[loom_js_deref_node_ro(p, ni->u.object.props[0].val_node)];
      const loom_js_node_t* vj =
          &p->nodes[loom_js_deref_node_ro(p, nj->u.object.props[0].val_node)];
      if (vi->kind != LOOM_JS_NODE_ENUM || vj->kind != LOOM_JS_NODE_ENUM) {
        return iree_ok_status();
      }
      bool dfas_dis = false;
      IREE_RETURN_IF_ERROR(loom_js_dfas_disjoint(
          c, vi->u.dfa_leaf.dfa_id, vj->u.dfa_leaf.dfa_id, &dfas_dis));
      if (!dfas_dis) {
        return iree_ok_status();
      }
    }
  }
  *out_discriminated = true;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t
loom_js_deref_checked(const loom_js_node_t* nodes, uint16_t node_count,
                      uint16_t node_id, uint16_t* out_id) {
  for (uint32_t step = 0; step < node_count; ++step) {
    if (nodes[node_id].kind != LOOM_JS_NODE_REF) {
      *out_id = node_id;
      return iree_ok_status();
    }
    node_id = nodes[node_id].u.ref.target_node;
  }
  return loom_js_invalid("cyclic schema $ref chain in anyOf");
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_flatten_anyof_dfs(
    loom_js_compiler_t* c, loom_js_node_t* nodes, uint16_t node_count,
    uint16_t u, uint8_t* state, uint32_t* stamp, uint32_t* cur_stamp) {
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  if (state[u] == 2u) {
    return iree_ok_status();
  }
  if (state[u] == 1u) {
    return loom_js_invalid("cyclic schema $ref chain in anyOf");
  }
  state[u] = 1u;
  const uint16_t raw_count = nodes[u].u.anyof.count;
  const uint16_t* raw_branches = nodes[u].u.anyof.branches;
  for (uint16_t i = 0; i < raw_count; ++i) {
    uint16_t b = 0;
    IREE_RETURN_IF_ERROR(
        loom_js_deref_checked(nodes, node_count, raw_branches[i], &b));
    if (nodes[b].kind == LOOM_JS_NODE_ANYOF) {
      IREE_RETURN_IF_ERROR(loom_js_flatten_anyof_dfs(c, nodes, node_count, b,
                                                     state, stamp, cur_stamp));
    }
  }
  const uint32_t tag = ++(*cur_stamp);
  uint16_t flat[LOOM_JS_MAX_ACTIVE_STATES];
  uint16_t flat_count = 0;
  for (uint16_t i = 0; i < raw_count; ++i) {
    uint16_t b = 0;
    IREE_RETURN_IF_ERROR(
        loom_js_deref_checked(nodes, node_count, raw_branches[i], &b));
    if (nodes[b].kind == LOOM_JS_NODE_ANYOF) {
      const loom_js_node_t* sub = &nodes[b];
      for (uint16_t k = 0; k < sub->u.anyof.count; ++k) {
        const uint16_t leaf = sub->u.anyof.branches[k];
        if (stamp[leaf] == tag) {
          continue;
        }
        if (flat_count >= LOOM_JS_MAX_ACTIVE_STATES) {
          state[u] = 0;
          return loom_js_invalid(
              "anyOf epsilon closure exceeds MAX_ACTIVE_STATES (64)");
        }
        stamp[leaf] = tag;
        flat[flat_count++] = leaf;
      }
    } else if (stamp[b] != tag) {
      if (flat_count >= LOOM_JS_MAX_ACTIVE_STATES) {
        state[u] = 0;
        return loom_js_invalid(
            "anyOf epsilon closure exceeds MAX_ACTIVE_STATES (64)");
      }
      stamp[b] = tag;
      flat[flat_count++] = b;
    }
  }
  if (flat_count == 0) {
    state[u] = 0;
    return loom_js_invalid("cyclic schema $ref chain in anyOf");
  }
  uint16_t* dst = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_runtime_alloc(c, flat_count * sizeof(*dst), (void**)&dst));
  memcpy(dst, flat, flat_count * sizeof(*dst));
  nodes[u].u.anyof.branches = dst;
  nodes[u].u.anyof.count = flat_count;
  state[u] = 2u;
  return iree_ok_status();
}

// Flattens and deduplicates every ANYOF node into <= 64 non-ANYOF,
// non-REF leaf node IDs DAG-linearly over the compiled schema graph.
static LOOM_JS_COLD_OPT iree_status_t loom_js_flatten_all_anyofs(
    loom_js_compiler_t* c, loom_js_node_t* nodes, uint16_t node_count) {
  if (node_count == 0) {
    return iree_ok_status();
  }
  uint8_t* state = NULL;
  uint32_t* stamp = NULL;
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, node_count * sizeof(*state), (void**)&state));
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, node_count * sizeof(*stamp), (void**)&stamp));
  memset(state, 0, node_count * sizeof(*state));
  memset(stamp, 0, node_count * sizeof(*stamp));
  uint32_t cur_stamp = 0;
  for (uint16_t u = 0; u < node_count; ++u) {
    if (nodes[u].kind == LOOM_JS_NODE_ANYOF && state[u] == 0) {
      IREE_RETURN_IF_ERROR(loom_js_flatten_anyof_dfs(c, nodes, node_count, u,
                                                     state, stamp, &cur_stamp));
    }
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_check_fanout_dfs(
    loom_js_compiler_t* c, const loom_js_program_t* p, uint16_t node_id,
    int32_t* stack_pos, uint8_t* vis_state, uint32_t* memo_fanout,
    uint8_t* memo_discrim, uint32_t depth, uint32_t* step_budget,
    uint32_t* out_fanout, uint32_t* out_lowlink) {
  if (depth > LOOM_JS_MAX_COMPILE_DEPTH) {
    return loom_js_invalid(
        "json_schema recursion depth exceeds max limit (128)");
  }
  IREE_RETURN_IF_ERROR(loom_js_charge_fuel(c, 1u));
  if (++(*step_budget) > 32768u) {
    return loom_js_invalid(
        "json_schema anyOf/ref graph exceeds static analysis limit");
  }
  while (stack_pos[node_id] < 0 && p->nodes[node_id].kind == LOOM_JS_NODE_REF) {
    node_id = p->nodes[node_id].u.ref.target_node;
  }
  if (stack_pos[node_id] >= 0) {
    *out_fanout = 1u;
    *out_lowlink = (uint32_t)stack_pos[node_id];
    return iree_ok_status();
  }
  if (vis_state[node_id] == 2u) {
    *out_fanout = memo_fanout[node_id];
    *out_lowlink = UINT32_MAX;
    return iree_ok_status();
  }
  vis_state[node_id] = 1u;
  stack_pos[node_id] = (int32_t)depth;

  const loom_js_node_t* n = &p->nodes[node_id];
  uint32_t fanout = 1u;
  uint32_t lowlink = UINT32_MAX;
  iree_status_t status = iree_ok_status();

  if (n->kind == LOOM_JS_NODE_ARRAY) {
    for (uint16_t i = 0;
         i < n->u.array.prefix_count && iree_status_is_ok(status); ++i) {
      uint32_t cf = 1u, cl = UINT32_MAX;
      status = loom_js_check_fanout_dfs(
          c, p, n->u.array.prefix_nodes[i], stack_pos, vis_state, memo_fanout,
          memo_discrim, depth + 1u, step_budget, &cf, &cl);
      if (cf > fanout) {
        fanout = cf;
      }
      if (cl < lowlink) {
        lowlink = cl;
      }
    }
    if (iree_status_is_ok(status) && n->u.array.has_rest &&
        n->u.array.rest_node != LOOM_JS_NO_NODE) {
      uint32_t cf = 1u, cl = UINT32_MAX;
      status = loom_js_check_fanout_dfs(c, p, n->u.array.rest_node, stack_pos,
                                        vis_state, memo_fanout, memo_discrim,
                                        depth + 1u, step_budget, &cf, &cl);
      if (cf > fanout) {
        fanout = cf;
      }
      if (cl < lowlink) {
        lowlink = cl;
      }
    }
  } else if (n->kind == LOOM_JS_NODE_OBJECT) {
    for (uint16_t i = 0;
         i < n->u.object.prop_count && iree_status_is_ok(status); ++i) {
      uint32_t cf = 1u, cl = UINT32_MAX;
      status = loom_js_check_fanout_dfs(
          c, p, n->u.object.props[i].val_node, stack_pos, vis_state,
          memo_fanout, memo_discrim, depth + 1u, step_budget, &cf, &cl);
      if (cf > fanout) {
        fanout = cf;
      }
      if (cl < lowlink) {
        lowlink = cl;
      }
    }
    if (iree_status_is_ok(status) &&
        n->u.object.add_mode == LOOM_JS_ADD_SCHEMA &&
        n->u.object.add_node != LOOM_JS_NO_NODE) {
      uint32_t cf = 1u, cl = UINT32_MAX;
      status = loom_js_check_fanout_dfs(c, p, n->u.object.add_node, stack_pos,
                                        vis_state, memo_fanout, memo_discrim,
                                        depth + 1u, step_budget, &cf, &cl);
      if (cf > fanout) {
        fanout = cf;
      }
      if (cl < lowlink) {
        lowlink = cl;
      }
    }
  } else if (n->kind == LOOM_JS_NODE_ANYOF) {
    const uint16_t* leaves = n->u.anyof.branches;
    const uint16_t leaf_count = n->u.anyof.count;
    uint32_t sum_fanout = 0;
    uint32_t max_branch = leaf_count > 0 ? leaf_count : 1u;
    uint32_t cyclic_branches = 0;
    for (uint16_t i = 0; i < leaf_count && iree_status_is_ok(status); ++i) {
      uint32_t bf = 1u, bl = UINT32_MAX;
      status = loom_js_check_fanout_dfs(c, p, leaves[i], stack_pos, vis_state,
                                        memo_fanout, memo_discrim, depth + 1u,
                                        step_budget, &bf, &bl);
      sum_fanout += bf;
      if (bf > max_branch) {
        max_branch = bf;
      }
      if (bl <= depth) {
        ++cyclic_branches;
      }
      if (bl < lowlink) {
        lowlink = bl;
      }
    }
    if (iree_status_is_ok(status)) {
      if (sum_fanout > LOOM_JS_MAX_ACTIVE_STATES || cyclic_branches >= 2u) {
        bool discrim = false;
        if (memo_discrim[node_id] != 0u) {
          discrim = (memo_discrim[node_id] == 1u);
        } else {
          status = loom_js_branches_discriminated(c, p, leaves, leaf_count,
                                                  &discrim);
          if (iree_status_is_ok(status)) {
            memo_discrim[node_id] = discrim ? 1u : 2u;
          }
        }
        if (iree_status_is_ok(status) &&
            (!discrim || max_branch > LOOM_JS_MAX_ACTIVE_STATES)) {
          status = loom_js_invalid(
              "anyOf active state multiplicity exceeds MAX_ACTIVE_STATES (64)");
        } else if (iree_status_is_ok(status)) {
          fanout = max_branch;
        }
      } else {
        fanout = sum_fanout > 0 ? sum_fanout : 1u;
      }
    }
  }

  stack_pos[node_id] = -1;
  if (!iree_status_is_ok(status)) {
    vis_state[node_id] = 0;
    return status;
  }
  if (lowlink >= depth) {
    vis_state[node_id] = 2u;
    memo_fanout[node_id] = fanout;
    lowlink = UINT32_MAX;
  } else {
    vis_state[node_id] = 0u;
  }
  *out_fanout = fanout;
  *out_lowlink = lowlink;
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT iree_status_t loom_js_check_static_program(
    loom_js_compiler_t* c, const loom_js_program_t* p) {
  if (p->node_count == 0) {
    return iree_ok_status();
  }
  uint16_t* min_depth = NULL;
  uint8_t* reachable = NULL;
  uint16_t* work = NULL;
  int32_t* stack_pos = NULL;
  uint8_t* vis_state = NULL;
  uint32_t* memo_fanout = NULL;
  uint8_t* memo_discrim = NULL;
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, p->node_count * sizeof(*min_depth), (void**)&min_depth));
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, p->node_count * sizeof(*reachable), (void**)&reachable));
  IREE_RETURN_IF_ERROR(
      loom_js_scratch_alloc(c, p->node_count * sizeof(*work), (void**)&work));
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, p->node_count * sizeof(*stack_pos), (void**)&stack_pos));
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, p->node_count * sizeof(*vis_state), (void**)&vis_state));
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, p->node_count * sizeof(*memo_fanout), (void**)&memo_fanout));
  IREE_RETURN_IF_ERROR(loom_js_scratch_alloc(
      c, p->node_count * sizeof(*memo_discrim), (void**)&memo_discrim));

  for (uint16_t i = 0; i < p->node_count; ++i) {
    min_depth[i] = UINT16_MAX;
    reachable[i] = 0;
    stack_pos[i] = -1;
    vis_state[i] = 0;
    memo_fanout[i] = 1u;
    memo_discrim[i] = 0;
  }

  for (uint16_t iter = 0; iter < p->node_count; ++iter) {
    bool changed = false;
    for (uint16_t i = 0; i < p->node_count; ++i) {
      const loom_js_node_t* n = &p->nodes[i];
      uint16_t cand = UINT16_MAX;
      switch (n->kind) {
        case LOOM_JS_NODE_REF:
          cand = min_depth[n->u.ref.target_node];
          break;
        case LOOM_JS_NODE_ANYOF:
          for (uint16_t k = 0; k < n->u.anyof.count; ++k) {
            if (min_depth[n->u.anyof.branches[k]] < cand) {
              cand = min_depth[n->u.anyof.branches[k]];
            }
          }
          break;
        case LOOM_JS_NODE_OBJECT: {
          bool ok = true;
          uint16_t req_max = 0;
          for (uint16_t k = 0; k < n->u.object.prop_count; ++k) {
            if (n->u.object.props[k].required) {
              uint16_t d = min_depth[n->u.object.props[k].val_node];
              if (d == UINT16_MAX) {
                ok = false;
                break;
              }
              if (d > req_max) {
                req_max = d;
              }
            }
          }
          if (ok) {
            cand = req_max < UINT16_MAX - 1u ? (uint16_t)(1u + req_max)
                                             : (uint16_t)(UINT16_MAX - 1u);
          }
          break;
        }
        case LOOM_JS_NODE_ARRAY: {
          bool ok = true;
          uint16_t req_max = 0;
          const uint32_t p_req = n->u.array.min_items < n->u.array.prefix_count
                                     ? n->u.array.min_items
                                     : n->u.array.prefix_count;
          for (uint32_t k = 0; k < p_req; ++k) {
            uint16_t d = min_depth[n->u.array.prefix_nodes[k]];
            if (d == UINT16_MAX) {
              ok = false;
              break;
            }
            if (d > req_max) {
              req_max = d;
            }
          }
          if (ok && n->u.array.min_items > n->u.array.prefix_count) {
            if (!n->u.array.has_rest ||
                min_depth[n->u.array.rest_node] == UINT16_MAX) {
              ok = false;
            } else if (min_depth[n->u.array.rest_node] > req_max) {
              req_max = min_depth[n->u.array.rest_node];
            }
          }
          if (ok) {
            cand = req_max < UINT16_MAX - 1u ? (uint16_t)(1u + req_max)
                                             : (uint16_t)(UINT16_MAX - 1u);
          }
          break;
        }
        default:
          cand = 0;
          break;
      }
      if (cand < min_depth[i]) {
        min_depth[i] = cand;
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }

  uint32_t q_head = 0, q_tail = 0;
  reachable[p->root_node] = 1u;
  work[q_tail++] = p->root_node;
  while (q_head < q_tail) {
    const loom_js_node_t* n = &p->nodes[work[q_head++]];
    if (n->kind == LOOM_JS_NODE_REF) {
      uint16_t t = n->u.ref.target_node;
      if (!reachable[t]) {
        reachable[t] = 1u;
        work[q_tail++] = t;
      }
    } else if (n->kind == LOOM_JS_NODE_ANYOF) {
      for (uint16_t k = 0; k < n->u.anyof.count; ++k) {
        uint16_t b = n->u.anyof.branches[k];
        if (!reachable[b]) {
          reachable[b] = 1u;
          work[q_tail++] = b;
        }
      }
    } else if (n->kind == LOOM_JS_NODE_OBJECT) {
      for (uint16_t k = 0; k < n->u.object.prop_count; ++k) {
        uint16_t v = n->u.object.props[k].val_node;
        if (!reachable[v]) {
          reachable[v] = 1u;
          work[q_tail++] = v;
        }
      }
      if (n->u.object.add_mode == LOOM_JS_ADD_SCHEMA &&
          n->u.object.add_node != LOOM_JS_NO_NODE &&
          !reachable[n->u.object.add_node]) {
        reachable[n->u.object.add_node] = 1u;
        work[q_tail++] = n->u.object.add_node;
      }
    } else if (n->kind == LOOM_JS_NODE_ARRAY) {
      for (uint16_t k = 0; k < n->u.array.prefix_count; ++k) {
        uint16_t e = n->u.array.prefix_nodes[k];
        if (!reachable[e]) {
          reachable[e] = 1u;
          work[q_tail++] = e;
        }
      }
      if (n->u.array.has_rest && n->u.array.rest_node != LOOM_JS_NO_NODE &&
          !reachable[n->u.array.rest_node]) {
        reachable[n->u.array.rest_node] = 1u;
        work[q_tail++] = n->u.array.rest_node;
      }
    }
  }

  for (uint16_t i = 0; i < p->node_count; ++i) {
    if (reachable[i] && min_depth[i] == UINT16_MAX) {
      return loom_js_invalid(
          "cyclic schema has no finite satisfiable instance");
    }
  }
  if (min_depth[p->root_node] > LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
    return loom_js_invalid(
        "schema minimum nesting depth exceeds maximum depth (64)");
  }

  uint32_t step_budget = 0;
  uint32_t root_fanout = 1u;
  uint32_t root_lowlink = UINT32_MAX;
  return loom_js_check_fanout_dfs(c, p, p->root_node, stack_pos, vis_state,
                                  memo_fanout, memo_discrim, 0u, &step_budget,
                                  &root_fanout, &root_lowlink);
}

//===----------------------------------------------------------------------===//
// Runtime PDA State, Multi-Branch Stepper, and Bitmask Cache
//===----------------------------------------------------------------------===//

typedef enum loom_js_lex_mode_e {
  JS_LEX_ROOT_DONE = 0,
  JS_LEX_BEFORE_VALUE,
  JS_LEX_AFTER_VALUE,
  JS_LEX_OBJ_FIRST,
  JS_LEX_OBJ_AFTER_COMMA,
  JS_LEX_OBJ_KEY,
  JS_LEX_OBJ_AFTER_KEY,
  JS_LEX_ARR_FIRST,
  JS_LEX_ARR_NEXT,
  JS_LEX_STRING_BODY,
  JS_LEX_STRING_ESCAPE,
  JS_LEX_STRING_U1,
  JS_LEX_STRING_U2,
  JS_LEX_STRING_U3,
  JS_LEX_STRING_U4,
  JS_LEX_STRING_SURR_BS,
  JS_LEX_STRING_SURR_U,
  JS_LEX_DFA,
  JS_LEX_BOOL_T1,
  JS_LEX_BOOL_T2,
  JS_LEX_BOOL_T3,
  JS_LEX_BOOL_F1,
  JS_LEX_BOOL_F2,
  JS_LEX_BOOL_F3,
  JS_LEX_BOOL_F4,
  JS_LEX_NULL_1,
  JS_LEX_NULL_2,
  JS_LEX_NULL_3,
  JS_LEX_NUM_SIGN,
  JS_LEX_NUM_ZERO,
  JS_LEX_NUM_INT,
  JS_LEX_NUM_DOT,
  JS_LEX_NUM_FRAC,
  JS_LEX_NUM_EXP_E,
  JS_LEX_NUM_EXP_SIGN,
  JS_LEX_NUM_EXP_DIGITS,
} loom_js_lex_mode_t;

typedef struct loom_js_frame_t {
  uint16_t node_id;
  uint16_t cursor;
  uint16_t pending_val_node;
  uint16_t reserved;
} loom_js_frame_t;

_Static_assert(sizeof(loom_js_frame_t) == 8,
               "loom_js_frame_t must remain 8 bytes without padding");

typedef struct loom_js_thread_t {
  uint8_t depth;
  uint8_t lex_mode;
  uint8_t ws_phase;
  uint8_t ws_count;
  uint8_t utf8_state;
  uint8_t utf8_len;
  uint8_t utf8_buf[3];
  uint8_t expect_low_surr;
  uint16_t high_surr;
  uint16_t u16_accum;
  uint16_t leaf_node;
  uint16_t dfa_state;
  uint16_t key_trie_state;
  uint8_t num_count;
  uint8_t allow_key_general;
  uint8_t pad[2];
  uint32_t cp_count;
  loom_js_frame_t stack[LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH];
} loom_js_thread_t;

_Static_assert(offsetof(loom_js_thread_t, stack) == 28,
               "loom_js_thread_t header must have no padding holes");

typedef struct loom_js_thread_set_t {
  uint16_t count;
  bool overflow;
  loom_js_thread_t threads[LOOM_JS_MAX_ACTIVE_STATES];
} loom_js_thread_set_t;

enum {
  LOOM_JS_MEMO_KEY_CAP = 3072u,
};

typedef struct loom_js_fp1b_thread_t {
  const loom_js_dfa_t* dfa;
  uint16_t start_state;
  uint32_t need_cp;
  uint32_t rem_cp;
  uint16_t ascii_next[96];  // 0x20..0x7F; UINT16_MAX = reject.
} loom_js_fp1b_thread_t;

typedef struct loom_js_memo_slot_t {
  bool occupied;
  uint64_t last_use;
  uint64_t state_hash;
  uint16_t key_len;
  uint8_t key_bytes[LOOM_JS_MEMO_KEY_CAP];
  uint32_t* mask;
} loom_js_memo_slot_t;

typedef struct loom_js_schema_grammar_t {
  loom_serve_text_grammar_t base;
  iree_arena_block_pool_t block_pool;
  iree_arena_allocator_t runtime_arena;
  loom_js_program_t program;
  loom_js_thread_set_t active;
  loom_js_thread_set_t scratch_a;
  loom_js_thread_set_t scratch_b;
  loom_js_thread_set_t scratch_c;
  loom_js_thread_set_t scratch_cb_a;
  loom_js_thread_set_t scratch_cb_b;
  uint64_t first_byte_mask[256];
  loom_js_fp1b_thread_t fp1b[LOOM_JS_MAX_ACTIVE_STATES];
  uint8_t memo_key_buf[LOOM_JS_MEMO_KEY_CAP];
  uint64_t use_clock;
  loom_js_memo_slot_t memo[LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS];
} loom_js_schema_grammar_t;

static inline bool loom_js_threads_equal(const loom_js_thread_t* a,
                                         const loom_js_thread_t* b) {
  const iree_host_size_t hdr_size = offsetof(loom_js_thread_t, stack);
  if (memcmp(a, b, hdr_size) != 0) {
    return false;
  }
  return a->depth == 0 ||
         memcmp(a->stack, b->stack, a->depth * sizeof(loom_js_frame_t)) == 0;
}

static uint64_t loom_js_hash_thread_set(const loom_js_thread_set_t* set) {
  uint64_t h = 14695981039346656037ull;
  h ^= set->count;
  h *= 1099511628211ull;
  const iree_host_size_t hdr_size = offsetof(loom_js_thread_t, stack);
  for (uint16_t i = 0; i < set->count; ++i) {
    const loom_js_thread_t* t = &set->threads[i];
    const uint8_t* p = (const uint8_t*)t;
    for (iree_host_size_t k = 0; k < hdr_size; ++k) {
      h ^= p[k];
      h *= 1099511628211ull;
    }
    const uint8_t* sp = (const uint8_t*)t->stack;
    const iree_host_size_t sb = t->depth * sizeof(loom_js_frame_t);
    for (iree_host_size_t k = 0; k < sb; ++k) {
      h ^= sp[k];
      h *= 1099511628211ull;
    }
  }
  return h;
}

static inline void loom_js_thread_copy(loom_js_thread_t* dst,
                                       const loom_js_thread_t* src) {
  const iree_host_size_t bytes =
      offsetof(loom_js_thread_t, stack) +
      (iree_host_size_t)src->depth * sizeof(loom_js_frame_t);
  memcpy(dst, src, bytes);
}

static IREE_ATTRIBUTE_NOINLINE void loom_js_thread_set_push(
    loom_js_thread_set_t* set, const loom_js_thread_t* t) {
  for (uint16_t i = 0; i < set->count; ++i) {
    if (loom_js_threads_equal(&set->threads[i], t)) {
      return;
    }
  }
  if (set->count < LOOM_JS_MAX_ACTIVE_STATES) {
    loom_js_thread_copy(&set->threads[set->count++], t);
  } else {
    set->overflow = true;
  }
}

static inline void loom_js_reset_ws(loom_js_thread_t* t) {
  t->ws_phase = LOOM_GRAMMAR_WS_NONE;
  t->ws_count = 0;
}

static uint16_t loom_js_deref_node(const loom_js_program_t* p,
                                   uint16_t node_id) {
  while (p->nodes[node_id].kind == LOOM_JS_NODE_REF) {
    node_id = p->nodes[node_id].u.ref.target_node;
  }
  return node_id;
}

static void loom_js_init_enter_thread(uint16_t leaf_node,
                                      const loom_js_thread_t* tmpl,
                                      loom_js_thread_t* out) {
  loom_js_thread_copy(out, tmpl);
  out->leaf_node = leaf_node;
  out->lex_mode = JS_LEX_BEFORE_VALUE;
  out->dfa_state = 0;
  out->cp_count = 0;
  out->num_count = 0;
  out->key_trie_state = 0;
  out->allow_key_general = 0;
  out->expect_low_surr = 0;
  out->high_surr = 0;
  out->u16_accum = 0;
  out->utf8_state = LOOM_JSON_UTF8_ACCEPT;
  out->utf8_len = 0;
  memset(out->utf8_buf, 0, sizeof(out->utf8_buf));
  loom_js_reset_ws(out);
}

static void loom_js_expand_enter(const loom_js_program_t* p, uint16_t node_id,
                                 const loom_js_thread_t* tmpl,
                                 loom_js_thread_set_t* out) {
  node_id = loom_js_deref_node(p, node_id);
  const loom_js_node_t* n = &p->nodes[node_id];
  if (n->kind == LOOM_JS_NODE_ANYOF) {
    for (uint16_t i = 0; i < n->u.anyof.count; ++i) {
      const uint16_t leaf_id = n->u.anyof.branches[i];
      IREE_ASSERT(p->nodes[leaf_id].kind != LOOM_JS_NODE_ANYOF &&
                  p->nodes[leaf_id].kind != LOOM_JS_NODE_REF);
      loom_js_thread_t copy;
      loom_js_init_enter_thread(leaf_id, tmpl, &copy);
      loom_js_thread_set_push(out, &copy);
    }
    return;
  }
  loom_js_thread_t copy;
  loom_js_init_enter_thread(node_id, tmpl, &copy);
  loom_js_thread_set_push(out, &copy);
}

static inline bool loom_js_can_close_obj(const loom_js_node_t* obj_node,
                                         uint16_t cursor) {
  if (obj_node->kind == LOOM_JS_NODE_ANY) {
    return true;
  }
  return cursor >= obj_node->u.object.prop_count ||
         obj_node->u.object.next_required[cursor] >=
             obj_node->u.object.prop_count;
}

static inline bool loom_js_can_continue_obj(const loom_js_node_t* obj_node,
                                            uint16_t cursor) {
  if (obj_node->kind == LOOM_JS_NODE_ANY) {
    return true;
  }
  return cursor < obj_node->u.object.prop_count ||
         obj_node->u.object.add_mode != LOOM_JS_ADD_FALSE;
}

static void loom_js_finish_value(const loom_js_program_t* p,
                                 loom_js_thread_t* t) {
  (void)p;
  loom_js_reset_ws(t);
  t->expect_low_surr = 0;
  t->high_surr = 0;
  t->u16_accum = 0;
  t->utf8_state = LOOM_JSON_UTF8_ACCEPT;
  t->utf8_len = 0;
  memset(t->utf8_buf, 0, sizeof(t->utf8_buf));
  t->key_trie_state = 0;
  t->allow_key_general = 0;
  t->dfa_state = 0;
  t->cp_count = 0;
  t->num_count = 0;
  if (t->depth == 0) {
    t->lex_mode = JS_LEX_ROOT_DONE;
    return;
  }
  loom_js_frame_t* parent = &t->stack[t->depth - 1];
  const loom_js_node_t* pnode = &p->nodes[parent->node_id];
  if (pnode->kind == LOOM_JS_NODE_ARRAY || pnode->kind == LOOM_JS_NODE_ANY) {
    if (parent->cursor < UINT16_MAX) {
      ++parent->cursor;
    }
  }
  t->lex_mode = JS_LEX_AFTER_VALUE;
}

static void loom_js_pop_container(const loom_js_program_t* p,
                                  loom_js_thread_t* t) {
  --t->depth;
  memset(&t->stack[t->depth], 0, sizeof(t->stack[t->depth]));
  loom_js_finish_value(p, t);
}

static bool loom_js_dfa_find_edge(const loom_js_dfa_t* dfa, uint16_t state,
                                  uint32_t sym, uint16_t* out_target) {
  const loom_js_dfa_state_t* st = &dfa->states[state];
  uint16_t lo = 0, hi = st->edge_count;
  const loom_js_dfa_edge_t* edges = dfa->edges + st->edge_offset;
  while (lo < hi) {
    uint16_t mid = (uint16_t)(lo + (hi - lo) / 2u);
    if (sym < edges[mid].lo) {
      hi = mid;
    } else if (sym > edges[mid].hi) {
      lo = (uint16_t)(mid + 1u);
    } else {
      *out_target = edges[mid].target;
      return true;
    }
  }
  return false;
}

static bool loom_js_dfa_has_overlap(const loom_js_dfa_t* dfa, uint16_t state,
                                    uint32_t range_lo, uint32_t range_hi) {
  const loom_js_dfa_state_t* st = &dfa->states[state];
  const loom_js_dfa_edge_t* edges = dfa->edges + st->edge_offset;
  for (uint16_t i = 0; i < st->edge_count; ++i) {
    if (edges[i].hi >= range_lo && edges[i].lo <= range_hi) {
      return true;
    }
    if (edges[i].lo > range_hi) {
      break;
    }
  }
  return false;
}

static bool loom_js_utf8_prefix_cp_range(uint8_t state, const uint8_t* buf,
                                         uint8_t len, uint32_t* out_lo,
                                         uint32_t* out_hi) {
  if (len == 1) {
    const uint8_t b0 = buf[0];
    if (state == LOOM_JSON_UTF8_EXP1_ANY) {
      uint32_t base = (uint32_t)(b0 & 0x1Fu) << 6;
      *out_lo = base;
      *out_hi = base | 0x3Fu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP2_E0) {
      *out_lo = 0x0800u;
      *out_hi = 0x0FFFu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP2_ED) {
      *out_lo = 0xD000u;
      *out_hi = 0xD7FFu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP2_ANY) {
      uint32_t base = (uint32_t)(b0 & 0x0Fu) << 12;
      *out_lo = base;
      *out_hi = base | 0x0FFFu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP3_F0) {
      *out_lo = 0x10000u;
      *out_hi = 0x3FFFFu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP3_F4) {
      *out_lo = 0x100000u;
      *out_hi = 0x10FFFFu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP3_ANY) {
      uint32_t base = (uint32_t)(b0 & 0x07u) << 18;
      *out_lo = base;
      *out_hi = base | 0x3FFFFu;
      return true;
    }
  } else if (len == 2) {
    const uint8_t b0 = buf[0];
    const uint8_t b1 = buf[1];
    if (state == LOOM_JSON_UTF8_EXP1_ANY) {
      uint32_t base =
          ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6);
      *out_lo = base;
      *out_hi = base | 0x3Fu;
      return true;
    }
    if (state == LOOM_JSON_UTF8_EXP2_ANY) {
      uint32_t base =
          ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12);
      *out_lo = base;
      *out_hi = base | 0x0FFFu;
      return true;
    }
  } else if (len == 3 && state == LOOM_JSON_UTF8_EXP1_ANY) {
    uint32_t base = ((uint32_t)(buf[0] & 0x07u) << 18) |
                    ((uint32_t)(buf[1] & 0x3Fu) << 12) |
                    ((uint32_t)(buf[2] & 0x3Fu) << 6);
    *out_lo = base;
    *out_hi = base | 0x3Fu;
    return true;
  }
  return false;
}

static bool loom_js_string_accept_cp(const loom_js_program_t* p,
                                     loom_js_thread_t* t, uint32_t cp) {
  const loom_js_node_t* sn = &p->nodes[t->leaf_node];
  const uint32_t max_len =
      (sn->kind == LOOM_JS_NODE_STRING) ? sn->u.string.max_length : UINT32_MAX;
  if (t->cp_count >= max_len) {
    return false;
  }
  if (sn->kind == LOOM_JS_NODE_STRING &&
      sn->u.string.dfa_id != LOOM_JS_NO_DFA) {
    const loom_js_dfa_t* dfa = &p->dfas[sn->u.string.dfa_id];
    uint16_t nxt = 0;
    if (!loom_js_dfa_find_edge(dfa, t->dfa_state, cp, &nxt)) {
      return false;
    }
    t->dfa_state = nxt;
  }
  ++t->cp_count;
  return true;
}

static bool loom_js_string_can_prefix_cp_range(const loom_js_program_t* p,
                                               const loom_js_thread_t* t,
                                               uint32_t lo, uint32_t hi) {
  const loom_js_node_t* sn = &p->nodes[t->leaf_node];
  if (sn->kind != LOOM_JS_NODE_STRING) {
    return true;
  }
  if (t->cp_count >= sn->u.string.max_length) {
    return false;
  }
  if (sn->u.string.dfa_id == LOOM_JS_NO_DFA) {
    return true;
  }
  return loom_js_dfa_has_overlap(&p->dfas[sn->u.string.dfa_id], t->dfa_state,
                                 lo, hi);
}

static void loom_js_trie_step(const loom_js_program_t* p, uint16_t obj_node_id,
                              uint16_t prop_cursor, uint16_t trie_st, uint8_t b,
                              uint16_t* out_trie, bool restrict_legal) {
  if (trie_st == LOOM_JS_NO_TRIE) {
    *out_trie = LOOM_JS_NO_TRIE;
    return;
  }
  const loom_js_key_trie_node_t* tn = &p->trie_nodes[trie_st];
  const loom_js_node_t* obj = &p->nodes[obj_node_id];
  uint64_t legal[2] = {~0ull, ~0ull};
  if (restrict_legal) {
    legal[0] = 0;
    legal[1] = 0;
    const uint16_t limit = obj->u.object.next_required[prop_cursor];
    const uint16_t stop = (limit < obj->u.object.prop_count)
                              ? (uint16_t)(limit + 1u)
                              : obj->u.object.prop_count;
    for (uint16_t i = prop_cursor; i < stop; ++i) {
      legal[i >> 6] |= (1ull << (i & 63u));
    }
  }
  for (uint16_t e = 0; e < tn->edge_count; ++e) {
    const loom_js_key_trie_edge_t edge = p->trie_edges[tn->edge_offset + e];
    if (edge.byte == b) {
      const loom_js_key_trie_node_t* dst = &p->trie_nodes[edge.target];
      if (!restrict_legal || ((dst->prop_mask[0] & legal[0]) |
                              (dst->prop_mask[1] & legal[1])) != 0) {
        *out_trie = edge.target;
        return;
      }
      break;
    }
  }
  *out_trie = LOOM_JS_NO_TRIE;
}

static LOOM_JS_COLD_OPT void loom_js_trie_step_canon_cp(
    const loom_js_program_t* p, uint16_t obj_node_id, uint16_t prop_cursor,
    uint16_t* trie_state, uint32_t cp) {
  uint8_t enc[6];
  uint8_t n = 0;
  if (cp == '"') {
    enc[0] = '\\';
    enc[1] = '"';
    n = 2;
  } else if (cp == '\\') {
    enc[0] = '\\';
    enc[1] = '\\';
    n = 2;
  } else if (cp == '\b' || cp == '\f' || cp == '\n' || cp == '\r' ||
             cp == '\t') {
    enc[0] = '\\';
    enc[1] =
        (uint8_t)(cp == '\b'
                      ? 'b'
                      : (cp == '\f'
                             ? 'f'
                             : (cp == '\n' ? 'n' : (cp == '\r' ? 'r' : 't'))));
    n = 2;
  } else if (cp < 0x20u) {
    static const char kHex[] = "0123456789abcdef";
    enc[0] = '\\';
    enc[1] = 'u';
    enc[2] = '0';
    enc[3] = '0';
    enc[4] = (uint8_t)kHex[(cp >> 4) & 0xFu];
    enc[5] = (uint8_t)kHex[cp & 0xFu];
    n = 6;
  } else if (cp < 0x80u) {
    enc[0] = (uint8_t)cp;
    n = 1;
  } else if (cp < 0x800u) {
    enc[0] = (uint8_t)(0xC0u | (cp >> 6));
    enc[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
    n = 2;
  } else if (cp < 0x10000u) {
    enc[0] = (uint8_t)(0xE0u | (cp >> 12));
    enc[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    enc[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
    n = 3;
  } else {
    enc[0] = (uint8_t)(0xF0u | (cp >> 18));
    enc[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    enc[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    enc[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    n = 4;
  }
  for (uint8_t i = 0; i < n && *trie_state != LOOM_JS_NO_TRIE; ++i) {
    uint16_t nt = LOOM_JS_NO_TRIE;
    loom_js_trie_step(p, obj_node_id, prop_cursor, *trie_state, enc[i], &nt,
                      false);
    *trie_state = nt;
  }
}

static void loom_js_step_thread_byte(const loom_js_program_t* p,
                                     const loom_js_thread_t* in_t, uint8_t b,
                                     loom_js_thread_set_t* out) {
  loom_js_thread_t t;
  loom_js_thread_copy(&t, in_t);
  switch (t.lex_mode) {
    case JS_LEX_ROOT_DONE:
      return;

    case JS_LEX_BEFORE_VALUE: {
      if (loom_grammar_step_ws_fields(&t.ws_phase, &t.ws_count, b)) {
        loom_js_thread_set_push(out, &t);
        return;
      }
      loom_js_reset_ws(&t);
      const loom_js_node_t* ln = &p->nodes[t.leaf_node];
      switch (ln->kind) {
        case LOOM_JS_NODE_NULL:
          if (b == 'n') {
            t.lex_mode = JS_LEX_NULL_1;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_BOOL:
          if (b == 't') {
            t.lex_mode = JS_LEX_BOOL_T1;
            loom_js_thread_set_push(out, &t);
          } else if (b == 'f') {
            t.lex_mode = JS_LEX_BOOL_F1;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_STRING:
          if (b == '"') {
            t.lex_mode = JS_LEX_STRING_BODY;
            t.dfa_state = (ln->u.string.dfa_id != LOOM_JS_NO_DFA)
                              ? p->dfas[ln->u.string.dfa_id].start_state
                              : 0;
            t.cp_count = 0;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_INT_DFA:
        case LOOM_JS_NODE_ENUM: {
          const loom_js_dfa_t* dfa = &p->dfas[ln->u.dfa_leaf.dfa_id];
          uint16_t nxt = 0;
          if (!loom_js_dfa_find_edge(dfa, dfa->start_state, b, &nxt)) {
            return;
          }
          t.dfa_state = nxt;
          if (dfa->states[nxt].accepting && dfa->states[nxt].edge_count == 0) {
            loom_js_finish_value(p, &t);
          } else {
            t.lex_mode = JS_LEX_DFA;
            if (b >= 0x80u) {
              t.utf8_state = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, b);
              if (t.utf8_state == LOOM_JSON_UTF8_REJECT) {
                return;
              }
            }
          }
          loom_js_thread_set_push(out, &t);
          return;
        }
        case LOOM_JS_NODE_INT_UNBOUNDED:
          if (b == '-') {
            t.lex_mode = JS_LEX_NUM_SIGN;
            loom_js_thread_set_push(out, &t);
          } else if (b == '0') {
            t.lex_mode = JS_LEX_NUM_ZERO;
            loom_js_thread_set_push(out, &t);
          } else if (b >= '1' && b <= '9') {
            t.lex_mode = JS_LEX_NUM_INT;
            t.num_count = 1;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_NUMBER:
          if (b == '-') {
            t.lex_mode = JS_LEX_NUM_SIGN;
            loom_js_thread_set_push(out, &t);
          } else if (b == '0') {
            t.lex_mode = JS_LEX_NUM_ZERO;
            loom_js_thread_set_push(out, &t);
          } else if (b >= '1' && b <= '9') {
            t.lex_mode = JS_LEX_NUM_INT;
            t.num_count = 1;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_OBJECT:
          if (b == '{') {
            if (t.depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
              return;
            }
            t.stack[t.depth++] =
                (loom_js_frame_t){.node_id = t.leaf_node, .cursor = 0};
            t.lex_mode = JS_LEX_OBJ_FIRST;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_ARRAY:
          if (b == '[') {
            if (t.depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
              return;
            }
            t.stack[t.depth++] = (loom_js_frame_t){
                .node_id = t.leaf_node, .cursor = 0, .reserved = 1};
            t.lex_mode = JS_LEX_ARR_FIRST;
            loom_js_thread_set_push(out, &t);
          }
          return;
        case LOOM_JS_NODE_ANY:
          if (b == '{') {
            if (t.depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
              return;
            }
            t.stack[t.depth++] =
                (loom_js_frame_t){.node_id = t.leaf_node, .cursor = 0};
            t.lex_mode = JS_LEX_OBJ_FIRST;
            loom_js_thread_set_push(out, &t);
          } else if (b == '[') {
            if (t.depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
              return;
            }
            t.stack[t.depth++] = (loom_js_frame_t){
                .node_id = t.leaf_node, .cursor = 0, .reserved = 1};
            t.lex_mode = JS_LEX_ARR_FIRST;
            loom_js_thread_set_push(out, &t);
          } else if (b == '"') {
            t.lex_mode = JS_LEX_STRING_BODY;
            t.cp_count = 0;
            loom_js_thread_set_push(out, &t);
          } else if (b == '-') {
            t.lex_mode = JS_LEX_NUM_SIGN;
            loom_js_thread_set_push(out, &t);
          } else if (b == '0') {
            t.lex_mode = JS_LEX_NUM_ZERO;
            loom_js_thread_set_push(out, &t);
          } else if (b >= '1' && b <= '9') {
            t.lex_mode = JS_LEX_NUM_INT;
            t.num_count = 1;
            loom_js_thread_set_push(out, &t);
          } else if (b == 't') {
            t.lex_mode = JS_LEX_BOOL_T1;
            loom_js_thread_set_push(out, &t);
          } else if (b == 'f') {
            t.lex_mode = JS_LEX_BOOL_F1;
            loom_js_thread_set_push(out, &t);
          } else if (b == 'n') {
            t.lex_mode = JS_LEX_NULL_1;
            loom_js_thread_set_push(out, &t);
          }
          return;
        default:
          return;
      }
    }

    case JS_LEX_OBJ_FIRST:
    case JS_LEX_OBJ_AFTER_COMMA: {
      if (loom_grammar_step_ws_fields(&t.ws_phase, &t.ws_count, b)) {
        loom_js_thread_set_push(out, &t);
        return;
      }
      const loom_js_frame_t* f = &t.stack[t.depth - 1];
      const loom_js_node_t* onode = &p->nodes[f->node_id];
      if (t.lex_mode == JS_LEX_OBJ_FIRST && b == '}') {
        if (loom_js_can_close_obj(onode, f->cursor)) {
          loom_js_pop_container(p, &t);
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (b == '"' && loom_js_can_continue_obj(onode, f->cursor)) {
        loom_js_reset_ws(&t);
        t.lex_mode = JS_LEX_OBJ_KEY;
        t.utf8_state = LOOM_JSON_UTF8_ACCEPT;
        t.utf8_len = 0;
        t.u16_accum = 0;
        t.high_surr = 0;
        t.expect_low_surr = 0;
        if (onode->kind == LOOM_JS_NODE_ANY) {
          t.key_trie_state = LOOM_JS_NO_TRIE;
          t.allow_key_general = 1;
        } else {
          const bool no_pending_req =
              onode->u.object.next_required[f->cursor] >=
              onode->u.object.prop_count;
          t.allow_key_general =
              (no_pending_req && onode->u.object.add_mode != LOOM_JS_ADD_FALSE)
                  ? 1u
                  : 0u;
          // Keep declared-key trie active even after f->cursor == prop_count
          // when allow_key_general is set so additionalProperties cannot alias
          // already-declared property names.
          t.key_trie_state = (onode->u.object.prop_count > 0)
                                 ? onode->u.object.key_trie_root
                                 : LOOM_JS_NO_TRIE;
          if (!t.allow_key_general &&
              (f->cursor >= onode->u.object.prop_count ||
               t.key_trie_state == LOOM_JS_NO_TRIE)) {
            return;
          }
        }
        loom_js_thread_set_push(out, &t);
      }
      return;
    }

    case JS_LEX_OBJ_KEY: {
      loom_js_frame_t* f = &t.stack[t.depth - 1];
      const loom_js_node_t* onode = &p->nodes[f->node_id];
      if (!t.allow_key_general) {
        // Closed declared-property trie mode. utf8_len != 0 tracks an active
        // backslash so an escaped \" inside a declared key is stepped in the
        // trie rather than closing the key string.
        if (b == '"' && t.utf8_len == 0) {
          if (t.key_trie_state == LOOM_JS_NO_TRIE) {
            return;
          }
          const uint16_t lp = p->trie_nodes[t.key_trie_state].leaf_prop;
          if (lp == LOOM_JS_NO_NODE || lp < f->cursor ||
              lp > onode->u.object.next_required[f->cursor]) {
            return;
          }
          f->pending_val_node = onode->u.object.props[lp].val_node;
          f->cursor = (uint16_t)(lp + 1u);
          t.lex_mode = JS_LEX_OBJ_AFTER_KEY;
          t.key_trie_state = 0;
          t.utf8_len = 0;
          loom_js_reset_ws(&t);
          loom_js_thread_set_push(out, &t);
          return;
        }
        uint16_t nt = LOOM_JS_NO_TRIE;
        loom_js_trie_step(p, f->node_id, f->cursor, t.key_trie_state, b, &nt,
                          true);
        if (nt != LOOM_JS_NO_TRIE) {
          t.key_trie_state = nt;
          t.utf8_len = (t.utf8_len == 0 && b == '\\') ? 255u : 0u;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      // General JSON string key (allowing additionalProperties, while checking
      // canonical trie match on declared properties).
      if (t.utf8_state != LOOM_JSON_UTF8_ACCEPT) {
        if (b < 0x80u) {
          return;
        }
        uint8_t nu = loom_json_utf8_step(t.utf8_state, b);
        if (nu == LOOM_JSON_UTF8_REJECT) {
          return;
        }
        t.utf8_state = nu;
        uint16_t nt = LOOM_JS_NO_TRIE;
        loom_js_trie_step(p, f->node_id, f->cursor, t.key_trie_state, b, &nt,
                          false);
        t.key_trie_state = nt;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (t.expect_low_surr && t.u16_accum >= 0xFFFEu) {
        if (t.u16_accum == 0xFFFFu) {
          if (b == '\\') {
            t.u16_accum = 0xFFFEu;
            loom_js_thread_set_push(out, &t);
          }
          return;
        }
        if (b == 'u') {
          t.u16_accum = 0;
          t.utf8_len = 250u;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (t.utf8_len == 255u) {
        uint32_t cp = 0;
        switch (b) {
          case '"':
            cp = '"';
            break;
          case '\\':
            cp = '\\';
            break;
          case '/':
            cp = '/';
            break;
          case 'b':
            cp = '\b';
            break;
          case 'f':
            cp = '\f';
            break;
          case 'n':
            cp = '\n';
            break;
          case 'r':
            cp = '\r';
            break;
          case 't':
            cp = '\t';
            break;
          case 'u':
            t.utf8_len = 250u;
            t.u16_accum = 0;
            loom_js_thread_set_push(out, &t);
            return;
          default:
            return;
        }
        t.utf8_len = 0;
        loom_js_trie_step_canon_cp(p, f->node_id, f->cursor, &t.key_trie_state,
                                   cp);
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (t.utf8_len >= 250u && t.utf8_len <= 253u) {
        uint16_t hx = 0;
        if (!loom_json_hex_digit(b, &hx)) {
          return;
        }
        uint16_t next_u16 = (uint16_t)((t.u16_accum << 4) | hx);
        if (t.utf8_len < 253u) {
          if (t.utf8_len == 251u) {
            uint8_t top = (uint8_t)(next_u16 & 0xFFu);
            if (t.expect_low_surr) {
              if (top < 0xDCu || top > 0xDFu) {
                return;
              }
            } else if (top >= 0xDCu && top <= 0xDFu) {
              return;
            }
          }
          t.u16_accum = next_u16;
          ++t.utf8_len;
          loom_js_thread_set_push(out, &t);
          return;
        }
        // Fourth hex nibble.
        uint32_t cp = 0;
        if (t.expect_low_surr) {
          if (next_u16 < 0xDC00u || next_u16 > 0xDFFFu) {
            return;
          }
          cp = 0x10000u + (((uint32_t)(t.high_surr - 0xD800u)) << 10) +
               (uint32_t)(next_u16 - 0xDC00u);
          t.expect_low_surr = 0;
          t.high_surr = 0;
        } else if (next_u16 >= 0xD800u && next_u16 <= 0xDBFFu) {
          t.expect_low_surr = 1;
          t.high_surr = next_u16;
          t.u16_accum = 0xFFFFu;
          t.utf8_len = 0;
          loom_js_thread_set_push(out, &t);
          return;
        } else if (next_u16 >= 0xDC00u && next_u16 <= 0xDFFFu) {
          return;
        } else {
          cp = next_u16;
        }
        t.u16_accum = 0;
        t.utf8_len = 0;
        loom_js_trie_step_canon_cp(p, f->node_id, f->cursor, &t.key_trie_state,
                                   cp);
        loom_js_thread_set_push(out, &t);
        return;
      }
      // Inside normal key character body at UTF8_ACCEPT.
      if (b < 0x20u) {
        return;
      }
      if (b == '"') {
        if (t.expect_low_surr) {
          return;
        }
        if (onode->kind == LOOM_JS_NODE_ANY) {
          f->pending_val_node = f->node_id;
        } else {
          uint16_t lp = (t.key_trie_state != LOOM_JS_NO_TRIE)
                            ? p->trie_nodes[t.key_trie_state].leaf_prop
                            : LOOM_JS_NO_NODE;
          if (lp != LOOM_JS_NO_NODE) {
            if (lp < f->cursor) {
              return;  // Out-of-order / duplicate key.
            }
            f->pending_val_node = onode->u.object.props[lp].val_node;
            f->cursor = (uint16_t)(lp + 1u);
          } else {
            f->pending_val_node = onode->u.object.add_node;
            f->cursor = onode->u.object.prop_count;
          }
        }
        t.lex_mode = JS_LEX_OBJ_AFTER_KEY;
        t.key_trie_state = 0;
        t.allow_key_general = 0;
        t.u16_accum = 0;
        t.utf8_len = 0;
        loom_js_reset_ws(&t);
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (b == '\\') {
        t.utf8_len = 255u;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (b >= 0x80u) {
        uint8_t nu = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, b);
        if (nu == LOOM_JSON_UTF8_REJECT) {
          return;
        }
        t.utf8_state = nu;
      }
      uint16_t nt = LOOM_JS_NO_TRIE;
      loom_js_trie_step(p, f->node_id, f->cursor, t.key_trie_state, b, &nt,
                        false);
      t.key_trie_state = nt;
      loom_js_thread_set_push(out, &t);
      return;
    }

    case JS_LEX_OBJ_AFTER_KEY: {
      if (loom_grammar_step_ws_fields(&t.ws_phase, &t.ws_count, b)) {
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (b == ':') {
        const uint16_t vnode = t.stack[t.depth - 1].pending_val_node;
        loom_js_expand_enter(p, vnode, &t, out);
      }
      return;
    }

    case JS_LEX_ARR_FIRST:
    case JS_LEX_ARR_NEXT: {
      if (loom_grammar_step_ws_fields(&t.ws_phase, &t.ws_count, b)) {
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (b == ' ' || b == '\t' || b == '\n') {
        return;
      }
      const loom_js_frame_t* f = &t.stack[t.depth - 1];
      const loom_js_node_t* anode = &p->nodes[f->node_id];
      const uint32_t min_items =
          (anode->kind == LOOM_JS_NODE_ARRAY) ? anode->u.array.min_items : 0;
      const uint32_t max_items =
          (anode->kind == LOOM_JS_NODE_ARRAY)
              ? (anode->u.array.has_rest ? anode->u.array.max_items
                                         : anode->u.array.prefix_count)
              : UINT32_MAX;
      if (t.lex_mode == JS_LEX_ARR_FIRST && b == ']') {
        if (f->cursor >= min_items) {
          loom_js_pop_container(p, &t);
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (f->cursor >= max_items) {
        return;
      }
      uint16_t item_node = LOOM_JS_NO_NODE;
      if (anode->kind == LOOM_JS_NODE_ANY) {
        item_node = f->node_id;
      } else if (f->cursor < anode->u.array.prefix_count) {
        item_node = anode->u.array.prefix_nodes[f->cursor];
      } else if (anode->u.array.has_rest) {
        item_node = anode->u.array.rest_node;
      } else {
        return;
      }
      loom_js_reset_ws(&t);
      const uint16_t nid = loom_js_deref_node(p, item_node);
      const loom_js_node_t* in_node = &p->nodes[nid];
      if (in_node->kind == LOOM_JS_NODE_ANYOF) {
        for (uint16_t bi = 0; bi < in_node->u.anyof.count; ++bi) {
          const uint16_t leaf_id = in_node->u.anyof.branches[bi];
          IREE_ASSERT(p->nodes[leaf_id].kind != LOOM_JS_NODE_ANYOF &&
                      p->nodes[leaf_id].kind != LOOM_JS_NODE_REF);
          loom_js_thread_t copy;
          loom_js_init_enter_thread(leaf_id, &t, &copy);
          loom_js_step_thread_byte(p, &copy, b, out);
        }
        return;
      }
      loom_js_thread_t copy;
      loom_js_init_enter_thread(nid, &t, &copy);
      loom_js_step_thread_byte(p, &copy, b, out);
      return;
    }

    case JS_LEX_AFTER_VALUE: {
      if (loom_grammar_step_ws_fields(&t.ws_phase, &t.ws_count, b)) {
        loom_js_thread_set_push(out, &t);
        return;
      }
      const loom_js_frame_t* f = &t.stack[t.depth - 1];
      const loom_js_node_t* pnode = &p->nodes[f->node_id];
      if (pnode->kind == LOOM_JS_NODE_ARRAY) {
        const uint32_t max_items = pnode->u.array.has_rest
                                       ? pnode->u.array.max_items
                                       : pnode->u.array.prefix_count;
        if (b == ']') {
          if (f->cursor >= pnode->u.array.min_items) {
            loom_js_pop_container(p, &t);
            loom_js_thread_set_push(out, &t);
          }
          return;
        }
        if (b == ',' && f->cursor < max_items) {
          loom_js_reset_ws(&t);
          t.lex_mode = JS_LEX_ARR_NEXT;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (pnode->kind == LOOM_JS_NODE_OBJECT) {
        if (b == '}') {
          if (loom_js_can_close_obj(pnode, f->cursor)) {
            loom_js_pop_container(p, &t);
            loom_js_thread_set_push(out, &t);
          }
          return;
        }
        if (b == ',' && loom_js_can_continue_obj(pnode, f->cursor)) {
          loom_js_reset_ws(&t);
          t.lex_mode = JS_LEX_OBJ_AFTER_COMMA;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      // LOOM_JS_NODE_ANY container: frame->reserved is 1 for '[' and 0 for '{'.
      if (f->reserved) {
        if (b == ']') {
          loom_js_pop_container(p, &t);
          loom_js_thread_set_push(out, &t);
        } else if (b == ',') {
          loom_js_reset_ws(&t);
          t.lex_mode = JS_LEX_ARR_NEXT;
          loom_js_thread_set_push(out, &t);
        }
      } else {
        if (b == '}') {
          loom_js_pop_container(p, &t);
          loom_js_thread_set_push(out, &t);
        } else if (b == ',') {
          loom_js_reset_ws(&t);
          t.lex_mode = JS_LEX_OBJ_AFTER_COMMA;
          loom_js_thread_set_push(out, &t);
        }
      }
      return;
    }

    case JS_LEX_STRING_BODY: {
      if (b < 0x20u) {
        return;
      }
      if (t.utf8_state != LOOM_JSON_UTF8_ACCEPT) {
        if (b < 0x80u) {
          return;
        }
        uint8_t nu = loom_json_utf8_step(t.utf8_state, b);
        if (nu == LOOM_JSON_UTF8_REJECT) {
          return;
        }
        if (nu == LOOM_JSON_UTF8_ACCEPT) {
          uint32_t cp = loom_js_decode_utf8_last(t.utf8_buf, t.utf8_len, b);
          t.utf8_state = LOOM_JSON_UTF8_ACCEPT;
          t.utf8_len = 0;
          memset(t.utf8_buf, 0, sizeof(t.utf8_buf));
          if (!loom_js_string_accept_cp(p, &t, cp)) {
            return;
          }
        } else {
          if (t.utf8_len >= 3) {
            return;
          }
          t.utf8_buf[t.utf8_len++] = b;
          t.utf8_state = nu;
          uint32_t rlo = 0, rhi = 0;
          if (!loom_js_utf8_prefix_cp_range(nu, t.utf8_buf, t.utf8_len, &rlo,
                                            &rhi) ||
              !loom_js_string_can_prefix_cp_range(p, &t, rlo, rhi)) {
            return;
          }
        }
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (t.expect_low_surr) {
        if (b == '\\') {
          t.lex_mode = JS_LEX_STRING_SURR_BS;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (b == '"') {
        const loom_js_node_t* sn = &p->nodes[t.leaf_node];
        if (sn->kind == LOOM_JS_NODE_STRING) {
          if (t.cp_count < sn->u.string.min_length) {
            return;
          }
          if (sn->u.string.dfa_id != LOOM_JS_NO_DFA &&
              !p->dfas[sn->u.string.dfa_id].states[t.dfa_state].accepting) {
            return;
          }
        }
        loom_js_finish_value(p, &t);
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (b == '\\') {
        const loom_js_node_t* sn = &p->nodes[t.leaf_node];
        if (sn->kind == LOOM_JS_NODE_STRING &&
            t.cp_count >= sn->u.string.max_length) {
          return;
        }
        // Only enter escape sequence if the current string DFA state has at
        // least one valid continuation codepoint.
        if (!loom_js_string_can_prefix_cp_range(p, &t, 0, 0x10FFFFu)) {
          return;
        }
        t.lex_mode = JS_LEX_STRING_ESCAPE;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (b >= 0x80u) {
        uint8_t nu = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, b);
        if (nu == LOOM_JSON_UTF8_REJECT) {
          return;
        }
        t.utf8_state = nu;
        t.utf8_len = 1;
        t.utf8_buf[0] = b;
        uint32_t rlo = 0, rhi = 0;
        if (!loom_js_utf8_prefix_cp_range(nu, t.utf8_buf, 1, &rlo, &rhi) ||
            !loom_js_string_can_prefix_cp_range(p, &t, rlo, rhi)) {
          return;
        }
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (!loom_js_string_accept_cp(p, &t, (uint32_t)b)) {
        return;
      }
      loom_js_thread_set_push(out, &t);
      return;
    }

    case JS_LEX_STRING_ESCAPE: {
      uint32_t cp = 0;
      switch (b) {
        case '"':
          cp = '"';
          break;
        case '\\':
          cp = '\\';
          break;
        case '/':
          cp = '/';
          break;
        case 'b':
          cp = '\b';
          break;
        case 'f':
          cp = '\f';
          break;
        case 'n':
          cp = '\n';
          break;
        case 'r':
          cp = '\r';
          break;
        case 't':
          cp = '\t';
          break;
        case 'u':
          t.u16_accum = 0;
          t.lex_mode = JS_LEX_STRING_U1;
          loom_js_thread_set_push(out, &t);
          return;
        default:
          return;
      }
      if (!loom_js_string_accept_cp(p, &t, cp)) {
        return;
      }
      t.lex_mode = JS_LEX_STRING_BODY;
      loom_js_thread_set_push(out, &t);
      return;
    }

    case JS_LEX_STRING_SURR_BS:
      if (b == 'u') {
        t.lex_mode = JS_LEX_STRING_SURR_U;
        t.u16_accum = 0;
        loom_js_thread_set_push(out, &t);
      }
      return;

    case JS_LEX_STRING_SURR_U:
    case JS_LEX_STRING_U1:
    case JS_LEX_STRING_U2:
    case JS_LEX_STRING_U3:
    case JS_LEX_STRING_U4: {
      if (t.lex_mode == JS_LEX_STRING_SURR_U) {
        t.u16_accum = 0;
        t.lex_mode = JS_LEX_STRING_U1;
      }
      uint16_t hx = 0;
      if (!loom_json_hex_digit(b, &hx)) {
        return;
      }
      uint16_t next_u16 = (uint16_t)((t.u16_accum << 4) | hx);
      if (t.lex_mode < JS_LEX_STRING_U4) {
        const unsigned rem_nibbles = (unsigned)(JS_LEX_STRING_U4 - t.lex_mode);
        const uint16_t lo16 = (uint16_t)(next_u16 << (rem_nibbles * 4u));
        const uint16_t hi16 =
            (uint16_t)(lo16 | ((1u << (rem_nibbles * 4u)) - 1u));
        if (t.expect_low_surr) {
          if (hi16 < 0xDC00u || lo16 > 0xDFFFu) {
            return;
          }
          uint32_t clo = 0x10000u +
                         (((uint32_t)(t.high_surr - 0xD800u)) << 10) +
                         (lo16 > 0xDC00u ? (lo16 - 0xDC00u) : 0u);
          uint32_t chi = 0x10000u +
                         (((uint32_t)(t.high_surr - 0xD800u)) << 10) +
                         (hi16 < 0xDFFFu ? (hi16 - 0xDC00u) : 0x3FFu);
          if (!loom_js_string_can_prefix_cp_range(p, &t, clo, chi)) {
            return;
          }
        } else {
          if (lo16 >= 0xDC00u && hi16 <= 0xDFFFu) {
            return;
          }
          bool ok = false;
          if (lo16 < 0xD800u) {
            uint32_t bhi = (hi16 < 0xD800u) ? hi16 : 0xD7FFu;
            if (loom_js_string_can_prefix_cp_range(p, &t, lo16, bhi)) {
              ok = true;
            }
          }
          if (!ok && hi16 > 0xDFFFu) {
            uint32_t blo = (lo16 > 0xDFFFu) ? lo16 : 0xE000u;
            if (loom_js_string_can_prefix_cp_range(p, &t, blo, hi16)) {
              ok = true;
            }
          }
          if (!ok && hi16 >= 0xD800u && lo16 <= 0xDBFFu) {
            uint16_t h0 = lo16 > 0xD800u ? lo16 : 0xD800u;
            uint16_t h1 = hi16 < 0xDBFFu ? hi16 : 0xDBFFu;
            uint32_t slo = 0x10000u + (((uint32_t)(h0 - 0xD800u)) << 10);
            uint32_t shi =
                0x10000u + (((uint32_t)(h1 - 0xD800u)) << 10) + 0x3FFu;
            if (loom_js_string_can_prefix_cp_range(p, &t, slo, shi)) {
              ok = true;
            }
          }
          if (!ok) {
            return;
          }
        }
        t.u16_accum = next_u16;
        ++t.lex_mode;
        loom_js_thread_set_push(out, &t);
        return;
      }
      // Fourth hex nibble.
      if (t.expect_low_surr) {
        if (next_u16 < 0xDC00u || next_u16 > 0xDFFFu) {
          return;
        }
        uint32_t cp = 0x10000u + (((uint32_t)(t.high_surr - 0xD800u)) << 10) +
                      (uint32_t)(next_u16 - 0xDC00u);
        t.expect_low_surr = 0;
        t.high_surr = 0;
        if (!loom_js_string_accept_cp(p, &t, cp)) {
          return;
        }
        t.u16_accum = 0;
        t.lex_mode = JS_LEX_STRING_BODY;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (next_u16 >= 0xD800u && next_u16 <= 0xDBFFu) {
        uint32_t slo = 0x10000u + (((uint32_t)(next_u16 - 0xD800u)) << 10);
        if (!loom_js_string_can_prefix_cp_range(p, &t, slo, slo + 0x3FFu)) {
          return;
        }
        t.expect_low_surr = 1;
        t.high_surr = next_u16;
        t.u16_accum = 0;
        t.lex_mode = JS_LEX_STRING_BODY;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (next_u16 >= 0xDC00u && next_u16 <= 0xDFFFu) {
        return;
      }
      if (!loom_js_string_accept_cp(p, &t, (uint32_t)next_u16)) {
        return;
      }
      t.u16_accum = 0;
      t.lex_mode = JS_LEX_STRING_BODY;
      loom_js_thread_set_push(out, &t);
      return;
    }

    case JS_LEX_DFA: {
      const loom_js_node_t* ln = &p->nodes[t.leaf_node];
      const loom_js_dfa_t* dfa = &p->dfas[ln->u.dfa_leaf.dfa_id];
      uint16_t nxt = 0;
      if (t.utf8_state == LOOM_JSON_UTF8_ACCEPT &&
          loom_js_dfa_find_edge(dfa, t.dfa_state, b, &nxt)) {
        t.dfa_state = nxt;
        if (dfa->states[nxt].accepting && dfa->states[nxt].edge_count == 0) {
          loom_js_finish_value(p, &t);
        } else if (b >= 0x80u) {
          uint8_t nu = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, b);
          if (nu == LOOM_JSON_UTF8_REJECT) {
            return;
          }
          t.utf8_state = nu;
        }
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (t.utf8_state != LOOM_JSON_UTF8_ACCEPT) {
        if (b >= 0x80u && loom_js_dfa_find_edge(dfa, t.dfa_state, b, &nxt)) {
          uint8_t nu = loom_json_utf8_step(t.utf8_state, b);
          if (nu == LOOM_JSON_UTF8_REJECT) {
            return;
          }
          t.utf8_state = nu;
          t.dfa_state = nxt;
          if (nu == LOOM_JSON_UTF8_ACCEPT && dfa->states[nxt].accepting &&
              dfa->states[nxt].edge_count == 0) {
            loom_js_finish_value(p, &t);
          }
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (dfa->states[t.dfa_state].accepting && t.depth > 0) {
        loom_js_finish_value(p, &t);
        loom_js_step_thread_byte(p, &t, b, out);
      }
      return;
    }

    case JS_LEX_BOOL_T1:
      if (b == 'r') {
        t.lex_mode = JS_LEX_BOOL_T2;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_BOOL_T2:
      if (b == 'u') {
        t.lex_mode = JS_LEX_BOOL_T3;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_BOOL_T3:
      if (b == 'e') {
        loom_js_finish_value(p, &t);
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_BOOL_F1:
      if (b == 'a') {
        t.lex_mode = JS_LEX_BOOL_F2;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_BOOL_F2:
      if (b == 'l') {
        t.lex_mode = JS_LEX_BOOL_F3;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_BOOL_F3:
      if (b == 's') {
        t.lex_mode = JS_LEX_BOOL_F4;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_BOOL_F4:
      if (b == 'e') {
        loom_js_finish_value(p, &t);
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_NULL_1:
      if (b == 'u') {
        t.lex_mode = JS_LEX_NULL_2;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_NULL_2:
      if (b == 'l') {
        t.lex_mode = JS_LEX_NULL_3;
        loom_js_thread_set_push(out, &t);
      }
      return;
    case JS_LEX_NULL_3:
      if (b == 'l') {
        loom_js_finish_value(p, &t);
        loom_js_thread_set_push(out, &t);
      }
      return;

    case JS_LEX_NUM_SIGN:
      if (b == '0') {
        t.lex_mode = JS_LEX_NUM_ZERO;
        loom_js_thread_set_push(out, &t);
      } else if (b >= '1' && b <= '9') {
        t.lex_mode = JS_LEX_NUM_INT;
        t.num_count = 1;
        loom_js_thread_set_push(out, &t);
      }
      return;

    case JS_LEX_NUM_ZERO:
    case JS_LEX_NUM_INT: {
      const loom_js_node_t* ln = &p->nodes[t.leaf_node];
      const bool allow_float = (ln->kind != LOOM_JS_NODE_INT_UNBOUNDED);
      if (t.lex_mode == JS_LEX_NUM_INT && b >= '0' && b <= '9') {
        if (t.num_count < LOOM_JS_MAX_NUM_DIGITS) {
          ++t.num_count;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (allow_float && b == '.') {
        t.lex_mode = JS_LEX_NUM_DOT;
        t.num_count = 0;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (allow_float && (b == 'e' || b == 'E')) {
        t.lex_mode = JS_LEX_NUM_EXP_E;
        t.num_count = 0;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (t.depth > 0) {
        loom_js_finish_value(p, &t);
        loom_js_step_thread_byte(p, &t, b, out);
      }
      return;
    }

    case JS_LEX_NUM_DOT:
      if (b >= '0' && b <= '9') {
        t.lex_mode = JS_LEX_NUM_FRAC;
        t.num_count = 1;
        loom_js_thread_set_push(out, &t);
      }
      return;

    case JS_LEX_NUM_FRAC:
      if (b >= '0' && b <= '9') {
        if (t.num_count < LOOM_JS_MAX_NUM_DIGITS) {
          ++t.num_count;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (b == 'e' || b == 'E') {
        t.lex_mode = JS_LEX_NUM_EXP_E;
        t.num_count = 0;
        loom_js_thread_set_push(out, &t);
        return;
      }
      if (t.depth > 0) {
        loom_js_finish_value(p, &t);
        loom_js_step_thread_byte(p, &t, b, out);
      }
      return;

    case JS_LEX_NUM_EXP_E:
      if (b == '+' || b == '-') {
        t.lex_mode = JS_LEX_NUM_EXP_SIGN;
        loom_js_thread_set_push(out, &t);
      } else if (b >= '0' && b <= '9') {
        t.lex_mode = JS_LEX_NUM_EXP_DIGITS;
        t.num_count = 1;
        loom_js_thread_set_push(out, &t);
      }
      return;

    case JS_LEX_NUM_EXP_SIGN:
      if (b >= '0' && b <= '9') {
        t.lex_mode = JS_LEX_NUM_EXP_DIGITS;
        t.num_count = 1;
        loom_js_thread_set_push(out, &t);
      }
      return;

    case JS_LEX_NUM_EXP_DIGITS:
      if (b >= '0' && b <= '9') {
        if (t.num_count < 3) {
          ++t.num_count;
          loom_js_thread_set_push(out, &t);
        }
        return;
      }
      if (t.depth > 0) {
        loom_js_finish_value(p, &t);
        loom_js_step_thread_byte(p, &t, b, out);
      }
      return;
  }
}

static IREE_ATTRIBUTE_NOINLINE bool loom_js_single_thread_accepts_bytes(
    const loom_js_program_t* p, const loom_js_thread_t* initial_t,
    const uint8_t* bytes, iree_host_size_t length, bool is_byte_token,
    loom_js_thread_set_t* tmp_a, loom_js_thread_set_t* tmp_b) {
  if (!length) {
    return false;
  }
  tmp_a->count = 0;
  tmp_a->overflow = false;
  loom_js_step_thread_byte(p, initial_t, bytes[0], tmp_a);
  if (!tmp_a->count) {
    return false;
  }
  if (tmp_a->overflow) {
    IREE_ASSERT(false && "json_schema thread set overflow unreachable");
    return false;
  }
  const loom_js_thread_set_t* cur = tmp_a;
  for (iree_host_size_t i = 1; i < length; ++i) {
    loom_js_thread_set_t* dst = (cur == tmp_a) ? tmp_b : tmp_a;
    dst->count = 0;
    dst->overflow = cur->overflow;
    const uint8_t b = bytes[i];
    for (uint16_t k = 0; k < cur->count; ++k) {
      loom_js_step_thread_byte(p, &cur->threads[k], b, dst);
    }
    if (!dst->count) {
      return false;
    }
    if (dst->overflow) {
      IREE_ASSERT(false && "json_schema thread set overflow unreachable");
      return false;
    }
    cur = dst;
  }
  if (!is_byte_token) {
    for (uint16_t k = 0; k < cur->count; ++k) {
      if (cur->threads[k].utf8_state == LOOM_JSON_UTF8_ACCEPT) {
        return true;
      }
    }
    return false;
  }
  return true;
}

static IREE_ATTRIBUTE_NOINLINE bool loom_js_any_thread_accepts_bytes(
    const loom_js_program_t* p, const loom_js_thread_set_t* origin,
    uint64_t candidate_mask, const uint8_t* bytes, iree_host_size_t length,
    bool is_byte_token, loom_js_thread_set_t* tmp_a,
    loom_js_thread_set_t* tmp_b) {
  if (!length || !origin->count || origin->overflow) {
    return false;
  }
  const uint64_t active_mask =
      (origin->count >= 64u) ? ~0ull : ((1ull << origin->count) - 1ull);
  uint64_t tm = candidate_mask & active_mask;
  while (tm) {
    const unsigned k = (unsigned)__builtin_ctzll(tm);
    tm &= tm - 1ull;
    if (loom_js_single_thread_accepts_bytes(p, &origin->threads[k], bytes,
                                            length, is_byte_token, tmp_a,
                                            tmp_b)) {
      return true;
    }
  }
  return false;
}

static bool loom_js_step_token_bytes(
    const loom_js_program_t* p, const loom_js_thread_set_t* initial,
    const uint8_t* bytes, iree_host_size_t length, bool is_byte_token,
    loom_js_thread_set_t* tmp_a, loom_js_thread_set_t* tmp_b,
    loom_js_thread_set_t* out_next) {
  if (!length) {
    return false;
  }
  if (!out_next) {
    return loom_js_any_thread_accepts_bytes(p, initial, ~0ull, bytes, length,
                                            is_byte_token, tmp_a, tmp_b);
  }
  const loom_js_thread_set_t* cur = initial;
  for (iree_host_size_t i = 0; i < length; ++i) {
    loom_js_thread_set_t* dst =
        (i + 1 == length) ? out_next : ((cur == tmp_a) ? tmp_b : tmp_a);
    dst->count = 0;
    dst->overflow = cur->overflow;
    const uint8_t b = bytes[i];
    for (uint16_t k = 0; k < cur->count; ++k) {
      loom_js_step_thread_byte(p, &cur->threads[k], b, dst);
    }
    if (!dst->count) {
      out_next->overflow = dst->overflow;
      return false;
    }
    if (dst->overflow) {
      IREE_ASSERT(false && "json_schema thread set overflow unreachable");
      out_next->overflow = true;
      return false;
    }
    cur = dst;
  }
  if (!is_byte_token) {
    // Non-byte-accumulator tokens must end with complete UTF-8 across every
    // surviving thread (unless some thread finished into non-UTF-8 state).
    bool any_complete = false;
    for (uint16_t k = 0; k < cur->count; ++k) {
      if (cur->threads[k].utf8_state == LOOM_JSON_UTF8_ACCEPT) {
        any_complete = true;
        break;
      }
    }
    if (!any_complete) {
      return false;
    }
    // Filter out any non-byte surviving branch still stuck mid-UTF-8.
    uint16_t keep = 0;
    for (uint16_t k = 0; k < out_next->count; ++k) {
      if (out_next->threads[k].utf8_state == LOOM_JSON_UTF8_ACCEPT) {
        if (keep != k) {
          loom_js_thread_copy(&out_next->threads[keep], &out_next->threads[k]);
        }
        ++keep;
      }
    }
    out_next->count = keep;
  }
  return true;
}

static bool loom_js_thread_allows_eos(const loom_js_program_t* p,
                                      const loom_js_thread_t* t) {
  if (t->utf8_state != LOOM_JSON_UTF8_ACCEPT || t->expect_low_surr ||
      t->depth != 0) {
    return false;
  }
  if (t->lex_mode == JS_LEX_ROOT_DONE || t->lex_mode == JS_LEX_NUM_ZERO ||
      t->lex_mode == JS_LEX_NUM_INT || t->lex_mode == JS_LEX_NUM_FRAC ||
      t->lex_mode == JS_LEX_NUM_EXP_DIGITS) {
    return true;
  }
  if (t->lex_mode == JS_LEX_DFA) {
    const loom_js_node_t* ln = &p->nodes[t->leaf_node];
    const loom_js_dfa_t* dfa = &p->dfas[ln->u.dfa_leaf.dfa_id];
    return dfa->states[t->dfa_state].accepting != 0;
  }
  return false;
}

static bool loom_js_accepts_callback(const void* state, const uint8_t* bytes,
                                     iree_host_size_t length,
                                     bool is_byte_token) {
  loom_js_schema_grammar_t* g = (loom_js_schema_grammar_t*)state;
  g->scratch_cb_a.count = 0;
  g->scratch_cb_a.overflow = false;
  g->scratch_cb_b.count = 0;
  g->scratch_cb_b.overflow = false;
  return loom_js_step_token_bytes(&g->program, &g->active, bytes, length,
                                  is_byte_token, &g->scratch_cb_a,
                                  &g->scratch_cb_b, NULL);
}

// Checks whether every active thread is in a clean JS_LEX_STRING_BODY value
// state (at UTF8_ACCEPT without pending surrogate/escape state) and sets
// |out_all_nodfa| when no thread has a compiled string DFA.
static bool loom_js_all_threads_clean_string(const loom_js_schema_grammar_t* g,
                                             bool* out_all_nodfa,
                                             bool* out_all_unbounded_close) {
  const uint32_t max_tok_cp = g->base.vocab_cache->max_token_codepoints;
  bool all_nodfa = true;
  bool all_unbounded_close = (max_tok_cp > 0);
  if (g->active.count == 0) {
    *out_all_nodfa = false;
    *out_all_unbounded_close = false;
    return false;
  }
  for (uint16_t k = 0; k < g->active.count; ++k) {
    const loom_js_thread_t* t = &g->active.threads[k];
    if (t->lex_mode != JS_LEX_STRING_BODY ||
        t->utf8_state != LOOM_JSON_UTF8_ACCEPT || t->expect_low_surr ||
        t->utf8_len != 0) {
      *out_all_nodfa = false;
      *out_all_unbounded_close = false;
      return false;
    }
    const loom_js_node_t* sn = &g->program.nodes[t->leaf_node];
    const bool has_dfa = (sn->kind == LOOM_JS_NODE_STRING &&
                          sn->u.string.dfa_id != LOOM_JS_NO_DFA);
    if (has_dfa) {
      all_nodfa = false;
      all_unbounded_close = false;
    } else if (sn->kind == LOOM_JS_NODE_STRING) {
      const uint32_t need = (sn->u.string.min_length > t->cp_count)
                                ? (sn->u.string.min_length - t->cp_count)
                                : 0u;
      const uint32_t rem = (sn->u.string.max_length >= t->cp_count)
                               ? (sn->u.string.max_length - t->cp_count)
                               : 0u;
      if (need != 0u || rem < max_tok_cp) {
        all_unbounded_close = false;
      }
    }
  }
  *out_all_nodfa = all_nodfa;
  *out_all_unbounded_close = all_unbounded_close;
  return true;
}

// Fast path 1: multi-thread and bounded-length no-DFA JS_LEX_STRING_BODY.
// Uses precomputed string_cp_len[id] for bounded min/maxLength bit-scanning.
static bool loom_js_try_fast_string_nodfa(loom_js_schema_grammar_t* g,
                                          bool is_first_token,
                                          uint32_t vocab_limit,
                                          iree_host_size_t cache_words,
                                          uint32_t* out_mask) {
  bool all_nodfa = false;
  bool all_unbounded_close = false;
  if (!loom_js_all_threads_clean_string(g, &all_nodfa, &all_unbounded_close) ||
      !all_nodfa) {
    return false;
  }
  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  uint32_t need_cp[LOOM_JS_MAX_ACTIVE_STATES];
  uint32_t rem_cp[LOOM_JS_MAX_ACTIVE_STATES];
  uint32_t max_rem_cp = 0;
  bool any_unbounded_close = false;
  for (uint16_t k = 0; k < g->active.count; ++k) {
    const loom_js_thread_t* t = &g->active.threads[k];
    const loom_js_node_t* sn = &g->program.nodes[t->leaf_node];
    const uint32_t min_len =
        (sn->kind == LOOM_JS_NODE_STRING) ? sn->u.string.min_length : 0u;
    const uint32_t max_len = (sn->kind == LOOM_JS_NODE_STRING)
                                 ? sn->u.string.max_length
                                 : UINT32_MAX;
    need_cp[k] = (min_len > t->cp_count) ? (min_len - t->cp_count) : 0u;
    rem_cp[k] = (max_len >= t->cp_count) ? (max_len - t->cp_count) : 0u;
    if (rem_cp[k] > max_rem_cp) {
      max_rem_cp = rem_cp[k];
    }
    if (need_cp[k] == 0u && rem_cp[k] >= cache->max_token_codepoints) {
      any_unbounded_close = true;
    }
  }

  if (max_rem_cp >= cache->max_token_codepoints) {
    memcpy(out_mask, cache->mask_string_safe_utf8,
           cache_words * sizeof(uint32_t));
  } else if (max_rem_cp > 0 && cache->string_cp_len) {
    for (iree_host_size_t w = 0; w < cache_words; ++w) {
      uint32_t bits = cache->mask_string_safe_utf8[w];
      uint32_t ok_bits = 0;
      while (bits) {
        unsigned bit = (unsigned)__builtin_ctz(bits);
        bits &= bits - 1u;
        const uint32_t id = (uint32_t)((w << 5) + bit);
        if (id >= vocab_limit) {
          break;
        }
        const uint8_t cpl = cache->string_cp_len[id];
        if (cpl < 255u) {
          if ((uint32_t)cpl <= max_rem_cp) {
            ok_bits |= (1u << bit);
          }
        } else {
          const uint32_t start = cache->offsets[id];
          const iree_host_size_t len = cache->offsets[id + 1] - start;
          const bool is_byte =
              loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
          if (loom_js_step_token_bytes(&g->program, &g->active,
                                       cache->data + start, len, is_byte,
                                       &g->scratch_a, &g->scratch_b, NULL)) {
            ok_bits |= (1u << bit);
          }
        }
      }
      out_mask[w] = ok_bits;
    }
  }

  if (any_unbounded_close) {
    for (iree_host_size_t w = 0; w < cache_words; ++w) {
      out_mask[w] |= cache->mask_string_close_exact[w];
    }
  } else {
    for (iree_host_size_t w = 0; w < cache_words; ++w) {
      uint32_t bits = cache->mask_string_close_exact[w];
      while (bits) {
        unsigned bit = (unsigned)__builtin_ctz(bits);
        bits &= bits - 1u;
        const uint32_t id = (uint32_t)((w << 5) + bit);
        if (id >= vocab_limit) {
          break;
        }
        const uint8_t cpl =
            cache->string_cp_len ? cache->string_cp_len[id] : 255u;
        if (cpl < 255u) {
          for (uint16_t k = 0; k < g->active.count; ++k) {
            if ((uint32_t)cpl >= need_cp[k] && (uint32_t)cpl <= rem_cp[k]) {
              out_mask[w] |= (1u << bit);
              break;
            }
          }
        } else {
          const uint32_t start = cache->offsets[id];
          const iree_host_size_t len = cache->offsets[id + 1] - start;
          const bool is_byte =
              loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
          if (loom_js_step_token_bytes(&g->program, &g->active,
                                       cache->data + start, len, is_byte,
                                       &g->scratch_a, &g->scratch_b, NULL)) {
            out_mask[w] |= (1u << bit);
          }
        }
      }
    }
  }

  if (cache_words > 0 && cache_words * 32u > vocab_limit) {
    out_mask[cache_words - 1] &= ((1u << (vocab_limit & 31u)) - 1u);
  }

  if (max_rem_cp > 0) {
    const uint32_t* stay = cache->string_stay_ids;
    for (iree_host_size_t i = 0; i < cache->string_stay_count; ++i) {
      const uint32_t id = stay[i];
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = cache->offsets[id];
      const iree_host_size_t len = cache->offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_step_token_bytes(&g->program, &g->active, cache->data + start,
                                   len, is_byte, &g->scratch_a, &g->scratch_b,
                                   NULL)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }

  const loom_js_thread_set_t* close_origin = &g->active;
  if (all_unbounded_close) {
    g->scratch_c.count = 0;
    g->scratch_c.overflow = false;
    for (uint16_t k = 0; k < g->active.count; ++k) {
      loom_js_thread_t ft;
      loom_js_thread_copy(&ft, &g->active.threads[k]);
      loom_js_finish_value(&g->program, &ft);
      loom_js_thread_set_push(&g->scratch_c, &ft);
    }
    close_origin = &g->scratch_c;
  }
  const loom_runtime_vocab_boundary_token_t* lists[2] = {
      cache->string_close_ws,
      cache->string_close_other,
  };
  const iree_host_size_t counts[2] = {
      cache->string_close_ws_count,
      cache->string_close_other_count,
  };
  for (int li = 0; li < 2; ++li) {
    for (iree_host_size_t i = 0; i < counts[li]; ++i) {
      const uint32_t id = lists[li][i].token_id;
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start =
          cache->offsets[id] +
          (all_unbounded_close ? lists[li][i].post_quote_offset : 0u);
      const iree_host_size_t len = cache->offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_step_token_bytes(&g->program, close_origin,
                                   cache->data + start, len, is_byte,
                                   &g->scratch_a, &g->scratch_b, NULL)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }
  if (is_first_token) {
    loom_grammar_patch_first_tokens(&g->base, loom_js_accepts_callback, g,
                                    out_mask);
  }
  return true;
}

static inline bool loom_js_fp1b_step_utf8(const loom_js_fp1b_thread_t* fp,
                                          const uint8_t* bytes,
                                          iree_host_size_t len,
                                          bool require_accepting) {
  uint16_t cur = fp->start_state;
  iree_host_size_t i = 0;
  while (i < len) {
    const uint8_t c0 = bytes[i];
    uint16_t nxt = UINT16_MAX;
    if (c0 < 0x80u) {
      if (cur == fp->start_state) {
        nxt = fp->ascii_next[c0 - 0x20u];
      } else if (!loom_js_dfa_find_edge(fp->dfa, cur, c0, &nxt)) {
        nxt = UINT16_MAX;
      }
      ++i;
    } else {
      uint32_t cp = 0;
      if ((c0 & 0xE0u) == 0xC0u) {
        cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (bytes[i + 1] & 0x3Fu);
        i += 2;
      } else if ((c0 & 0xF0u) == 0xE0u) {
        cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
             ((uint32_t)(bytes[i + 1] & 0x3Fu) << 6) | (bytes[i + 2] & 0x3Fu);
        i += 3;
      } else {
        cp = ((uint32_t)(c0 & 0x07u) << 18) |
             ((uint32_t)(bytes[i + 1] & 0x3Fu) << 12) |
             ((uint32_t)(bytes[i + 2] & 0x3Fu) << 6) | (bytes[i + 3] & 0x3Fu);
        i += 4;
      }
      if (!loom_js_dfa_find_edge(fp->dfa, cur, cp, &nxt)) {
        nxt = UINT16_MAX;
      }
    }
    if (nxt == UINT16_MAX) {
      return false;
    }
    cur = nxt;
  }
  return !require_accepting || fp->dfa->states[cur].accepting != 0;
}

// Fast path 1b: 1..64 active threads in clean JS_LEX_STRING_BODY with at least
// one pattern/format DFA. Restricts work to vocab_mask_cache's string-valid
// token partition and dispatches only to threads whose start byte allows b0.
static bool loom_js_try_fast_string_dfa(loom_js_schema_grammar_t* g,
                                        bool is_first_token,
                                        uint32_t vocab_limit,
                                        iree_host_size_t cache_words,
                                        uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  if (g->active.count == 0 || g->active.count > LOOM_JS_MAX_ACTIVE_STATES ||
      !cache->string_cp_len) {
    return false;
  }
  bool all_nodfa = false;
  bool all_unbounded_close = false;
  if (!loom_js_all_threads_clean_string(g, &all_nodfa, &all_unbounded_close) ||
      all_nodfa) {
    return false;
  }

  memset(g->first_byte_mask, 0, sizeof(g->first_byte_mask));
  uint64_t nodfa_mask = 0;
  uint64_t dfa_mask = 0;
  uint32_t max_rem_cp = 0;
  uint32_t max_nodfa_rem_cp = 0;

  for (uint16_t k = 0; k < g->active.count; ++k) {
    const loom_js_thread_t* t = &g->active.threads[k];
    const loom_js_node_t* sn = &g->program.nodes[t->leaf_node];
    loom_js_fp1b_thread_t* fp = &g->fp1b[k];
    fp->dfa = (sn->kind == LOOM_JS_NODE_STRING &&
               sn->u.string.dfa_id != LOOM_JS_NO_DFA)
                  ? &g->program.dfas[sn->u.string.dfa_id]
                  : NULL;
    fp->start_state = t->dfa_state;
    const uint32_t min_len =
        (sn->kind == LOOM_JS_NODE_STRING) ? sn->u.string.min_length : 0u;
    const uint32_t max_len = (sn->kind == LOOM_JS_NODE_STRING)
                                 ? sn->u.string.max_length
                                 : UINT32_MAX;
    fp->need_cp = (min_len > t->cp_count) ? (min_len - t->cp_count) : 0u;
    fp->rem_cp = (max_len >= t->cp_count) ? (max_len - t->cp_count) : 0u;
    if (fp->rem_cp > max_rem_cp) {
      max_rem_cp = fp->rem_cp;
    }
    const uint64_t kbit = 1ull << k;
    if (!fp->dfa) {
      nodfa_mask |= kbit;
      if (fp->rem_cp > max_nodfa_rem_cp) {
        max_nodfa_rem_cp = fp->rem_cp;
      }
      if (t->cp_count >= min_len) {
        g->first_byte_mask['"'] |= kbit;
      }
      if (fp->rem_cp > 0) {
        for (uint32_t b = 0x20u; b <= 0x7Fu; ++b) {
          if (b != '"') {
            g->first_byte_mask[b] |= kbit;
          }
        }
        for (uint32_t b = 0xC2u; b <= 0xF4u; ++b) {
          g->first_byte_mask[b] |= kbit;
        }
      }
    } else {
      dfa_mask |= kbit;
      for (uint32_t i = 0; i < 96u; ++i) {
        fp->ascii_next[i] = UINT16_MAX;
      }
      if (t->cp_count >= min_len &&
          fp->dfa->states[fp->start_state].accepting) {
        g->first_byte_mask['"'] |= kbit;
      }
      if (fp->rem_cp > 0) {
        const loom_js_dfa_state_t* st0 = &fp->dfa->states[fp->start_state];
        if (st0->edge_count > 0) {
          g->first_byte_mask['\\'] |= kbit;
        }
        for (uint16_t ei = 0; ei < st0->edge_count; ++ei) {
          const loom_js_dfa_edge_t edge = fp->dfa->edges[st0->edge_offset + ei];
          if (edge.lo <= 0x7Fu && edge.hi >= 0x20u) {
            const uint32_t alo = edge.lo < 0x20u ? 0x20u : edge.lo;
            const uint32_t ahi = edge.hi > 0x7Fu ? 0x7Fu : edge.hi;
            for (uint32_t b = alo; b <= ahi; ++b) {
              if (b != '"' && b != '\\') {
                fp->ascii_next[b - 0x20u] = edge.target;
                g->first_byte_mask[b] |= kbit;
              }
            }
          }
          if (edge.lo > 0x7Fu) {
            break;
          }
        }
        if (loom_js_dfa_has_overlap(fp->dfa, fp->start_state, 0x80u,
                                    0x10FFFFu)) {
          for (uint32_t b = 0xC2u; b <= 0xF4u; ++b) {
            const uint8_t lb = (uint8_t)b;
            const uint8_t nu = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, lb);
            uint32_t rlo = 0, rhi = 0;
            if (nu != LOOM_JSON_UTF8_REJECT &&
                loom_js_utf8_prefix_cp_range(nu, &lb, 1, &rlo, &rhi) &&
                loom_js_dfa_has_overlap(fp->dfa, fp->start_state, rlo, rhi)) {
              g->first_byte_mask[b] |= kbit;
            }
          }
        }
      }
    }
  }

  const uint32_t* offsets = cache->offsets;
  const uint8_t* data = cache->data;
  const uint32_t* bucket_ids = cache->bucket_token_ids;

  // Pass 1: safe UTF-8 body tokens filtered per bucket by first_byte_mask.
  if (max_rem_cp > 0) {
    for (uint32_t b = 0x20u; b <= 0xF4u; ++b) {
      if (b == '"' || b == '\\' || (b >= 0x80u && b < 0xC2u)) {
        continue;
      }
      const uint64_t tm_init = g->first_byte_mask[b];
      if (!tm_init) {
        continue;
      }
      const uint32_t begin = cache->bucket_offsets[b];
      const uint32_t end = cache->bucket_offsets[b + 1];
      for (uint32_t idx = begin; idx < end; ++idx) {
        const uint32_t id = bucket_ids[idx];
        if (id >= vocab_limit) {
          continue;
        }
        if ((cache->mask_string_safe_utf8[id >> 5] & (1u << (id & 31u))) == 0) {
          continue;
        }
        const uint8_t raw_cpl = cache->string_cp_len[id];
        if (raw_cpl < 255u) {
          const uint32_t cpl = raw_cpl;
          if (cpl > max_rem_cp) {
            continue;
          }
          if (nodfa_mask && cpl <= max_nodfa_rem_cp) {
            loom_grammar_set_bit(out_mask, id);
            continue;
          }
          const uint32_t start = offsets[id];
          const iree_host_size_t len = offsets[id + 1] - start;
          const uint8_t* bytes = data + start;
          bool matched = false;
          uint64_t tm = tm_init & dfa_mask;
          while (tm) {
            const unsigned k = (unsigned)__builtin_ctzll(tm);
            tm &= tm - 1ull;
            if (cpl <= g->fp1b[k].rem_cp &&
                loom_js_fp1b_step_utf8(&g->fp1b[k], bytes, len, false)) {
              matched = true;
              break;
            }
          }
          if (matched) {
            loom_grammar_set_bit(out_mask, id);
          }
          continue;
        }
        const uint32_t start = offsets[id];
        const iree_host_size_t len = offsets[id + 1] - start;
        const bool is_byte =
            loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
        if (loom_js_any_thread_accepts_bytes(&g->program, &g->active, tm_init,
                                             data + start, len, is_byte,
                                             &g->scratch_a, &g->scratch_b)) {
          loom_grammar_set_bit(out_mask, id);
        }
      }
    }
  }

  // Pass 2: tokens ending cleanly at closing '"'.
  for (iree_host_size_t w = 0; w < cache_words; ++w) {
    uint32_t bits = cache->mask_string_close_exact[w];
    while (bits) {
      const unsigned bit = (unsigned)__builtin_ctz(bits);
      bits &= bits - 1u;
      const uint32_t id = (uint32_t)((w << 5) + bit);
      if (id >= vocab_limit) {
        break;
      }
      const uint8_t raw_cpl = cache->string_cp_len[id];
      if (raw_cpl < 255u && (uint32_t)raw_cpl > max_rem_cp) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const uint8_t* bytes = data + start;
      const uint64_t tm_init = g->first_byte_mask[bytes[0]];
      if (!tm_init) {
        continue;
      }
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (!is_byte && raw_cpl < 255u && bytes[len - 1] == '"' &&
          (len <= 1 || memchr(bytes, '\\', len - 1) == NULL)) {
        bool matched = false;
        uint64_t tm = tm_init;
        while (tm) {
          const unsigned k = (unsigned)__builtin_ctzll(tm);
          tm &= tm - 1ull;
          const loom_js_fp1b_thread_t* fp = &g->fp1b[k];
          if ((uint32_t)raw_cpl < fp->need_cp ||
              (uint32_t)raw_cpl > fp->rem_cp) {
            continue;
          }
          if (!fp->dfa || loom_js_fp1b_step_utf8(fp, bytes, len - 1, true)) {
            matched = true;
            break;
          }
        }
        if (matched) {
          out_mask[w] |= (1u << bit);
        }
        continue;
      }
      if (loom_js_any_thread_accepts_bytes(&g->program, &g->active, tm_init,
                                           bytes, len, is_byte, &g->scratch_a,
                                           &g->scratch_b)) {
        out_mask[w] |= (1u << bit);
      }
    }
  }

  // Pass 3: remaining string-stay tokens (escapes and partial UTF-8 bytes).
  if (max_rem_cp > 0) {
    const uint32_t* stay = cache->string_stay_ids;
    for (iree_host_size_t i = 0; i < cache->string_stay_count; ++i) {
      const uint32_t id = stay[i];
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const uint8_t* bytes = data + start;
      const uint64_t tm_init = g->first_byte_mask[bytes[0]];
      if (!tm_init) {
        continue;
      }
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_any_thread_accepts_bytes(&g->program, &g->active, tm_init,
                                           bytes, len, is_byte, &g->scratch_a,
                                           &g->scratch_b)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }

  // Pass 4: closing-quote tokens with whitespace or structural suffixes.
  const loom_runtime_vocab_boundary_token_t* lists[2] = {
      cache->string_close_ws,
      cache->string_close_other,
  };
  const iree_host_size_t counts[2] = {
      cache->string_close_ws_count,
      cache->string_close_other_count,
  };
  for (int li = 0; li < 2; ++li) {
    for (iree_host_size_t i = 0; i < counts[li]; ++i) {
      const uint32_t id = lists[li][i].token_id;
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const uint8_t* bytes = data + start;
      const uint64_t tm_init = g->first_byte_mask[bytes[0]];
      if (!tm_init) {
        continue;
      }
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_any_thread_accepts_bytes(&g->program, &g->active, tm_init,
                                           bytes, len, is_byte, &g->scratch_a,
                                           &g->scratch_b)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }

  if (is_first_token) {
    loom_grammar_patch_first_tokens(&g->base, loom_js_accepts_callback, g,
                                    out_mask);
  }
  return true;
}

// Fast path 2: open JS_LEX_OBJ_KEY with no active declared-key trie prefix.
static bool loom_js_try_fast_open_obj_key(loom_js_schema_grammar_t* g,
                                          bool is_first_token,
                                          uint32_t vocab_limit,
                                          iree_host_size_t cache_words,
                                          uint32_t* out_mask) {
  if (g->active.count != 1) {
    return false;
  }
  const loom_js_thread_t* t = &g->active.threads[0];
  if (t->lex_mode != JS_LEX_OBJ_KEY || !t->allow_key_general ||
      t->key_trie_state != LOOM_JS_NO_TRIE ||
      t->utf8_state != LOOM_JSON_UTF8_ACCEPT || t->expect_low_surr ||
      t->utf8_len != 0 || t->depth == 0) {
    return false;
  }
  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  for (iree_host_size_t w = 0; w < cache_words; ++w) {
    out_mask[w] =
        cache->mask_string_safe_utf8[w] | cache->mask_string_close_exact[w];
  }
  if (cache_words > 0 && cache_words * 32u > vocab_limit) {
    out_mask[cache_words - 1] &= ((1u << (vocab_limit & 31u)) - 1u);
  }
  const uint32_t* stay = cache->string_stay_ids;
  for (iree_host_size_t i = 0; i < cache->string_stay_count; ++i) {
    const uint32_t id = stay[i];
    if (id >= vocab_limit) {
      continue;
    }
    const uint32_t start = cache->offsets[id];
    const iree_host_size_t len = cache->offsets[id + 1] - start;
    const bool is_byte = loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
    if (loom_js_step_token_bytes(&g->program, &g->active, cache->data + start,
                                 len, is_byte, &g->scratch_a, &g->scratch_b,
                                 NULL)) {
      loom_grammar_set_bit(out_mask, id);
    }
  }
  g->scratch_c.count = 1;
  g->scratch_c.overflow = false;
  loom_js_thread_copy(&g->scratch_c.threads[0], t);
  loom_js_thread_t* ct = &g->scratch_c.threads[0];
  loom_js_frame_t* cf = &ct->stack[ct->depth - 1];
  const loom_js_node_t* onode = &g->program.nodes[cf->node_id];
  if (onode->kind == LOOM_JS_NODE_ANY) {
    cf->pending_val_node = cf->node_id;
  } else {
    cf->pending_val_node = onode->u.object.add_node;
    cf->cursor = onode->u.object.prop_count;
  }
  ct->lex_mode = JS_LEX_OBJ_AFTER_KEY;
  ct->key_trie_state = 0;
  ct->allow_key_general = 0;
  ct->u16_accum = 0;
  ct->utf8_len = 0;
  loom_js_reset_ws(ct);
  const loom_runtime_vocab_boundary_token_t* lists[2] = {
      cache->string_close_colon,
      cache->string_close_ws,
  };
  const iree_host_size_t counts[2] = {
      cache->string_close_colon_count,
      cache->string_close_ws_count,
  };
  for (int li = 0; li < 2; ++li) {
    for (iree_host_size_t i = 0; i < counts[li]; ++i) {
      const uint32_t id = lists[li][i].token_id;
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start =
          cache->offsets[id] + lists[li][i].post_quote_offset;
      const iree_host_size_t len = cache->offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_step_token_bytes(&g->program, &g->scratch_c,
                                   cache->data + start, len, is_byte,
                                   &g->scratch_a, &g->scratch_b, NULL)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }
  if (is_first_token) {
    loom_grammar_patch_first_tokens(&g->base, loom_js_accepts_callback, g,
                                    out_mask);
  }
  return true;
}

// Evaluates structural whitespace sub-buckets (ws_pure + ws_lead) when every
// active thread obeys JSON structural whitespace rules.
static void loom_js_eval_ws_subbuckets(loom_js_schema_grammar_t* g,
                                       uint32_t vocab_limit,
                                       const uint8_t* ws_accept,
                                       const uint8_t* ws_eff_phase,
                                       const uint8_t* ws_eff_count,
                                       uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  const uint32_t* offsets = cache->offsets;
  const uint8_t* data = cache->data;
  for (iree_host_size_t k = 0; k < cache->ws_pure_count; ++k) {
    const uint8_t kind = cache->ws_pure_kinds[k];
    bool ok = false;
    for (uint16_t ti = 0; ti < g->active.count; ++ti) {
      if (ws_accept[ti] && loom_grammar_ws_kind_matches(kind, ws_eff_phase[ti],
                                                        ws_eff_count[ti])) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      continue;
    }
    const uint32_t id = cache->ws_pure_token_ids[k];
    if (id < vocab_limit) {
      loom_grammar_set_bit(out_mask, id);
    }
  }
  g->scratch_c.count = 0;
  g->scratch_c.overflow = false;
  for (uint16_t ti = 0; ti < g->active.count; ++ti) {
    loom_js_step_thread_byte(&g->program, &g->active.threads[ti], ' ',
                             &g->scratch_c);
  }
  if (g->scratch_c.count == 0 && !g->scratch_c.overflow) {
    return;
  }
  for (uint32_t b2 = 0; b2 < 256u; ++b2) {
    if (b2 == ' ' || b2 == '\t' || b2 == '\n') {
      continue;
    }
    const uint32_t begin = cache->ws_lead_offsets[b2];
    const uint32_t end = cache->ws_lead_offsets[b2 + 1];
    if (begin == end) {
      continue;
    }
    bool b2_ok = g->scratch_c.overflow;
    if (!b2_ok) {
      for (uint16_t ti = 0; ti < g->scratch_c.count; ++ti) {
        g->scratch_a.count = 0;
        g->scratch_a.overflow = false;
        loom_js_step_thread_byte(&g->program, &g->scratch_c.threads[ti],
                                 (uint8_t)b2, &g->scratch_a);
        if (g->scratch_a.count > 0 || g->scratch_a.overflow) {
          b2_ok = true;
          break;
        }
      }
    }
    if (!b2_ok) {
      continue;
    }
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint8_t kind = cache->ws_lead_kinds[idx];
      uint64_t kind_tm = 0;
      for (uint16_t ti = 0; ti < g->active.count; ++ti) {
        if (ws_accept[ti] && loom_grammar_ws_kind_matches(
                                 kind, ws_eff_phase[ti], ws_eff_count[ti])) {
          kind_tm |= (1ull << ti);
        }
      }
      if (!kind_tm) {
        continue;
      }
      const uint32_t id = cache->ws_lead_token_ids[idx];
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_any_thread_accepts_bytes(&g->program, &g->active, kind_tm,
                                           data + start, len, is_byte,
                                           &g->scratch_a, &g->scratch_b)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }
}

static void loom_js_compute_uncached(loom_js_schema_grammar_t* g,
                                     bool is_first_token, uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  const iree_host_size_t mask_words = g->base.mask_words;
  const uint32_t vocab_limit =
      (uint32_t)(cache->vocab_capacity <
                         (iree_host_size_t)g->base.model_vocab_size
                     ? cache->vocab_capacity
                     : (iree_host_size_t)g->base.model_vocab_size);
  const iree_host_size_t cache_words = (vocab_limit + 31u) / 32u < mask_words
                                           ? (vocab_limit + 31u) / 32u
                                           : mask_words;
  memset(out_mask, 0, mask_words * sizeof(uint32_t));

  if (loom_js_try_fast_string_nodfa(g, is_first_token, vocab_limit, cache_words,
                                    out_mask) ||
      loom_js_try_fast_string_dfa(g, is_first_token, vocab_limit, cache_words,
                                  out_mask) ||
      loom_js_try_fast_open_obj_key(g, is_first_token, vocab_limit, cache_words,
                                    out_mask)) {
    return;
  }

  // Structural / constrained DFA bucket path.
  memset(g->first_byte_mask, 0, sizeof(g->first_byte_mask));
  for (uint32_t b = 0; b < 256; ++b) {
    const uint8_t byte = (uint8_t)b;
    uint64_t bm = 0;
    for (uint16_t k = 0; k < g->active.count; ++k) {
      g->scratch_a.count = 0;
      g->scratch_a.overflow = false;
      loom_js_step_thread_byte(&g->program, &g->active.threads[k], byte,
                               &g->scratch_a);
      if (g->scratch_a.count > 0 || g->scratch_a.overflow) {
        bm |= (1ull << k);
      }
    }
    g->first_byte_mask[b] = bm;
  }

  bool use_ws_subbuckets = (g->active.count > 0);
  uint8_t ws_accept[LOOM_JS_MAX_ACTIVE_STATES];
  uint8_t ws_eff_phase[LOOM_JS_MAX_ACTIVE_STATES];
  uint8_t ws_eff_count[LOOM_JS_MAX_ACTIVE_STATES];
  for (uint16_t k = 0; k < g->active.count; ++k) {
    const loom_js_thread_t* t = &g->active.threads[k];
    switch (t->lex_mode) {
      case JS_LEX_ROOT_DONE:
        ws_accept[k] = 0;
        ws_eff_phase[k] = 0;
        ws_eff_count[k] = 0;
        break;
      case JS_LEX_BEFORE_VALUE:
      case JS_LEX_AFTER_VALUE:
      case JS_LEX_OBJ_FIRST:
      case JS_LEX_OBJ_AFTER_COMMA:
      case JS_LEX_OBJ_AFTER_KEY:
      case JS_LEX_ARR_FIRST:
      case JS_LEX_ARR_NEXT:
        ws_accept[k] = 1;
        ws_eff_phase[k] = t->ws_phase;
        ws_eff_count[k] = t->ws_count;
        break;
      case JS_LEX_NUM_ZERO:
      case JS_LEX_NUM_INT:
      case JS_LEX_NUM_FRAC:
      case JS_LEX_NUM_EXP_DIGITS:
        ws_accept[k] = (t->depth > 0) ? 1u : 0u;
        ws_eff_phase[k] = LOOM_GRAMMAR_WS_NONE;
        ws_eff_count[k] = 0;
        break;
      case JS_LEX_DFA: {
        const loom_js_node_t* ln = &g->program.nodes[t->leaf_node];
        if (ln->kind != LOOM_JS_NODE_INT_DFA) {
          use_ws_subbuckets = false;
          break;
        }
        const loom_js_dfa_t* dfa = &g->program.dfas[ln->u.dfa_leaf.dfa_id];
        ws_accept[k] =
            (t->depth > 0 && dfa->states[t->dfa_state].accepting) ? 1u : 0u;
        ws_eff_phase[k] = LOOM_GRAMMAR_WS_NONE;
        ws_eff_count[k] = 0;
        break;
      }
      default:
        use_ws_subbuckets = false;
        break;
    }
    if (!use_ws_subbuckets) {
      break;
    }
  }

  const uint32_t* offsets = cache->offsets;
  const uint8_t* data = cache->data;
  const uint32_t* bucket_ids = cache->bucket_token_ids;
  for (uint32_t b = 0; b < 256; ++b) {
    const uint64_t tm_init = g->first_byte_mask[b];
    if (!tm_init) {
      continue;
    }
    if (use_ws_subbuckets && (b == ' ' || b == '\t' || b == '\n')) {
      continue;
    }
    const uint32_t begin = cache->bucket_offsets[b];
    const uint32_t end = cache->bucket_offsets[b + 1];
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint32_t id = bucket_ids[idx];
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_js_any_thread_accepts_bytes(&g->program, &g->active, tm_init,
                                           data + start, len, is_byte,
                                           &g->scratch_a, &g->scratch_b)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }
  if (use_ws_subbuckets &&
      (g->first_byte_mask[' '] || g->first_byte_mask['\t'] ||
       g->first_byte_mask['\n'])) {
    loom_js_eval_ws_subbuckets(g, vocab_limit, ws_accept, ws_eff_phase,
                               ws_eff_count, out_mask);
  }
  if (is_first_token) {
    loom_grammar_patch_first_tokens(&g->base, loom_js_accepts_callback, g,
                                    out_mask);
  }
}

// Serializes and normalizes up to 64 active threads into a bounded memoization
// key, skipping states handled directly by bitwise fast paths.
static bool loom_js_build_memo_key(const loom_js_schema_grammar_t* g,
                                   uint8_t* key_buf,
                                   iree_host_size_t* out_len) {
  enum { LOOM_JS_MEMO_MAX_THREADS = LOOM_JS_MAX_ACTIVE_STATES };
  if (g->active.count == 0 || g->active.count > LOOM_JS_MEMO_MAX_THREADS) {
    return false;
  }
  bool all_nodfa = false;
  bool all_unbounded_close = false;
  if (loom_js_all_threads_clean_string(g, &all_nodfa, &all_unbounded_close) &&
      all_nodfa && all_unbounded_close) {
    return false;
  }
  if (g->active.count == 1) {
    const loom_js_thread_t* t0 = &g->active.threads[0];
    if (t0->lex_mode == JS_LEX_OBJ_KEY && t0->allow_key_general &&
        t0->key_trie_state == LOOM_JS_NO_TRIE &&
        t0->utf8_state == LOOM_JSON_UTF8_ACCEPT && !t0->expect_low_surr &&
        t0->utf8_len == 0 && t0->depth > 0) {
      return false;
    }
  }

  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  const iree_host_size_t hdr_size = offsetof(loom_js_thread_t, stack);
  const uint16_t cnt = g->active.count;
  memcpy(key_buf, &cnt, sizeof(cnt));
  iree_host_size_t pos = sizeof(cnt);

  for (uint16_t k = 0; k < cnt; ++k) {
    loom_js_thread_t norm;
    memcpy(&norm, &g->active.threads[k], hdr_size);
    norm.pad[0] = 0;
    norm.pad[1] = 0;
    if (norm.lex_mode != JS_LEX_OBJ_KEY && (norm.lex_mode < JS_LEX_STRING_U1 ||
                                            norm.lex_mode > JS_LEX_STRING_U4)) {
      norm.u16_accum = 0;
    }
    const bool in_string_or_key = norm.lex_mode == JS_LEX_OBJ_KEY ||
                                  (norm.lex_mode >= JS_LEX_STRING_BODY &&
                                   norm.lex_mode <= JS_LEX_STRING_SURR_U);
    if (!in_string_or_key || !norm.expect_low_surr) {
      if (!in_string_or_key) {
        norm.expect_low_surr = 0;
      }
      norm.high_surr = 0;
    }
    if (norm.lex_mode != JS_LEX_OBJ_KEY) {
      norm.key_trie_state = 0;
      norm.allow_key_general = 0;
    }
    if (norm.ws_phase == LOOM_GRAMMAR_WS_INDENT) {
      const uint32_t max_ws =
          cache->max_ws_bytes_in_token < LOOM_JSON_MAX_WS_INDENT
              ? cache->max_ws_bytes_in_token
              : LOOM_JSON_MAX_WS_INDENT;
      if ((uint32_t)norm.ws_count + max_ws <= LOOM_JSON_MAX_WS_INDENT) {
        norm.ws_count = 0;
      }
    }
    if (norm.lex_mode == JS_LEX_NUM_INT || norm.lex_mode == JS_LEX_NUM_FRAC) {
      const uint32_t max_d =
          cache->max_ascii_digits_in_token < (LOOM_JS_MAX_NUM_DIGITS - 1u)
              ? cache->max_ascii_digits_in_token
              : (LOOM_JS_MAX_NUM_DIGITS - 1u);
      if (norm.num_count >= 1u &&
          norm.num_count <= LOOM_JS_MAX_NUM_DIGITS - max_d) {
        norm.num_count = 1u;
      }
    } else if (norm.lex_mode == JS_LEX_NUM_EXP_DIGITS) {
      const uint32_t max_d = cache->max_ascii_digits_in_token < 2u
                                 ? cache->max_ascii_digits_in_token
                                 : 2u;
      if (norm.num_count >= 1u && norm.num_count <= 3u - max_d) {
        norm.num_count = 1u;
      }
    }
    if (norm.lex_mode == JS_LEX_STRING_BODY &&
        norm.utf8_state == LOOM_JSON_UTF8_ACCEPT && !norm.expect_low_surr &&
        norm.utf8_len == 0 && cache->max_token_codepoints > 0) {
      const loom_js_node_t* sn = &g->program.nodes[norm.leaf_node];
      if (sn->kind == LOOM_JS_NODE_ANY) {
        norm.cp_count = 0;
      } else if (sn->kind == LOOM_JS_NODE_STRING &&
                 norm.cp_count >= sn->u.string.min_length) {
        if (sn->u.string.max_length == UINT32_MAX ||
            (sn->u.string.max_length >= norm.cp_count &&
             sn->u.string.max_length - norm.cp_count >=
                 cache->max_token_codepoints)) {
          norm.cp_count = sn->u.string.min_length;
        }
      }
    }
    const iree_host_size_t stack_bytes =
        (iree_host_size_t)norm.depth * sizeof(loom_js_frame_t);
    if (pos + hdr_size + stack_bytes > LOOM_JS_MEMO_KEY_CAP) {
      return false;
    }
    memcpy(key_buf + pos, &norm, hdr_size);
    pos += hdr_size;
    if (stack_bytes) {
      memcpy(key_buf + pos, g->active.threads[k].stack, stack_bytes);
      pos += stack_bytes;
    }
  }
  *out_len = pos;
  return true;
}

static void loom_js_fill_mask(loom_serve_text_grammar_t* base,
                              uint32_t* out_mask) {
  loom_js_schema_grammar_t* g = (loom_js_schema_grammar_t*)base;
  const iree_host_size_t mask_bytes = base->mask_words * sizeof(uint32_t);
  if (base->is_first_token && base->vocab_cache->position_sensitive) {
    loom_js_compute_uncached(g, true, out_mask);
    return;
  }
  uint8_t* key_buf = g->memo_key_buf;
  iree_host_size_t key_len = 0;
  if (!loom_js_build_memo_key(g, key_buf, &key_len)) {
    loom_js_compute_uncached(g, false, out_mask);
    return;
  }
  const uint64_t h1 = loom_grammar_fnv1a(key_buf, key_len);
  const iree_host_size_t home =
      (iree_host_size_t)(h1 & (LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS - 1u));
  if (g->memo[home].occupied && g->memo[home].state_hash == h1 &&
      g->memo[home].key_len == (uint16_t)key_len &&
      memcmp(g->memo[home].key_bytes, key_buf, key_len) == 0) {
    g->memo[home].last_use = ++g->use_clock;
    memcpy(out_mask, g->memo[home].mask, mask_bytes);
    return;
  }
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS;
       ++i) {
    if (g->memo[i].occupied && g->memo[i].state_hash == h1 &&
        g->memo[i].key_len == (uint16_t)key_len &&
        memcmp(g->memo[i].key_bytes, key_buf, key_len) == 0) {
      g->memo[i].last_use = ++g->use_clock;
      memcpy(out_mask, g->memo[i].mask, mask_bytes);
      return;
    }
  }
  loom_js_compute_uncached(g, false, out_mask);
  iree_host_size_t victim = home;
  if (g->memo[victim].occupied) {
    uint64_t oldest = g->memo[0].last_use;
    victim = 0;
    for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS;
         ++i) {
      if (!g->memo[i].occupied) {
        victim = i;
        break;
      }
      if (g->memo[i].last_use < oldest) {
        oldest = g->memo[i].last_use;
        victim = i;
      }
    }
  }
  if (!g->memo[victim].mask) {
    iree_status_t st = iree_allocator_malloc(base->host_allocator, mask_bytes,
                                             (void**)&g->memo[victim].mask);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      return;
    }
  }
  g->memo[victim].occupied = true;
  g->memo[victim].last_use = ++g->use_clock;
  g->memo[victim].state_hash = h1;
  g->memo[victim].key_len = (uint16_t)key_len;
  memcpy(g->memo[victim].key_bytes, key_buf, key_len);
  memcpy(g->memo[victim].mask, out_mask, mask_bytes);
}

static iree_status_t loom_js_step_bytes(loom_serve_text_grammar_t* base,
                                        iree_string_view_t bytes,
                                        bool is_byte_token) {
  loom_js_schema_grammar_t* g = (loom_js_schema_grammar_t*)base;
  loom_js_thread_set_t* next = &g->scratch_c;
  next->count = 0;
  next->overflow = false;
  const bool stepped = loom_js_step_token_bytes(
      &g->program, &g->active, (const uint8_t*)bytes.data, bytes.size,
      is_byte_token, &g->scratch_a, &g->scratch_b, next);
  if (!stepped && next->overflow) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "json_schema active state count exceeded MAX_ACTIVE_STATES (64)");
  }
  if (!stepped || !next->count) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "generated bytes violated json_schema grammar at active=%u mode=%u",
        (unsigned)g->active.count,
        g->active.count ? (unsigned)g->active.threads[0].lex_mode : 0u);
  }
  g->active.count = next->count;
  g->active.overflow = false;
  for (uint16_t k = 0; k < next->count; ++k) {
    loom_js_thread_copy(&g->active.threads[k], &next->threads[k]);
  }
  return iree_ok_status();
}

static LOOM_JS_COLD_OPT bool loom_js_accepts_bytes(
    const loom_serve_text_grammar_t* base, iree_string_view_t bytes,
    bool is_byte_token) {
  return loom_js_accepts_callback(base, (const uint8_t*)bytes.data, bytes.size,
                                  is_byte_token);
}

static bool loom_js_allows_eos(const loom_serve_text_grammar_t* base) {
  const loom_js_schema_grammar_t* g = (const loom_js_schema_grammar_t*)base;
  for (uint16_t k = 0; k < g->active.count; ++k) {
    if (loom_js_thread_allows_eos(&g->program, &g->active.threads[k])) {
      return true;
    }
  }
  return false;
}

static LOOM_JS_COLD_OPT void loom_js_format_state(
    const loom_serve_text_grammar_t* base, char* buffer,
    iree_host_size_t capacity) {
  const loom_js_schema_grammar_t* g = (const loom_js_schema_grammar_t*)base;
  snprintf(buffer, (size_t)capacity,
           "json_schema(active=%u mode0=%u depth0=%u utf8=%u)",
           (unsigned)g->active.count,
           g->active.count ? (unsigned)g->active.threads[0].lex_mode : 0u,
           g->active.count ? (unsigned)g->active.threads[0].depth : 0u,
           g->active.count ? (unsigned)g->active.threads[0].utf8_state : 0u);
}

static LOOM_JS_COLD_OPT void loom_js_destroy(loom_serve_text_grammar_t* base) {
  loom_js_schema_grammar_t* g = (loom_js_schema_grammar_t*)base;
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS;
       ++i) {
    iree_allocator_free(base->host_allocator, g->memo[i].mask);
    g->memo[i].mask = NULL;
  }
  iree_arena_deinitialize(&g->runtime_arena);
  iree_arena_block_pool_deinitialize(&g->block_pool);
}

static const loom_serve_text_grammar_vtable_t loom_js_vtable = {
    .destroy = loom_js_destroy,
    .fill_mask = loom_js_fill_mask,
    .step_bytes = loom_js_step_bytes,
    .accepts_bytes = loom_js_accepts_bytes,
    .allows_eos = loom_js_allows_eos,
    .format_state = loom_js_format_state,
};

LOOM_JS_COLD_OPT iree_status_t loom_serve_text_grammar_create_json_schema(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t schema_json,
    bool strict, iree_allocator_t host_allocator,
    bool* out_compile_cap_exceeded, loom_serve_text_grammar_t** out_grammar) {
  if (out_compile_cap_exceeded) {
    *out_compile_cap_exceeded = false;
  }
  *out_grammar = NULL;
  if (!loom_runtime_vocab_mask_cache_supports_constrained(vocab_cache) ||
      model_vocab_size <= 0 || eos_token < 0 || eos_token >= model_vocab_size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tokenizer or model does not support constrained output");
  }
  if (schema_json.size > LOOM_JS_CAP_SCHEMA_BYTES) {
    if (out_compile_cap_exceeded) {
      *out_compile_cap_exceeded = true;
    }
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "json_schema exceeds 64 KiB size cap");
  }
  const iree_host_size_t mask_words =
      ((iree_host_size_t)model_vocab_size + 31u) / 32u;
  iree_host_size_t mask_bytes = 0;
  if (!iree_host_size_checked_mul(mask_words, sizeof(uint32_t), &mask_bytes)) {
    if (out_compile_cap_exceeded) {
      *out_compile_cap_exceeded = true;
    }
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "grammar mask size overflow");
  }

  loom_js_schema_grammar_t* g = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*g), (void**)&g));
  memset(g, 0, sizeof(*g));
  g->base.vtable = &loom_js_vtable;
  g->base.host_allocator = host_allocator;
  g->base.vocab_cache = vocab_cache;
  g->base.model_vocab_size = model_vocab_size;
  g->base.eos_token = eos_token;
  g->base.mask_words = mask_words;
  g->base.is_first_token = true;
  g->base.accepted_byte_count = 0;
  g->base.accepted_hash = LOOM_GRAMMAR_FNV1A_OFFSET;
  iree_arena_block_pool_initialize(16384u, host_allocator, &g->block_pool);
  iree_arena_initialize(&g->block_pool, &g->runtime_arena);

  iree_status_t status = iree_allocator_malloc(host_allocator, mask_bytes,
                                               (void**)&g->base.active_mask);
  if (iree_status_is_ok(status)) {
    memset(g->base.active_mask, 0, mask_bytes);
  }

  loom_js_compiler_t comp = {
      .strict = strict,
      .out_cap_exceeded = out_compile_cap_exceeded,
      .root_json = schema_json,
      .host_allocator = host_allocator,
  };
  iree_arena_block_pool_initialize(16384u, host_allocator, &comp.block_pool);
  iree_arena_initialize(&comp.block_pool, &comp.scratch);
  comp.runtime = g->runtime_arena;

  uint16_t root_id = LOOM_JS_NO_NODE;
  if (iree_status_is_ok(status)) {
    loom_js_ast_t* root_ast = NULL;
    status = loom_js_parse_ast(&comp, schema_json, &root_ast);
    if (iree_status_is_ok(status)) {
      status = loom_js_compile_ast(&comp, root_ast, &root_id);
    }
  }
  if (iree_status_is_ok(status)) {
    // Copy node, dfa, trie tables into runtime_arena (compact).
    loom_js_node_t* rnodes = NULL;
    status = loom_js_runtime_alloc(&comp, comp.node_count * sizeof(*rnodes),
                                   (void**)&rnodes);
    if (iree_status_is_ok(status)) {
      memcpy(rnodes, comp.nodes, comp.node_count * sizeof(*rnodes));
    }
    loom_js_dfa_t* rdfas = NULL;
    if (iree_status_is_ok(status) && comp.dfa_count > 0) {
      status = loom_js_runtime_alloc(&comp, comp.dfa_count * sizeof(*rdfas),
                                     (void**)&rdfas);
      if (iree_status_is_ok(status)) {
        memcpy(rdfas, comp.dfas, comp.dfa_count * sizeof(*rdfas));
      }
    }
    loom_js_key_trie_node_t* rtnodes = NULL;
    if (iree_status_is_ok(status) && comp.trie_node_count > 0) {
      status = loom_js_runtime_alloc(
          &comp, comp.trie_node_count * sizeof(*rtnodes), (void**)&rtnodes);
      if (iree_status_is_ok(status)) {
        memcpy(rtnodes, comp.trie_nodes,
               comp.trie_node_count * sizeof(*rtnodes));
      }
    }
    loom_js_key_trie_edge_t* rtedges = NULL;
    if (iree_status_is_ok(status) && comp.trie_edge_count > 0) {
      status = loom_js_runtime_alloc(
          &comp, comp.trie_edge_count * sizeof(*rtedges), (void**)&rtedges);
      if (iree_status_is_ok(status)) {
        memcpy(rtedges, comp.trie_edges,
               comp.trie_edge_count * sizeof(*rtedges));
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_js_flatten_all_anyofs(&comp, rnodes, comp.node_count);
      if (iree_status_is_ok(status)) {
        g->program = (loom_js_program_t){
            .root_node = root_id,
            .node_count = comp.node_count,
            .nodes = rnodes,
            .dfa_count = comp.dfa_count,
            .dfas = rdfas,
            .trie_node_count = comp.trie_node_count,
            .trie_nodes = rtnodes,
            .trie_edges = rtedges,
        };
        status = loom_js_check_static_program(&comp, &g->program);
      }
    }
    if (iree_status_is_ok(status)) {
      g->active.count = 0;
      g->active.overflow = false;
      loom_js_thread_t init = {0};
      loom_js_expand_enter(&g->program, root_id, &init, &g->active);
      if (g->active.overflow) {
        status = loom_js_invalid(
            "json_schema initial active states exceed MAX_ACTIVE_STATES (64)");
      }
    }
  }

  g->runtime_arena = comp.runtime;
  iree_arena_deinitialize(&comp.scratch);
  iree_arena_block_pool_deinitialize(&comp.block_pool);

  if (!iree_status_is_ok(status)) {
    if (iree_status_is_failed_precondition(status)) {
      iree_string_builder_t sb;
      iree_string_builder_initialize(host_allocator, &sb);
      iree_status_ignore(iree_string_builder_append_status(&sb, status));
      iree_string_view_t msg = iree_string_builder_view(&sb);
      iree_status_t remapped =
          msg.size ? iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%.*s",
                                      (int)msg.size, msg.data)
                   : loom_js_invalid("unsatisfiable json_schema constraints");
      iree_string_builder_deinitialize(&sb);
      iree_status_ignore(status);
      status = remapped;
    }
    loom_serve_text_grammar_free(&g->base);
    return status;
  }
  *out_grammar = &g->base;
  return iree_ok_status();
}
