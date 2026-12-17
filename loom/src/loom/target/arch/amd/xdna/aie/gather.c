// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/gather.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "loom/codegen/low/lower/module_state.h"
#include "loom/codegen/low/lower/source_memory.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/register_op.h"
#include "loom/target/registers.h"
#include "loom/util/fact_extensions.h"
#include "loom/util/fact_origin.h"
#include "loom/util/fact_table.h"

typedef struct loom_aie_gather_plan_t {
  // Immutable source definition at byte zero of the observed view.
  loom_symbol_id_t symbol;
  // Word offsets or a packed source supplying the same logical indices.
  loom_value_id_t indices;
  // Index of the 16-, 32-, or 64-bit native payload recipe.
  uint8_t width;
  // Number of proven offsets and returned payloads.
  uint8_t lanes;
  // Lane width to widen, or zero for indices already in words.
  uint8_t packed_bits;
  // First 16-word group to consume from the widened source.
  uint8_t first_group;
} loom_aie_gather_plan_t;

// A pair of gathers can use the two halves of one widening instruction.
// Exact lane provenance lets each request the original packed register.
// The nonnegative bounds also allow unsigned widening after a signed cast.
static void loom_aie_select_packed_indices(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    int64_t upper, loom_aie_gather_plan_t* plan) {
  loom_value_fact_exact_lane_origin_t origin;
  if (!loom_value_fact_table_query_exact_lane_origin(fact_table, module,
                                                     plan->indices, &origin) ||
      origin.source_lane_stride != 1 || origin.source_lane_offset % 16) {
    return;
  }
  const loom_type_t type =
      loom_module_value_type(module, origin.source_value_id);
  const loom_scalar_type_t element = loom_type_element_type(type);
  uint64_t lanes;
  if ((element != LOOM_SCALAR_TYPE_I8 && element != LOOM_SCALAR_TYPE_I16) ||
      !loom_type_static_element_count(type, &lanes) || lanes > 32) {
    return;
  }
  const uint8_t bits = (uint8_t)loom_scalar_type_bitwidth(element);
  if (upper >= (INT64_C(1) << bits)) {
    return;
  }
  plan->indices = origin.source_value_id;
  plan->packed_bits = bits;
  plan->first_group = (uint8_t)(origin.source_lane_offset / 16);
}

// A gather reads an entire group of eight addresses. Selection requires
// bounds on every lane and a root-relative view with one logical element
// per index. All other observations retain ordinary gather semantics.
static bool loom_aie_match_gather(
    const loom_aie_gather_rules_t* rules, const loom_module_t* module,
    const loom_value_fact_table_t* fact_table, const loom_op_t* op,
    const loom_low_source_memory_access_plan_t* access,
    loom_aie_gather_plan_t* out_plan) {
  if (!access ||
      access->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT ||
      access->address_layout !=
          LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR ||
      access->access_flags ||
      access->static_byte_offset != access->physical_root_byte_offset ||
      access->dynamic_term_count ||
      access->dynamic_view_base_value_id != LOOM_VALUE_ID_INVALID ||
      access->materialized_base_region ||
      access->vector_lane_byte_stride != access->element_byte_count ||
      !loom_symbol_ref_is_valid(access->root_symbol) ||
      access->root_symbol.module_id) {
    return false;
  }

  const loom_type_t view =
      loom_module_value_type(module, loom_vector_gather_view(op));
  const loom_value_id_t offsets = loom_vector_gather_offsets(op);
  const loom_type_t indices = loom_module_value_type(module, offsets);
  if (loom_type_rank(view) != 1 || loom_type_dim_is_dynamic_at(view, 0) ||
      loom_type_rank(indices) != 1 ||
      loom_type_element_type(indices) != LOOM_SCALAR_TYPE_I32) {
    return false;
  }
  const loom_scalar_type_t element = loom_type_element_type(view);
  if (!loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element)) {
    return false;
  }
  const uint32_t bits = loom_scalar_type_bitwidth(element);
  const uint32_t lanes = access->vector_lane_count;
  if ((bits != 16 && bits != 32 && bits != 64) ||
      (lanes != 8 && lanes != 16 && lanes != 32) || bits * lanes > 1024) {
    return false;
  }

  const loom_symbol_id_t symbol = access->root_symbol.symbol_id;
  const loom_op_t* definition = module->symbols.entries[symbol].defining_op;
  if (!loom_global_rodata_def_isa(definition)) {
    return false;
  }
  const iree_const_byte_span_t contents =
      loom_global_rodata_def_contents(definition);
  const int64_t count = loom_type_dim_static_size_at(view, 0);
  // Each of the two programmer banks must fit the line-doubled table.
  if (count <= 0 || count > rules->bank_bytes / (2 * (bits / 8)) ||
      contents.data_length != (uint64_t)count * (bits / 8)) {
    return false;
  }
  int64_t lower = 0, upper = 0;
  if (!loom_value_facts_query_vector_integer_bounds(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table, offsets), lanes, &lower,
          &upper) ||
      lower < 0 || upper >= count) {
    return false;
  }

  if (out_plan) {
    *out_plan =
        (loom_aie_gather_plan_t){.symbol = symbol,
                                 .indices = offsets,
                                 .width = bits == 64 ? 2 : (bits == 32 ? 1 : 0),
                                 .lanes = (uint8_t)lanes};
    if (rules->scale_indices) {
      loom_aie_select_packed_indices(module, fact_table, upper, out_plan);
    }
  }
  return true;
}

iree_status_t loom_aie_query_gather_contract(
    const loom_aie_gather_rules_t* rules,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  *out_result = loom_target_contract_query_result_empty();
  loom_target_contract_query_environment_t resolved = *environment;
  IREE_RETURN_IF_ERROR(
      loom_target_contract_query_resolve_function_analysis(&resolved));
  loom_low_source_memory_access_plan_t access;
  loom_low_source_memory_access_diagnostic_t diagnostic;
  if (loom_low_source_memory_access_plan_build(resolved.view_regions, source_op,
                                               /*axis_byte_strides=*/NULL,
                                               &access, &diagnostic) &&
      loom_aie_match_gather(rules, resolved.module, resolved.fact_table,
                            source_op, &access, /*out_plan=*/NULL)) {
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  }
  return iree_ok_status();
}

iree_status_t loom_aie_select_gather_plan(const loom_aie_gather_rules_t* rules,
                                          loom_low_lower_plan_id_t id,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  loom_low_source_memory_access_diagnostic_t diagnostic;
  const loom_low_source_memory_access_plan_t* access =
      loom_low_lower_source_memory_access(context, source_op, &diagnostic);
  loom_module_t* module = loom_low_lower_context_module(context);
  loom_aie_gather_plan_t match;
  if (!loom_aie_match_gather(rules, module,
                             loom_low_lower_context_fact_table(context),
                             source_op, access, &match)) {
    return iree_ok_status();
  }
  const loom_value_id_t result = loom_vector_gather_result(source_op);
  loom_type_t type;
  IREE_RETURN_IF_ERROR(loom_low_lower_map_type(
      context, source_op, loom_module_value_type(module, result), &type));
  IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(context, result, type));
  loom_aie_gather_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  *plan = match;
  *out_plan = loom_low_lower_plan_make(id, plan);
  return iree_ok_status();
}

void loom_aie_mark_gather_demands(loom_low_lower_context_t* context,
                                  loom_low_lower_plan_t plan) {
  const loom_aie_gather_plan_t* gather = plan.target_data;
  loom_low_lower_require_source_value_storage(context, gather->indices);
}

loom_low_lower_plan_report_t loom_aie_describe_gather_plan(
    loom_low_lower_plan_t plan) {
  static const iree_string_view_t kKeys[3][3] = {
      {IREE_SVL("read-only-data.gather.vldb16x8"),
       IREE_SVL("read-only-data.gather.vldb16x16"),
       IREE_SVL("read-only-data.gather.vldb16x32")},
      {IREE_SVL("read-only-data.gather.vldb32x8"),
       IREE_SVL("read-only-data.gather.vldb32x16"),
       IREE_SVL("read-only-data.gather.vldb32x32")},
      {IREE_SVL("read-only-data.gather.vldb64x8"),
       IREE_SVL("read-only-data.gather.vldb64x16")},
  };
  const loom_aie_gather_plan_t* gather = plan.target_data;
  return (loom_low_lower_plan_report_t){
      .plan_key = kKeys[gather->width][gather->lanes / 16]};
}

typedef struct loom_aie_gather_pair_t {
  // One copy per pair of physical banks.
  loom_symbol_ref_t symbols[2];
  // Borrowed contents of the original immutable definition.
  iree_const_byte_span_t contents;
  // Location of the first reference to the table.
  loom_location_id_t location;
} loom_aie_gather_pair_t;

typedef struct loom_aie_gather_state_t {
  // One slot per source symbol. Derived symbols are never sources.
  loom_aie_gather_pair_t** pairs;
  // Number of source symbol slots, fixed before the first pair is published.
  iree_host_size_t count;
} loom_aie_gather_state_t;

static iree_status_t loom_aie_gather_reserve_derived_symbol(
    loom_module_t* module, loom_low_lower_module_state_t* module_state,
    iree_string_view_t source_name, iree_string_view_t suffix,
    loom_symbol_ref_t* out_symbol) {
  *out_symbol = loom_symbol_ref_null();
  iree_host_size_t name_capacity = 0;
  if (!iree_host_size_checked_add(source_name.size, suffix.size + 16,
                                  &name_capacity)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "XDNA gather symbol name overflow");
  }
  char* name_storage = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_module_state_allocate_bytes(
      module_state, name_capacity, (void**)&name_storage));
  memcpy(name_storage, source_name.data, source_name.size);
  memcpy(name_storage + source_name.size, suffix.data, suffix.size);

  for (uint32_t discriminator = 0; discriminator < LOOM_SYMBOL_ID_INVALID;
       ++discriminator) {
    iree_host_size_t name_length = source_name.size + suffix.size;
    if (discriminator != 0) {
      const int suffix_length =
          snprintf(name_storage + name_length, name_capacity - name_length,
                   "$%" PRIu32, discriminator);
      if (suffix_length < 0 ||
          (iree_host_size_t)suffix_length >= name_capacity - name_length) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "XDNA gather symbol suffix overflow");
      }
      name_length += (iree_host_size_t)suffix_length;
    }
    const iree_string_view_t name =
        iree_make_string_view(name_storage, name_length);
    const loom_string_id_t existing_name_id =
        loom_module_lookup_string(module, name);
    if (existing_name_id != LOOM_STRING_ID_INVALID &&
        loom_module_find_symbol(module, existing_name_id) !=
            LOOM_SYMBOL_ID_INVALID) {
      continue;
    }
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_intern_string(module, name, &name_id));
    out_symbol->module_id = 0;
    return loom_module_add_symbol(module, name_id, &out_symbol->symbol_id);
  }
  return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                          "could not reserve a unique XDNA gather symbol");
}

// Claim the two identities on first emission. Elided gathers reserve no
// symbols or table bytes. The rule address separates stripe geometries.
static iree_status_t loom_aie_reference_gather_pair(
    const loom_aie_gather_rules_t* rules, loom_low_lower_context_t* context,
    loom_symbol_id_t symbol, loom_location_id_t location,
    const loom_aie_gather_pair_t** out_pair) {
  loom_module_t* module = loom_low_lower_context_module(context);
  loom_low_lower_module_state_t* module_state =
      loom_low_lower_context_module_state(context);
  loom_aie_gather_state_t* state;
  IREE_RETURN_IF_ERROR(loom_low_lower_get_or_allocate_module_target_state(
      context, rules, sizeof(*state), (void**)&state));
  if (!state->pairs) {
    state->count = module->symbols.count;
    IREE_RETURN_IF_ERROR(loom_low_lower_module_state_allocate_array(
        module_state, state->count, sizeof(*state->pairs),
        (void**)&state->pairs));
    memset(state->pairs, 0, state->count * sizeof(*state->pairs));
  }
  if (!state->pairs[symbol]) {
    const loom_symbol_t* source = &module->symbols.entries[symbol];
    const iree_string_view_t name =
        loom_string_table_get(&module->strings, source->name_id);
    loom_aie_gather_pair_t* pair;
    IREE_RETURN_IF_ERROR(loom_low_lower_module_state_allocate_bytes(
        module_state, sizeof(*pair), (void**)&pair));
    pair->location = location;
    pair->contents = loom_global_rodata_def_contents(source->defining_op);
    for (uint32_t i = 0; i < 2; ++i) {
      IREE_RETURN_IF_ERROR(loom_aie_gather_reserve_derived_symbol(
          module, module_state, name, rules->suffixes[i], &pair->symbols[i]));
    }
    state->pairs[symbol] = pair;
  }
  *out_pair = state->pairs[symbol];
  return iree_ok_status();
}

// VLDB assigns adjacent lanes to different physical banks. Each programmer
// bank interleaves two physical banks. Duplicating every stripe lets either
// lane select the same logical element with twice its ordinary byte offset.
static iree_status_t loom_aie_define_gather_pair(
    const loom_aie_gather_rules_t* rules, loom_builder_t* builder,
    loom_low_lower_module_state_t* module_state,
    const loom_aie_gather_pair_t* pair) {
  const iree_host_size_t stripe = rules->stripe_bytes;
  const iree_host_size_t length = pair->contents.data_length;
  const iree_host_size_t padded = iree_host_align(length, stripe);
  uint8_t* data;
  IREE_RETURN_IF_ERROR(loom_low_lower_module_state_allocate_bytes(
      module_state, 2 * padded, (void**)&data));
  for (iree_host_size_t i = 0; i < padded; i += stripe) {
    const iree_host_size_t count = iree_min(stripe, length - i);
    memcpy(data + 2 * i, pair->contents.data + i, count);
    memset(data + 2 * i + count, 0, stripe - count);
    memcpy(data + 2 * i + stripe, data + 2 * i, stripe);
  }
  for (uint32_t i = 0; i < 2; ++i) {
    loom_op_t* definition;
    IREE_RETURN_IF_ERROR(loom_global_rodata_def_build(
        builder,
        LOOM_GLOBAL_RODATA_DEF_BUILD_FLAG_HAS_ALIGNMENT |
            LOOM_GLOBAL_RODATA_DEF_BUILD_FLAG_HAS_BANK_CONFLICTS,
        /*visibility=*/0, /*linkage=*/0, pair->symbols[i], 2 * stripe,
        loom_make_symbol_ref_array(&pair->symbols[1 - i], 1),
        iree_make_const_byte_span(data, 2 * padded), pair->location,
        &definition));
  }
  return iree_ok_status();
}

iree_status_t loom_aie_finalize_gather_module(
    void* user_data, loom_module_t* module,
    loom_low_lower_module_state_t* module_state,
    iree_arena_allocator_t* scratch_arena) {
  const loom_aie_gather_rules_t* rules = user_data;
  loom_aie_gather_state_t* state;
  IREE_RETURN_IF_ERROR(loom_low_lower_module_state_get_or_allocate(
      module_state, rules, sizeof(*state), (void**)&state));
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  for (iree_host_size_t i = 0; i < state->count; ++i) {
    if (!state->pairs[i]) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_aie_define_gather_pair(
        rules, &builder, module_state, state->pairs[i]));
  }
  return iree_ok_status();
}

// Four address lanes select banks A/B/C/D in that order. A/B share a
// programmer address and C/D share the other. Keep the bases symbolic so
// the linker can place the pair independently of every other allocation.
static iree_status_t loom_aie_gather_bases(
    const loom_aie_gather_rules_t* rules,
    const loom_aie_rodata_rule_t* address_rule,
    loom_low_lower_context_t* context, loom_location_id_t location,
    const loom_aie_gather_pair_t* pair, loom_type_t vector_type,
    loom_value_id_t* out_bases) {
  loom_type_t word_type;
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, rules->word_class, 1, &word_type));
  loom_value_id_t operands[3];
  for (uint32_t i = 0; i < 2; ++i) {
    loom_value_id_t address, word;
    IREE_RETURN_IF_ERROR(loom_aie_emit_rodata_address(
        address_rule, context, pair->symbols[i], location, &address));
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
        context, location, rules->read_address, &address, 1, word_type, &word));
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(context, location,
                                                   rules->broadcast, &word, 1,
                                                   vector_type, &operands[i]));
  }
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(context, location, rules->mode,
                                             rules->mode_class,
                                             rules->base_mode, &operands[2]));
  return loom_aie_emit_register_op(context, location, rules->shuffle, operands,
                                   IREE_ARRAYSIZE(operands), vector_type,
                                   out_bases);
}

static iree_status_t loom_aie_gather_slice(loom_low_lower_context_t* context,
                                           loom_location_id_t location,
                                           loom_value_id_t source,
                                           uint32_t start, loom_type_t type,
                                           loom_value_id_t* out_value) {
  loom_op_t* slice;
  IREE_RETURN_IF_ERROR(
      loom_low_slice_build(loom_low_lower_context_builder(context), source,
                           start, type, location, &slice));
  *out_value = loom_low_slice_result(slice);
  return iree_ok_status();
}

static iree_status_t loom_aie_gather_concat(loom_low_lower_context_t* context,
                                            loom_location_id_t location,
                                            const loom_value_id_t halves[2],
                                            loom_type_t type,
                                            loom_value_id_t* out_value) {
  loom_op_t* concat;
  IREE_RETURN_IF_ERROR(
      loom_low_concat_build(loom_low_lower_context_builder(context), halves, 2,
                            type, location, &concat));
  *out_value = loom_low_concat_result(concat);
  return iree_ok_status();
}

// Build one X or an aligned pair of X registers in place. Each load
// advances the live prefix of its destination until every W is defined.
static iree_status_t loom_aie_gather_tied_windows(
    loom_low_lower_context_t* context, loom_location_id_t location,
    loom_value_id_t addresses, const uint32_t* loads, uint32_t count,
    loom_type_t type, loom_value_id_t* out_value) {
  loom_value_id_t operands[2] = {addresses};
  IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
      context, location, loads[0], operands, 1, type, &operands[1]));
  const loom_tied_result_t tie = {.result_index = 0, .operand_index = 1};
  for (uint32_t i = 1; i < count; ++i) {
    const loom_low_lower_resolved_descriptor_t next = {
        .descriptor = &loom_low_lower_context_descriptor_set(context)
                           ->descriptors[loads[i]]};
    loom_op_t* load;
    IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
        context, &next, operands, 2, loom_named_attr_slice_empty(), &type, 1,
        &tie, 1, location, &load));
    operands[1] = loom_low_op_results(load).values[0];
  }
  *out_value = operands[1];
  return iree_ok_status();
}

// Two VLDB instructions read eight addresses from one W and produce
// eight 64-bit windows. A separately allocatable W can be concatenated
// directly. On an X-only register file the second load defines its high
// half and preserves the first load's low half through a storage tie.
static iree_status_t loom_aie_gather_windows(
    const loom_aie_gather_rules_t* rules, const loom_aie_gather_width_t* width,
    loom_low_lower_context_t* context, loom_location_id_t location,
    loom_value_id_t addresses, uint32_t half, loom_type_t unit_type,
    loom_type_t vector_type, loom_value_id_t* out_windows) {
  if (rules->vector_units == 1) {
    return loom_aie_gather_tied_windows(context, location, addresses,
                                        width->loads[half], 2, vector_type,
                                        out_windows);
  }
  loom_value_id_t pointers;
  IREE_RETURN_IF_ERROR(loom_aie_gather_slice(context, location, addresses, half,
                                             unit_type, &pointers));
  loom_value_id_t windows[2];
  for (uint32_t i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_aie_emit_register_op(context, location, width->loads[0][i],
                                  &pointers, 1, unit_type, &windows[i]));
  }
  return loom_aie_gather_concat(context, location, windows, vector_type,
                                out_windows);
}

iree_status_t loom_aie_emit_gather_plan(
    const loom_aie_gather_rules_t* rules,
    const loom_aie_rodata_rule_t* address_rule,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan) {
  const loom_aie_gather_plan_t* gather = plan.target_data;
  const loom_aie_gather_width_t* width = &rules->widths[gather->width];
  const loom_location_id_t location = source_op->location;
  const loom_aie_gather_pair_t* pair;
  IREE_RETURN_IF_ERROR(loom_aie_reference_gather_pair(
      rules, context, gather->symbol, location, &pair));
  loom_type_t unit_type, vector_type;
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, rules->vector_class, 1, &unit_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, rules->vector_class, rules->vector_units, &vector_type));
  const loom_value_id_t result = loom_vector_gather_result(source_op);
  const loom_type_t result_type =
      loom_low_lower_value_binding_type(context, result);
  loom_value_id_t offsets =
      loom_low_lower_lookup_value(context, gather->indices);
  // Each pair of physical banks doubles the logical element stride.
  const uint8_t shift = 2 + gather->width;
  if (gather->packed_bits) {
    IREE_RETURN_IF_ERROR(rules->scale_indices(
        context, location, offsets, gather->packed_bits, shift, &offsets));
  }
  loom_value_id_t bases;
  IREE_RETURN_IF_ERROR(loom_aie_gather_bases(
      rules, address_rule, context, location, pair, vector_type, &bases));

  loom_value_id_t mode = LOOM_VALUE_ID_INVALID;
  if (gather->width < 2) {
    IREE_RETURN_IF_ERROR(loom_aie_emit_control(context, location, rules->mode,
                                               rules->mode_class,
                                               width->shuffle_mode, &mode));
  }
  const uint32_t groups = gather->lanes == 32 ? 2 : 1;
  const uint32_t halves = gather->lanes == 8 ? 1 : 2;
  // A word shuffle normally yields one X. A floating-point carrier can
  // instead require a Y prefix or a 512-bit accumulator quarter.
  loom_type_t group_type = vector_type;
  if (gather->width == 1) {
    group_type = loom_low_register_carrier_type_with_unit_count(
        result_type, loom_low_register_type_unit_count(result_type) / groups);
  }
  uint32_t shuffle = rules->shuffle;
  loom_type_t shuffle_type = group_type;
  if (!loom_type_equal(vector_type, group_type)) {
    shuffle = rules->f32_shuffle;
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, rules->f32_shuffle_class,
        loom_low_register_type_unit_count(group_type), &shuffle_type));
  }
  loom_value_id_t payloads[2];
  for (uint32_t group = 0; group < groups; ++group) {
    loom_value_id_t scaled = offsets;
    if (groups > 1 || gather->packed_bits) {
      IREE_RETURN_IF_ERROR(loom_aie_gather_slice(
          context, location, offsets,
          (gather->first_group + group) * rules->vector_units, vector_type,
          &scaled));
    }
    if (!gather->packed_bits) {
      for (uint32_t i = 0; i < shift; ++i) {
        const loom_value_id_t operands[] = {scaled, scaled};
        IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
            context, location, rules->add, operands, 2, vector_type, &scaled));
      }
    }
    const loom_value_id_t address_operands[] = {bases, scaled};
    loom_value_id_t addresses;
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(context, location,
                                                   rules->add, address_operands,
                                                   2, vector_type, &addresses));

    if (gather->width == 2 && halves == 2 && rules->paired_loads) {
      // At 64 bits all four windows belong to the final result. Narrower
      // accesses extract their payloads with a shuffle before joining.
      IREE_RETURN_IF_ERROR(loom_aie_gather_tied_windows(
          context, location, addresses, rules->paired_loads, 4, result_type,
          &payloads[0]));
      continue;
    }
    loom_value_id_t windows[2];
    for (uint32_t half = 0; half < halves; ++half) {
      IREE_RETURN_IF_ERROR(loom_aie_gather_windows(
          rules, width, context, location, addresses, half, unit_type,
          vector_type, &windows[half]));
    }
    if (gather->width == 2) {
      // Every window is an entire payload.
      payloads[0] = windows[0];
      if (halves == 2) {
        IREE_RETURN_IF_ERROR(loom_aie_gather_concat(context, location, windows,
                                                    result_type, &payloads[0]));
      }
    } else {
      // Short vectors observe only the prefix. Reusing the first source
      // for the second avoids reading any padding lanes from memory.
      const loom_value_id_t operands[] = {windows[0], windows[halves - 1],
                                          mode};
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(context, location, shuffle,
                                                     operands, 3, shuffle_type,
                                                     &payloads[group]));
      if (!loom_type_equal(group_type, shuffle_type)) {
        loom_op_t* copy;
        IREE_RETURN_IF_ERROR(loom_low_copy_build(
            loom_low_lower_context_builder(context), payloads[group],
            /*detached=*/false, group_type, location, &copy));
        payloads[group] = loom_low_copy_result(copy);
      }
    }
  }
  loom_value_id_t value = payloads[0];
  if (groups == 2) {
    // Each group supplies 16 payloads, occupying either one W or one X.
    if (gather->width == 0 && rules->vector_units == 1) {
      IREE_RETURN_IF_ERROR(loom_aie_emit_control(context, location, rules->mode,
                                                 rules->mode_class,
                                                 rules->join_mode, &mode));
      const loom_value_id_t operands[] = {payloads[0], payloads[1], mode};
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
          context, location, rules->shuffle, operands, 3, result_type, &value));
    } else {
      if (gather->width == 0) {
        for (uint32_t i = 0; i < 2; ++i) {
          IREE_RETURN_IF_ERROR(loom_aie_gather_slice(
              context, location, payloads[i], 0, unit_type, &payloads[i]));
        }
      }
      IREE_RETURN_IF_ERROR(loom_aie_gather_concat(context, location, payloads,
                                                  result_type, &value));
    }
  }
  return loom_low_lower_bind_value(context, result, value);
}
