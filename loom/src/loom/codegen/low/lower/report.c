// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/lower/report.h"

#include <limits.h>
#include <stdint.h>
#include <string.h>

#include "loom/codegen/low/lower/context.h"
#include "loom/codegen/low/lower/execution.h"
#include "loom/codegen/low/lower/rule_emit.h"
#include "loom/codegen/low/lower/source_plan.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/error/source.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/util/fact_cfg.h"

enum {
  // Target allocation size for homogeneous source-to-Low report row chunks.
  LOOM_LOW_LOWER_REPORT_ROW_CHUNK_BYTE_LENGTH = 4096,
};

typedef struct loom_low_lower_memory_expression_term_t {
  // Source SSA value multiplied into this symbolic byte expression.
  loom_value_id_t value_id;
  // Signed byte coefficient applied to |value_id|.
  int64_t coefficient;
} loom_low_lower_memory_expression_term_t;

typedef struct loom_low_lower_memory_expression_key_t {
  // Static byte constant added to all dynamic terms.
  int64_t constant;
  // Number of populated entries in |terms|.
  uint8_t term_count;
  // Sorted symbolic byte terms.
  loom_low_lower_memory_expression_term_t
      terms[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY];
} loom_low_lower_memory_expression_key_t;

struct loom_low_lower_memory_expression_entry_t {
  // Ordered subtrees of canonical symbolic byte expressions.
  loom_low_lower_memory_expression_entry_t* children[2];
  // Static byte constant added to all dynamic terms.
  int64_t constant;
  // First-seen identity, independent of tree position or rotations.
  loom_low_memory_expr_id_t id;
  // Number of populated entries in |terms|.
  uint8_t term_count;
  // AVL height; empty subtrees have height zero.
  uint8_t height;
  // Sorted symbolic terms, allocated only for the populated key length.
  loom_low_lower_memory_expression_term_t terms[];
};

static iree_status_t loom_low_lower_report_op_finalized(void* user_data,
                                                        loom_op_t* op) {
  loom_low_lower_report_state_t* report =
      (loom_low_lower_report_state_t*)user_data;
  ++report->emitted_op_count;
  return iree_ok_status();
}

void loom_low_lower_report_initialize(loom_low_lower_context_t* context) {
  if (context->result->report != NULL) {
    context->report.selection_cursor = context->result->report->rows.head;
    context->builder.on_op_finalized = (loom_builder_callback_t){
        .fn = loom_low_lower_report_op_finalized,
        .user_data = &context->report,
    };
  }
}

static iree_string_view_t loom_low_lower_report_descriptor_string(
    const loom_low_lower_context_t* context,
    const loom_low_descriptor_t* descriptor, loom_string_ref_t string_ref) {
  if (descriptor == NULL || string_ref == LOOM_STRING_REF_NONE) {
    return iree_string_view_empty();
  }
  return loom_low_descriptor_set_string(context->descriptor_set, string_ref);
}

static void loom_low_lower_report_populate_descriptor(
    const loom_low_lower_context_t* context,
    const loom_low_descriptor_t* descriptor, loom_low_lower_report_row_t* row) {
  if (descriptor == NULL) {
    return;
  }
  row->descriptor_key = loom_low_lower_report_descriptor_string(
      context, descriptor,
      loom_low_descriptor_key_string_ref(context->descriptor_set, descriptor));
  row->descriptor_semantic_tag = loom_low_lower_report_descriptor_string(
      context, descriptor,
      loom_low_descriptor_semantic_tag_string_ref(context->descriptor_set,
                                                  descriptor));
}

void loom_low_lower_result_deinitialize(loom_low_lower_result_t* result) {
  if (result == NULL || result->report == NULL) {
    return;
  }
  loom_low_lower_report_t* report = result->report;
  iree_arena_deinitialize(&report->row_arena);
  iree_allocator_free(report->allocator, report);
  result->report = NULL;
}

static iree_status_t loom_low_lower_report_row_list_append(
    loom_low_lower_report_row_list_t* list, iree_arena_allocator_t* arena,
    iree_host_size_t row_size, const void* row) {
  if (list->tail == NULL || list->tail->count == list->tail->capacity) {
    const iree_host_size_t chunk_byte_length =
        iree_min((iree_host_size_t)LOOM_LOW_LOWER_REPORT_ROW_CHUNK_BYTE_LENGTH,
                 iree_arena_block_pool_max_allocation_size(arena->block_pool));
    iree_host_size_t capacity = 1;
    if (chunk_byte_length > sizeof(loom_low_lower_report_row_vec_t)) {
      capacity = iree_max(
          (iree_host_size_t)1,
          (chunk_byte_length - sizeof(loom_low_lower_report_row_vec_t)) /
              row_size);
    }
    loom_low_lower_report_row_vec_t* vec = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
        iree_arena_allocator(arena), sizeof(*vec), capacity, row_size,
        (void**)&vec));
    *vec = (loom_low_lower_report_row_vec_t){
        .capacity = capacity,
    };
    if (list->tail != NULL) {
      list->tail->next = vec;
    } else {
      list->head = vec;
    }
    list->tail = vec;
  }
  uint8_t* rows = (uint8_t*)(list->tail + 1);
  memcpy(rows + list->tail->count++ * row_size, row, row_size);
  ++list->count;
  return iree_ok_status();
}

static uint16_t loom_low_lower_report_key_ordinal(
    const loom_low_lower_rule_set_t* rule_set, uint16_t rule_index,
    const loom_low_lower_rule_t* rule) {
  if (rule->report_key_ordinal != LOOM_LOW_LOWER_RULE_REPORT_KEY_WIDE) {
    return rule->report_key_ordinal;
  }

  uint16_t lower = 0;
  uint16_t upper = rule_set->wide_report_key_count;
  while (lower < upper) {
    const uint16_t middle = lower + (upper - lower) / 2;
    const uint16_t middle_rule_index =
        rule_set->wide_report_keys[middle].rule_index;
    if (middle_rule_index < rule_index) {
      lower = middle + 1;
    } else {
      upper = middle;
    }
  }
  IREE_ASSERT_LT(lower, rule_set->wide_report_key_count);
  const loom_low_lower_wide_report_key_t* wide_report_key =
      &rule_set->wide_report_keys[lower];
  IREE_ASSERT_EQ(wide_report_key->rule_index, rule_index);
  return wide_report_key->report_key_ordinal;
}

loom_low_transfer_alignment_t loom_low_classify_transfer_alignment(
    const loom_module_t* module, const loom_block_t* entry,
    const loom_low_source_memory_access_plan_t* access, uint32_t lane_count,
    uint16_t required_alignment) {
  const uint32_t mask = required_alignment - 1u;
  const uint32_t offset = (uint32_t)access->static_byte_offset;
  loom_value_id_t value_id = access->view_value_id;
  loom_low_alignment_source_t source;
  if (((offset | access->dynamic_displacement_mask) & mask) == 0) {
    value_id = access->byte_origin_value_id;
    source = loom_type_is_buffer(loom_module_value_type(module, value_id))
                 ? LOOM_LOW_ALIGNMENT_BUFFER
                 : LOOM_LOW_ALIGNMENT_VIEW;
  } else {
    // Any fixed nonzero low bits after adding an aligned origin and dynamic
    // terms rule out an alignment promise, even on the view itself.
    const uint32_t multiple = (uint32_t)loom_value_fact_displaced_alignment(
        access->root_minimum_alignment, access->dynamic_displacement_mask);
    if ((offset & (multiple - 1u) & mask) != 0) {
      source = LOOM_LOW_ALIGNMENT_LAYOUT;
    } else if ((access->view_displacement_mask & mask) == 0) {
      source = LOOM_LOW_ALIGNMENT_VIEW;
    } else {
      source = LOOM_LOW_ALIGNMENT_INDEX;
    }
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  return (loom_low_transfer_alignment_t){
      .proven_bytes = (uint16_t)access->minimum_alignment,
      .required_bytes = required_alignment,
      .lane_count = lane_count,
      .value_id = value_id,
      .argument_index =
          loom_value_is_block_arg(value) && loom_value_def_block(value) == entry
              ? loom_value_def_index(value)
              : UINT16_MAX,
      .source = source,
  };
}

void loom_low_transfer_site_initialize(const loom_module_t* module,
                                       const loom_op_t* op,
                                       loom_low_transfer_alignment_t alignment,
                                       loom_low_transfer_site_t* out_site) {
  *out_site = (loom_low_transfer_site_t){
      .alignment = alignment,
      .address_name = loom_module_value_name(module, alignment.value_id),
  };
  loom_source_range_t range;
  if (loom_source_resolve((loom_source_resolver_t){0}, module, op->location,
                          &range)) {
    out_site->filename = range.filename;
    out_site->line = range.start_line;
    out_site->column = range.start_column;
  }
}

// A scalar plan can establish a necessary alignment without having probed a
// native rule. Short tails and volatile lane accesses have independent limits.
static iree_status_t loom_low_lower_report_scalar_transfer(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_plan_report_t* plan,
    const loom_low_transfer_site_t** out_site) {
  const loom_low_source_memory_access_plan_t* access = plan->scalar_transfer;
  const uint16_t required_bytes = plan->minimum_vector_bytes;
  if (access->minimum_alignment >= required_bytes ||
      access->vector_lane_count * access->element_byte_count < required_bytes ||
      iree_any_bit_set(access->access_flags,
                       LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
    return iree_ok_status();
  }
  loom_low_transfer_site_t* site = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(&context->result->report->row_arena,
                                           sizeof(*site), (void**)&site));
  const loom_block_t* entry = loom_region_const_entry_block(
      loom_func_like_body(context->source_function));
  loom_low_transfer_alignment_t alignment =
      loom_low_classify_transfer_alignment(context->module, entry, access,
                                           access->vector_lane_count,
                                           required_bytes);
  alignment.scalar_element_bytes = (uint8_t)access->element_byte_count;
  loom_low_transfer_site_initialize(context->module, source_op, alignment,
                                    site);
  *out_site = site;
  return iree_ok_status();
}

static iree_status_t loom_low_lower_report_prepare_selected_plan(
    loom_low_lower_context_t* context,
    const loom_low_lower_selected_plan_t* selected_plan) {
  if (context->result->report == NULL) {
    const iree_allocator_t allocator = context->options->report_allocator;
    IREE_RETURN_IF_ERROR(
        iree_allocator_malloc(allocator, sizeof(*context->result->report),
                              (void**)&context->result->report));
    *context->result->report = (loom_low_lower_report_t){
        .allocator = allocator,
    };
    iree_arena_initialize(context->module->arena.block_pool,
                          &context->result->report->row_arena);
  }
  loom_low_lower_report_t* report = context->result->report;
  ++report->selected_source_op_count;

  loom_low_lower_report_row_t row = {
      .function_name = loom_low_lower_context_function_name(context),
      .source_op_name = loom_op_name(context->module, selected_plan->source_op),
      .source_op_kind = selected_plan->source_op->kind,
      .selection_kind = LOOM_LOW_LOWER_REPORT_SELECTION_PLAN,
      .rule_set_index = UINT16_MAX,
      .rule_index = UINT16_MAX,
      .plan_id = LOOM_LOW_LOWER_PLAN_ID_NONE,
      .plan_key = iree_string_view_empty(),
      .native_contraction_facts = NULL,
      .native_transition_facts = NULL,
      .descriptor_key = iree_string_view_empty(),
      .descriptor_semantic_tag = iree_string_view_empty(),
      .emitted_low_op_count = 0,
      .execution_count_plus_one =
          LOOM_LOW_LOWER_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN,
  };
  IREE_RETURN_IF_ERROR(loom_low_lower_source_op_execution_count_plus_one(
      context, selected_plan->source_op, &row.execution_count_plus_one));
  const loom_low_lower_rule_set_t* rule_set =
      loom_low_lower_selected_plan_rule_set(selected_plan);
  const loom_low_lower_rule_t* rule =
      loom_low_lower_selected_plan_rule(selected_plan);
  const bool is_elided = iree_any_bit_set(selected_plan->flags,
                                          LOOM_LOW_LOWER_SELECTED_PLAN_ELIDED);
  const bool has_target_plan =
      selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_CALLBACK ||
      selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_DESCRIPTOR_MATRIX;
  const loom_low_lower_plan_t target_plan =
      has_target_plan ? loom_low_lower_selected_plan_target(selected_plan)
                      : loom_low_lower_plan_empty();
  if (has_target_plan) {
    row.plan_id = target_plan.id;
  }
  if (rule != NULL) {
    const loom_low_lower_selected_source_memory_t* memory =
        loom_low_lower_selected_plan_source_memory(selected_plan);
    if (memory && !is_elided) {
      row.cache_policy =
          loom_low_source_memory_unencoded_cache_policy(&memory->access);
      if (iree_any_bit_set(selected_plan->flags,
                           LOOM_LOW_LOWER_SELECTED_PLAN_RULE_CACHE_POLICY)) {
        row.cache_policy.effect =
            row.cache_policy.temporal == LOOM_CACHE_TEMPORAL_REGULAR
                ? LOOM_CACHE_POLICY_EFFECT_DEFAULT
                : LOOM_CACHE_POLICY_EFFECT_ENCODED;
      }
    }
    row.selection_kind = LOOM_LOW_LOWER_REPORT_SELECTION_RULE;
    row.rule_set_index = selected_plan->selection.rule.rule_set_index;
    row.rule_index = selected_plan->selection.rule.rule_index;
    row.plan_id = LOOM_LOW_LOWER_PLAN_ID_NONE;
    const uint16_t report_key_ordinal = loom_low_lower_report_key_ordinal(
        rule_set, selected_plan->selection.rule.rule_index, rule);
    if (report_key_ordinal != LOOM_LOW_LOWER_RULE_REPORT_KEY_NONE) {
      const uint16_t report_key_index = report_key_ordinal - 1u;
      IREE_ASSERT_LT(report_key_index, rule_set->report_key_count);
      row.plan_key = loom_low_lower_rule_set_string(
          rule_set, rule_set->report_key_string_refs[report_key_index]);
    }
    if (rule->emit_count != 0 &&
        selected_plan->data.rule.resolved_emits != NULL) {
      const uint16_t primary_emit_ordinal =
          loom_low_lower_rule_primary_emit_ordinal(rule);
      if (primary_emit_ordinal != LOOM_LOW_LOWER_RULE_PRIMARY_EMIT_NONE) {
        IREE_ASSERT_LT(primary_emit_ordinal, rule->emit_count);
        loom_low_lower_report_populate_descriptor(
            context,
            selected_plan->data.rule.resolved_emits[primary_emit_ordinal]
                .descriptor.descriptor,
            &row);
      }
    }
  } else if (selected_plan->kind ==
             LOOM_LOW_LOWER_SELECTED_PLAN_DESCRIPTOR_MATRIX) {
    const loom_low_lower_descriptor_matrix_plan_t* plan =
        (const loom_low_lower_descriptor_matrix_plan_t*)target_plan.target_data;
    loom_low_lower_report_populate_descriptor(
        context, plan->descriptor.descriptor, &row);
    row.native_contraction_facts = plan->native_contraction_facts;
  } else if (selected_plan->kind ==
             LOOM_LOW_LOWER_SELECTED_PLAN_FUNCTION_STORAGE) {
    row.plan_key = IREE_SV("function-storage.alloca");
  } else if (selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_CALL) {
    row.plan_key = IREE_SV("call.direct");
  } else if (selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_INVOKE) {
    row.plan_key = IREE_SV("call.invoke");
  } else if (selected_plan->kind ==
             LOOM_LOW_LOWER_SELECTED_PLAN_PROJECTED_CALL) {
    row.plan_key = IREE_SV("call.source_signature");
  } else if (selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_STRUCTURAL) {
    row.plan_key = IREE_SV("structural.cond_br");
  }
  if (has_target_plan && context->policy->describe_plan.fn != NULL) {
    loom_low_lower_plan_report_t plan_report = {0};
    IREE_RETURN_IF_ERROR(context->policy->describe_plan.fn(
        context->policy->describe_plan.user_data, context,
        selected_plan->source_op, target_plan, is_elided,
        row.execution_count_plus_one, &plan_report));
    if (plan_report.scalar_transfer && !is_elided) {
      IREE_RETURN_IF_ERROR(loom_low_lower_report_scalar_transfer(
          context, selected_plan->source_op, &plan_report, &row.transfer));
    }
    row.plan_key = plan_report.plan_key;
    row.cache_policy = plan_report.cache_policy;
    if (plan_report.native_contraction_facts != NULL) {
      row.native_contraction_facts = plan_report.native_contraction_facts;
    }
    row.native_transition_facts = plan_report.native_transition_facts;
    row.native_transition_source_type =
        plan_report.native_transition_source_type;
    row.native_transition_destination_type =
        plan_report.native_transition_destination_type;
  }
  return loom_low_lower_report_row_list_append(
      &report->rows, &report->row_arena, sizeof(row), &row);
}

iree_status_t loom_low_lower_report_prepare(loom_low_lower_context_t* context) {
  if (!loom_low_lower_context_wants_report_rows(context)) {
    return iree_ok_status();
  }
  const loom_low_lower_source_plan_t* plan = &context->lowering->source_plan;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < plan->selected_plan_count && iree_status_is_ok(status); ++i) {
    const loom_low_lower_selected_plan_t* selected = &plan->selected_plans[i];
    if (!iree_any_bit_set(selected->flags,
                          LOOM_LOW_LOWER_SELECTED_PLAN_CLAIMED)) {
      status = loom_low_lower_report_prepare_selected_plan(context, selected);
    }
  }
  return status;
}

void loom_low_lower_report_record_emission(loom_low_lower_context_t* context,
                                           uint32_t emitted_low_op_count) {
  loom_low_lower_report_state_t* report = &context->report;
  loom_low_lower_report_row_t* row = &loom_low_lower_report_row_vec_rows(
      report->selection_cursor)[report->selection_index++];
  row->emitted_low_op_count = emitted_low_op_count;
  context->result->report->emitted_low_op_count += emitted_low_op_count;
  if (report->selection_index == report->selection_cursor->count) {
    report->selection_cursor = report->selection_cursor->next;
    report->selection_index = 0;
  }
}

static bool loom_low_lower_report_multiply_u64(uint64_t lhs, uint64_t rhs,
                                               uint64_t* out_result) {
  if (lhs != 0 && rhs > UINT64_MAX / lhs) {
    return false;
  }
  *out_result = lhs * rhs;
  return true;
}

static int loom_low_lower_memory_expression_compare(
    const loom_low_lower_memory_expression_key_t* key,
    const loom_low_lower_memory_expression_entry_t* entry) {
  if (key->constant != entry->constant) {
    return key->constant < entry->constant ? -1 : 1;
  }
  if (key->term_count != entry->term_count) {
    return key->term_count < entry->term_count ? -1 : 1;
  }
  for (uint8_t i = 0; i < key->term_count; ++i) {
    if (key->terms[i].value_id != entry->terms[i].value_id) {
      return key->terms[i].value_id < entry->terms[i].value_id ? -1 : 1;
    }
    if (key->terms[i].coefficient != entry->terms[i].coefficient) {
      return key->terms[i].coefficient < entry->terms[i].coefficient ? -1 : 1;
    }
  }
  return 0;
}

static bool loom_low_lower_memory_expression_key_append_term(
    loom_low_lower_memory_expression_key_t* key, loom_value_id_t value_id,
    int64_t coefficient) {
  if (coefficient == 0) {
    return true;
  }
  uint8_t insert_index = 0;
  while (insert_index < key->term_count &&
         key->terms[insert_index].value_id < value_id) {
    ++insert_index;
  }
  if (insert_index < key->term_count &&
      key->terms[insert_index].value_id == value_id) {
    int64_t combined_coefficient = 0;
    if (!iree_checked_add_i64(key->terms[insert_index].coefficient, coefficient,
                              &combined_coefficient)) {
      return false;
    }
    if (combined_coefficient == 0) {
      memmove(&key->terms[insert_index], &key->terms[insert_index + 1],
              (key->term_count - insert_index - 1) * sizeof(key->terms[0]));
      --key->term_count;
      return true;
    }
    key->terms[insert_index].coefficient = combined_coefficient;
    return true;
  }
  if (key->term_count >= IREE_ARRAYSIZE(key->terms)) {
    return false;
  }
  memmove(&key->terms[insert_index + 1], &key->terms[insert_index],
          (key->term_count - insert_index) * sizeof(key->terms[0]));
  key->terms[insert_index] = (loom_low_lower_memory_expression_term_t){
      .value_id = value_id,
      .coefficient = coefficient,
  };
  ++key->term_count;
  return true;
}

static bool loom_low_lower_memory_expression_key_from_source_plan(
    const loom_low_source_memory_access_plan_t* source_plan,
    int64_t lane_offset, loom_low_lower_memory_expression_key_t* out_key) {
  *out_key = (loom_low_lower_memory_expression_key_t){0};
  if (source_plan->dynamic_term_count == 0) {
    return false;
  }
  if (!iree_checked_add_i64(source_plan->static_byte_offset, lane_offset,
                            &out_key->constant)) {
    return false;
  }
  for (uint8_t i = 0; i < source_plan->dynamic_term_count; ++i) {
    const loom_low_source_memory_dynamic_term_t* term =
        &source_plan->dynamic_terms[i];
    if (term->index == LOOM_VALUE_ID_INVALID || term->stride_value_count != 0 ||
        !loom_low_lower_memory_expression_key_append_term(out_key, term->index,
                                                          term->byte_stride)) {
      return false;
    }
  }
  return out_key->term_count != 0;
}

static uint8_t loom_low_lower_memory_expression_height(
    const loom_low_lower_memory_expression_entry_t* entry) {
  return entry ? entry->height : 0;
}

static void loom_low_lower_memory_expression_update_height(
    loom_low_lower_memory_expression_entry_t* entry) {
  entry->height =
      1 + iree_max(loom_low_lower_memory_expression_height(entry->children[0]),
                   loom_low_lower_memory_expression_height(entry->children[1]));
}

static loom_low_lower_memory_expression_entry_t*
loom_low_lower_memory_expression_rotate(
    loom_low_lower_memory_expression_entry_t* entry, uint32_t direction) {
  loom_low_lower_memory_expression_entry_t* pivot = entry->children[direction];
  entry->children[direction] = pivot->children[1 - direction];
  pivot->children[1 - direction] = entry;
  loom_low_lower_memory_expression_update_height(entry);
  loom_low_lower_memory_expression_update_height(pivot);
  return pivot;
}

static loom_low_lower_memory_expression_entry_t*
loom_low_lower_memory_expression_balance(
    loom_low_lower_memory_expression_entry_t* entry) {
  loom_low_lower_memory_expression_update_height(entry);
  const int balance =
      (int)loom_low_lower_memory_expression_height(entry->children[0]) -
      (int)loom_low_lower_memory_expression_height(entry->children[1]);
  if (balance < -1 || balance > 1) {
    const uint32_t direction = balance < 0;
    loom_low_lower_memory_expression_entry_t* child =
        entry->children[direction];
    if (loom_low_lower_memory_expression_height(child->children[direction]) <
        loom_low_lower_memory_expression_height(
            child->children[1 - direction])) {
      entry->children[direction] =
          loom_low_lower_memory_expression_rotate(child, 1 - direction);
    }
    entry = loom_low_lower_memory_expression_rotate(entry, direction);
  }
  return entry;
}

static iree_status_t loom_low_lower_memory_expression_intern(
    loom_low_lower_context_t* context,
    const loom_low_lower_memory_expression_key_t* key,
    loom_low_memory_expr_id_t* out_expression_id) {
  *out_expression_id = LOOM_LOW_MEMORY_EXPR_ID_NONE;
  // AVL height is below twice log2(entry_count + 1). Expression IDs bound
  // the number of entries, so the insertion path needs no arena allocation.
  loom_low_lower_memory_expression_entry_t**
      path[2 * sizeof(uint32_t) * CHAR_BIT];
  uint32_t depth = 0;
  loom_low_lower_memory_expression_entry_t** link =
      &context->report.memory_expressions.root;
  while (*link != NULL) {
    const int order = loom_low_lower_memory_expression_compare(key, *link);
    if (order == 0) {
      *out_expression_id = (*link)->id;
      return iree_ok_status();
    }
    path[depth++] = link;
    link = &(*link)->children[order > 0];
  }
  if (context->report.memory_expressions.count ==
      LOOM_LOW_MEMORY_EXPR_ID_NONE) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many source-memory report expressions");
  }
  loom_low_lower_memory_expression_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &context->analysis_arena,
      sizeof(*entry) + key->term_count * sizeof(key->terms[0]),
      (void**)&entry));
  *entry = (loom_low_lower_memory_expression_entry_t){
      .constant = key->constant,
      .id = context->report.memory_expressions.count++,
      .term_count = key->term_count,
      .height = 1,
  };
  memcpy(entry->terms, key->terms, key->term_count * sizeof(key->terms[0]));
  *link = entry;
  while (depth != 0) {
    link = path[--depth];
    const uint8_t old_height = (*link)->height;
    *link = loom_low_lower_memory_expression_balance(*link);
    if ((*link)->height == old_height) {
      break;
    }
  }
  *out_expression_id = entry->id;
  return iree_ok_status();
}

iree_status_t loom_low_lower_memory_report_row_populate_source_interval(
    loom_low_lower_context_t* context,
    const loom_low_source_memory_access_plan_t* source_plan,
    loom_low_lower_memory_report_row_t* row) {
  loom_low_byte_interval_t byte_interval = {0};
  loom_low_memory_access_summary_t summary = {0};
  loom_low_source_memory_access_plan_make_summary(source_plan, &byte_interval,
                                                  &summary);
  if (summary.byte_interval == NULL) {
    return iree_ok_status();
  }
  row->source_interval = *summary.byte_interval;

  int64_t lane_begin_offset = 0;
  int64_t lane_end_offset = 0;
  if (!loom_low_source_memory_access_plan_lane_byte_envelope(
          source_plan, &lane_begin_offset, &lane_end_offset)) {
    return iree_ok_status();
  }
  loom_low_lower_memory_expression_key_t begin_key = {0};
  loom_low_lower_memory_expression_key_t end_key = {0};
  if (!loom_low_lower_memory_expression_key_from_source_plan(
          source_plan, lane_begin_offset, &begin_key) ||
      !loom_low_lower_memory_expression_key_from_source_plan(
          source_plan, lane_end_offset, &end_key)) {
    return iree_ok_status();
  }

  loom_low_memory_expr_id_t begin_expression_id = LOOM_LOW_MEMORY_EXPR_ID_NONE;
  loom_low_memory_expr_id_t end_expression_id = LOOM_LOW_MEMORY_EXPR_ID_NONE;
  IREE_RETURN_IF_ERROR(loom_low_lower_memory_expression_intern(
      context, &begin_key, &begin_expression_id));
  IREE_RETURN_IF_ERROR(loom_low_lower_memory_expression_intern(
      context, &end_key, &end_expression_id));
  row->source_interval.begin_expr_id = begin_expression_id;
  row->source_interval.end_expr_id = end_expression_id;
  row->source_interval.precision_flags |=
      LOOM_LOW_BYTE_INTERVAL_PRECISION_BEGIN_EXPR |
      LOOM_LOW_BYTE_INTERVAL_PRECISION_END_EXPR;
  return iree_ok_status();
}

static bool loom_low_lower_report_loop_region_execution_count(
    const loom_low_lower_context_t* context, loom_loop_like_t loop,
    const loom_region_t* executed_region, uint64_t* out_trip_count) {
  *out_trip_count = 0;
  const loom_value_fact_table_t* fact_table = context->fact_table;
  if (fact_table == NULL || !loom_loop_like_isa(loop)) {
    return false;
  }
  const loom_region_t* condition = loom_loop_like_condition_region(loop);
  if (condition) {
    const loom_value_fact_induction_t* induction =
        loom_value_fact_table_lookup_condition_induction(fact_table, condition);
    if (!induction) {
      return false;
    }
    const loom_loop_recurrence_facts_t recurrence =
        loom_value_fact_induction_facts(fact_table, context->module, induction);
    if (recurrence.trip_count_kind != LOOM_LOOP_TRIP_COUNT_EXACT ||
        (executed_region == condition && recurrence.trip_count == UINT64_MAX)) {
      return false;
    }
    *out_trip_count = recurrence.trip_count + (executed_region == condition);
    return true;
  }
  if (!loom_loop_like_has_counted_range(loop)) {
    return false;
  }
  int64_t lower_bound = 0;
  int64_t upper_bound = 0;
  int64_t step = 0;
  if (!loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(fact_table,
                                       loom_loop_like_lower_bound(loop)),
          &lower_bound) ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(fact_table,
                                       loom_loop_like_upper_bound(loop)),
          &upper_bound) ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(fact_table, loom_loop_like_step(loop)),
          &step) ||
      step <= 0) {
    return false;
  }
  if (upper_bound <= lower_bound) {
    return true;
  }
  int64_t span = 0;
  if (!iree_checked_sub_i64(upper_bound, lower_bound, &span)) {
    return false;
  }
  const uint64_t unsigned_span = (uint64_t)span;
  const uint64_t unsigned_step = (uint64_t)step;
  *out_trip_count = ((unsigned_span - 1) / unsigned_step) + 1;
  return true;
}

static const loom_block_t* loom_low_lower_source_op_function_block(
    const loom_low_lower_context_t* context, const loom_op_t* source_op) {
  const loom_block_t* block = source_op ? source_op->parent_block : NULL;
  for (const loom_op_t* parent = source_op ? source_op->parent_op : NULL;
       parent != NULL && parent != context->source_function.op;
       parent = parent->parent_op) {
    if (parent->parent_block != NULL) {
      block = parent->parent_block;
    }
  }
  return block;
}

iree_status_t loom_low_lower_source_op_execution_count_plus_one(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint64_t* out_execution_count_plus_one) {
  uint64_t execution_count = 1;
  for (const loom_op_t *child = source_op,
                       *parent = source_op ? source_op->parent_op : NULL;
       parent; child = parent, parent = parent->parent_op) {
    if (loom_region_branch_isa(
            loom_region_branch_cast(context->module, (loom_op_t*)parent))) {
      // Loop multiplicities do not prove entry into a conditional region.
      // Surviving branches have no retained execution-frequency proof.
      *out_execution_count_plus_one =
          LOOM_LOW_LOWER_MEMORY_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN;
      return iree_ok_status();
    }
    loom_loop_like_t loop =
        loom_loop_like_cast(context->module, (loom_op_t*)parent);
    if (!loom_loop_like_isa(loop)) {
      continue;
    }
    uint64_t trip_count = 0;
    if (!loom_low_lower_report_loop_region_execution_count(
            context, loop, child->parent_block->parent_region, &trip_count) ||
        !loom_low_lower_report_multiply_u64(execution_count, trip_count,
                                            &execution_count) ||
        execution_count == UINT64_MAX) {
      *out_execution_count_plus_one =
          LOOM_LOW_LOWER_MEMORY_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN;
      return iree_ok_status();
    }
  }

  const loom_block_t* function_block =
      loom_low_lower_source_op_function_block(context, source_op);
  loom_region_t* body = loom_func_like_body(context->source_function);
  uint16_t block_index = 0;
  if (body != NULL && function_block != NULL &&
      loom_region_try_block_index(body, function_block, &block_index)) {
    uint64_t block_count = 0;
    bool block_count_exact = false;
    IREE_RETURN_IF_ERROR(loom_low_lower_source_block_execution_count(
        context, block_index, &block_count, &block_count_exact));
    if (!block_count_exact ||
        !loom_low_lower_report_multiply_u64(execution_count, block_count,
                                            &execution_count)) {
      *out_execution_count_plus_one =
          LOOM_LOW_LOWER_MEMORY_REPORT_EXECUTION_COUNT_PLUS_ONE_UNKNOWN;
      return iree_ok_status();
    }
  }

  *out_execution_count_plus_one = execution_count + 1;
  return iree_ok_status();
}

iree_status_t loom_low_lower_record_memory_report_row(
    loom_low_lower_context_t* context,
    const loom_low_lower_memory_report_row_t* row) {
  loom_low_lower_report_t* report = context->result->report;
  return loom_low_lower_report_row_list_append(
      &report->memory_rows, &report->row_arena, sizeof(*row), row);
}
