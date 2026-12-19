// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/rewrite/greedy.h"

#include <string.h>

#include "loom/util/fact_observation.h"
#include "loom/util/walk.h"

void loom_greedy_rewrite_driver_initialize(
    loom_module_t* module, iree_arena_allocator_t* scratch_arena,
    loom_value_fact_table_t* fact_table,
    loom_greedy_rewrite_driver_t* out_driver) {
  memset(out_driver, 0, sizeof(*out_driver));
  out_driver->module = module;
  out_driver->scratch_arena = scratch_arena;
  out_driver->fact_table = fact_table;
}

void loom_greedy_rewrite_driver_set_fact_table(
    loom_greedy_rewrite_driver_t* driver, loom_value_fact_table_t* fact_table) {
  IREE_ASSERT(!driver->rewriter_initialized);
  driver->fact_table = fact_table;
}

void loom_greedy_rewrite_driver_reset(loom_greedy_rewrite_driver_t* driver) {
  if (!driver) {
    return;
  }
  if (driver->rewriter_initialized) {
    loom_rewriter_deinitialize(&driver->rewriter);
    driver->rewriter_initialized = false;
  }
  if (driver->scratch_arena) {
    iree_arena_reset(driver->scratch_arena);
  }
}

void loom_greedy_rewrite_driver_deinitialize(
    loom_greedy_rewrite_driver_t* driver) {
  if (!driver) {
    return;
  }
  loom_greedy_rewrite_driver_reset(driver);
  memset(driver, 0, sizeof(*driver));
}

const loom_value_fact_table_t* loom_greedy_rewrite_driver_fact_table(
    const loom_greedy_rewrite_driver_t* driver) {
  return driver ? driver->fact_table : NULL;
}

void loom_greedy_rewrite_result_record_rewriter_flags(
    loom_greedy_rewrite_result_t* result, const loom_rewriter_t* rewriter) {
  if (!result || !rewriter) {
    return;
  }
  if (iree_any_bit_set(rewriter->flags, LOOM_REWRITER_FLAG_FACTS_CHANGED)) {
    result->facts_changed = true;
  }
  if (iree_any_bit_set(rewriter->flags, LOOM_REWRITER_FLAG_TYPE_CHANGED)) {
    result->types_changed = true;
  }
}

void loom_greedy_rewrite_result_record_change(
    loom_greedy_rewrite_result_t* result, const loom_rewriter_t* rewriter,
    loom_greedy_rewrite_change_flags_t flags) {
  if (!result) {
    return;
  }
  result->changed = true;
  loom_greedy_rewrite_result_record_rewriter_flags(result, rewriter);
  if (iree_any_bit_set(flags,
                       LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP)) {
    ++result->ops_modified;
  }
}

typedef struct loom_rewrite_preparation_t {
  // Policy selected for this batch.
  loom_rewrite_prepare_callback_t prepare;
  // Coherent read-only IR and facts throughout preparation.
  const loom_rewriter_t* rewriter;
  // Short-lived storage for successful matches.
  iree_arena_allocator_t* arena;
  // Collected actions, each owning a distinct root.
  loom_rewrite_action_t* actions;
} loom_rewrite_preparation_t;

static iree_status_t loom_greedy_rewrite_prepare_op(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_rewrite_preparation_t* preparation = user_data;
  loom_rewrite_action_t* action = NULL;
  IREE_RETURN_IF_ERROR(preparation->prepare.fn(preparation->prepare.user_data,
                                               preparation->rewriter, op,
                                               preparation->arena, &action));
  if (action) {
    action->root = op;
    action->next = preparation->actions;
    preparation->actions = action;
    if (op->region_count) {
      const uint8_t selected = action->selected_region;
      *out_result = selected < op->region_count
                        ? loom_walk_only_region(selected)
                        : LOOM_WALK_SKIP;
    }
  }
  return iree_ok_status();
}

static void loom_greedy_rewrite_record_action(
    loom_greedy_rewrite_driver_t* driver,
    const loom_greedy_rewrite_callbacks_t* callbacks,
    loom_greedy_rewrite_result_t* result) {
  loom_greedy_rewrite_result_record_change(
      result, &driver->rewriter,
      LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
  if (callbacks && callbacks->changed) {
    callbacks->changed(callbacks->user_data, driver);
  }
}

iree_status_t loom_greedy_rewrite_apply_prepared(
    loom_greedy_rewrite_driver_t* driver, loom_region_t* region,
    loom_rewrite_prepare_callback_t prepare,
    const loom_greedy_rewrite_callbacks_t* callbacks,
    loom_greedy_rewrite_result_t* result) {
  IREE_RETURN_IF_ERROR(loom_rewriter_propagate_value_facts(&driver->rewriter));
  loom_greedy_rewrite_result_record_rewriter_flags(result, &driver->rewriter);
  iree_arena_allocator_t arena;
  iree_arena_initialize(driver->scratch_arena->block_pool, &arena);
  loom_rewrite_preparation_t preparation = {
      .prepare = prepare, .rewriter = &driver->rewriter, .arena = &arena};
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
#ifndef NDEBUG
  const loom_value_fact_observation_t observation =
      loom_value_fact_observation_capture(driver->fact_table);
  loom_value_fact_observation_assert_valid(observation);
#endif
  iree_status_t status = loom_walk_region(
      driver->module, region, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){loom_greedy_rewrite_prepare_op, &preparation},
      &walk_result);
#ifndef NDEBUG
  loom_value_fact_observation_assert_valid(observation);
#endif
  loom_block_t* ordered_block = preparation.actions && preparation.actions->next
                                    ? preparation.actions->root->parent_block
                                    : NULL;
  // Apply local rewrites while their producers and enclosing owners are
  // still live. Relink branch choices in forward structural order.
  loom_rewrite_action_t* branches = NULL;
  while (iree_status_is_ok(status) && preparation.actions) {
    loom_rewrite_action_t* action = preparation.actions;
    preparation.actions = action->next;
    if (action->root->parent_block != ordered_block) {
      ordered_block = NULL;
    }
    if (action->root->region_count) {
      action->next = branches;
      branches = action;
      continue;
    }
    driver->rewriter.flags = 0;
    status = action->apply(action, &driver->rewriter);
    if (iree_status_is_ok(status)) {
      loom_greedy_rewrite_record_action(driver, callbacks, result);
    }
  }

  // Directly nested choices share the outermost insertion point. Move each
  // prefix there once, then finish the live yield tuples inside-out. A
  // retained region owner ends the chain and moves with its subtree intact.
  // Reuse the action links as the stack of open choices.
  loom_rewrite_action_t* open = NULL;
  loom_op_t* before = NULL;
  while (iree_status_is_ok(status) && (branches || open)) {
    driver->rewriter.flags = 0;
    while (iree_status_is_ok(status) && branches &&
           (!open || branches->root->parent_op == open->root)) {
      if (open) {
        status = loom_rewriter_move_block_prefix_before(&driver->rewriter,
                                                        branches->root, before);
      } else {
        before = branches->root;
      }
      loom_rewrite_action_t* next = branches->next;
      branches->next = open;
      open = branches;
      branches = next;
    }
    if (iree_status_is_ok(status)) {
      status = loom_rewriter_inline_region_before(
          &driver->rewriter, open->root, open->selected_region, before);
      open = open->next;
    }
    if (iree_status_is_ok(status)) {
      loom_greedy_rewrite_record_action(driver, callbacks, result);
    }
  }
  if (iree_status_is_ok(status) && ordered_block) {
    status = loom_rewriter_publish_block_value_facts(&driver->rewriter,
                                                     ordered_block);
    loom_greedy_rewrite_result_record_rewriter_flags(result, &driver->rewriter);
  }
  iree_arena_deinitialize(&arena);
  return status;
}

static iree_status_t loom_greedy_rewrite_prepare_pattern(
    void* user_data, const loom_rewriter_t* rewriter, const loom_op_t* op,
    iree_arena_allocator_t* arena, loom_rewrite_action_t** out_action) {
  return loom_rewrite_pattern_registry_prepare_op(user_data, rewriter, op,
                                                  arena, out_action);
}

typedef struct loom_rewrite_value_substitution_t {
  // Substitutions commit in reverse SSA order within one block.
  loom_rewrite_action_t action;
  // Dominating value produced or forwarded by the builder.
  loom_value_id_t value;
} loom_rewrite_value_substitution_t;

static iree_status_t loom_greedy_apply_substitution(
    const loom_rewrite_action_t* action, loom_rewriter_t* rewriter) {
  const loom_rewrite_value_substitution_t* substitution =
      (const loom_rewrite_value_substitution_t*)action;
  return loom_rewriter_replace_all_uses_and_erase(rewriter, action->root,
                                                  &substitution->value, 1);
}

iree_status_t loom_greedy_prepare_substitution(
    loom_value_id_t value, iree_arena_allocator_t* arena,
    loom_rewrite_action_t** out_action) {
  *out_action = NULL;
  if (value == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  loom_rewrite_value_substitution_t* substitution = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*substitution), (void**)&substitution));
  substitution->action.apply = loom_greedy_apply_substitution;
  substitution->value = value;
  *out_action = &substitution->action;
  return iree_ok_status();
}

typedef struct loom_rewrite_value_batch_t {
  // Prepares a substitution against the current facts and operands.
  loom_greedy_prepare_value_fn_t prepare;
  // Invocation-owned policy.
  void* user_data;
  // Active rewriter and its attached fact table.
  loom_rewriter_t* rewriter;
  // Records every substituted root, including nested recipe expansions.
  loom_greedy_rewrite_result_t* result;
} loom_rewrite_value_batch_t;

iree_status_t loom_greedy_rewrite_block_values(
    loom_rewriter_t* rewriter, loom_block_t* block,
    loom_greedy_prepare_value_fn_t prepare, void* user_data,
    loom_greedy_rewrite_result_t* result) {
  IREE_RETURN_IF_ERROR(loom_rewriter_propagate_value_facts(rewriter));
  loom_value_fact_table_t* table = rewriter->fact_table;
  const loom_target_facts_t* enclosing_target =
      table ? table->context.target_facts : NULL;
  const struct loom_target_math_policy_t* enclosing_policy =
      rewriter->math_policy;
  if (table && table->regions.has_independent_targets) {
    table->context.target_facts =
        loom_value_fact_table_block_target_facts(table, block);
    if (table->context.target_facts != enclosing_target) {
      rewriter->math_policy = NULL;
    }
  }
  loom_rewrite_action_t* substitutions = NULL;
  loom_rewrite_action_t** tail = &substitutions;
  iree_arena_allocator_t arena;
  iree_arena_initialize(rewriter->arena->block_pool, &arena);
  iree_status_t status = iree_ok_status();
  // New definitions inserted before a root are also visited. Replacements
  // outlive every consumer that may forward to them when the batch commits.
  for (loom_op_t* op = block->last_op; op && iree_status_is_ok(status);
       op = op->prev_op) {
    if (op->region_count || op->result_count != 1 ||
        loom_op_const_results(op)[0] == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    loom_rewrite_action_t* item = NULL;
    status = prepare(user_data, rewriter, op, &arena, &item);
    if (iree_status_is_ok(status) && item) {
      item->root = op;
      item->next = NULL;
      *tail = item;
      tail = &item->next;
      // A fresh shaped result can refine facts of its extent providers.
      status = loom_rewriter_propagate_value_facts(rewriter);
    }
  }
  for (loom_rewrite_action_t* item = substitutions;
       item && iree_status_is_ok(status); item = item->next) {
    status = item->apply(item, rewriter);
    loom_greedy_rewrite_result_record_change(
        result, rewriter, LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
  }
  if (table) {
    table->context.target_facts = enclosing_target;
  }
  rewriter->math_policy = enclosing_policy;
  if (iree_status_is_ok(status) && substitutions) {
    status = loom_rewriter_publish_block_value_facts(
        rewriter, substitutions->next ? block : NULL);
    loom_greedy_rewrite_result_record_rewriter_flags(result, rewriter);
  }
  iree_arena_deinitialize(&arena);
  return status;
}

static iree_status_t loom_greedy_rewrite_at_block_end(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  *out_result = LOOM_WALK_CONTINUE;
  if (op != context->block->last_op) {
    return iree_ok_status();
  }
  loom_rewrite_value_batch_t* batch = user_data;
  return loom_greedy_rewrite_block_values(batch->rewriter, context->block,
                                          batch->prepare, batch->user_data,
                                          batch->result);
}

iree_status_t loom_greedy_rewrite_values(loom_rewriter_t* rewriter,
                                         loom_region_t* region,
                                         loom_greedy_prepare_value_fn_t prepare,
                                         void* user_data,
                                         loom_greedy_rewrite_result_t* result) {
  loom_rewrite_value_batch_t batch = {.prepare = prepare,
                                      .user_data = user_data,
                                      .rewriter = rewriter,
                                      .result = result};
  loom_walk_result_t walk_result;
  return loom_walk_region(
      rewriter->module, region, LOOM_WALK_POST_ORDER,
      (loom_walk_callback_t){loom_greedy_rewrite_at_block_end, &batch},
      &walk_result);
}

iree_status_t loom_greedy_rewrite_run_region(
    loom_greedy_rewrite_driver_t* driver, loom_func_like_t function,
    loom_region_t* region, loom_op_t* parent_op,
    const loom_greedy_rewrite_options_t* options,
    const loom_greedy_rewrite_callbacks_t* callbacks,
    loom_greedy_rewrite_result_t* out_result) {
  if (out_result) {
    memset(out_result, 0, sizeof(*out_result));
  }
  loom_greedy_rewrite_driver_reset(driver);
  if (!region) {
    return iree_ok_status();
  }

  uint32_t max_iterations = options && options->max_iterations > 0
                                ? options->max_iterations
                                : LOOM_GREEDY_REWRITE_DEFAULT_MAX_ITERATIONS;
  loom_greedy_rewrite_result_t result = {0};
  loom_rewriter_initialize(&driver->rewriter, driver->module,
                           driver->scratch_arena);
  driver->rewriter_initialized = true;
  loom_rewriter_attach_value_facts(&driver->rewriter, driver->fact_table);
  if (options) {
    driver->rewriter.constant_materializer = options->constant_materializer;
    driver->rewriter.pending_exact_relations_callback =
        options->pending_exact_relations_callback;
    driver->rewriter.math_policy = options->math_policy;
    driver->rewriter.math_target_bundle = options->math_target_bundle;
  }
  iree_status_t status = loom_rewriter_enable_worklist(&driver->rewriter);
  bool prepare_region_called = false;
  if (iree_status_is_ok(status) && callbacks && callbacks->prepare_region) {
    prepare_region_called = true;
    status = callbacks->prepare_region(callbacks->user_data, driver, function,
                                       region, parent_op);
  }
  if (iree_status_is_ok(status) && options && options->prepared_patterns &&
      options->prepared_patterns->pattern_count) {
    status = loom_greedy_rewrite_apply_prepared(
        driver, region,
        (loom_rewrite_prepare_callback_t){
            .user_data = (void*)options->prepared_patterns,
            .fn = loom_greedy_rewrite_prepare_pattern},
        callbacks, &result);
  }

  for (uint32_t iteration = 0;
       iree_status_is_ok(status) && iteration < max_iterations; ++iteration) {
    status = loom_rewriter_seed_region(&driver->rewriter, region);
    if (!iree_status_is_ok(status)) {
      break;
    }

    bool any_changed = false;
    if (callbacks && callbacks->rewrite_op_without_facts) {
      loom_op_t* op = NULL;
      while ((op = loom_rewriter_pop(&driver->rewriter)) != NULL) {
        bool changed = false;
        status = callbacks->rewrite_op_without_facts(
            callbacks->user_data, driver, op, &result, &changed);
        if (!iree_status_is_ok(status)) {
          break;
        }
        if (changed) {
          any_changed = true;
          if (callbacks->changed) {
            callbacks->changed(callbacks->user_data, driver);
          }
        }
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
    }

    if (callbacks && callbacks->before_worklist) {
      bool changed = false;
      status = loom_rewriter_propagate_value_facts(&driver->rewriter);
      loom_greedy_rewrite_result_record_rewriter_flags(&result,
                                                       &driver->rewriter);
      if (iree_status_is_ok(status)) {
        status = callbacks->before_worklist(callbacks->user_data, driver,
                                            region, &result, &changed);
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (changed) {
        any_changed = true;
        if (callbacks->changed) {
          callbacks->changed(callbacks->user_data, driver);
        }
      }
    }

    if (callbacks && callbacks->rewrite_op_without_facts) {
      status = loom_rewriter_propagate_value_facts(&driver->rewriter);
      loom_greedy_rewrite_result_record_rewriter_flags(&result,
                                                       &driver->rewriter);
      if (!iree_status_is_ok(status)) {
        break;
      }
      // Preparation can retire regions and inline their surviving contents.
      // The ordinary region seed supersedes incremental enrollment.
      while (loom_rewriter_pop(&driver->rewriter) != NULL) {
      }
      status = loom_rewriter_seed_region(&driver->rewriter, region);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }

    loom_op_t* op = NULL;
    while ((op = loom_rewriter_pop(&driver->rewriter)) != NULL) {
      if (!callbacks || !callbacks->rewrite_op) {
        continue;
      }
      status = loom_rewriter_propagate_value_facts(&driver->rewriter);
      loom_greedy_rewrite_result_record_rewriter_flags(&result,
                                                       &driver->rewriter);
      if (!iree_status_is_ok(status)) {
        break;
      }
      // Patterns and any operations they create use the current region's
      // target. Optional math choices require that target's own policy.
      driver->rewriter.math_policy = options ? options->math_policy : NULL;
      const loom_target_facts_t* enclosing_target =
          driver->fact_table ? driver->fact_table->context.target_facts : NULL;
      if (driver->fact_table &&
          driver->fact_table->regions.has_independent_targets) {
        driver->fact_table->context.target_facts =
            loom_value_fact_table_block_target_facts(driver->fact_table,
                                                     op->parent_block);
        if (driver->fact_table->context.target_facts != enclosing_target) {
          driver->rewriter.math_policy = NULL;
        }
      }
      bool changed = false;
      status = callbacks->rewrite_op(callbacks->user_data, driver, op, &result,
                                     &changed);
      if (driver->fact_table) {
        driver->fact_table->context.target_facts = enclosing_target;
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (changed) {
        any_changed = true;
        if (callbacks->changed) {
          callbacks->changed(callbacks->user_data, driver);
        }
      }
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (!any_changed) {
      break;
    }
  }

  if (iree_status_is_ok(status)) {
    status = loom_rewriter_propagate_value_facts(&driver->rewriter);
    loom_greedy_rewrite_result_record_rewriter_flags(&result,
                                                     &driver->rewriter);
  }
  if (prepare_region_called && callbacks && callbacks->cleanup_region) {
    callbacks->cleanup_region(callbacks->user_data, driver);
  }
  if (iree_status_is_ok(status)) {
    result.boundary_maybe_changed =
        result.changed || result.facts_changed || result.types_changed;
    loom_rewriter_deinitialize(&driver->rewriter);
    driver->rewriter_initialized = false;
    if (out_result) {
      *out_result = result;
    }
    return iree_ok_status();
  }

  loom_greedy_rewrite_driver_reset(driver);
  return status;
}

typedef struct loom_pattern_rewrite_state_t {
  // Indexed pattern registry composed for this invocation.
  const loom_rewrite_pattern_registry_t* registry;

  // Invocation-owned state shared by registry callbacks.
  void* context;
} loom_pattern_rewrite_state_t;

static iree_status_t loom_greedy_rewrite_patterns_op(
    void* user_data, loom_greedy_rewrite_driver_t* driver, loom_op_t* op,
    loom_greedy_rewrite_result_t* result, bool* out_changed) {
  *out_changed = false;
  loom_pattern_rewrite_state_t* state =
      (loom_pattern_rewrite_state_t*)user_data;
  driver->rewriter.flags = 0;
  IREE_RETURN_IF_ERROR(loom_rewrite_pattern_registry_apply(
      state->registry, state->context, op, &driver->rewriter, out_changed));
  loom_greedy_rewrite_result_record_rewriter_flags(result, &driver->rewriter);
  if (*out_changed) {
    loom_greedy_rewrite_result_record_change(
        result, &driver->rewriter,
        LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
  }
  return iree_ok_status();
}

iree_status_t loom_greedy_rewrite_run_patterns(
    loom_greedy_rewrite_driver_t* driver, loom_func_like_t function,
    const loom_rewrite_pattern_registry_t* pattern_registry,
    void* pattern_context, const loom_greedy_rewrite_options_t* options,
    loom_greedy_rewrite_result_t* out_result) {
  if (pattern_registry == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "rewrite pattern registry is required");
  }
  loom_pattern_rewrite_state_t state = {
      .registry = pattern_registry,
      .context = pattern_context,
  };
  loom_greedy_rewrite_callbacks_t callbacks = {
      .user_data = &state,
      .rewrite_op = loom_greedy_rewrite_patterns_op,
  };
  return loom_greedy_rewrite_run_region(
      driver, function, loom_func_like_body(function), function.op, options,
      &callbacks, out_result);
}

iree_status_t loom_greedy_rewrite(
    iree_arena_allocator_t* arena, loom_module_t* module,
    loom_func_like_t function,
    const loom_rewrite_pattern_registry_t* pattern_registry,
    void* pattern_context, const loom_rewrite_config_t* config) {
  loom_greedy_rewrite_driver_t driver;
  loom_greedy_rewrite_driver_initialize(module, arena, /*fact_table=*/NULL,
                                        &driver);
  loom_greedy_rewrite_options_t options = {
      .max_iterations = config ? config->max_iterations : 0,
  };
  iree_status_t status = loom_greedy_rewrite_run_patterns(
      &driver, function, pattern_registry, pattern_context, &options, NULL);
  loom_greedy_rewrite_driver_deinitialize(&driver);
  return status;
}
