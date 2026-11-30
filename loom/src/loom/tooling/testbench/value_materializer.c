// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/testbench/value_materializer.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/base/internal/prng.h"
#include "iree/tooling/numpy_io.h"

enum {
  LOOM_TESTBENCH_MAX_SHAPE_RANK = 15,
  LOOM_TESTBENCH_INLINE_BUFFER_REFERENCE_COUNT = 64,
};

typedef enum loom_testbench_generator_kind_e {
  LOOM_TESTBENCH_GENERATOR_IOTA = 0,
  LOOM_TESTBENCH_GENERATOR_FILL = 1,
  LOOM_TESTBENCH_GENERATOR_RANDOM_UNIFORM = 2,
} loom_testbench_generator_kind_t;

typedef struct loom_testbench_generator_state_t {
  // Generated value kind.
  loom_testbench_generator_kind_t kind;
  // Scalar element type being generated.
  loom_scalar_type_t scalar_type;
  // Offset, fill payload, or random lower-bound payload.
  loom_attribute_t first_attr;
  // Step, fill payload, or random upper-bound payload.
  loom_attribute_t second_attr;
  // Iota element period, or zero when the sequence does not repeat.
  iree_host_size_t iota_period;
  // Deterministic random state for RANDOM_UNIFORM.
  iree_prng_xoroshiro128_state_t prng_state;
} loom_testbench_generator_state_t;

void loom_testbench_value_materializer_options_initialize(
    loom_testbench_value_materializer_options_t* out_options) {
  memset(out_options, 0, sizeof(*out_options));
  out_options->host_allocator = iree_allocator_system();
}

static iree_status_t loom_testbench_value_table_add_slot_capacity(
    iree_host_size_t count, iree_host_size_t addend,
    iree_host_size_t* out_count) {
  if (!iree_host_size_checked_add(count, addend, out_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "testbench value slot count overflow");
  }
  return iree_ok_status();
}

typedef iree_status_t (*loom_testbench_value_callback_fn_t)(
    void* user_data, loom_value_id_t value_id);

typedef struct loom_testbench_value_callback_t {
  // Function invoked for each value ID referenced by an execution scope.
  loom_testbench_value_callback_fn_t fn;
  // Opaque caller-owned context passed to |fn|.
  void* user_data;
} loom_testbench_value_callback_t;

static iree_status_t loom_testbench_value_callback_invoke(
    loom_testbench_value_callback_t callback, loom_value_id_t value_id) {
  return callback.fn(callback.user_data, value_id);
}

static iree_status_t loom_testbench_walk_type_dynamic_dimensions(
    loom_type_t type, loom_testbench_value_callback_t callback) {
  if (!loom_type_is_shaped(type)) {
    return iree_ok_status();
  }
  iree_host_size_t rank = loom_type_rank(type);
  for (iree_host_size_t dim_index = 0; dim_index < rank; ++dim_index) {
    if (!loom_type_dim_is_dynamic_at(type, dim_index)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, loom_type_dim_value_id_at(type, dim_index)));
  }
  return iree_ok_status();
}

static iree_status_t loom_testbench_walk_value_source(
    const loom_testbench_value_source_plan_t* source,
    loom_testbench_value_callback_t callback) {
  IREE_RETURN_IF_ERROR(
      loom_testbench_value_callback_invoke(callback, source->value_id));
  switch (source->kind) {
    case LOOM_TESTBENCH_VALUE_SOURCE_RANDOM_UNIFORM: {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, source->random_uniform.seed_value_id));
      break;
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_TENSOR_VIEW: {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, source->tensor_view.source_value_id));
      break;
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_ENTROPY_FORK: {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, source->entropy_fork.entropy_value_id));
      break;
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_ENTROPY_READ: {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, source->entropy_read.entropy_value_id));
      for (iree_host_size_t ordinal_index = 0;
           ordinal_index < source->entropy_read.ordinal_value_count;
           ++ordinal_index) {
        IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
            callback, source->entropy_read.ordinal_value_ids[ordinal_index]));
      }
      break;
    }
    default:
      break;
  }
  return loom_testbench_walk_type_dynamic_dimensions(source->type, callback);
}

static iree_status_t loom_testbench_walk_invocation(
    const loom_testbench_invocation_plan_t* invocation,
    loom_testbench_value_callback_t callback) {
  for (iree_host_size_t workload_index = 0;
       workload_index < invocation->workload_count; ++workload_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, invocation->workload_value_ids[workload_index]));
  }
  for (iree_host_size_t input_index = 0; input_index < invocation->input_count;
       ++input_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, invocation->input_value_ids[input_index]));
  }
  for (iree_host_size_t result_index = 0;
       result_index < invocation->result_count; ++result_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, invocation->result_value_ids[result_index]));
  }
  return iree_ok_status();
}

static iree_status_t loom_testbench_walk_expectations(
    const loom_testbench_expectation_plan_t* expectations,
    iree_host_size_t expectation_count,
    loom_testbench_value_callback_t callback) {
  for (iree_host_size_t expectation_index = 0;
       expectation_index < expectation_count; ++expectation_index) {
    const loom_testbench_expectation_plan_t* expectation =
        &expectations[expectation_index];
    if (expectation->actual_value_id != LOOM_VALUE_ID_INVALID) {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, expectation->actual_value_id));
    }
    if (expectation->expected_value_id != LOOM_VALUE_ID_INVALID) {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, expectation->expected_value_id));
    }
    if (expectation->kind != LOOM_CHECK_EXPECTATION_SHAPE) {
      continue;
    }
    for (iree_host_size_t dim_index = 0;
         dim_index < expectation->shape.dimension_value_count; ++dim_index) {
      IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
          callback, expectation->shape.dimension_value_ids[dim_index]));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_testbench_case_plan_walk_values(
    const loom_testbench_case_plan_t* case_plan,
    loom_testbench_value_callback_t callback) {
  for (iree_host_size_t parameter_index = 0;
       parameter_index < case_plan->parameter_count; ++parameter_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, case_plan->parameters[parameter_index].value_id));
  }
  for (iree_host_size_t source_index = 0;
       source_index < case_plan->value_source_count; ++source_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_walk_value_source(
        &case_plan->value_sources[source_index], callback));
  }
  for (iree_host_size_t file_write_index = 0;
       file_write_index < case_plan->file_write_count; ++file_write_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, case_plan->file_writes[file_write_index].value_id));
  }
  for (iree_host_size_t invocation_index = 0;
       invocation_index < case_plan->invocation_count; ++invocation_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_walk_invocation(
        &case_plan->invocations[invocation_index], callback));
  }
  return loom_testbench_walk_expectations(
      case_plan->expectations, case_plan->expectation_count, callback);
}

static iree_status_t loom_testbench_scenario_configuration_plan_walk_values(
    const loom_testbench_scenario_plan_t* scenario_plan,
    loom_testbench_value_callback_t callback) {
  if (scenario_plan->configuration_ordinal_value_id != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, scenario_plan->configuration_ordinal_value_id));
  }
  if (scenario_plan->configuration_entropy_value_id != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
        callback, scenario_plan->configuration_entropy_value_id));
  }
  for (iree_host_size_t source_index = 0;
       source_index < scenario_plan->configuration_source_count;
       ++source_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_walk_value_source(
        &scenario_plan->configuration_sources[source_index], callback));
  }
  return iree_ok_status();
}

static iree_status_t loom_testbench_scenario_trial_plan_walk_values(
    const loom_testbench_scenario_plan_t* scenario_plan,
    const loom_testbench_trial_plan_t* trial_plan,
    loom_testbench_value_callback_t callback) {
  IREE_RETURN_IF_ERROR(loom_testbench_scenario_configuration_plan_walk_values(
      scenario_plan, callback));
  IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
      callback, trial_plan->ordinal_value_id));
  IREE_RETURN_IF_ERROR(loom_testbench_value_callback_invoke(
      callback, trial_plan->entropy_value_id));
  for (iree_host_size_t step_index = 0;
       step_index < trial_plan->recipe_step_count; ++step_index) {
    const loom_testbench_trial_recipe_step_t* step =
        &trial_plan->recipe_steps[step_index];
    if (step->kind == LOOM_TESTBENCH_TRIAL_RECIPE_STEP_VALUE_SOURCE) {
      IREE_RETURN_IF_ERROR(
          loom_testbench_walk_value_source(&step->value_source, callback));
    } else if (step->kind == LOOM_TESTBENCH_TRIAL_RECIPE_STEP_GENERATOR) {
      IREE_RETURN_IF_ERROR(
          loom_testbench_walk_invocation(&step->generator, callback));
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_testbench_walk_invocation(&trial_plan->action.target, callback));
  IREE_RETURN_IF_ERROR(
      loom_testbench_walk_invocation(&trial_plan->action.oracle, callback));
  return loom_testbench_walk_expectations(trial_plan->action.expectations,
                                          trial_plan->action.expectation_count,
                                          callback);
}

static iree_status_t loom_testbench_value_table_count_slot(
    void* user_data, loom_value_id_t value_id) {
  (void)value_id;
  iree_host_size_t* count = (iree_host_size_t*)user_data;
  return loom_testbench_value_table_add_slot_capacity(*count, 1, count);
}

typedef iree_status_t (*loom_testbench_value_walk_fn_t)(
    const void* plan, loom_testbench_value_callback_t callback);

static iree_host_size_t loom_testbench_value_table_lower_bound(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id,
    bool* out_found) {
  iree_host_size_t lo = 0;
  iree_host_size_t hi = table->slot_count;
  while (lo < hi) {
    iree_host_size_t mid = lo + (hi - lo) / 2;
    if (table->slots[mid].value_id < value_id) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  *out_found = lo < table->slot_count && table->slots[lo].value_id == value_id;
  return lo;
}

static const loom_testbench_value_slot_t*
loom_testbench_value_table_lookup_slot(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id) {
  bool found = false;
  iree_host_size_t slot_index =
      loom_testbench_value_table_lower_bound(table, value_id, &found);
  return found ? &table->slots[slot_index] : NULL;
}

static loom_testbench_value_slot_t* loom_testbench_value_table_lookup_slot_mut(
    loom_testbench_value_table_t* table, loom_value_id_t value_id) {
  bool found = false;
  iree_host_size_t slot_index =
      loom_testbench_value_table_lower_bound(table, value_id, &found);
  return found ? &table->slots[slot_index] : NULL;
}

static iree_status_t loom_testbench_value_table_include_value_callback(
    void* user_data, loom_value_id_t value_id) {
  loom_testbench_value_table_t* table =
      (loom_testbench_value_table_t*)user_data;
  if (value_id >= table->module->values.count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "value ID %u is outside the module value table",
                            (unsigned)value_id);
  }
  bool found = false;
  iree_host_size_t slot_index =
      loom_testbench_value_table_lower_bound(table, value_id, &found);
  if (found) {
    return iree_ok_status();
  }
  IREE_ASSERT(table->slot_count < table->slot_capacity,
              "testbench value slot capacity must cover the planned scope");
  memmove(&table->slots[slot_index + 1], &table->slots[slot_index],
          (table->slot_count - slot_index) * sizeof(*table->slots));
  table->slots[slot_index] = (loom_testbench_value_slot_t){
      .value_id = value_id,
      .flags = 0,
      .value = {0},
  };
  ++table->slot_count;
  return iree_ok_status();
}

static iree_status_t loom_testbench_value_table_initialize_scope(
    const loom_module_t* module, const void* plan,
    loom_testbench_value_walk_fn_t walk, iree_allocator_t host_allocator,
    loom_testbench_value_table_t* out_table) {
  memset(out_table, 0, sizeof(*out_table));
  out_table->module = module;
  out_table->host_allocator = host_allocator;

  iree_host_size_t max_slot_count = 0;
  IREE_RETURN_IF_ERROR(
      walk(plan, (loom_testbench_value_callback_t){
                     .fn = loom_testbench_value_table_count_slot,
                     .user_data = &max_slot_count,
                 }));
  if (max_slot_count == 0) {
    return iree_ok_status();
  }

  iree_status_t status = iree_allocator_malloc(
      host_allocator, max_slot_count * sizeof(*out_table->slots),
      (void**)&out_table->slots);
  if (iree_status_is_ok(status)) {
    out_table->slot_capacity = max_slot_count;
  }
  if (iree_status_is_ok(status)) {
    status =
        walk(plan, (loom_testbench_value_callback_t){
                       .fn = loom_testbench_value_table_include_value_callback,
                       .user_data = out_table,
                   });
  }
  if (!iree_status_is_ok(status)) {
    loom_testbench_value_table_deinitialize(out_table);
  }
  return status;
}

static iree_status_t loom_testbench_case_plan_walk_values_erased(
    const void* plan, loom_testbench_value_callback_t callback) {
  return loom_testbench_case_plan_walk_values(
      (const loom_testbench_case_plan_t*)plan, callback);
}

iree_status_t loom_testbench_value_table_initialize_case(
    const loom_module_t* module, const loom_testbench_case_plan_t* case_plan,
    iree_allocator_t host_allocator, loom_testbench_value_table_t* out_table) {
  return loom_testbench_value_table_initialize_scope(
      module, case_plan, loom_testbench_case_plan_walk_values_erased,
      host_allocator, out_table);
}

static iree_status_t
loom_testbench_scenario_configuration_plan_walk_values_erased(
    const void* plan, loom_testbench_value_callback_t callback) {
  return loom_testbench_scenario_configuration_plan_walk_values(
      (const loom_testbench_scenario_plan_t*)plan, callback);
}

iree_status_t loom_testbench_value_table_initialize_scenario_configuration(
    const loom_module_t* module,
    const loom_testbench_scenario_plan_t* scenario_plan,
    iree_allocator_t host_allocator, loom_testbench_value_table_t* out_table) {
  return loom_testbench_value_table_initialize_scope(
      module, scenario_plan,
      loom_testbench_scenario_configuration_plan_walk_values_erased,
      host_allocator, out_table);
}

typedef struct loom_testbench_scenario_trial_value_scope_t {
  // Scenario that owns |trial_plan|.
  const loom_testbench_scenario_plan_t* scenario_plan;
  // Trial whose reachable values define the table.
  const loom_testbench_trial_plan_t* trial_plan;
} loom_testbench_scenario_trial_value_scope_t;

static iree_status_t loom_testbench_scenario_trial_plan_walk_values_erased(
    const void* plan, loom_testbench_value_callback_t callback) {
  const loom_testbench_scenario_trial_value_scope_t* scope =
      (const loom_testbench_scenario_trial_value_scope_t*)plan;
  return loom_testbench_scenario_trial_plan_walk_values(
      scope->scenario_plan, scope->trial_plan, callback);
}

iree_status_t loom_testbench_value_table_initialize_scenario_trial(
    const loom_module_t* module,
    const loom_testbench_scenario_plan_t* scenario_plan,
    const loom_testbench_trial_plan_t* trial_plan,
    iree_allocator_t host_allocator, loom_testbench_value_table_t* out_table) {
  const loom_testbench_scenario_trial_value_scope_t scope = {
      .scenario_plan = scenario_plan,
      .trial_plan = trial_plan,
  };
  return loom_testbench_value_table_initialize_scope(
      module, &scope, loom_testbench_scenario_trial_plan_walk_values_erased,
      host_allocator, out_table);
}

void loom_testbench_value_table_deinitialize(
    loom_testbench_value_table_t* table) {
  if (!table) {
    return;
  }
  loom_testbench_value_table_reset(table);
  iree_allocator_free(table->host_allocator, table->slots);
  memset(table, 0, sizeof(*table));
}

void loom_testbench_value_table_reset(loom_testbench_value_table_t* table) {
  if (!table->slots) {
    return;
  }
  for (iree_host_size_t slot_index = 0; slot_index < table->slot_count;
       ++slot_index) {
    loom_testbench_value_slot_t* slot = &table->slots[slot_index];
    if (iree_any_bit_set(slot->flags,
                         LOOM_TESTBENCH_VALUE_SLOT_FLAG_ASSIGNED)) {
      loom_testbench_value_deinitialize(&slot->value);
      slot->flags &= ~LOOM_TESTBENCH_VALUE_SLOT_FLAG_ASSIGNED;
    }
  }
}

bool loom_testbench_value_table_contains(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id) {
  const loom_testbench_value_slot_t* slot =
      loom_testbench_value_table_lookup_slot(table, value_id);
  return slot &&
         iree_any_bit_set(slot->flags, LOOM_TESTBENCH_VALUE_SLOT_FLAG_ASSIGNED);
}

void loom_testbench_value_deinitialize(loom_testbench_value_t* value) {
  if (value == NULL) {
    return;
  }
  if (value->kind == LOOM_TESTBENCH_VALUE_KIND_BUFFER) {
    iree_tooling_buffer_binding_deinitialize(&value->buffer);
  }
  memset(value, 0, sizeof(*value));
}

bool loom_testbench_value_is_scalar(const loom_testbench_value_t* value) {
  return value != NULL && value->kind == LOOM_TESTBENCH_VALUE_KIND_SCALAR;
}

bool loom_testbench_value_is_buffer(const loom_testbench_value_t* value) {
  return value != NULL && value->kind == LOOM_TESTBENCH_VALUE_KIND_BUFFER;
}

bool loom_testbench_value_is_entropy(const loom_testbench_value_t* value) {
  return value != NULL && value->kind == LOOM_TESTBENCH_VALUE_KIND_ENTROPY;
}

iree_hal_buffer_view_t* loom_testbench_value_buffer_view(
    const loom_testbench_value_t* value) {
  if (!loom_testbench_value_is_buffer(value)) {
    return NULL;
  }
  return value->buffer.buffer_view;
}

void loom_testbench_value_set_buffer_reference(
    loom_value_id_t allocation_value_id, iree_device_size_t byte_offset,
    iree_device_size_t byte_length, loom_testbench_value_t* value) {
  IREE_ASSERT(loom_testbench_value_is_buffer(value));
  value->buffer_reference = (loom_testbench_buffer_reference_t){
      .is_traceable = true,
      .allocation_value_id = allocation_value_id,
      .byte_offset = byte_offset,
      .byte_length = byte_length,
  };
}

void loom_testbench_value_retain(const loom_testbench_value_t* source,
                                 loom_testbench_value_t* out_value) {
  *out_value = (loom_testbench_value_t){0};
  if (source == NULL) {
    return;
  }
  *out_value = *source;
  if (source->kind == LOOM_TESTBENCH_VALUE_KIND_BUFFER) {
    iree_hal_buffer_retain(out_value->buffer.buffer);
    iree_hal_buffer_view_retain(out_value->buffer.buffer_view);
  }
}

iree_status_t loom_testbench_value_as_i64(const loom_testbench_value_t* value,
                                          int64_t* out_value) {
  if (!loom_testbench_value_is_scalar(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "value is not a scalar");
  }
  switch (value->scalar.kind) {
    case IREE_TOOLING_VALUE_KIND_I32:
      *out_value = value->scalar.storage.i32;
      return iree_ok_status();
    case IREE_TOOLING_VALUE_KIND_U32:
    case IREE_TOOLING_VALUE_KIND_RAW_U32:
      *out_value = value->scalar.storage.u32;
      return iree_ok_status();
    case IREE_TOOLING_VALUE_KIND_I64:
      *out_value = value->scalar.storage.i64;
      return iree_ok_status();
    case IREE_TOOLING_VALUE_KIND_U64:
      if (value->scalar.storage.u64 > (uint64_t)INT64_MAX) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "unsigned scalar does not fit int64");
      }
      *out_value = (int64_t)value->scalar.storage.u64;
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "value is not an integer scalar");
  }
}

iree_status_t loom_testbench_value_set_buffer_view_move(
    iree_hal_buffer_view_t* buffer_view, loom_testbench_value_t* out_value) {
  *out_value = (loom_testbench_value_t){0};
  if (!buffer_view) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "buffer view is required");
  }
  iree_hal_buffer_t* buffer = iree_hal_buffer_view_buffer(buffer_view);
  *out_value = (loom_testbench_value_t){
      .kind = LOOM_TESTBENCH_VALUE_KIND_BUFFER,
      .buffer =
          {
              .kind = IREE_TOOLING_BUFFER_BINDING_KIND_BUFFER_VIEW,
              .buffer = buffer,
              .buffer_view = buffer_view,
              .byte_offset = 0,
              .byte_length = iree_hal_buffer_view_byte_length(buffer_view),
          },
  };
  iree_hal_buffer_retain(buffer);
  return iree_ok_status();
}

iree_status_t loom_testbench_value_table_assign_move(
    loom_testbench_value_table_t* table, loom_value_id_t value_id,
    loom_testbench_value_t* value) {
  loom_testbench_value_slot_t* slot =
      loom_testbench_value_table_lookup_slot_mut(table, value_id);
  if (!slot) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "value ID %u is outside the value table",
                            (unsigned)value_id);
  }
  if (iree_any_bit_set(slot->flags, LOOM_TESTBENCH_VALUE_SLOT_FLAG_ASSIGNED)) {
    loom_testbench_value_deinitialize(&slot->value);
  }
  slot->value = *value;
  slot->flags |= LOOM_TESTBENCH_VALUE_SLOT_FLAG_ASSIGNED;
  *value = (loom_testbench_value_t){0};
  return iree_ok_status();
}

static iree_status_t loom_testbench_value_table_set_value(
    loom_testbench_value_table_t* table, loom_value_id_t value_id,
    iree_tooling_value_t scalar) {
  loom_testbench_value_t value = {
      .kind = LOOM_TESTBENCH_VALUE_KIND_SCALAR,
      .scalar = scalar,
  };
  return loom_testbench_value_table_assign_move(table, value_id, &value);
}

iree_status_t loom_testbench_value_table_lookup_borrow(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id,
    const loom_testbench_value_t** out_value) {
  *out_value = NULL;
  const loom_testbench_value_slot_t* slot =
      loom_testbench_value_table_lookup_slot(table, value_id);
  if (!slot ||
      !iree_any_bit_set(slot->flags, LOOM_TESTBENCH_VALUE_SLOT_FLAG_ASSIGNED)) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "value ID %u has not been materialized",
                            (unsigned)value_id);
  }
  *out_value = &slot->value;
  return iree_ok_status();
}

iree_status_t loom_testbench_value_table_lookup_retain(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id,
    loom_testbench_value_t* out_value) {
  *out_value = (loom_testbench_value_t){0};
  const loom_testbench_value_t* borrowed_value = NULL;
  IREE_RETURN_IF_ERROR(loom_testbench_value_table_lookup_borrow(
      table, value_id, &borrowed_value));
  loom_testbench_value_retain(borrowed_value, out_value);
  return iree_ok_status();
}

static int loom_testbench_compare_buffer_references(const void* lhs_ptr,
                                                    const void* rhs_ptr) {
  const loom_testbench_buffer_reference_t* lhs =
      (const loom_testbench_buffer_reference_t*)lhs_ptr;
  const loom_testbench_buffer_reference_t* rhs =
      (const loom_testbench_buffer_reference_t*)rhs_ptr;
  if (lhs->allocation_value_id != rhs->allocation_value_id) {
    return (lhs->allocation_value_id > rhs->allocation_value_id) -
           (lhs->allocation_value_id < rhs->allocation_value_id);
  }
  if (lhs->byte_offset != rhs->byte_offset) {
    return (lhs->byte_offset > rhs->byte_offset) -
           (lhs->byte_offset < rhs->byte_offset);
  }
  return (lhs->byte_length > rhs->byte_length) -
         (lhs->byte_length < rhs->byte_length);
}

bool loom_testbench_buffer_footprint_equal(
    const loom_testbench_buffer_footprint_t* lhs,
    const loom_testbench_buffer_footprint_t* rhs) {
  return lhs->storage_allocation_count == rhs->storage_allocation_count &&
         lhs->storage_byte_length == rhs->storage_byte_length &&
         lhs->binding_range_count == rhs->binding_range_count &&
         lhs->binding_range_byte_length == rhs->binding_range_byte_length;
}

iree_status_t loom_testbench_value_table_resolve_buffer_footprint(
    const loom_testbench_value_table_t* table, iree_host_size_t value_id_count,
    const loom_value_id_t* value_ids,
    loom_testbench_buffer_footprint_t* out_footprint) {
  *out_footprint = (loom_testbench_buffer_footprint_t){0};

  loom_testbench_buffer_reference_t
      inline_buffer_references[LOOM_TESTBENCH_INLINE_BUFFER_REFERENCE_COUNT];
  loom_testbench_buffer_reference_t* buffer_references =
      inline_buffer_references;
  bool buffer_references_owned = false;
  if (value_id_count > IREE_ARRAYSIZE(inline_buffer_references)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array_uninitialized(
        table->host_allocator, value_id_count, sizeof(*buffer_references),
        (void**)&buffer_references));
    buffer_references_owned = true;
  }

  iree_status_t status = iree_ok_status();
  iree_host_size_t buffer_reference_count = 0;
  for (iree_host_size_t value_index = 0; value_index < value_id_count;
       ++value_index) {
    const loom_testbench_value_t* value = NULL;
    status = loom_testbench_value_table_lookup_borrow(
        table, value_ids[value_index], &value);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (!loom_testbench_value_is_buffer(value)) {
      continue;
    }
    if (!value->buffer_reference.is_traceable) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "materialized buffer value ID %u has no logical allocation identity",
          (unsigned)value_ids[value_index]);
      break;
    }
    buffer_references[buffer_reference_count++] = value->buffer_reference;
  }

  if (iree_status_is_ok(status) && buffer_reference_count > 1) {
    qsort(buffer_references, buffer_reference_count, sizeof(*buffer_references),
          loom_testbench_compare_buffer_references);
  }
  loom_value_id_t current_allocation_value_id = LOOM_VALUE_ID_INVALID;
  iree_device_size_t current_range_end = 0;
  bool has_current_range = false;
  for (iree_host_size_t reference_index = 0;
       iree_status_is_ok(status) && reference_index < buffer_reference_count;
       ++reference_index) {
    const loom_testbench_buffer_reference_t* reference =
        &buffer_references[reference_index];
    if (reference->allocation_value_id != current_allocation_value_id) {
      current_allocation_value_id = reference->allocation_value_id;
      current_range_end = 0;
      has_current_range = false;

      const loom_testbench_value_t* allocation = NULL;
      status = loom_testbench_value_table_lookup_borrow(
          table, current_allocation_value_id, &allocation);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (!loom_testbench_value_is_buffer(allocation) ||
          !allocation->buffer_reference.is_traceable ||
          allocation->buffer_reference.allocation_value_id !=
              current_allocation_value_id) {
        status = iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "authored allocation value ID %u is not a traceable root buffer",
            (unsigned)current_allocation_value_id);
        break;
      }
      if (UINT64_MAX - out_footprint->storage_byte_length <
          allocation->buffer_reference.byte_length) {
        status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "materialized storage footprint overflowed "
                                  "uint64");
        break;
      }
      out_footprint->storage_byte_length +=
          allocation->buffer_reference.byte_length;
      ++out_footprint->storage_allocation_count;
    }

    if (reference->byte_length == 0) {
      continue;
    }
    const iree_device_size_t range_end =
        reference->byte_offset + reference->byte_length;
    uint64_t additional_byte_length = 0;
    if (!has_current_range || reference->byte_offset > current_range_end) {
      ++out_footprint->binding_range_count;
      additional_byte_length = reference->byte_length;
      has_current_range = true;
    } else if (range_end > current_range_end) {
      additional_byte_length = range_end - current_range_end;
    }
    if (UINT64_MAX - out_footprint->binding_range_byte_length <
        additional_byte_length) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "reachable binding footprint overflowed "
                                "uint64");
      break;
    }
    out_footprint->binding_range_byte_length += additional_byte_length;
    if (range_end > current_range_end) {
      current_range_end = range_end;
    }
  }
  if (buffer_references_owned) {
    iree_allocator_free(table->host_allocator, buffer_references);
  }
  if (!iree_status_is_ok(status)) {
    *out_footprint = (loom_testbench_buffer_footprint_t){0};
  }
  return status;
}

static bool loom_testbench_attr_as_i64(loom_attribute_t attr,
                                       int64_t* out_value) {
  if (attr.kind != LOOM_ATTR_I64) {
    return false;
  }
  *out_value = loom_attr_as_i64(attr);
  return true;
}

static bool loom_testbench_attr_as_f64(loom_attribute_t attr,
                                       double* out_value) {
  if (attr.kind == LOOM_ATTR_F64) {
    *out_value = loom_attr_as_f64(attr);
    return true;
  }
  if (attr.kind == LOOM_ATTR_I64) {
    *out_value = (double)loom_attr_as_i64(attr);
    return true;
  }
  return false;
}

static iree_status_t loom_testbench_attr_to_scalar_value(
    loom_attribute_t attr, loom_scalar_type_t scalar_type,
    iree_tooling_value_t* out_value) {
  loom_attr_kind_t expected_kind = LOOM_ATTR_ABSENT;
  if (!loom_attr_matches_scalar_type(attr, scalar_type, &expected_kind)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "literal attribute kind %u does not match scalar type %s",
        (unsigned)attr.kind, loom_scalar_type_name(scalar_type));
  }

  int64_t integer_value = 0;
  double floating_value = 0.0;
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_I1:
      if (attr.kind == LOOM_ATTR_BOOL) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_I32,
            .storage.i32 = attr.raw ? 1 : 0,
        };
        return iree_ok_status();
      }
      if (loom_testbench_attr_as_i64(attr, &integer_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_I32,
            .storage.i32 = integer_value != 0 ? 1 : 0,
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_I8:
      if (loom_testbench_attr_as_i64(attr, &integer_value) &&
          integer_value >= INT8_MIN && integer_value <= INT8_MAX) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_I32,
            .storage.i32 = (int32_t)integer_value,
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_I16:
      if (loom_testbench_attr_as_i64(attr, &integer_value) &&
          integer_value >= INT16_MIN && integer_value <= INT16_MAX) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_I32,
            .storage.i32 = (int32_t)integer_value,
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_I32:
      if (loom_testbench_attr_as_i64(attr, &integer_value) &&
          integer_value >= INT32_MIN && integer_value <= INT32_MAX) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_I32,
            .storage.i32 = (int32_t)integer_value,
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_OFFSET:
    case LOOM_SCALAR_TYPE_I64:
      if (loom_testbench_attr_as_i64(attr, &integer_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_I64,
            .storage.i64 = integer_value,
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_F8E4M3:
      if (loom_testbench_attr_as_f64(attr, &floating_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_RAW_U32,
            .storage.u32 = iree_math_f64_to_f8e4m3fn(floating_value),
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_F8E5M2:
      if (loom_testbench_attr_as_f64(attr, &floating_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_RAW_U32,
            .storage.u32 = iree_math_f64_to_f8e5m2(floating_value),
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_F16:
      if (loom_testbench_attr_as_f64(attr, &floating_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_RAW_U32,
            .storage.u32 = iree_math_f64_to_f16(floating_value),
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_BF16:
      if (loom_testbench_attr_as_f64(attr, &floating_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_RAW_U32,
            .storage.u32 = iree_math_f64_to_bf16(floating_value),
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_F32:
      if (loom_testbench_attr_as_f64(attr, &floating_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_F32,
            .storage.f32 = (float)floating_value,
        };
        return iree_ok_status();
      }
      break;
    case LOOM_SCALAR_TYPE_F64:
      if (loom_testbench_attr_as_f64(attr, &floating_value)) {
        *out_value = (iree_tooling_value_t){
            .kind = IREE_TOOLING_VALUE_KIND_F64,
            .storage.f64 = floating_value,
        };
        return iree_ok_status();
      }
      break;
    default:
      break;
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported scalar materialization type %s",
                          loom_scalar_type_name(scalar_type));
}

static iree_status_t loom_testbench_value_as_nonnegative_dim(
    const loom_testbench_value_t* value, iree_hal_dim_t* out_dim) {
  int64_t signed_value = 0;
  IREE_RETURN_IF_ERROR(loom_testbench_value_as_i64(value, &signed_value));
  if (signed_value < 0) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "dynamic dimension is negative");
  }
  *out_dim = (iree_hal_dim_t)signed_value;
  return iree_ok_status();
}

static iree_status_t loom_testbench_resolve_shape(
    const loom_testbench_value_table_t* table, loom_type_t type,
    iree_hal_dim_t* out_shape, iree_host_size_t* out_shape_rank) {
  if (!loom_type_is_shaped(type)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected shaped value type");
  }
  if (loom_type_has_encoding(type)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "testbench buffer views require dense row-major storage without an "
        "encoding");
  }
  iree_host_size_t rank = loom_type_rank(type);
  if (rank > LOOM_TESTBENCH_MAX_SHAPE_RANK) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shape rank %zu exceeds testbench limit %u", rank,
                            LOOM_TESTBENCH_MAX_SHAPE_RANK);
  }
  for (iree_host_size_t dim_index = 0; dim_index < rank; ++dim_index) {
    if (loom_type_dim_is_dynamic_at(type, dim_index)) {
      loom_value_id_t dim_value_id = loom_type_dim_value_id_at(type, dim_index);
      const loom_testbench_value_t* dim_value = NULL;
      IREE_RETURN_IF_ERROR(loom_testbench_value_table_lookup_borrow(
          table, dim_value_id, &dim_value));
      IREE_RETURN_IF_ERROR(loom_testbench_value_as_nonnegative_dim(
          dim_value, &out_shape[dim_index]));
    } else {
      int64_t static_size = loom_type_dim_static_size_at(type, dim_index);
      if (static_size < 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "static dimension is negative");
      }
      out_shape[dim_index] = (iree_hal_dim_t)static_size;
    }
  }
  *out_shape_rank = rank;
  return iree_ok_status();
}

static iree_status_t loom_testbench_scalar_type_to_hal_element_type(
    loom_scalar_type_t scalar_type, iree_hal_element_type_t* out_element_type) {
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_INDEX:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_SINT_64;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_OFFSET:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_UINT_64;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I1:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_BOOL_8;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I8:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_SINT_8;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I16:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_SINT_16;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I32:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_SINT_32;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I64:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_SINT_64;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F8E4M3:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FN;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F8E5M2:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F16:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_FLOAT_16;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_BF16:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_BFLOAT_16;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F32:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_FLOAT_32;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F64:
      *out_element_type = IREE_HAL_ELEMENT_TYPE_FLOAT_64;
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported scalar type %u",
                              (unsigned)scalar_type);
  }
}

static iree_status_t loom_testbench_get_i64_value(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id,
    int64_t* out_value) {
  const loom_testbench_value_t* value = NULL;
  IREE_RETURN_IF_ERROR(
      loom_testbench_value_table_lookup_borrow(table, value_id, &value));
  return loom_testbench_value_as_i64(value, out_value);
}

static iree_status_t loom_testbench_get_entropy_value(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id,
    loom_testbench_entropy_t* out_entropy) {
  const loom_testbench_value_t* value = NULL;
  IREE_RETURN_IF_ERROR(
      loom_testbench_value_table_lookup_borrow(table, value_id, &value));
  if (!loom_testbench_value_is_entropy(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "value is not an entropy identity");
  }
  *out_entropy = value->entropy;
  return iree_ok_status();
}

static uint64_t loom_testbench_random_bounded_u64(
    iree_prng_xoroshiro128_state_t* state, uint64_t bound) {
  // A wrapped interval width represents the full 64-bit domain.
  if (bound == 0) {
    return iree_prng_xoroshiro128starstar_next_uint64(state);
  }
  const uint64_t threshold = (UINT64_C(0) - bound) % bound;
  uint64_t value = 0;
  do {
    value = iree_prng_xoroshiro128starstar_next_uint64(state);
  } while (value < threshold);
  return value % bound;
}

static int64_t loom_testbench_random_integer(
    iree_prng_xoroshiro128_state_t* state, int64_t lower, uint64_t width) {
  const uint64_t bits =
      (uint64_t)lower + loom_testbench_random_bounded_u64(state, width);
  int64_t value = 0;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

static double loom_testbench_random_unit_f64(
    iree_prng_xoroshiro128_state_t* state) {
  uint64_t bits = iree_prng_xoroshiro128starstar_next_uint64(state) >> 11;
  return (double)bits * (1.0 / 9007199254740992.0);
}

static iree_host_size_t loom_testbench_iota_index(
    const loom_testbench_generator_state_t* state, iree_host_size_t index) {
  return state->iota_period == 0 ? index : index % state->iota_period;
}

static bool loom_testbench_iota_i64_value(int64_t offset, int64_t step,
                                          iree_host_size_t index,
                                          int64_t* out_value) {
  // The displacement may exceed INT64_MAX while the final value still fits.
  // Bound it against the available distance before doing unsigned arithmetic.
  uint64_t bits = (uint64_t)offset;
  if (step > 0) {
    const uint64_t distance = (uint64_t)INT64_MAX - (uint64_t)offset;
    if (index > distance / (uint64_t)step) {
      return false;
    }
    bits += (uint64_t)index * (uint64_t)step;
  } else if (step < 0) {
    const uint64_t magnitude = UINT64_C(0) - (uint64_t)step;
    const uint64_t distance = (uint64_t)offset - (uint64_t)INT64_MIN;
    if (index > distance / magnitude) {
      return false;
    }
    bits -= (uint64_t)index * magnitude;
  }
  memcpy(out_value, &bits, sizeof(bits));
  return true;
}

#define LOOM_TESTBENCH_FILL_INT_TYPED(contents, c_type, min_value, max_value, \
                                      expression)                             \
  do {                                                                        \
    c_type* values = (c_type*)(contents).data;                                \
    iree_host_size_t count = (contents).data_length / sizeof(*values);        \
    for (iree_host_size_t index = 0; index < count; ++index) {                \
      int64_t generated_value = (expression);                                 \
      if (generated_value < (min_value) || generated_value > (max_value)) {   \
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,                     \
                                "generated integer value is out of range");   \
      }                                                                       \
      values[index] = (c_type)generated_value;                                \
    }                                                                         \
    return iree_ok_status();                                                  \
  } while (0)

// Values are monotonic within each period. The offset is already in range,
// so checking the largest generated index proves the entire sequence fits.
#define LOOM_TESTBENCH_FILL_IOTA_TYPED(contents, c_type, min_value, max_value) \
  do {                                                                         \
    c_type* values = (c_type*)(contents).data;                                 \
    iree_host_size_t count = (contents).data_length / sizeof(*values);         \
    if (count != 0) {                                                          \
      iree_host_size_t last_index = count - 1;                                 \
      if (state->iota_period != 0 && last_index >= state->iota_period) {       \
        last_index = state->iota_period - 1;                                   \
      }                                                                        \
      int64_t last_value = 0;                                                  \
      if (!loom_testbench_iota_i64_value(first_value, second_value,            \
                                         last_index, &last_value) ||           \
          last_value < (min_value) || last_value > (max_value)) {              \
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,                      \
                                "generated iota value is out of range");       \
      }                                                                        \
    }                                                                          \
    for (iree_host_size_t index = 0; index < count; ++index) {                 \
      uint64_t bits = (uint64_t)first_value +                                  \
                      (uint64_t)loom_testbench_iota_index(state, index) *      \
                          (uint64_t)second_value;                              \
      int64_t generated_value = 0;                                             \
      memcpy(&generated_value, &bits, sizeof(bits));                           \
      values[index] = (c_type)generated_value;                                 \
    }                                                                          \
    return iree_ok_status();                                                   \
  } while (0)

#define LOOM_TESTBENCH_FILL_FLOAT_TYPED(contents, c_type, expression)  \
  do {                                                                 \
    c_type* values = (c_type*)(contents).data;                         \
    iree_host_size_t count = (contents).data_length / sizeof(*values); \
    for (iree_host_size_t index = 0; index < count; ++index) {         \
      values[index] = (c_type)(expression);                            \
    }                                                                  \
    return iree_ok_status();                                           \
  } while (0)

#define LOOM_TESTBENCH_FILL_FLOAT16_TYPED(contents, convert, expression) \
  do {                                                                   \
    uint16_t* values = (uint16_t*)(contents).data;                       \
    iree_host_size_t count = (contents).data_length / sizeof(*values);   \
    for (iree_host_size_t index = 0; index < count; ++index) {           \
      values[index] = convert((double)(expression));                     \
    }                                                                    \
    return iree_ok_status();                                             \
  } while (0)

#define LOOM_TESTBENCH_FILL_FLOAT8_TYPED(contents, convert, expression) \
  do {                                                                  \
    uint8_t* values = (uint8_t*)(contents).data;                        \
    iree_host_size_t count = (contents).data_length / sizeof(*values);  \
    for (iree_host_size_t index = 0; index < count; ++index) {          \
      values[index] = convert((double)(expression));                    \
    }                                                                   \
    return iree_ok_status();                                            \
  } while (0)

static iree_status_t loom_testbench_generate_integer_buffer(
    iree_byte_span_t contents, loom_testbench_generator_state_t* state,
    int64_t min_value, int64_t max_value) {
  int64_t first_value = 0;
  int64_t second_value = 0;
  if (!loom_testbench_attr_as_i64(state->first_attr, &first_value) ||
      !loom_testbench_attr_as_i64(state->second_attr, &second_value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "integer generator requires i64 attributes");
  }
  if (first_value < min_value || first_value > max_value ||
      second_value < min_value || second_value > max_value) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "integer generator value is out of range");
  }

  switch (state->kind) {
    case LOOM_TESTBENCH_GENERATOR_IOTA:
      switch (state->scalar_type) {
        case LOOM_SCALAR_TYPE_I8:
          LOOM_TESTBENCH_FILL_IOTA_TYPED(contents, int8_t, INT8_MIN, INT8_MAX);
        case LOOM_SCALAR_TYPE_I16:
          LOOM_TESTBENCH_FILL_IOTA_TYPED(contents, int16_t, INT16_MIN,
                                         INT16_MAX);
        case LOOM_SCALAR_TYPE_I32:
          LOOM_TESTBENCH_FILL_IOTA_TYPED(contents, int32_t, INT32_MIN,
                                         INT32_MAX);
        case LOOM_SCALAR_TYPE_INDEX:
        case LOOM_SCALAR_TYPE_OFFSET:
        case LOOM_SCALAR_TYPE_I64:
          LOOM_TESTBENCH_FILL_IOTA_TYPED(contents, int64_t, min_value,
                                         max_value);
        default:
          break;
      }
      break;
    case LOOM_TESTBENCH_GENERATOR_FILL:
      switch (state->scalar_type) {
        case LOOM_SCALAR_TYPE_I8:
          LOOM_TESTBENCH_FILL_INT_TYPED(contents, int8_t, INT8_MIN, INT8_MAX,
                                        first_value);
        case LOOM_SCALAR_TYPE_I16:
          LOOM_TESTBENCH_FILL_INT_TYPED(contents, int16_t, INT16_MIN, INT16_MAX,
                                        first_value);
        case LOOM_SCALAR_TYPE_I32:
          LOOM_TESTBENCH_FILL_INT_TYPED(contents, int32_t, INT32_MIN, INT32_MAX,
                                        first_value);
        case LOOM_SCALAR_TYPE_INDEX:
        case LOOM_SCALAR_TYPE_OFFSET:
        case LOOM_SCALAR_TYPE_I64:
          LOOM_TESTBENCH_FILL_INT_TYPED(contents, int64_t, min_value, max_value,
                                        first_value);
        default:
          break;
      }
      break;
    case LOOM_TESTBENCH_GENERATOR_RANDOM_UNIFORM: {
      if (second_value < first_value) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "random integer upper bound is below lower");
      }
      const uint64_t width = (uint64_t)second_value - (uint64_t)first_value + 1;
      switch (state->scalar_type) {
        case LOOM_SCALAR_TYPE_I8:
          LOOM_TESTBENCH_FILL_INT_TYPED(
              contents, int8_t, INT8_MIN, INT8_MAX,
              loom_testbench_random_integer(&state->prng_state, first_value,
                                            width));
        case LOOM_SCALAR_TYPE_I16:
          LOOM_TESTBENCH_FILL_INT_TYPED(
              contents, int16_t, INT16_MIN, INT16_MAX,
              loom_testbench_random_integer(&state->prng_state, first_value,
                                            width));
        case LOOM_SCALAR_TYPE_I32:
          LOOM_TESTBENCH_FILL_INT_TYPED(
              contents, int32_t, INT32_MIN, INT32_MAX,
              loom_testbench_random_integer(&state->prng_state, first_value,
                                            width));
        case LOOM_SCALAR_TYPE_INDEX:
        case LOOM_SCALAR_TYPE_OFFSET:
        case LOOM_SCALAR_TYPE_I64:
          LOOM_TESTBENCH_FILL_INT_TYPED(
              contents, int64_t, min_value, max_value,
              loom_testbench_random_integer(&state->prng_state, first_value,
                                            width));
        default:
          break;
      }
      break;
    }
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported integer generator type %s",
                          loom_scalar_type_name(state->scalar_type));
}

static iree_status_t loom_testbench_generate_float_buffer(
    iree_byte_span_t contents, loom_testbench_generator_state_t* state) {
  double first_value = 0.0;
  double second_value = 0.0;
  if (!loom_testbench_attr_as_f64(state->first_attr, &first_value) ||
      !loom_testbench_attr_as_f64(state->second_attr, &second_value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "floating-point generator requires numeric attrs");
  }
  switch (state->kind) {
    case LOOM_TESTBENCH_GENERATOR_IOTA:
      switch (state->scalar_type) {
        case LOOM_SCALAR_TYPE_F8E4M3:
          LOOM_TESTBENCH_FILL_FLOAT8_TYPED(
              contents, iree_math_f64_to_f8e4m3fn,
              first_value + (double)loom_testbench_iota_index(state, index) *
                                second_value);
        case LOOM_SCALAR_TYPE_F8E5M2:
          LOOM_TESTBENCH_FILL_FLOAT8_TYPED(
              contents, iree_math_f64_to_f8e5m2,
              first_value + (double)loom_testbench_iota_index(state, index) *
                                second_value);
        case LOOM_SCALAR_TYPE_F16:
          LOOM_TESTBENCH_FILL_FLOAT16_TYPED(
              contents, iree_math_f64_to_f16,
              first_value + (double)loom_testbench_iota_index(state, index) *
                                second_value);
        case LOOM_SCALAR_TYPE_BF16:
          LOOM_TESTBENCH_FILL_FLOAT16_TYPED(
              contents, iree_math_f64_to_bf16,
              first_value + (double)loom_testbench_iota_index(state, index) *
                                second_value);
        case LOOM_SCALAR_TYPE_F32:
          LOOM_TESTBENCH_FILL_FLOAT_TYPED(
              contents, float,
              first_value + (double)loom_testbench_iota_index(state, index) *
                                second_value);
        case LOOM_SCALAR_TYPE_F64:
          LOOM_TESTBENCH_FILL_FLOAT_TYPED(
              contents, double,
              first_value + (double)loom_testbench_iota_index(state, index) *
                                second_value);
        default:
          break;
      }
      break;
    case LOOM_TESTBENCH_GENERATOR_FILL:
      switch (state->scalar_type) {
        case LOOM_SCALAR_TYPE_F8E4M3:
          LOOM_TESTBENCH_FILL_FLOAT8_TYPED(contents, iree_math_f64_to_f8e4m3fn,
                                           first_value);
        case LOOM_SCALAR_TYPE_F8E5M2:
          LOOM_TESTBENCH_FILL_FLOAT8_TYPED(contents, iree_math_f64_to_f8e5m2,
                                           first_value);
        case LOOM_SCALAR_TYPE_F16:
          LOOM_TESTBENCH_FILL_FLOAT16_TYPED(contents, iree_math_f64_to_f16,
                                            first_value);
        case LOOM_SCALAR_TYPE_BF16:
          LOOM_TESTBENCH_FILL_FLOAT16_TYPED(contents, iree_math_f64_to_bf16,
                                            first_value);
        case LOOM_SCALAR_TYPE_F32:
          LOOM_TESTBENCH_FILL_FLOAT_TYPED(contents, float, first_value);
        case LOOM_SCALAR_TYPE_F64:
          LOOM_TESTBENCH_FILL_FLOAT_TYPED(contents, double, first_value);
        default:
          break;
      }
      break;
    case LOOM_TESTBENCH_GENERATOR_RANDOM_UNIFORM:
      if (second_value < first_value) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "random floating-point upper bound is below "
                                "lower");
      }
      switch (state->scalar_type) {
        case LOOM_SCALAR_TYPE_F8E4M3:
          LOOM_TESTBENCH_FILL_FLOAT8_TYPED(
              contents, iree_math_f64_to_f8e4m3fn,
              first_value + loom_testbench_random_unit_f64(&state->prng_state) *
                                (second_value - first_value));
        case LOOM_SCALAR_TYPE_F8E5M2:
          LOOM_TESTBENCH_FILL_FLOAT8_TYPED(
              contents, iree_math_f64_to_f8e5m2,
              first_value + loom_testbench_random_unit_f64(&state->prng_state) *
                                (second_value - first_value));
        case LOOM_SCALAR_TYPE_F16:
          LOOM_TESTBENCH_FILL_FLOAT16_TYPED(
              contents, iree_math_f64_to_f16,
              first_value + loom_testbench_random_unit_f64(&state->prng_state) *
                                (second_value - first_value));
        case LOOM_SCALAR_TYPE_BF16:
          LOOM_TESTBENCH_FILL_FLOAT16_TYPED(
              contents, iree_math_f64_to_bf16,
              first_value + loom_testbench_random_unit_f64(&state->prng_state) *
                                (second_value - first_value));
        case LOOM_SCALAR_TYPE_F32:
          LOOM_TESTBENCH_FILL_FLOAT_TYPED(
              contents, float,
              first_value + loom_testbench_random_unit_f64(&state->prng_state) *
                                (second_value - first_value));
        case LOOM_SCALAR_TYPE_F64:
          LOOM_TESTBENCH_FILL_FLOAT_TYPED(
              contents, double,
              first_value + loom_testbench_random_unit_f64(&state->prng_state) *
                                (second_value - first_value));
        default:
          break;
      }
      break;
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported floating-point generator type %s",
                          loom_scalar_type_name(state->scalar_type));
}

static iree_status_t loom_testbench_generate_buffer(void* user_data,
                                                    iree_byte_span_t contents) {
  loom_testbench_generator_state_t* state =
      (loom_testbench_generator_state_t*)user_data;
  switch (state->scalar_type) {
    case LOOM_SCALAR_TYPE_I8:
      return loom_testbench_generate_integer_buffer(contents, state, INT8_MIN,
                                                    INT8_MAX);
    case LOOM_SCALAR_TYPE_I16:
      return loom_testbench_generate_integer_buffer(contents, state, INT16_MIN,
                                                    INT16_MAX);
    case LOOM_SCALAR_TYPE_I32:
      return loom_testbench_generate_integer_buffer(contents, state, INT32_MIN,
                                                    INT32_MAX);
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_I64:
      return loom_testbench_generate_integer_buffer(contents, state, INT64_MIN,
                                                    INT64_MAX);
    case LOOM_SCALAR_TYPE_OFFSET:
      return loom_testbench_generate_integer_buffer(contents, state, 0,
                                                    INT64_MAX);
    case LOOM_SCALAR_TYPE_F8E4M3:
    case LOOM_SCALAR_TYPE_F8E5M2:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    case LOOM_SCALAR_TYPE_F64:
      return loom_testbench_generate_float_buffer(contents, state);
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported generated scalar type %s",
                              loom_scalar_type_name(state->scalar_type));
  }
}

#undef LOOM_TESTBENCH_FILL_FLOAT_TYPED
#undef LOOM_TESTBENCH_FILL_FLOAT16_TYPED
#undef LOOM_TESTBENCH_FILL_FLOAT8_TYPED
#undef LOOM_TESTBENCH_FILL_INT_TYPED
#undef LOOM_TESTBENCH_FILL_IOTA_TYPED

static bool loom_testbench_should_stage_target_pool(
    const loom_testbench_value_materializer_options_t* options) {
  const iree_hal_pool_host_access_t host_access =
      iree_hal_pool_query_host_access(options->target_pool);
  return !iree_all_bits_set(host_access.access, IREE_HAL_MEMORY_ACCESS_WRITE) ||
         !iree_all_bits_set(host_access.modes, IREE_HAL_MAPPING_MODE_SCOPED);
}

iree_status_t loom_testbench_copy_buffer_view_to_target(
    const loom_testbench_value_materializer_options_t* options,
    iree_hal_buffer_view_t* source_buffer_view,
    iree_hal_buffer_view_t** out_target_buffer_view) {
  iree_hal_buffer_view_t* target_buffer_view = NULL;
  iree_status_t status = iree_hal_buffer_view_create_uninitialized_like(
      options->target_pool, options->min_alignment, source_buffer_view,
      &target_buffer_view);

  if (iree_status_is_ok(status) &&
      iree_hal_buffer_view_byte_length(source_buffer_view) == 0) {
    *out_target_buffer_view = target_buffer_view;
    return iree_ok_status();
  }

  iree_hal_semaphore_t* completion_semaphore = NULL;
  if (iree_status_is_ok(status)) {
    iree_hal_device_t* device = iree_hal_queue_family_device(
        iree_hal_queue_family(options->transfer_queue));
    status = iree_hal_semaphore_create(
        device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &completion_semaphore);
  }
  if (iree_status_is_ok(status)) {
    uint64_t completion_value = 1;
    iree_hal_semaphore_list_t signal_semaphore_list = {
        .count = 1,
        .semaphores = &completion_semaphore,
        .payload_values = &completion_value,
    };
    status = iree_hal_queue_copy_linear(
        options->transfer_queue, iree_hal_semaphore_list_empty(),
        signal_semaphore_list, iree_hal_buffer_view_buffer(source_buffer_view),
        0, iree_hal_buffer_view_buffer(target_buffer_view), 0,
        iree_hal_buffer_view_byte_length(source_buffer_view), /*barriers=*/NULL,
        IREE_HAL_COPY_FLAG_NONE);
    if (iree_status_is_ok(status)) {
      status = iree_hal_semaphore_wait(completion_semaphore, completion_value,
                                       iree_infinite_timeout(),
                                       IREE_ASYNC_WAIT_FLAG_NONE);
      if (!iree_status_is_ok(status)) {
        // A failed HAL wait may carry only a code. Query before releasing the
        // semaphore so the materialization error includes its saved diagnostic.
        uint64_t semaphore_value = 0;
        iree_status_t query_status =
            iree_hal_semaphore_query(completion_semaphore, &semaphore_value);
        status = iree_status_join(query_status, status);
      }
    }
  }

  iree_hal_semaphore_release(completion_semaphore);
  if (iree_status_is_ok(status)) {
    *out_target_buffer_view = target_buffer_view;
  } else {
    iree_hal_buffer_view_release(target_buffer_view);
  }
  return status;
}

static iree_status_t loom_testbench_materialize_generated_source(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_value_source_plan_t* source,
    loom_testbench_generator_state_t* generator_state,
    loom_testbench_value_table_t* table) {
  if (!options->target_pool) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "shaped value generation requires a target pool");
  }
  if (!loom_type_is_shaped(source->type)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "check.generate.* requires a shaped result type");
  }

  iree_hal_dim_t shape[LOOM_TESTBENCH_MAX_SHAPE_RANK] = {0};
  iree_host_size_t shape_rank = 0;
  IREE_RETURN_IF_ERROR(
      loom_testbench_resolve_shape(table, source->type, shape, &shape_rank));

  iree_hal_element_type_t element_type = IREE_HAL_ELEMENT_TYPE_NONE;
  IREE_RETURN_IF_ERROR(loom_testbench_scalar_type_to_hal_element_type(
      loom_type_element_type(source->type), &element_type));

  iree_hal_buffer_view_t* buffer_view = NULL;
  if (loom_testbench_should_stage_target_pool(options)) {
    if (!options->staging_pool || !options->transfer_queue) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "a non-host-writable target pool requires a staging pool and "
          "transfer queue");
    }
    iree_hal_buffer_view_t* staging_buffer_view = NULL;
    iree_status_t status = iree_hal_buffer_view_generate(
        options->staging_pool, options->min_alignment, shape_rank, shape,
        element_type, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
        loom_testbench_generate_buffer, generator_state, &staging_buffer_view);
    if (iree_status_is_ok(status)) {
      status = loom_testbench_copy_buffer_view_to_target(
          options, staging_buffer_view, &buffer_view);
    }
    iree_hal_buffer_view_release(staging_buffer_view);
    IREE_RETURN_IF_ERROR(status);
  } else {
    IREE_RETURN_IF_ERROR(iree_hal_buffer_view_generate(
        options->target_pool, options->min_alignment, shape_rank, shape,
        element_type, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
        loom_testbench_generate_buffer, generator_state, &buffer_view));
  }

  loom_testbench_value_t value = {0};
  iree_status_t status =
      loom_testbench_value_set_buffer_view_move(buffer_view, &value);
  if (iree_status_is_ok(status)) {
    loom_testbench_value_set_buffer_reference(
        source->value_id, /*byte_offset=*/0,
        iree_hal_buffer_view_byte_length(buffer_view), &value);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_testbench_value_table_assign_move(table, source->value_id, &value);
  }
  if (!iree_status_is_ok(status)) {
    if (value.kind == LOOM_TESTBENCH_VALUE_KIND_NONE) {
      iree_hal_buffer_view_release(buffer_view);
    } else {
      loom_testbench_value_deinitialize(&value);
    }
  }
  return status;
}

static iree_status_t loom_testbench_validate_buffer_view_type(
    const loom_testbench_value_table_t* table, loom_type_t expected_type,
    iree_hal_buffer_view_t* buffer_view) {
  if (!loom_type_is_shaped(expected_type)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "file-backed value requires a shaped result type");
  }

  iree_hal_dim_t expected_shape[LOOM_TESTBENCH_MAX_SHAPE_RANK] = {0};
  iree_host_size_t expected_rank = 0;
  IREE_RETURN_IF_ERROR(loom_testbench_resolve_shape(
      table, expected_type, expected_shape, &expected_rank));
  iree_host_size_t actual_rank = iree_hal_buffer_view_shape_rank(buffer_view);
  if (actual_rank != expected_rank) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "NPY rank %zu does not match expected rank %zu",
                            actual_rank, expected_rank);
  }
  for (iree_host_size_t dim_index = 0; dim_index < expected_rank; ++dim_index) {
    if (iree_hal_buffer_view_shape_dim(buffer_view, dim_index) !=
        expected_shape[dim_index]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "NPY dimension %zu does not match expected shape",
                              dim_index);
    }
  }

  iree_hal_element_type_t expected_element_type = IREE_HAL_ELEMENT_TYPE_NONE;
  IREE_RETURN_IF_ERROR(loom_testbench_scalar_type_to_hal_element_type(
      loom_type_element_type(expected_type), &expected_element_type));
  iree_hal_element_type_t actual_element_type =
      iree_hal_buffer_view_element_type(buffer_view);
  if (actual_element_type != expected_element_type) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "NPY element type 0x%08x does not match expected "
                            "element type 0x%08x",
                            actual_element_type, expected_element_type);
  }
  return iree_ok_status();
}

static iree_status_t loom_testbench_materialize_parameter_bank(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_value_source_plan_t* source,
    loom_testbench_value_table_t* table) {
  if (!options->load_parameter_bank) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "check.parameter.bank requires a prepared command scenario target");
  }
  if (!options->target_pool || !loom_type_is_tensor(source->type) ||
      loom_type_rank(source->type) != 1 ||
      loom_type_has_encoding(source->type) ||
      loom_type_element_type(source->type) != LOOM_SCALAR_TYPE_I8 ||
      loom_type_dim_is_dynamic_at(source->type, 0) ||
      loom_type_dim_static_size_at(source->type, 0) <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter banks require a target pool and a "
                            "static nonempty rank-1 i8 tensor");
  }
  iree_hal_buffer_view_t* view = NULL;
  iree_status_t status = options->load_parameter_bank(
      options->parameter_bank_user_data, options, table->module,
      &source->parameter_bank,
      (iree_device_size_t)loom_type_dim_static_size_at(source->type, 0), &view);
  if (iree_status_is_ok(status) && !view) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "parameter provider returned no buffer");
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_testbench_validate_buffer_view_type(table, source->type, view);
  }
  loom_testbench_value_t value = {0};
  if (iree_status_is_ok(status)) {
    status = loom_testbench_value_set_buffer_view_move(view, &value);
    if (iree_status_is_ok(status)) {
      view = NULL;
      loom_testbench_value_set_buffer_reference(
          source->value_id, 0, value.buffer.byte_length, &value);
      status = loom_testbench_value_table_assign_move(table, source->value_id,
                                                      &value);
    }
  }
  iree_hal_buffer_view_release(view);
  loom_testbench_value_deinitialize(&value);
  return status;
}

static iree_status_t loom_testbench_materialize_file_read_npy(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_value_source_plan_t* source,
    loom_testbench_value_table_t* table) {
  if (!options->target_pool) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "NPY reads require a target pool");
  }
  if (!options->open_read_file.fn) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no check.file.read provider is configured");
  }

  iree_io_stream_t* stream = NULL;
  IREE_RETURN_IF_ERROR(options->open_read_file.fn(
      options->open_read_file.user_data, source->file.path, &stream));
  if (!stream) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "file provider returned NULL stream");
  }

  iree_hal_buffer_view_t* buffer_view = NULL;
  iree_status_t status = iree_ok_status();
  if (loom_testbench_should_stage_target_pool(options)) {
    if (!options->staging_pool || !options->transfer_queue) {
      iree_io_stream_release(stream);
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "a non-host-writable target pool requires a staging pool and "
          "transfer queue");
    }
    iree_hal_buffer_view_t* staging_buffer_view = NULL;
    status = iree_numpy_npy_load_ndarray(
        stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, options->staging_pool,
        options->min_alignment, &staging_buffer_view);
    if (iree_status_is_ok(status)) {
      status = loom_testbench_copy_buffer_view_to_target(
          options, staging_buffer_view, &buffer_view);
    }
    iree_hal_buffer_view_release(staging_buffer_view);
  } else {
    status = iree_numpy_npy_load_ndarray(
        stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, options->target_pool,
        options->min_alignment, &buffer_view);
  }
  iree_io_stream_release(stream);

  if (iree_status_is_ok(status)) {
    status = loom_testbench_validate_buffer_view_type(table, source->type,
                                                      buffer_view);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_buffer_view_release(buffer_view);
    return status;
  }
  loom_testbench_value_t value = {0};
  status = loom_testbench_value_set_buffer_view_move(buffer_view, &value);
  if (iree_status_is_ok(status)) {
    loom_testbench_value_set_buffer_reference(
        source->value_id, /*byte_offset=*/0,
        iree_hal_buffer_view_byte_length(buffer_view), &value);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_testbench_value_table_assign_move(table, source->value_id, &value);
  }
  if (!iree_status_is_ok(status)) {
    if (value.kind == LOOM_TESTBENCH_VALUE_KIND_NONE) {
      iree_hal_buffer_view_release(buffer_view);
    } else {
      loom_testbench_value_deinitialize(&value);
    }
  }
  return status;
}

static iree_status_t loom_testbench_make_buffer_view(
    const loom_testbench_value_table_t* table, loom_type_t type,
    const loom_testbench_value_t* source_value, iree_device_size_t byte_offset,
    loom_testbench_value_t* out_value) {
  *out_value = (loom_testbench_value_t){0};
  iree_hal_dim_t shape[LOOM_TESTBENCH_MAX_SHAPE_RANK] = {0};
  iree_host_size_t shape_rank = 0;
  IREE_RETURN_IF_ERROR(
      loom_testbench_resolve_shape(table, type, shape, &shape_rank));
  iree_hal_element_type_t element_type = IREE_HAL_ELEMENT_TYPE_NONE;
  IREE_RETURN_IF_ERROR(loom_testbench_scalar_type_to_hal_element_type(
      loom_type_element_type(type), &element_type));

  iree_device_size_t element_count = 1;
  for (iree_host_size_t dimension_index = 0; dimension_index < shape_rank;
       ++dimension_index) {
    if (!iree_device_size_checked_mul(element_count, shape[dimension_index],
                                      &element_count)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "buffer view result element count "
                              "overflows device size");
    }
  }
  iree_device_size_t bit_count = 0;
  if (!iree_device_size_checked_mul(element_count,
                                    iree_hal_element_bit_count(element_type),
                                    &bit_count) ||
      bit_count > IREE_DEVICE_SIZE_MAX - 7) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view result byte length overflows "
                            "device size");
  }
  const iree_device_size_t result_byte_length = (bit_count + 7) / 8;
  if (byte_offset > source_value->buffer.byte_length ||
      result_byte_length > source_value->buffer.byte_length - byte_offset) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view byte range [%" PRIdsz ", %" PRIdsz
                            ") exceeds source byte length %" PRIdsz,
                            byte_offset, byte_offset + result_byte_length,
                            source_value->buffer.byte_length);
  }

  iree_device_size_t source_byte_offset = 0;
  if (!iree_device_size_checked_add(source_value->buffer.byte_offset,
                                    byte_offset, &source_byte_offset)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view source byte offset overflows "
                            "device size");
  }
  iree_hal_buffer_t* subspan_buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_subspan(
      source_value->buffer.buffer, source_byte_offset, result_byte_length,
      table->host_allocator, &subspan_buffer));
  iree_hal_buffer_view_t* buffer_view = NULL;
  iree_status_t status = iree_hal_buffer_view_create(
      subspan_buffer, shape_rank, shape, element_type,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, table->host_allocator,
      &buffer_view);
  iree_hal_buffer_release(subspan_buffer);

  if (iree_status_is_ok(status)) {
    status = loom_testbench_value_set_buffer_view_move(buffer_view, out_value);
  }
  iree_device_size_t reference_byte_offset = 0;
  if (iree_status_is_ok(status) &&
      source_value->buffer_reference.is_traceable &&
      !iree_device_size_checked_add(source_value->buffer_reference.byte_offset,
                                    byte_offset, &reference_byte_offset)) {
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "buffer view logical allocation byte offset overflows");
  }
  if (iree_status_is_ok(status) &&
      source_value->buffer_reference.is_traceable) {
    loom_testbench_value_set_buffer_reference(
        source_value->buffer_reference.allocation_value_id,
        reference_byte_offset, result_byte_length, out_value);
  }
  if (!iree_status_is_ok(status)) {
    if (out_value->kind == LOOM_TESTBENCH_VALUE_KIND_NONE) {
      iree_hal_buffer_view_release(buffer_view);
    } else {
      loom_testbench_value_deinitialize(out_value);
    }
  }
  return status;
}

static iree_status_t loom_testbench_materialize_tensor_view(
    const loom_testbench_value_source_plan_t* source,
    loom_testbench_value_table_t* table) {
  const loom_testbench_value_t* source_value = NULL;
  IREE_RETURN_IF_ERROR(loom_testbench_value_table_lookup_borrow(
      table, source->tensor_view.source_value_id, &source_value));
  if (!loom_testbench_value_buffer_view(source_value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "check.tensor.view source is not a tensor");
  }
  if (!source_value->buffer_reference.is_traceable) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "check.tensor.view source has no logical allocation identity");
  }
  loom_testbench_value_t value = {0};
  IREE_RETURN_IF_ERROR(
      loom_testbench_make_buffer_view(table, source->type, source_value,
                                      source->tensor_view.byte_offset, &value));
  iree_status_t status =
      loom_testbench_value_table_assign_move(table, source->value_id, &value);
  loom_testbench_value_deinitialize(&value);
  return status;
}

iree_status_t loom_testbench_value_table_assign_results(
    loom_testbench_value_table_t* table, iree_host_size_t result_count,
    const loom_value_id_t* result_value_ids, loom_testbench_value_t* results) {
  for (iree_host_size_t i = 0; i < result_count; ++i) {
    if (results[i].kind == LOOM_TESTBENCH_VALUE_KIND_NONE) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "invocation result %zu was not assigned", i);
    }
  }
  // Dynamic dimensions may themselves be results. Publish the whole tuple
  // before resolving any shaped type, independently of its position in the
  // signature.
  for (iree_host_size_t i = 0; i < result_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_testbench_value_table_assign_move(
        table, result_value_ids[i], &results[i]));
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < result_count && iree_status_is_ok(status);
       ++i) {
    const loom_type_t type =
        loom_module_value_type(table->module, result_value_ids[i]);
    if (!loom_type_is_shaped(type)) {
      continue;
    }
    loom_testbench_value_slot_t* slot =
        loom_testbench_value_table_lookup_slot_mut(table, result_value_ids[i]);
    if (slot->value.kind != LOOM_TESTBENCH_VALUE_KIND_BUFFER ||
        slot->value.buffer.buffer_view) {
      continue;
    }
    loom_testbench_value_t value = {0};
    status =
        loom_testbench_make_buffer_view(table, type, &slot->value, 0, &value);
    if (iree_status_is_ok(status)) {
      status = loom_testbench_value_table_assign_move(
          table, result_value_ids[i], &value);
    }
    loom_testbench_value_deinitialize(&value);
  }
  return status;
}

static iree_status_t loom_testbench_materialize_value_source(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_value_source_plan_t* source,
    loom_testbench_value_table_t* table) {
  switch (source->kind) {
    case LOOM_TESTBENCH_VALUE_SOURCE_LITERAL: {
      if (!loom_type_is_scalar(source->type)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "check.literal requires a scalar result type");
      }
      iree_tooling_value_t value = {0};
      IREE_RETURN_IF_ERROR(loom_testbench_attr_to_scalar_value(
          source->literal.value, loom_type_element_type(source->type), &value));
      return loom_testbench_value_table_set_value(table, source->value_id,
                                                  value);
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_IOTA: {
      loom_testbench_generator_state_t generator_state = {
          .kind = LOOM_TESTBENCH_GENERATOR_IOTA,
          .scalar_type = loom_type_element_type(source->type),
          .first_attr = source->iota.offset,
          .second_attr = source->iota.step,
          .iota_period = source->iota.period,
      };
      return loom_testbench_materialize_generated_source(
          options, source, &generator_state, table);
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_FILL: {
      loom_testbench_generator_state_t generator_state = {
          .kind = LOOM_TESTBENCH_GENERATOR_FILL,
          .scalar_type = loom_type_element_type(source->type),
          .first_attr = source->fill.value,
          .second_attr = source->fill.value,
      };
      return loom_testbench_materialize_generated_source(
          options, source, &generator_state, table);
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_RANDOM_UNIFORM: {
      int64_t seed = 0;
      IREE_RETURN_IF_ERROR(loom_testbench_get_i64_value(
          table, source->random_uniform.seed_value_id, &seed));
      loom_testbench_generator_state_t generator_state = {
          .kind = LOOM_TESTBENCH_GENERATOR_RANDOM_UNIFORM,
          .scalar_type = loom_type_element_type(source->type),
          .first_attr = source->random_uniform.lower,
          .second_attr = source->random_uniform.upper,
      };
      iree_prng_xoroshiro128_initialize((uint64_t)seed,
                                        &generator_state.prng_state);
      return loom_testbench_materialize_generated_source(
          options, source, &generator_state, table);
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_PARAMETER_BANK:
      return loom_testbench_materialize_parameter_bank(options, source, table);
    case LOOM_TESTBENCH_VALUE_SOURCE_FILE_READ_NPY:
      return loom_testbench_materialize_file_read_npy(options, source, table);
    case LOOM_TESTBENCH_VALUE_SOURCE_TENSOR_VIEW:
      return loom_testbench_materialize_tensor_view(source, table);
    case LOOM_TESTBENCH_VALUE_SOURCE_ENTROPY_FORK: {
      loom_testbench_entropy_t parent = {0};
      IREE_RETURN_IF_ERROR(loom_testbench_get_entropy_value(
          table, source->entropy_fork.entropy_value_id, &parent));
      loom_testbench_value_t value = {
          .kind = LOOM_TESTBENCH_VALUE_KIND_ENTROPY,
          .entropy =
              loom_testbench_entropy_fork(parent, source->entropy_fork.name),
      };
      return loom_testbench_value_table_assign_move(table, source->value_id,
                                                    &value);
    }
    case LOOM_TESTBENCH_VALUE_SOURCE_ENTROPY_READ: {
      loom_testbench_entropy_t entropy = {0};
      IREE_RETURN_IF_ERROR(loom_testbench_get_entropy_value(
          table, source->entropy_read.entropy_value_id, &entropy));
      int64_t ordinal = source->entropy_read.static_ordinals[0];
      if (ordinal == INT64_MIN) {
        IREE_RETURN_IF_ERROR(loom_testbench_get_i64_value(
            table, source->entropy_read.ordinal_value_ids[0], &ordinal));
      }
      if (ordinal < 0) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "entropy read ordinal is negative");
      }
      const uint64_t word =
          loom_testbench_entropy_read(entropy, (uint64_t)ordinal);
      int64_t signed_word = 0;
      memcpy(&signed_word, &word, sizeof(signed_word));
      return loom_testbench_value_table_set_value(
          table, source->value_id,
          (iree_tooling_value_t){
              .kind = IREE_TOOLING_VALUE_KIND_I64,
              .storage.i64 = signed_word,
          });
    }
    default:
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "invalid value source plan kind %u",
                              (unsigned)source->kind);
  }
}

iree_status_t loom_testbench_materialize_value_sources(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_value_source_plan_t* sources,
    iree_host_size_t source_count, loom_testbench_value_table_t* table) {
  for (iree_host_size_t source_index = 0; source_index < source_count;
       ++source_index) {
    IREE_RETURN_IF_ERROR(loom_testbench_materialize_value_source(
        options, &sources[source_index], table));
  }
  return iree_ok_status();
}

iree_status_t loom_testbench_materialize_case_sample(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_case_plan_t* case_plan,
    loom_testbench_case_sample_t sample, loom_testbench_value_table_t* table) {
  for (iree_host_size_t parameter_index = 0;
       parameter_index < case_plan->parameter_count; ++parameter_index) {
    const loom_testbench_parameter_plan_t* parameter =
        &case_plan->parameters[parameter_index];
    iree_host_size_t parameter_sample_ordinal =
        loom_testbench_case_sample_next(&sample, parameter->sample_count);
    loom_attribute_t attr = {0};
    IREE_RETURN_IF_ERROR(loom_testbench_parameter_sample_value(
        parameter, parameter_sample_ordinal, &attr));
    if (!loom_type_is_scalar(parameter->type)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "check.param.* requires a scalar result type");
    }
    iree_tooling_value_t value = {0};
    IREE_RETURN_IF_ERROR(loom_testbench_attr_to_scalar_value(
        attr, loom_type_element_type(parameter->type), &value));
    IREE_RETURN_IF_ERROR(loom_testbench_value_table_set_value(
        table, parameter->value_id, value));
  }

  return loom_testbench_materialize_value_sources(
      options, case_plan->value_sources, case_plan->value_source_count, table);
}

iree_status_t loom_testbench_write_file(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_file_write_plan_t* file_write,
    const loom_testbench_value_table_t* table, iree_string_view_t path) {
  if (!options->open_write_file.fn) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no check.file.write provider is configured");
  }
  loom_testbench_value_t value = {0};
  IREE_RETURN_IF_ERROR(loom_testbench_value_table_lookup_retain(
      table, file_write->value_id, &value));
  iree_hal_buffer_view_t* buffer_view =
      loom_testbench_value_buffer_view(&value);
  if (!buffer_view) {
    loom_testbench_value_deinitialize(&value);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "check.file.write.npy requires a buffer view "
                            "value");
  }
  iree_status_t status = loom_testbench_validate_buffer_view_type(
      table, file_write->type, buffer_view);

  iree_io_stream_t* stream = NULL;
  if (iree_status_is_ok(status)) {
    status = options->open_write_file.fn(options->open_write_file.user_data,
                                         path, &stream);
    if (iree_status_is_ok(status) && !stream) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "file provider returned NULL stream");
    }
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_numpy_npy_save_ndarray(stream, IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT,
                                    buffer_view, options->host_allocator);
  }
  if (iree_status_is_ok(status)) {
    status = iree_io_stream_flush(stream);
  }
  iree_io_stream_release(stream);
  loom_testbench_value_deinitialize(&value);
  return status;
}

iree_status_t loom_testbench_write_case_files(
    const loom_testbench_value_materializer_options_t* options,
    const loom_testbench_case_plan_t* case_plan,
    const loom_testbench_value_table_t* table, bool case_failed) {
  for (iree_host_size_t file_write_index = 0;
       file_write_index < case_plan->file_write_count; ++file_write_index) {
    const loom_testbench_file_write_plan_t* file_write =
        &case_plan->file_writes[file_write_index];
    if (file_write->mode == LOOM_CHECK_FILE_WRITE_NPY_MODE_ON_FAILURE &&
        !case_failed) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_testbench_write_file(options, file_write, table,
                                                   file_write->path));
  }
  return iree_ok_status();
}
