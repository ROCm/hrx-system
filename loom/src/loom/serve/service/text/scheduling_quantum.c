// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/scheduling_quantum.h"

#include "iree/base/internal/math.h"

// Returns the representable proportional token estimate. The controller only
// uses this with positive scheduled work and target; a zero duration denotes a
// result above every finite demand and is clamped by the caller.
static iree_host_size_t loom_serve_text_scheduling_quantum_proportional_limit(
    iree_host_size_t scheduled_token_count, iree_duration_t target,
    iree_duration_t duration) {
  if (!duration) {
    return IREE_HOST_SIZE_MAX;
  }
  uint64_t result = 0;
  if (!iree_math_round_mul_div_u64((uint64_t)scheduled_token_count,
                                   (uint64_t)target, (uint64_t)duration,
                                   &result) ||
      result > IREE_HOST_SIZE_MAX) {
    return IREE_HOST_SIZE_MAX;
  }
  return iree_max((iree_host_size_t)1, (iree_host_size_t)result);
}

static iree_duration_t loom_serve_text_scheduling_quantum_upper_edge(
    iree_duration_t target) {
  const iree_duration_t finite_maximum = IREE_TIME_INFINITE_FUTURE - 1;
  const iree_duration_t eighth = target / 8;
  return target > finite_maximum - eighth ? finite_maximum : target + eighth;
}

static void loom_serve_text_scheduling_quantum_clear_low(
    loom_serve_text_scheduling_quantum_t* policy) {
  policy->low.pending = false;
  policy->low.device_epoch_count = 0;
}

void loom_serve_text_scheduling_quantum_initialize(
    iree_duration_t target, loom_runtime_variant_id_t execution_variant,
    loom_serve_text_scheduling_quantum_t* out_policy) {
  *out_policy = (loom_serve_text_scheduling_quantum_t){
      .target = target,
      .execution_variant = execution_variant,
  };
}

void loom_serve_text_scheduling_quantum_set_execution_variant(
    loom_serve_text_scheduling_quantum_t* policy,
    loom_runtime_variant_id_t execution_variant) {
  if (policy->execution_variant == execution_variant) {
    return;
  }
  const iree_duration_t target = policy->target;
  *policy = (loom_serve_text_scheduling_quantum_t){
      .target = target,
      .execution_variant = execution_variant,
  };
}

loom_serve_text_scheduling_quantum_selection_t
loom_serve_text_scheduling_quantum_select(
    loom_serve_text_scheduling_quantum_t* policy,
    const loom_serve_text_scheduling_quantum_demand_t* demand) {
  loom_serve_text_scheduling_quantum_selection_t selection = {
      .state = policy->target ? LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_WIDE
                              : LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_DISABLED,
      .requested_token_limit = demand->maximum_token_count,
      .token_limit = demand->maximum_token_count,
  };
  if (!policy->target || !demand->contended) {
    loom_serve_text_scheduling_quantum_clear_low(policy);
    return selection;
  }
  if (policy->low.pending &&
      policy->low.device_epoch_count != demand->device_epoch_count) {
    loom_serve_text_scheduling_quantum_clear_low(policy);
  }

  if (policy->desired_token_limit) {
    selection.state = LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_TRACK;
    selection.requested_token_limit = policy->desired_token_limit;
  } else {
    selection.state = LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_SEARCH;
    iree_host_size_t wide_index = demand->device_epoch_count - 1;
    IREE_ASSERT(wide_index < IREE_ARRAYSIZE(policy->wide));
    // Uncontended prefill may not require a configured continuation epoch.
    // Retain that same-execution observation as the bounded initial estimate.
    if (!policy->wide[wide_index].valid) {
      wide_index = wide_index ? 0 : 1;
    }
    if (policy->wide[wide_index].valid) {
      selection.requested_token_limit =
          loom_serve_text_scheduling_quantum_proportional_limit(
              policy->wide[wide_index].scheduled_token_count, policy->target,
              policy->wide[wide_index].duration);
    }
  }
  selection.token_limit =
      iree_min(selection.requested_token_limit, demand->maximum_token_count);
  if (selection.token_limit < demand->minimum_token_count) {
    selection.state = LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_FLOOR;
    selection.token_limit = demand->minimum_token_count;
  }
  selection.growth_eligible =
      selection.requested_token_limit >= demand->minimum_token_count &&
      selection.requested_token_limit <= demand->maximum_token_count;
  return selection;
}

void loom_serve_text_scheduling_quantum_observe(
    loom_serve_text_scheduling_quantum_t* policy,
    const loom_serve_text_scheduling_quantum_observation_t* observation) {
  if (!policy->target) {
    return;
  }
  if (observation->state == LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_WIDE) {
    if (observation->prefill_token_count &&
        observation->minimum_token_count < observation->maximum_token_count &&
        observation->scheduled_token_count ==
            observation->maximum_token_count &&
        observation->token_limit == observation->maximum_token_count) {
      const iree_host_size_t wide_index = observation->device_epoch_count - 1;
      IREE_ASSERT(wide_index < IREE_ARRAYSIZE(policy->wide));
      if (!policy->wide[wide_index].valid ||
          observation->scheduled_token_count >=
              policy->wide[wide_index].scheduled_token_count) {
        policy->wide[wide_index].valid = true;
        policy->wide[wide_index].scheduled_token_count =
            observation->scheduled_token_count;
        policy->wide[wide_index].duration = observation->duration;
      }
    }
    return;
  }
  if (!observation->contended || !observation->prefill_token_count ||
      observation->state == LOOM_SERVICE_TEXT_SCHEDULING_QUANTUM_DISABLED) {
    return;
  }

  if (!policy->desired_token_limit) {
    policy->desired_token_limit =
        iree_max((iree_host_size_t)1, observation->requested_token_limit);
  }
  const iree_duration_t lower_edge = policy->target - policy->target / 8;
  const iree_duration_t upper_edge =
      loom_serve_text_scheduling_quantum_upper_edge(policy->target);
  if (observation->duration > upper_edge) {
    const iree_host_size_t estimate =
        loom_serve_text_scheduling_quantum_proportional_limit(
            observation->scheduled_token_count, policy->target,
            observation->duration);
    policy->desired_token_limit =
        iree_min(policy->desired_token_limit, estimate);
    loom_serve_text_scheduling_quantum_clear_low(policy);
    return;
  }
  if (observation->duration >= lower_edge) {
    loom_serve_text_scheduling_quantum_clear_low(policy);
    return;
  }

  const bool saturated =
      observation->growth_eligible &&
      observation->scheduled_token_count == observation->token_limit;
  if (!saturated) {
    loom_serve_text_scheduling_quantum_clear_low(policy);
    return;
  }
  if (!policy->low.pending ||
      policy->low.device_epoch_count != observation->device_epoch_count) {
    policy->low.pending = true;
    policy->low.device_epoch_count = observation->device_epoch_count;
    return;
  }

  loom_serve_text_scheduling_quantum_clear_low(policy);
  const iree_host_size_t doubled =
      observation->token_limit > IREE_HOST_SIZE_MAX / 2
          ? IREE_HOST_SIZE_MAX
          : observation->token_limit * 2;
  const iree_host_size_t growth_limit =
      iree_min(doubled, observation->maximum_token_count);
  if (growth_limit <= observation->token_limit) {
    return;
  }
  iree_host_size_t estimate =
      loom_serve_text_scheduling_quantum_proportional_limit(
          observation->scheduled_token_count, policy->target,
          observation->duration);
  estimate = iree_max(estimate, observation->token_limit + 1);
  policy->desired_token_limit = iree_min(estimate, growth_limit);
}
