// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdlib.h>
#include <string.h>

#include "loom/analysis/error_flow.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/function_version.h"
#include "loom/ir/module.h"
#include "loom/ir/value_refs.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/callable_effects.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/mutation.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/ref/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/canonicalize.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/signature_flags.h"
#include "loom/ops/special_values.h"
#include "loom/ops/type_builders.h"
#include "loom/ops/use_list.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/function_version.h"
#include "loom/target/pass_environment.h"
#include "loom/transforms/scf/scf_to_cfg.h"

// A mixed finally has two distinct successful destinations. Defer its edges
// until nested scopes have supplied the values that reach each destination.
// This keeps the common return-only and yield-only cases on the direct path.
typedef struct loom_finally_input_t {
  // Predecessor whose outgoing transfer is being replaced.
  loom_block_t* block;
  // Immutable operand IDs of the original transfer or a nested cleanup.
  const loom_value_id_t* values;
  // Cause forwarded with a complete return tuple, or an invalid ID.
  loom_value_id_t cause;
  // Location of the original transfer.
  loom_location_id_t location;
  // Other predecessors with the same destination after cleanup.
  struct loom_finally_input_t* next;
} loom_finally_input_t;

typedef struct loom_finally_slot_t {
  // Yield and return ordinals. UINT16_MAX marks an arm without this field.
  uint16_t ordinals[2];
} loom_finally_slot_t;

typedef struct loom_finally_arm_t {
  // Successful incoming edges for this continuation.
  loom_finally_input_t* inputs;
  // Dominating captures and cleanup arguments in original result order.
  loom_value_id_t* values;
  // Number of results of the scope or function.
  uint16_t count;
} loom_finally_arm_t;

typedef struct loom_finally_release_t {
  // Owner that is still live on all exits from a nested finally.
  loom_value_id_t value;
  // Corresponding field of the common function return.
  uint16_t ordinal;
  // Nested outgoing raise, or NULL for this cleanup's own capture.
  loom_op_t* before;
} loom_finally_release_t;

typedef struct loom_finally_exits_t {
  // Indexed by the returning bit. Zero resumes after the protected scope.
  loom_finally_arm_t arms[2];
  // Sources of the cleanup arguments, absent for an intact signature.
  loom_finally_slot_t* slots;
  // Scratch for the projected tuple, or NULL when forwarding intact tuples.
  loom_value_id_t* arguments;
  // Releases deferred by nested scopes that also return through this one.
  loom_finally_release_t* releases;
  // Number of nested cancellation sites or owners pending release.
  iree_host_size_t release_count;
  // Allocated capacity of the sparse list.
  iree_host_size_t release_capacity;
} loom_finally_exits_t;

// A full tuple can reach a return or a shared finally. A raise-only edge
// needs just the cause. Its destination supplies any inactive fields once
// for all such edges. A catch accepts only the cause.
typedef struct loom_raise_destination_t {
  // Entry taking the entire tuple, or NULL for a function return.
  loom_block_t* entry;
  // Entry taking a cause. Built lazily unless this is a catch.
  loom_block_t* failure;
  // Prototypes for the ordinary fields, including sibling type references.
  const loom_value_id_t* fields;
  // Number of ordinary fields.
  uint16_t count;
  // Whether the pending error follows the ordinary fields.
  bool pending;
  // A public ABI requires an empty result even though no raise escapes.
  bool reserved;
  // Whether successful edges must distinguish return from yield.
  bool selects_return;
  // Deferred inputs to a shared cleanup or a nested transfer of its owners.
  loom_finally_exits_t* exits;
} loom_raise_destination_t;

static bool loom_raise_has_result(const loom_raise_destination_t* target) {
  return target->pending || target->reserved;
}

typedef struct loom_raise_route_t {
  // First handler, finally, or callable boundary reached by a raise.
  loom_raise_destination_t* raised;
  // First finally or callable boundary reached by an early return.
  loom_raise_destination_t* returned;
} loom_raise_route_t;

typedef struct loom_raise_scope_t {
  // Lexical scope and exit witnesses, frozen before moving its arms.
  const loom_error_scope_t* source;
  // Blocks assigned when this scope reaches the SCF frontier.
  loom_scf_cfg_scope_t blocks;
  // An early return can complete every enclosing cleanup.
  bool returns_to_caller;
  // Whether either reachable arm can yield ordinary results.
  bool yields;
  // A raising cleanup can abandon a transferred managed reference.
  bool releases_owners;
  // Last preorder ordinal within this protected scope, inclusive.
  uint32_t last_scope;
  // The single protected body handler.
  loom_raise_destination_t handler;
  // Shared finally and its pending tuple.
  loom_raise_destination_t finally;
  // A cleanup raise abandons ordinary results or joins a pending cause.
  loom_raise_destination_t abandoned;
  // Obligations that remain after this scope.
  loom_raise_route_t outer;
  // Exit destinations from within the body.
  loom_raise_route_t body;
  // Exit destinations from within the handler.
  loom_raise_route_t caught;
  // Exit destinations from within finally.
  loom_raise_route_t cleanup;
} loom_raise_scope_t;

typedef struct loom_raise_function_t {
  // Callable boundary, updated if expansion appends a raised result.
  loom_func_like_t function;
  // Stable identity of this specialization, or NULL before specialization.
  loom_function_version_t* version;
  // The original results and the selected representation of throws.
  loom_raise_destination_t exit;
  // Immutable result suffix shared with every rewritten call.
  iree_const_byte_span_t flags;
  // Integer bounds of the early returns that may visit a shared cleanup.
  loom_value_facts_t* returned_facts;
  // Whether a mixed cleanup can weaken integer results on either exit.
  bool project_integers;
  // A loop needs facts while all incoming protected edges still exist.
  bool needs_loop_facts;
  // Whether local structured operations need to be flattened.
  bool lower_body;
} loom_raise_function_t;

struct loom_raise_plan_t {
  // Owning module pass and its temporary storage.
  loom_pass_t* pass;
  // The program being transformed atomically.
  loom_module_t* module;
  // Definition and declaration decisions indexed by stable symbol ID.
  loom_raise_function_t* functions;
  // Source scopes in preorder, so parents have destinations before children.
  loom_raise_scope_t* scopes;
  // Index used only when the SCF frontier encounters a protected region.
  loom_raise_scope_t** by_op;
  // Number of scope records in each index.
  uint32_t scope_count;
  // Original return, raise, and ownership destinations.
  loom_error_sites_t sites;
  // Shared builder for all expanded transfers.
  loom_rewriter_t rewriter;
};

static int loom_raise_compare_scope(const void* lhs, const void* rhs) {
  const uintptr_t a = (uintptr_t)(*(loom_raise_scope_t* const*)lhs)->source->op;
  const uintptr_t b = (uintptr_t)(*(loom_raise_scope_t* const*)rhs)->source->op;
  return (a > b) - (a < b);
}

loom_scf_cfg_scope_t* loom_expand_raises_scope(loom_raise_plan_t* plan,
                                               const loom_op_t* op) {
  uint32_t low = 0, high = plan->scope_count;
  while (low < high) {
    const uint32_t mid = low + (high - low) / 2;
    if ((uintptr_t)plan->by_op[mid]->source->op < (uintptr_t)op) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return &plan->by_op[low]->blocks;
}

static iree_status_t loom_raise_unsupported(loom_raise_plan_t* plan,
                                            const loom_op_t* op,
                                            iree_string_view_t reason) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(plan->module, op)),
      loom_param_string(reason)};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_LOWERING_077,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params)};
  return iree_diagnostic_emit(plan->pass->diagnostic_emitter, &emission);
}

static bool loom_raise_has_integers(const loom_module_t* module,
                                    const loom_op_t* op) {
  const loom_value_id_t* fields = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_type_t type = loom_module_value_type(module, fields[i]);
    if (loom_type_is_scalar(type) &&
        !loom_scalar_type_is_float(loom_type_element_type(type))) {
      return true;
    }
  }
  return false;
}

// A return in a dead handler, or under an unconditional cleanup throw,
// contributes no result to the callable. Propagate this once in preorder.
static bool loom_raise_returns_to_caller(const loom_raise_plan_t* plan,
                                         const loom_error_clause_t* clause) {
  const loom_raise_scope_t* scope = &plan->scopes[clause->scope->ordinal];
  return scope->returns_to_caller &&
         (clause != &clause->scope->handler || scope->blocks.catches);
}

static iree_status_t loom_raise_capture(loom_raise_plan_t* plan) {
  loom_module_t* module = plan->module;
  iree_arena_allocator_t* arena = plan->pass->arena;
  const iree_host_size_t count = module->symbols.count;
  loom_error_flow_t flow;
  IREE_RETURN_IF_ERROR(
      loom_error_flow_build_sites(module, arena, &flow, &plan->sites));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*plan->functions), (void**)&plan->functions));
  memset(plan->functions, 0, count * sizeof(*plan->functions));
  const loom_function_version_list_t* versions =
      loom_target_pass_capability_function_versions(
          loom_target_pass_capability_from_pass(plan->pass));
  if (versions) {
    for (iree_host_size_t i = 0; i < versions->count; ++i) {
      loom_function_version_t* version = versions->values[i];
      const loom_symbol_id_t id =
          loom_func_like_callee(version->function).symbol_id;
      plan->functions[id].version = version;
    }
  }
  for (uint16_t i = 0; i < flow.graph.node_count; ++i) {
    const loom_symbol_id_t id = flow.graph.nodes[i].symbol_id;
    loom_raise_function_t* function = &plan->functions[id];
    function->function =
        loom_func_like_cast(module, module->symbols.entries[id].defining_op);
    function->exit.pending = loom_error_flow_escape(&flow, id) != NULL;
    // Optimization can change which exits are live. A separate caller only
    // sees the declaration, so an exported throws field is always present.
    function->exit.reserved =
        !function->exit.pending && loom_func_def_isa(function->function.op) &&
        loom_func_like_is_exported(function->function) &&
        loom_func_like_declares_throws(function->function);
    function->lower_body = function->exit.pending;
    function->needs_loop_facts = loom_error_flow_needs_loop_facts(&flow, id);
  }
  plan->scope_count = flow.scope_count;
  if (plan->scope_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, plan->scope_count,
                                                   sizeof(*plan->scopes),
                                                   (void**)&plan->scopes));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, plan->scope_count, sizeof(*plan->by_op), (void**)&plan->by_op));
    for (const loom_error_scope_t* s = flow.scopes; s; s = s->previous) {
      plan->scopes[s->ordinal].source = s;
    }
    for (uint32_t i = 0; i < plan->scope_count; ++i) {
      loom_raise_scope_t* scope = &plan->scopes[i];
      const loom_error_scope_t* s = scope->source;
      loom_raise_function_t* f = &plan->functions[s->caller];
      f->lower_body = true;
      const bool catches = s->body.witness && loom_scf_try_handler(s->op);
      loom_region_t* cleanup = loom_scf_try_cleanup(s->op);
      const bool resumes = loom_scf_region_terminator(cleanup) != NULL;
      *scope = (loom_raise_scope_t){
          .source = s,
          .last_scope = i,
          .returns_to_caller = (!cleanup || resumes) &&
                               (!s->enclosing || loom_raise_returns_to_caller(
                                                     plan, s->enclosing)),
          .blocks.catches = catches,
          .blocks.returns = s->body_returns || (catches && s->handler_returns),
          .finally.pending =
              s->body.witness && (!catches || s->handler.witness)};
      if (!f->project_integers && scope->blocks.returns && resumes &&
          (loom_scf_region_terminator(loom_scf_try_body(s->op)) ||
           (catches &&
            loom_scf_region_terminator(loom_scf_try_handler(s->op)))) &&
          (loom_raise_has_integers(module, s->op) ||
           (scope->returns_to_caller &&
            loom_raise_has_integers(module, f->function.op)))) {
        f->project_integers = true;
      }
      plan->by_op[s->ordinal] = scope;
    }
    qsort(plan->by_op, plan->scope_count, sizeof(*plan->by_op),
          loom_raise_compare_scope);
  }
  return iree_ok_status();
}

// Freeze the facts before moving a loop or rewriting any return operands.
// The SCF frontier consumes this same snapshot for loop state and try yields.
// Only the integer summary of protected returns outlives the borrowed table.
static iree_status_t loom_raise_capture_facts(
    loom_raise_plan_t* plan, loom_symbol_id_t id,
    loom_value_fact_table_t** out_table) {
  loom_raise_function_t* f = &plan->functions[id];
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      plan->pass, plan->module,
      loom_pass_value_fact_scope_function_for_target(
          f->function, loom_target_function_version_target_facts(f->version)),
      out_table));
  if (!f->project_integers ||
      !loom_raise_has_integers(plan->module, f->function.op) ||
      loom_func_like_raised_result(f->function) != UINT16_MAX) {
    return iree_ok_status();
  }
  // A preexisting explicit outcome can carry unobservable ordinary fields.
  // Only implicit, successful returns are eligible for refinement.
  const uint16_t count = f->function.op->result_count;
  for (const loom_error_site_t* site = plan->sites.callers[id]; site;
       site = site->previous) {
    if (!site->clause || !loom_func_return_isa(site->op) ||
        !loom_raise_returns_to_caller(plan, site->clause)) {
      continue;
    }
    const bool first = !f->returned_facts;
    if (first) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          plan->pass->arena, count, sizeof(*f->returned_facts),
          (void**)&f->returned_facts));
    }
    const loom_value_id_t* values = loom_op_const_operands(site->op);
    for (uint16_t i = 0; i < count; ++i) {
      const loom_type_t type = loom_module_value_type(plan->module, values[i]);
      if (!loom_type_is_scalar(type) ||
          loom_scalar_type_is_float(loom_type_element_type(type))) {
        continue;
      }
      loom_value_facts_t facts =
          loom_value_fact_table_lookup(*out_table, values[i]);
      facts.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
      if (first) {
        f->returned_facts[i] = facts;
      } else {
        loom_value_facts_meet(&f->returned_facts[i], &facts,
                              &f->returned_facts[i]);
      }
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Callable and call signatures
//===----------------------------------------------------------------------===//

// Appending preserves every old ordinal and SSA ID. In particular, sibling
// types, ties, and the lexical sites recorded before expansion need no fixup.
static iree_status_t loom_raise_append(loom_raise_plan_t* plan,
                                       loom_op_t* source, uint8_t flags_index,
                                       iree_const_byte_span_t flags,
                                       loom_op_t** out_op) {
  loom_module_t* module = plan->module;
  loom_builder_t* builder = &plan->rewriter.builder;
  loom_builder_set_before(builder, source);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
      builder, source->kind, source->operand_count, source->result_count + 1,
      source->region_count, source->tied_result_count, source->attribute_count,
      source->location, &op));
  memcpy(loom_op_operands(op), loom_op_const_operands(source),
         source->operand_count * sizeof(loom_value_id_t));
  memcpy(loom_op_results(op), loom_op_const_results(source),
         source->result_count * sizeof(loom_value_id_t));
  memcpy(loom_op_tied_results(op), loom_op_tied_results(source),
         source->tied_result_count * sizeof(loom_tied_result_t));
  memcpy(loom_op_attrs(op), loom_op_const_attrs(source),
         source->attribute_count * sizeof(loom_attribute_t));
  loom_op_attrs(op)[flags_index] =
      loom_attr_signature_flags(flags.data, (uint32_t)flags.data_length);
  op->instance_flags = source->instance_flags;
  op->flags |= source->flags & LOOM_OP_SOURCE_PRESENTATION_FLAG_MASK;
  IREE_RETURN_IF_ERROR(loom_builder_define_value(
      builder, loom_type_error(), &loom_op_results(op)[source->result_count]));
  iree_host_size_t comment_count = 0;
  const iree_string_view_t* comments =
      loom_module_op_comments(module, source, &comment_count);
  if (comment_count) {
    IREE_RETURN_IF_ERROR(
        loom_module_attach_op_comments(module, op, comments, comment_count));
  }

  // Retire the old header without erasing its still-live result and
  // declaration type dependencies. Finalization installs the new definition.
  loom_module_drop_op_attribute_uses(module, source);
  for (uint16_t i = 0; i < source->operand_count; ++i) {
    loom_value_remove_use(module, loom_op_const_operands(source)[i], source, i);
  }
  loom_op_transfer_regions(source, op);
  loom_block_unlink_op(module, source);
  source->flags |= LOOM_OP_FLAG_DEAD;
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, op));
  plan->rewriter.flags |= LOOM_REWRITER_FLAG_CHANGED;
  *out_op = op;
  return iree_ok_status();
}

static iree_status_t loom_raise_define(loom_raise_plan_t* plan,
                                       loom_symbol_id_t id) {
  loom_raise_function_t* f = &plan->functions[id];
  f->exit.count = f->function.op->result_count;
  if (loom_func_like_declares_throws(f->function)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_set_attr(
        &plan->rewriter, f->function.op,
        f->function.vtable->raise_contract_attr_index, loom_attr_absent()));
  }
  if (loom_raise_has_result(&f->exit)) {
    if (f->exit.count == UINT16_MAX) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "raised result exceeds callable result capacity");
    }
    uint16_t arguments = 0;
    loom_func_like_arg_ids(f->function, &arguments);
    const uint32_t count = (uint32_t)arguments + f->exit.count;
    uint8_t* flags = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(&plan->module->arena, count + 1, (void**)&flags));
    iree_const_byte_span_t original =
        loom_func_like_signature_flags(f->function);
    if (original.data_length) {
      memcpy(flags, original.data, count);
    } else {
      memset(flags, 0, count);
    }
    flags[count] = LOOM_SIGNATURE_FLAG_RAISED;
    loom_op_t* replacement = NULL;
    IREE_RETURN_IF_ERROR(loom_raise_append(
        plan, f->function.op, f->function.vtable->signature_flags_attr_index,
        iree_make_const_byte_span(flags, count + 1), &replacement));
    plan->module->symbols.entries[id].defining_op = replacement;
    f->function.op = replacement;
    if (f->version) {
      loom_function_version_update(f->version, f->function);
    }
    f->flags = iree_make_const_byte_span(flags + arguments, f->exit.count + 1);
  }
  f->exit.fields = loom_op_const_results(f->function.op);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Typed pending values
//===----------------------------------------------------------------------===//

static loom_builder_t* loom_raise_at(loom_raise_plan_t* plan,
                                     loom_block_t* block) {
  loom_builder_t* builder = &plan->rewriter.builder;
  builder->ip = (loom_builder_ip_t){
      .block = block, .parent_op = block->parent_region->parent_op};
  return builder;
}

static iree_status_t loom_raise_block(loom_raise_plan_t* plan,
                                      loom_region_t* body,
                                      loom_block_t** out_block) {
  body->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  return loom_region_append_block(plan->module, body, out_block);
}

static iree_status_t loom_raise_remap_types(loom_raise_plan_t* plan,
                                            const loom_value_id_t* from,
                                            const loom_value_id_t* to,
                                            uint16_t count,
                                            loom_type_t** out_types) {
  loom_ir_remap_t remap = {0};
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      plan->module, plan->module, plan->pass->arena,
      &(loom_ir_remap_options_t){.allow_unmapped_values = true}, &remap));
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(&remap, from, to, count));
  return loom_ir_remap_value_types(&remap, from, count, out_types);
}

// Reserve sibling IDs before assigning types. An unavailable view can thus
// depend on its own inactive extent, never on a successful value or an
// unbound signature parameter.
static iree_status_t loom_raise_poison(loom_raise_plan_t* plan,
                                       const loom_raise_destination_t* target,
                                       loom_value_id_t cause,
                                       loom_location_id_t location,
                                       const loom_value_id_t** out_fields) {
  *out_fields = NULL;
  if (!target->count) {
    return iree_ok_status();
  }
  loom_builder_t* builder = &plan->rewriter.builder;
  loom_value_id_t* fields = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->pass->arena, target->count, sizeof(*fields), (void**)&fields));
  IREE_RETURN_IF_ERROR(
      loom_builder_reserve_values(builder, target->count, fields));
  loom_type_t* types = NULL;
  IREE_RETURN_IF_ERROR(loom_raise_remap_types(plan, target->fields, fields,
                                              target->count, &types));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_error_poison_build(
      builder, cause, types, target->count, NULL, 0, location, &op));
  *out_fields = loom_op_const_results(op);
  return iree_ok_status();
}

static iree_status_t loom_raise_emit_tuple(
    loom_raise_plan_t* plan, const loom_raise_destination_t* target,
    const loom_value_id_t* fields, loom_value_id_t cause, bool returning,
    loom_location_id_t location) {
  loom_builder_t* builder = &plan->rewriter.builder;
  const bool has_cause = loom_raise_has_result(target);
  const uint32_t count =
      (uint32_t)target->count + has_cause + target->selects_return;
  const loom_value_id_t* operands = fields;
  if (count != target->count) {
    loom_value_id_t* values = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        plan->pass->arena, count, sizeof(*values), (void**)&values));
    if (target->count) {
      memcpy(values, fields, target->count * sizeof(*values));
    }
    if (has_cause) {
      if (cause == LOOM_VALUE_ID_INVALID) {
        loom_op_t* none = NULL;
        IREE_RETURN_IF_ERROR(loom_error_none_build(builder, location, &none));
        cause = loom_error_none_result(none);
      }
      values[target->count] = cause;
    }
    if (target->selects_return) {
      loom_op_t* selector = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
          builder, loom_attr_i64(returning),
          loom_type_scalar(LOOM_SCALAR_TYPE_I1), location, &selector));
      values[count - 1] = loom_scalar_constant_result(selector);
    }
    operands = values;
  }
  loom_op_t* terminator = NULL;
  return target->entry ? loom_cfg_br_build(builder, target->entry, operands,
                                           count, location, &terminator)
                       : loom_func_return_build(builder, operands, count,
                                                location, &terminator);
}

static iree_status_t loom_raise_emit(loom_raise_plan_t* plan,
                                     loom_raise_destination_t* target,
                                     const loom_value_id_t* fields,
                                     loom_value_id_t cause, bool returning,
                                     loom_location_id_t location) {
  if (!target->exits) {
    return loom_raise_emit_tuple(plan, target, fields, cause, returning,
                                 location);
  }
  // All calls have been split before these terminators are removed. The
  // operand tables remain module-owned even after erasure.
  loom_finally_arm_t* arm = &target->exits->arms[returning];
  loom_finally_input_t* input = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(plan->pass->arena, sizeof(*input), (void**)&input));
  *input = (loom_finally_input_t){.block = plan->rewriter.builder.ip.block,
                                  .values = fields,
                                  .cause = cause,
                                  .location = location,
                                  .next = arm->inputs};
  arm->inputs = input;
  return iree_ok_status();
}

static iree_status_t loom_raise_failure_tuple(loom_raise_plan_t* plan,
                                              loom_raise_destination_t* target,
                                              loom_location_id_t location) {
  loom_raise_at(plan, target->failure);
  const loom_value_id_t pending = target->failure->arg_ids[0];
  const loom_value_id_t* fields = NULL;
  IREE_RETURN_IF_ERROR(
      loom_raise_poison(plan, target, pending, location, &fields));
  return loom_raise_emit_tuple(plan, target, fields, pending, false, location);
}

// One failure block supplies the inactive fields, independent of how many
// calls or throws can reach this destination.
static iree_status_t loom_raise_transfer(loom_raise_plan_t* plan,
                                         loom_raise_destination_t* target,
                                         loom_value_id_t cause,
                                         loom_location_id_t location) {
  loom_builder_t* builder = &plan->rewriter.builder;
  if (!target->failure && target->entry && !target->count && !target->exits) {
    target->failure = target->entry;
  }
  if (!target->failure) {
    loom_builder_ip_t saved = loom_builder_save(builder);
    IREE_RETURN_IF_ERROR(
        loom_raise_block(plan, saved.block->parent_region, &target->failure));
    loom_raise_at(plan, target->failure);
    loom_value_id_t pending = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
        builder, target->failure, loom_type_error(), &pending));
    if (!target->exits) {
      IREE_RETURN_IF_ERROR(loom_raise_failure_tuple(plan, target, location));
    }
    loom_builder_restore(builder, saved);
  }
  loom_op_t* branch = NULL;
  return loom_cfg_br_build(builder, target->failure, &cause, 1, location,
                           &branch);
}

static iree_status_t loom_raise_discard_owner(loom_builder_t* builder,
                                              loom_value_id_t value,
                                              loom_location_id_t location) {
  if (!loom_ref_type_isa(loom_module_value_type(builder->module, value))) {
    return iree_ok_status();
  }
  loom_op_t* release = NULL;
  return loom_ref_release_build(builder, value, location, &release);
}

static iree_status_t loom_raise_test(loom_raise_plan_t* plan,
                                     loom_raise_destination_t* target,
                                     const loom_value_id_t* fields,
                                     uint16_t count, loom_block_t* success,
                                     loom_location_id_t location) {
  const loom_value_id_t cause = fields[count];
  loom_block_t* refused = NULL;
  IREE_RETURN_IF_ERROR(
      loom_raise_block(plan, success->parent_region, &refused));
  loom_builder_t* builder = &plan->rewriter.builder;
  loom_op_t* ok = NULL;
  IREE_RETURN_IF_ERROR(
      loom_error_compare_none_build(builder, cause, location, &ok));
  loom_op_t* branch = NULL;
  IREE_RETURN_IF_ERROR(
      loom_cfg_cond_br_build(builder, loom_error_compare_none_result(ok),
                             success, refused, location, &branch));
  loom_raise_at(plan, refused);
  // The rejected fields have no observable payload. An explicit owner
  // still needs a lifetime end on this edge after ABI projection.
  for (uint16_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_raise_discard_owner(builder, fields[i], location));
  }
  IREE_RETURN_IF_ERROR(loom_raise_transfer(plan, target, cause, location));
  loom_raise_at(plan, success);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Lexical destinations
//===----------------------------------------------------------------------===//

static loom_raise_route_t loom_raise_route(loom_raise_plan_t* plan,
                                           loom_raise_function_t* function,
                                           const loom_error_clause_t* clause) {
  if (!clause) {
    return (loom_raise_route_t){.raised = &function->exit,
                                .returned = &function->exit};
  }
  const loom_error_scope_t* source = clause->scope;
  loom_raise_scope_t* scope = &plan->scopes[source->ordinal];
  if (clause == &source->body) {
    return scope->body;
  }
  if (clause == &source->handler) {
    return scope->caught;
  }
  return scope->cleanup;
}

static iree_status_t loom_raise_bind_fields(loom_raise_plan_t* plan,
                                            loom_raise_scope_t* scope,
                                            const loom_value_id_t* fields,
                                            uint32_t count) {
  loom_raise_destination_t* target = &scope->finally;
  if (count + target->pending + target->selects_return > UINT16_MAX) {
    return loom_raise_unsupported(
        plan, scope->source->op,
        IREE_SV("pending finally tuple exceeds block argument capacity"));
  }
  target->count = (uint16_t)count;
  loom_builder_t* builder = &plan->rewriter.builder;
  loom_value_id_t argument = LOOM_VALUE_ID_INVALID;
  const bool independent =
      scope->yields && target->exits && target->exits->arguments;
  for (uint16_t i = 0; i < target->count; ++i) {
    const loom_type_t type =
        independent ? loom_module_value_type(plan->module, fields[i])
                    : loom_type_none();
    IREE_RETURN_IF_ERROR(
        loom_builder_define_block_arg(builder, target->entry, type, &argument));
  }
  if (target->pending) {
    IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
        builder, target->entry, loom_type_error(), &argument));
  }
  if (target->selects_return) {
    IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
        builder, target->entry, loom_type_scalar(LOOM_SCALAR_TYPE_I1),
        &argument));
  }
  target->fields = target->entry->arg_ids;
  if (target->count && !independent) {
    loom_type_t* types = NULL;
    IREE_RETURN_IF_ERROR(loom_raise_remap_types(plan, fields, target->fields,
                                                target->count, &types));
    for (uint16_t i = 0; i < target->count; ++i) {
      IREE_RETURN_IF_ERROR(loom_module_set_value_type(
          plan->module, target->fields[i], types[i]));
    }
  }
  return iree_ok_status();
}

// A deliberate cleanup raise supersedes a successful transfer. Release
// its owners before entering the outer handler. If both clauses raised,
// join the two causes in order without reading the ordinary payload.
static iree_status_t loom_finally_abandon(loom_raise_plan_t* plan,
                                          loom_raise_scope_t* scope) {
  loom_block_t* block = scope->abandoned.failure;
  loom_builder_t* builder = loom_raise_at(plan, block);
  const loom_location_id_t location = scope->source->op->location;
  const loom_raise_destination_t* target = &scope->finally;
  const loom_value_id_t cause = block->arg_ids[0];
  for (uint16_t i = 0; i < target->count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_raise_discard_owner(builder, target->fields[i], location));
  }
  if (!target->pending) {
    return loom_raise_transfer(plan, scope->outer.raised, cause, location);
  }
  loom_op_t* joined = NULL;
  IREE_RETURN_IF_ERROR(loom_error_join_build(
      builder, target->fields[target->count], cause, location, &joined));
  return loom_raise_transfer(plan, scope->outer.raised,
                             loom_error_join_result(joined), location);
}

static iree_status_t loom_raise_bind_scope(loom_raise_plan_t* plan,
                                           loom_raise_scope_t* scope) {
  // A provably unreachable catch can contain scopes of its own.
  if (!scope->blocks.join) {
    return iree_ok_status();
  }
  loom_region_t* region = scope->blocks.join->parent_region;
  loom_raise_function_t* function = &plan->functions[scope->source->caller];
  if (region->parent_op != function->function.op) {
    return loom_raise_unsupported(
        plan, scope->source->op,
        IREE_SV("the enclosing region must be lowered to the function CFG"));
  }
  scope->yields = scope->blocks.yields[0] || scope->blocks.yields[1];
  scope->outer = loom_raise_route(plan, function, scope->source->enclosing);
  scope->cleanup = scope->outer;
  scope->caught = scope->outer;
  if (scope->blocks.cleanup) {
    scope->finally.entry = scope->blocks.cleanup;
    // A return-only child must preserve owners that the parent's yielding
    // path may still need, even if this cleanup always cancels the return.
    const bool shared_owners =
        scope->source->caller_returns_owner && scope->outer.returned->exits;
    if (scope->blocks.returns && (scope->yields || shared_owners)) {
      loom_finally_exits_t* exits = NULL;
      IREE_RETURN_IF_ERROR(iree_arena_allocate(plan->pass->arena,
                                               sizeof(*exits), (void**)&exits));
      *exits = (loom_finally_exits_t){
          .arms = {{.count = scope->yields ? scope->blocks.join->arg_count : 0},
                   {.count = function->exit.count}}};
      scope->finally.exits = exits;
    } else if (scope->blocks.returns) {
      IREE_RETURN_IF_ERROR(loom_raise_bind_fields(
          plan, scope, function->exit.fields, function->exit.count));
    } else {
      IREE_RETURN_IF_ERROR(loom_raise_bind_fields(
          plan, scope, scope->blocks.join->arg_ids,
          scope->yields ? scope->blocks.join->arg_count : 0));
    }
    if (loom_pass_has_error_diagnostics(plan->pass)) {
      return iree_ok_status();
    }
    scope->caught = (loom_raise_route_t){.raised = &scope->finally,
                                         .returned = &scope->finally};
    if (scope->source->cleanup.witness) {
      scope->releases_owners =
          (scope->blocks.returns && scope->source->caller_returns_owner) ||
          (scope->yields && scope->source->yields_owner);
    }
    if (scope->releases_owners ||
        (scope->finally.pending && scope->source->cleanup.witness)) {
      IREE_RETURN_IF_ERROR(
          loom_raise_block(plan, region, &scope->abandoned.failure));
      loom_builder_t* builder = loom_raise_at(plan, scope->abandoned.failure);
      loom_value_id_t second = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
          builder, scope->abandoned.failure, loom_type_error(), &second));
      scope->cleanup.raised = &scope->abandoned;
      if (!scope->finally.exits) {
        IREE_RETURN_IF_ERROR(loom_finally_abandon(plan, scope));
      }
    }
  }
  scope->body = scope->caught;
  if (scope->blocks.handler) {
    scope->handler.failure = scope->blocks.handler;
    scope->body.raised = &scope->handler;
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Two successful continuations through one finally
//===----------------------------------------------------------------------===//

static int loom_finally_compare_owners(const void* lhs, const void* rhs) {
  const loom_value_id_t a = *((const loom_error_owner_t*)lhs)->returned;
  const loom_value_id_t b = *((const loom_error_owner_t*)rhs)->returned;
  return (a > b) - (a < b);
}

static int loom_finally_compare_moves(const void* lhs, const void* rhs) {
  const loom_error_move_t* a = lhs;
  const loom_error_move_t* b = rhs;
  if (a->source != b->source) {
    return a->source < b->source ? -1 : 1;
  }
  const uint32_t x = a->clause->scope->ordinal;
  const uint32_t y = b->clause->scope->ordinal;
  return (x > y) - (x < y);
}

// Structured results have their final CFG identities. Their original IDs
// still identify competing transfers, including compacted yields.
static void loom_finally_index_owners(loom_raise_plan_t* plan) {
  loom_error_sites_t* sites = &plan->sites;
  if (!sites->owner_count) {
    return;
  }
  qsort(sites->owners, sites->owner_count, sizeof(*sites->owners),
        loom_finally_compare_owners);
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < sites->move_count; ++i) {
    const loom_error_clause_t* clause = sites->moves[i].clause;
    const loom_scf_cfg_scope_t* blocks =
        &plan->scopes[clause->scope->ordinal].blocks;
    if (blocks->join &&
        (blocks->catches || clause != &clause->scope->handler)) {
      sites->moves[count++] = sites->moves[i];
    }
  }
  sites->move_count = count;
  if (count > 1) {
    qsort(sites->moves, count, sizeof(*sites->moves),
          loom_finally_compare_moves);
  }
}

// A capture must exist on entry. No other transfer in the protected
// subtree may consume it, even on a different exit.
static bool loom_finally_can_capture_owner(const loom_raise_plan_t* plan,
                                           const loom_raise_scope_t* scope,
                                           loom_value_id_t value) {
  const loom_error_sites_t* sites = &plan->sites;
  if (!sites->owner_count) {
    return false;
  }
  const loom_error_owner_t key = {.returned = &value};
  const loom_error_owner_t* owner =
      bsearch(&key, sites->owners, sites->owner_count, sizeof(*sites->owners),
              loom_finally_compare_owners);
  const uint32_t first = scope->source->ordinal;
  if (!owner ||
      (first <= owner->origin && owner->origin <= scope->last_scope)) {
    return false;
  }
  iree_host_size_t low = 0, high = sites->move_count;
  while (low < high) {
    const iree_host_size_t mid = low + (high - low) / 2;
    const loom_error_move_t* move = &sites->moves[mid];
    const uint32_t ordinal = move->clause->scope->ordinal;
    if (move->source < owner->source ||
        (move->source == owner->source && ordinal < first)) {
      low = mid + 1;
    } else if (move->source > owner->source || ordinal > scope->last_scope) {
      high = mid;
    } else {
      return false;
    }
  }
  return true;
}

// A capture must denote the same dominating value on every edge for one
// destination. In particular a frame supplied by the caller need not move
// through a loop's cleanup.
static loom_value_id_t loom_finally_capture(const loom_raise_plan_t* plan,
                                            const loom_raise_scope_t* scope,
                                            const loom_finally_input_t* input,
                                            uint16_t ordinal) {
  const loom_value_id_t value = input->values[ordinal];
  for (input = input->next; input; input = input->next) {
    if (value != input->values[ordinal]) {
      return LOOM_VALUE_ID_INVALID;
    }
  }
  const loom_value_t* definition = loom_module_value(plan->module, value);
  if (loom_ref_type_isa(definition->type)) {
    return loom_finally_can_capture_owner(plan, scope, value)
               ? value
               : LOOM_VALUE_ID_INVALID;
  }
  const loom_block_t* block = loom_value_is_block_arg(definition)
                                  ? loom_value_def_block(definition)
                                  : loom_value_def_op(definition)->parent_block;
  if (block == scope->blocks.before ||
      block == loom_region_entry_block(scope->blocks.before->parent_region)) {
    return value;
  }
  return LOOM_VALUE_ID_INVALID;
}

static iree_status_t loom_finally_plan(loom_raise_plan_t* plan,
                                       loom_raise_scope_t* scope) {
  const bool matching =
      scope->yields && scope->blocks.matching && scope->blocks.resume;
  const bool independent = scope->yields && !matching;
  const loom_raise_destination_t* returned =
      &plan->functions[scope->source->caller].exit;
  if (matching) {
    // Bind sibling dimensions together. A matching type alone cannot tell
    // whether a returned owner must stay available on the yielding path.
    const loom_block_t* join = scope->blocks.join;
    IREE_RETURN_IF_ERROR(
        loom_raise_bind_fields(plan, scope, join->arg_ids, join->arg_count));
    if (!scope->source->caller_returns_owner ||
        loom_pass_has_error_diagnostics(plan->pass)) {
      return iree_ok_status();
    }
  }
  loom_finally_exits_t* exits = scope->finally.exits;
  const uint32_t capacity =
      matching ? exits->arms[0].count
               : (uint32_t)exits->arms[0].count + exits->arms[1].count;
  loom_value_id_t* arguments = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->pass->arena, capacity, sizeof(*arguments), (void**)&arguments));
  loom_finally_slot_t* slots = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->pass->arena, capacity, sizeof(*slots), (void**)&slots));
  for (unsigned side = 0; side < 2; ++side) {
    loom_finally_arm_t* arm = &exits->arms[side];
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(plan->pass->arena, arm->count,
                                  sizeof(*arm->values), (void**)&arm->values));
  }
  const uint16_t length = iree_max(exits->arms[0].count, exits->arms[1].count);
  uint32_t count = 0;
  for (uint16_t i = 0; i < length; ++i) {
    const uint32_t first = count;
    for (unsigned side = 0; side < 2; ++side) {
      loom_finally_arm_t* arm = &exits->arms[side];
      if (i >= arm->count) {
        continue;
      }
      const loom_value_id_t value = arm->inputs->values[i];
      const loom_type_t type = loom_module_value_type(plan->module, value);
      arm->values[i] = LOOM_VALUE_ID_INVALID;
      const bool owner = loom_ref_type_isa(type);
      if (!scope->blocks.resume && !owner) {
        continue;
      }
      // Yields move their owners. A return can leave a stable owner in
      // place. Scalars of an intact tuple travel with their dependents.
      if (owner ? side != 0 : independent) {
        arm->values[i] = loom_finally_capture(plan, scope, arm->inputs, i);
        if (arm->values[i] != LOOM_VALUE_ID_INVALID) {
          continue;
        }
      }
      if (independent && !loom_type_is_scalar(type) &&
          !loom_type_is_error(type) && !loom_type_is_reference(type) &&
          !loom_type_is_buffer(type)) {
        return loom_raise_unsupported(
            plan, scope->source->op,
            IREE_SV("cannot carry a path-local aggregate through finally "
                    "with different yield and return types"));
      }
      // Two fields at this ordinal can share one argument of the same type.
      if (count == first ||
          (!matching &&
           !loom_type_equal(
               loom_module_value_type(plan->module, arguments[first]), type))) {
        slots[count] = (loom_finally_slot_t){{UINT16_MAX, UINT16_MAX}};
        // A return-only child may omit captured owners. Reserve the
        // remaining sibling dimensions using the callable's signature.
        arguments[count++] = scope->yields ? value : returned->fields[i];
      }
      slots[count - 1].ordinals[side] = i;
    }
  }
  exits->slots = slots;
  exits->arguments = arguments;
  return matching ? iree_ok_status()
                  : loom_raise_bind_fields(plan, scope, arguments, count);
}

static iree_status_t loom_finally_send(loom_raise_plan_t* plan,
                                       const loom_raise_destination_t* target,
                                       const loom_finally_input_t* input,
                                       bool returning) {
  loom_builder_t* builder = loom_raise_at(plan, input->block);
  loom_value_id_t* arguments = target->exits ? target->exits->arguments : NULL;
  if (!arguments) {
    return loom_raise_emit_tuple(plan, target, input->values, input->cause,
                                 returning, input->location);
  }
  for (uint16_t i = 0; i < target->count; ++i) {
    const uint16_t ordinal = target->exits->slots[i].ordinals[returning];
    if (ordinal != UINT16_MAX) {
      arguments[i] = input->values[ordinal];
      continue;
    }
    // Only the other destination observes this slot.
    const loom_type_t type =
        loom_module_value_type(plan->module, target->fields[i]);
    loom_op_t* empty = NULL;
    if (loom_type_is_error(type)) {
      IREE_RETURN_IF_ERROR(
          loom_error_none_build(builder, input->location, &empty));
      arguments[i] = loom_error_none_result(empty);
    } else if (loom_type_is_reference(type)) {
      IREE_RETURN_IF_ERROR(
          loom_ref_null_build(builder, type, input->location, &empty));
      arguments[i] = loom_ref_null_result(empty);
    } else if (loom_type_is_buffer(type)) {
      IREE_RETURN_IF_ERROR(
          loom_buffer_null_build(builder, type, input->location, &empty));
      arguments[i] = loom_buffer_null_result(empty);
    } else {
      const loom_scalar_type_t scalar = loom_type_element_type(type);
      const loom_value_facts_t zero =
          loom_scalar_type_is_float(scalar)
              ? loom_value_facts_exact_float(scalar, 0)
              : loom_value_facts_exact_i64(0);
      IREE_RETURN_IF_ERROR(loom_constant_build(builder, zero, type,
                                               input->location, &arguments[i]));
    }
  }
  return loom_raise_emit_tuple(plan, target, arguments, input->cause, returning,
                               input->location);
}

static iree_status_t loom_finally_restore(
    loom_raise_plan_t* plan, const loom_raise_destination_t* target,
    bool returning, loom_location_id_t location,
    const loom_value_id_t** out_values) {
  *out_values = target->fields;
  if (!target->exits->arguments) {
    return iree_ok_status();
  }
  loom_finally_arm_t* arm = &target->exits->arms[returning];
  for (uint16_t i = 0; i < target->count; ++i) {
    const loom_value_id_t value = target->fields[i];
    const uint16_t ordinal = target->exits->slots[i].ordinals[returning];
    if (ordinal != UINT16_MAX) {
      arm->values[ordinal] = value;
      continue;
    }
    // Even an owned null requires a transfer or release on every path.
    // The corresponding owner is live only on the opposite path.
    IREE_RETURN_IF_ERROR(
        loom_raise_discard_owner(&plan->rewriter.builder, value, location));
  }
  *out_values = arm->values;
  return iree_ok_status();
}

static iree_status_t loom_raise_continue(loom_raise_plan_t* plan,
                                         loom_raise_scope_t* scope,
                                         const loom_value_id_t* fields,
                                         loom_location_id_t location) {
  loom_op_t* branch = NULL;
  return loom_cfg_br_build(&plan->rewriter.builder, scope->blocks.join, fields,
                           scope->blocks.join->arg_count, location, &branch);
}

// Cleanup completed normally. Resume the pending transfer. A transparent
// forwarder returns the entire tuple, including the cause, without a test.
static iree_status_t loom_raise_resume(loom_raise_plan_t* plan,
                                       loom_raise_scope_t* scope,
                                       loom_location_id_t location) {
  const loom_raise_destination_t* target = &scope->finally;
  const loom_value_id_t* fields = target->fields;
  const loom_value_id_t cause =
      target->pending ? fields[target->count] : LOOM_VALUE_ID_INVALID;
  if (scope->blocks.returns && !target->exits &&
      (!target->pending || scope->outer.raised == scope->outer.returned)) {
    return loom_raise_emit(plan, scope->outer.returned, fields, cause, true,
                           location);
  }
  if (!scope->blocks.returns && !scope->yields) {
    return loom_raise_transfer(plan, scope->outer.raised, cause, location);
  }
  loom_region_t* region = target->entry->parent_region;
  if (target->pending) {
    loom_block_t* success = NULL;
    IREE_RETURN_IF_ERROR(loom_raise_block(plan, region, &success));
    IREE_RETURN_IF_ERROR(loom_raise_test(plan, scope->outer.raised, fields,
                                         target->count, success, location));
  }
  if (!scope->blocks.returns) {
    return loom_raise_continue(plan, scope, fields, location);
  }
  if (scope->yields) {
    loom_block_t* returning = NULL;
    loom_block_t* yielding = NULL;
    IREE_RETURN_IF_ERROR(loom_raise_block(plan, region, &returning));
    IREE_RETURN_IF_ERROR(loom_raise_block(plan, region, &yielding));
    loom_op_t* branch = NULL;
    IREE_RETURN_IF_ERROR(loom_cfg_cond_br_build(
        &plan->rewriter.builder, fields[target->count + target->pending],
        returning, yielding, location, &branch));
    loom_raise_at(plan, yielding);
    IREE_RETURN_IF_ERROR(
        loom_finally_restore(plan, target, false, location, &fields));
    IREE_RETURN_IF_ERROR(loom_raise_continue(plan, scope, fields, location));
    loom_raise_at(plan, returning);
  }
  if (target->exits) {
    IREE_RETURN_IF_ERROR(
        loom_finally_restore(plan, target, true, location, &fields));
    const loom_raise_function_t* function =
        &plan->functions[scope->source->caller];
    if (scope->yields && scope->returns_to_caller && function->returned_facts) {
      IREE_RETURN_IF_ERROR(loom_scf_cfg_refine_return(
          &plan->rewriter.builder, plan->pass->arena, function->exit.fields,
          function->exit.count, function->returned_facts, location, &fields));
    }
  }
  return loom_raise_emit(plan, scope->outer.returned, fields,
                         LOOM_VALUE_ID_INVALID, true, location);
}

static iree_status_t loom_finally_record_release(
    loom_raise_plan_t* plan, loom_finally_exits_t* exits,
    loom_finally_release_t release) {
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      plan->pass->arena, exits->release_count, exits->release_count + 1,
      sizeof(*exits->releases), &exits->release_capacity,
      (void**)&exits->releases));
  exits->releases[exits->release_count++] = release;
  return iree_ok_status();
}

static int loom_finally_compare_releases(const void* lhs, const void* rhs) {
  const loom_value_id_t a = ((const loom_finally_release_t*)lhs)->value;
  const loom_value_id_t b = ((const loom_finally_release_t*)rhs)->value;
  return (a > b) - (a < b);
}

// A nested return and the raise cancelling it may both visit another
// finally. Keep its captures live until the paths separate. Even if every
// nested return was cancelled, a yielding path may still need the owner.
static iree_status_t loom_finally_retire_captures(loom_raise_plan_t* plan,
                                                  loom_raise_scope_t* scope,
                                                  loom_finally_exits_t* exits) {
  loom_builder_t* builder = &plan->rewriter.builder;
  const loom_finally_arm_t* arm = &exits->arms[1];
  iree_host_size_t inherited = 0;
  for (iree_host_size_t i = 0; i < exits->release_count; ++i) {
    const loom_finally_release_t r = exits->releases[i];
    const bool captured =
        scope->blocks.returns
            ? arm->values && arm->values[r.ordinal] == r.value
            : loom_finally_can_capture_owner(plan, scope, r.value);
    if (captured) {
      exits->releases[inherited++] = r;
    } else {
      loom_builder_set_before(builder, r.before);
      IREE_RETURN_IF_ERROR(
          loom_raise_discard_owner(builder, r.value, r.before->location));
    }
  }
  exits->release_count = inherited;
  if (scope->releases_owners && arm->values) {
    for (uint16_t i = 0; i < arm->count; ++i) {
      // Before restore only dominating captures are available.
      const loom_value_id_t value = arm->values[i];
      if (value != LOOM_VALUE_ID_INVALID &&
          loom_ref_type_isa(loom_module_value_type(plan->module, value))) {
        IREE_RETURN_IF_ERROR(loom_finally_record_release(
            plan, exits,
            (loom_finally_release_t){.value = value, .ordinal = i}));
      }
    }
  }
  if (!exits->release_count) {
    return iree_ok_status();
  }
  // Several nested exits can cancel a return of the same owner.
  if (inherited && exits->release_count > 1) {
    qsort(exits->releases, exits->release_count, sizeof(*exits->releases),
          loom_finally_compare_releases);
  }
  // Both a pending raise and a new cleanup raise leave via this edge.
  const loom_location_id_t location = scope->source->op->location;
  loom_raise_destination_t* outer = scope->outer.raised;
  loom_raise_destination_t* escape = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(plan->pass->arena, sizeof(*escape), (void**)&escape));
  *escape = (loom_raise_destination_t){0};
  IREE_RETURN_IF_ERROR(loom_raise_block(
      plan, scope->finally.entry->parent_region, &escape->failure));
  loom_raise_at(plan, escape->failure);
  loom_value_id_t cause = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
      builder, escape->failure, loom_type_error(), &cause));
  IREE_RETURN_IF_ERROR(loom_raise_transfer(plan, outer, cause, location));
  loom_op_t* before = escape->failure->last_op;
  scope->outer.raised = escape;
  for (iree_host_size_t i = 0; i < exits->release_count; ++i) {
    loom_finally_release_t r = exits->releases[i];
    if (i && exits->releases[i - 1].value == r.value) {
      continue;
    }
    if (outer->exits) {
      r.before = before;
      IREE_RETURN_IF_ERROR(loom_finally_record_release(plan, outer->exits, r));
    } else {
      loom_builder_set_before(builder, before);
      IREE_RETURN_IF_ERROR(
          loom_raise_discard_owner(builder, r.value, location));
    }
  }
  return iree_ok_status();
}

// Nested cleanup can replace an early return with an unconditional raise.
// Only arrivals that still reach this cleanup decide which payload it needs.
static iree_status_t loom_finally_finish(loom_raise_plan_t* plan,
                                         loom_raise_scope_t* scope) {
  loom_raise_destination_t* target = &scope->finally;
  loom_finally_exits_t* exits = target->exits;
  scope->blocks.returns = exits->arms[1].inputs != NULL;
  scope->yields = exits->arms[0].inputs != NULL;
  const bool carries_fields = scope->blocks.resume || scope->releases_owners;
  if (scope->blocks.returns && carries_fields) {
    target->selects_return = scope->yields && scope->blocks.resume;
    IREE_RETURN_IF_ERROR(loom_finally_plan(plan, scope));
  } else {
    target->exits = NULL;
    const loom_block_t* join = scope->blocks.join;
    IREE_RETURN_IF_ERROR(loom_raise_bind_fields(
        plan, scope, join->arg_ids,
        scope->yields && carries_fields ? join->arg_count : 0));
  }
  if (loom_pass_has_error_diagnostics(plan->pass)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_finally_retire_captures(plan, scope, exits));
  if (scope->abandoned.failure) {
    IREE_RETURN_IF_ERROR(loom_finally_abandon(plan, scope));
  }
  if (target->failure) {
    IREE_RETURN_IF_ERROR(
        loom_raise_failure_tuple(plan, target, scope->source->op->location));
  }
  for (unsigned side = 0; side < 2; ++side) {
    for (const loom_finally_input_t* input = exits->arms[side].inputs; input;
         input = input->next) {
      IREE_RETURN_IF_ERROR(loom_finally_send(plan, target, input, side != 0));
    }
  }
  return iree_ok_status();
}

// Local arm yields belong to the frontier that moves them. Complete the
// scope after its children have supplied all nonlocal exits to this one.
static iree_status_t loom_raise_finish_scope(loom_raise_plan_t* plan,
                                             loom_raise_scope_t* scope) {
  for (unsigned i = 0; i < IREE_ARRAYSIZE(scope->blocks.yields); ++i) {
    loom_op_t* op = scope->blocks.yields[i];
    if (!op) {
      continue;
    }
    loom_builder_set_before(&plan->rewriter.builder, op);
    if (scope->blocks.cleanup) {
      IREE_RETURN_IF_ERROR(
          loom_raise_emit(plan, &scope->finally, loom_op_const_operands(op),
                          LOOM_VALUE_ID_INVALID, false, op->location));
    } else {
      IREE_RETURN_IF_ERROR(loom_raise_continue(
          plan, scope, loom_op_const_operands(op), op->location));
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(&plan->rewriter, op));
  }
  if (scope->finally.exits) {
    IREE_RETURN_IF_ERROR(loom_finally_finish(plan, scope));
    if (loom_pass_has_error_diagnostics(plan->pass)) {
      return iree_ok_status();
    }
  }
  loom_op_t* resume = scope->blocks.resume;
  if (resume) {
    loom_builder_set_before(&plan->rewriter.builder, resume);
    IREE_RETURN_IF_ERROR(loom_raise_resume(plan, scope, resume->location));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(&plan->rewriter, resume));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Calls and exits
//===----------------------------------------------------------------------===//

// An immediate return can select/reorder results or forward an already
// available scalar (e.g., one specialized by boundary refinement). Never
// move an unrelated owner onto the failure path.
static bool loom_raise_forwards(const loom_module_t* module,
                                const loom_op_t* call, const loom_op_t* exit) {
  const loom_value_id_t* values = loom_op_const_operands(exit);
  for (uint16_t i = 0; i < exit->operand_count; ++i) {
    const loom_value_t* value = loom_module_value(module, values[i]);
    if (!loom_value_is_block_arg(value) && loom_value_def_op(value) == call) {
      continue;
    }
    if (!loom_type_is_scalar(loom_module_value_type(module, values[i]))) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_raise_return(loom_raise_plan_t* plan,
                                       loom_raise_destination_t* destination,
                                       loom_op_t* op, loom_value_id_t cause) {
  loom_builder_set_before(&plan->rewriter.builder, op);
  IREE_RETURN_IF_ERROR(loom_raise_emit(plan, destination,
                                       loom_op_const_operands(op), cause, true,
                                       op->location));
  return loom_rewriter_erase(&plan->rewriter, op);
}

static iree_status_t loom_raise_call(loom_raise_plan_t* plan,
                                     loom_raise_function_t* caller,
                                     const loom_error_site_t* site) {
  const loom_raise_function_t* callee = &plan->functions[site->callee];
  if (!loom_raise_has_result(&callee->exit)) {
    // A private definition proved unable to raise. Its qualified callers
    // may have kept an observable effect solely for the old contract.
    loom_callable_effects_bind(plan->module, site->op);
    return iree_ok_status();
  }
  if (!loom_func_call_isa(site->op)) {
    return loom_raise_unsupported(
        plan, site->op,
        IREE_SV("only direct func.call supports a raised result"));
  }
  if (callee->exit.pending && site->op->parent_op != caller->function.op) {
    return loom_raise_unsupported(
        plan, site->op,
        IREE_SV("the enclosing region must be lowered to the function CFG"));
  }
  loom_call_like_t source = loom_call_like_cast(plan->module, site->op);
  loom_op_t* call = NULL;
  IREE_RETURN_IF_ERROR(loom_raise_append(plan, site->op,
                                         source.vtable->result_flags_attr_index,
                                         callee->flags, &call));
  // Every return of a reserved field is error.none. Verification can
  // establish this from the visible body, even after serialization.
  if (callee->exit.reserved) {
    return iree_ok_status();
  }
  const loom_raise_route_t route = loom_raise_route(plan, caller, site->clause);
  const loom_value_id_t cause = loom_op_const_results(call)[callee->exit.count];
  loom_op_t* exit = call->parent_block->last_op;
  if (!route.returned->exits && route.returned->pending &&
      loom_func_return_isa(exit) &&
      exit->operand_count == route.returned->count) {
    const bool forward = route.raised == route.returned &&
                         call->next_op == exit &&
                         loom_raise_forwards(plan->module, call, exit);
    // In a tested continuation this same value is known empty. Returning
    // it instead of a new error.none lets identical exits merge after IPO
    // removes the last intervening computation and its ordinary results.
    IREE_RETURN_IF_ERROR(loom_raise_return(plan, route.returned, exit, cause));
    if (forward) {
      return iree_ok_status();
    }
  }
  // Reverse lexical site order moves an already split continuation, so a
  // straight line of calls does not repeatedly copy the rest of the block.
  loom_block_t* success = NULL;
  IREE_RETURN_IF_ERROR(
      loom_raise_block(plan, call->parent_block->parent_region, &success));
  while (call->next_op) {
    IREE_RETURN_IF_ERROR(loom_rewriter_move_to_block_end(
        &plan->rewriter, call->next_op, success, call->parent_op));
  }
  loom_raise_at(plan, call->parent_block);
  return loom_raise_test(plan, route.raised, loom_op_const_results(call),
                         callee->exit.count, success, call->location);
}

static iree_status_t loom_raise_exit(loom_raise_plan_t* plan,
                                     loom_raise_function_t* function,
                                     const loom_error_site_t* site) {
  loom_op_t* op = site->op;
  if (function->lower_body && op->parent_op != function->function.op) {
    return loom_raise_unsupported(
        plan, op,
        IREE_SV("the enclosing region must be lowered to the function CFG"));
  }
  const loom_raise_route_t route =
      loom_raise_route(plan, function, site->clause);
  loom_builder_set_before(&plan->rewriter.builder, op);
  if (loom_func_return_isa(op)) {
    if (!route.returned->entry && !loom_raise_has_result(route.returned)) {
      return iree_ok_status();
    }
    return loom_raise_return(plan, route.returned, op, LOOM_VALUE_ID_INVALID);
  } else if (loom_scf_throw_isa(op)) {
    loom_value_id_t cause = loom_scf_throw_cause(op);
    if (site->checks_cause) {
      loom_op_t* checked = NULL;
      IREE_RETURN_IF_ERROR(loom_error_require_build(
          &plan->rewriter.builder, cause, op->location, &checked));
      cause = loom_error_require_result(checked);
    }
    IREE_RETURN_IF_ERROR(
        loom_raise_transfer(plan, route.raised, cause, op->location));
  } else {
    return loom_raise_unsupported(
        plan, op,
        IREE_SV("only direct source functions support a raised result"));
  }
  return loom_rewriter_erase(&plan->rewriter, op);
}

static iree_status_t loom_raise_expand(loom_raise_plan_t* plan) {
  const iree_host_size_t count = plan->module->symbols.count;
  // The SCF frontier still sees the original call and return types when
  // capturing loop facts. No callee-dependent pass runs during expansion.
  for (loom_symbol_id_t i = 0; i < count; ++i) {
    loom_raise_function_t* function = &plan->functions[i];
    if (!function->lower_body) {
      continue;
    }
    if (!loom_func_def_isa(function->function.op)) {
      return loom_raise_unsupported(
          plan, function->function.op,
          IREE_SV("only direct source functions support a raised result"));
    }
    loom_value_fact_table_t* source_facts = NULL;
    if (function->project_integers || function->needs_loop_facts) {
      IREE_RETURN_IF_ERROR(loom_raise_capture_facts(plan, i, &source_facts));
    }
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_expand(
        plan->pass, plan->module, function->function, plan, source_facts));
    if (loom_pass_has_error_diagnostics(plan->pass)) {
      return iree_ok_status();
    }
  }
  for (loom_symbol_id_t i = 0; i < count; ++i) {
    loom_raise_function_t* f = &plan->functions[i];
    loom_op_t* op = plan->module->symbols.entries[i].defining_op;
    if (op && loom_func_decl_isa(op) && loom_func_decl_has_raise_contract(op)) {
      // Even an import with no surviving callers has a fixed ABI.
      f->function = loom_func_like_cast(plan->module, op);
      f->exit.pending = true;
    }
    if (f->lower_body || loom_func_like_declares_throws(f->function)) {
      IREE_RETURN_IF_ERROR(loom_raise_define(plan, i));
    }
  }
  for (uint32_t i = 0; i < plan->scope_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_raise_bind_scope(plan, &plan->scopes[i]));
    if (loom_pass_has_error_diagnostics(plan->pass)) {
      return iree_ok_status();
    }
  }
  for (iree_host_size_t i = count; i > 0; --i) {
    loom_raise_function_t* f = &plan->functions[i - 1];
    // Callers of a reserved export only change their call signature.
    // Other calls must split before saving the predecessors of nonlocal exits.
    for (const loom_error_site_t* site = plan->sites.callers[i - 1];
         site && !loom_pass_has_error_diagnostics(plan->pass);
         site = site->previous) {
      if (site->callee == LOOM_SYMBOL_ID_INVALID ||
          (site->op->flags & LOOM_OP_FLAG_DEAD)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_raise_call(plan, f, site));
    }
    if (!f->lower_body && !f->exit.reserved) {
      continue;
    }
    for (const loom_error_site_t* site = plan->sites.callers[i - 1];
         site && !loom_pass_has_error_diagnostics(plan->pass);
         site = site->previous) {
      if (site->callee != LOOM_SYMBOL_ID_INVALID ||
          (site->op->flags & LOOM_OP_FLAG_DEAD)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_raise_exit(plan, f, site));
    }
  }
  loom_finally_index_owners(plan);
  for (uint32_t i = plan->scope_count;
       i && !loom_pass_has_error_diagnostics(plan->pass); --i) {
    loom_raise_scope_t* scope = &plan->scopes[i - 1];
    if (scope->source->enclosing) {
      loom_raise_scope_t* parent =
          &plan->scopes[scope->source->enclosing->scope->ordinal];
      parent->last_scope = iree_max(parent->last_scope, scope->last_scope);
    }
    IREE_RETURN_IF_ERROR(loom_raise_finish_scope(plan, scope));
  }
  return iree_ok_status();
}

iree_status_t loom_expand_raises_run(loom_pass_t* pass, loom_module_t* module) {
  if (!module->may_have_throws && !module->may_have_ordered_regions) {
    return iree_ok_status();
  }
  loom_raise_plan_t plan = {.pass = pass, .module = module};
  IREE_RETURN_IF_ERROR(loom_raise_capture(&plan));
  if (loom_pass_has_error_diagnostics(pass)) {
    return iree_ok_status();
  }
  loom_rewriter_initialize(&plan.rewriter, module, pass->arena);
  iree_status_t status = loom_raise_expand(&plan);
  if (plan.rewriter.flags & LOOM_REWRITER_FLAG_CHANGED) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    loom_pass_mark_changed(pass);
  }
  loom_rewriter_deinitialize(&plan.rewriter);
  return status;
}
