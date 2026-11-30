// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/execution/hal/parameter_bank.h"

#include <string.h>

#include "iree/hal/buffer_view_util.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/parameter/weights.h"
#include "loom/runtime/program/jit.h"

struct loom_run_hal_parameter_loader_t {
  // Resources retained independently of the borrowing testbench context.
  loom_run_hal_runtime_t runtime;
  // One shared worker and compiler environment for this product's cold setup.
  loom_runtime_host_t* host;
  // Bounded transient preparation storage, independent of retained inputs.
  loom_runtime_workspace_t* workspace;
  // Allocator owning this loader and transient source descriptors.
  iree_allocator_t host_allocator;
  // Current setup, retained if destruction fails. At most one load is active.
  loom_runtime_weights_t* weights;
  // Current immutable source catalog, independent of target/oracle values.
  loom_runtime_parameter_sources_t* sources;
  // Policy and preparer compiler, retained until current weights retire.
  loom_runtime_jit_t* jit;
  // Compiler evidence borrowed by jit until its final release.
  loom_runtime_compilation_report_t report;
  // Target policy copied from the subject, also applied to weight preparers.
  loomc_sanitizer_options_t sanitizer;
  // Distinguishes the default policy from an explicitly supplied descriptor.
  bool has_sanitizer;
};

static iree_status_t loom_run_hal_parameter_loader_retire(
    loom_run_hal_parameter_loader_t* loader) {
  if (loader->weights) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_weights_await_retirement(loader->weights));
    IREE_RETURN_IF_ERROR(loom_runtime_weights_free(loader->weights));
    loader->weights = NULL;
  }
  loom_runtime_jit_release(loader->jit);
  loader->jit = NULL;
  loom_runtime_parameter_sources_release(loader->sources);
  loader->sources = NULL;
  return iree_ok_status();
}

iree_status_t loom_run_hal_parameter_loader_free(
    loom_run_hal_parameter_loader_t* loader) {
  if (!loader) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_run_hal_parameter_loader_retire(loader));
  loom_runtime_workspace_release(loader->workspace);
  loom_runtime_host_release(loader->host);
  iree_hal_queue_release(loader->runtime.dispatch_queue);
  iree_hal_queue_release(loader->runtime.transfer_queue);
  loom_run_hal_runtime_deinitialize(&loader->runtime);
  iree_allocator_free(loader->host_allocator, loader);
  return iree_ok_status();
}

iree_status_t loom_run_hal_parameter_loader_create(
    loom_run_hal_testbench_context_t* context,
    const loomc_sanitizer_options_t* sanitizer,
    loom_run_hal_parameter_loader_t** out_loader) {
  *out_loader = NULL;
  IREE_RETURN_IF_ERROR(loom_run_hal_testbench_context_ensure_runtime(context));
  loom_run_hal_parameter_loader_t* loader = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(context->host_allocator,
                                             sizeof(*loader), (void**)&loader));
  loader->host_allocator = context->host_allocator;
  if (sanitizer) {
    loader->sanitizer = *sanitizer;
    loader->has_sanitizer = true;
  }
  loader->runtime = context->runtime;
  iree_hal_device_retain(loader->runtime.device);
  iree_hal_device_group_retain(loader->runtime.device_group);
  iree_hal_queue_retain(loader->runtime.dispatch_queue);
  iree_hal_queue_retain(loader->runtime.transfer_queue);
  iree_hal_pool_retain(loader->runtime.device_pool);
  iree_hal_pool_retain(loader->runtime.staging_pool);
  const loomc_iree_hal_target_provider_t** providers = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      loader->host_allocator, context->target_route_count, sizeof(*providers),
      (void**)&providers);
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < context->target_route_count; ++i) {
      providers[i] = context->target_routes[i].provider;
    }
    const loom_runtime_compiler_options_t compiler = {
        .target_providers = providers,
        .target_provider_count = context->target_route_count,
        .target_environment = context->target_environment,
    };
    status = loom_runtime_host_create(1, NULL, &compiler,
                                      loader->host_allocator, &loader->host);
  }
  iree_allocator_free(loader->host_allocator, providers);
  if (iree_status_is_ok(status)) {
    const iree_hal_asan_pool_options_t no_asan = {0};
    const iree_hal_device_sanitizer_spec_t* device_sanitizer =
        iree_hal_device_spec_sanitizer(
            iree_hal_device_spec(loader->runtime.device));
    const iree_hal_asan_pool_options_t* asan =
        iree_any_bit_set(device_sanitizer->flags,
                         IREE_HAL_DEVICE_SANITIZER_FLAG_ASAN)
            ? &device_sanitizer->asan.pool_options
            : &no_asan;
    status = loom_runtime_workspace_create(
        loader->runtime.device_group, loader->runtime.device_pool, asan,
        loader->host_allocator, &loader->workspace);
  }
  if (iree_status_is_ok(status)) {
    *out_loader = loader;
  } else {
    status =
        iree_status_join(status, loom_run_hal_parameter_loader_free(loader));
  }
  return status;
}

static iree_status_t loom_run_hal_parameter_copy_contents(
    void* user_data, iree_byte_span_t contents) {
  const iree_hal_buffer_mapping_t* mapping = user_data;
  if (contents.data_length != mapping->contents.data_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter copy extent mismatch");
  }
  memcpy(contents.data, mapping->contents.data, contents.data_length);
  return iree_ok_status();
}

static iree_status_t loom_run_hal_parameter_copy(
    loom_run_hal_parameter_loader_t* loader,
    const loom_testbench_value_materializer_options_t* options,
    iree_hal_buffer_t* buffer, iree_device_size_t byte_length,
    iree_device_size_t alignment, iree_hal_buffer_view_t** out_view) {
  const iree_hal_dim_t shape = byte_length;
  const iree_hal_pool_host_access_t host_access =
      iree_hal_pool_query_host_access(options->target_pool);
  if (iree_all_bits_set(host_access.access, IREE_HAL_MEMORY_ACCESS_WRITE) &&
      iree_all_bits_set(host_access.modes, IREE_HAL_MAPPING_MODE_SCOPED)) {
    iree_hal_buffer_mapping_t mapping = {0};
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
        IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, byte_length, &mapping));
    iree_status_t status = iree_hal_buffer_view_generate(
        options->target_pool, alignment, 1, &shape,
        IREE_HAL_ELEMENT_TYPE_SINT_8, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
        loom_run_hal_parameter_copy_contents, &mapping, out_view);
    return iree_status_join(status, iree_hal_buffer_unmap_range(&mapping));
  }
  iree_hal_buffer_view_t* source_view = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_view_create(
      buffer, 1, &shape, IREE_HAL_ELEMENT_TYPE_SINT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, loader->host_allocator,
      &source_view));
  loom_testbench_value_materializer_options_t copy_options = *options;
  copy_options.min_alignment = alignment;
  copy_options.transfer_queue = loader->runtime.transfer_queue;
  iree_status_t status = loom_testbench_copy_buffer_view_to_target(
      &copy_options, source_view, out_view);
  iree_hal_buffer_view_release(source_view);
  return status;
}

iree_status_t loom_run_hal_parameter_loader_load(
    loom_run_hal_parameter_loader_t* loader, const loom_cmd_program_t* program,
    const loom_testbench_value_materializer_options_t* options,
    const loom_module_t* module,
    const loom_testbench_parameter_bank_source_plan_t* source,
    iree_device_size_t byte_length, iree_hal_buffer_view_t** out_view) {
  *out_view = NULL;
  if (source->root >= program->parameter_roots.count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "parameter root ordinal is out of range");
  }
  const loom_cmd_program_parameter_root_t root =
      loom_cmd_program_parameter_root_at(program, source->root);
  if (byte_length != root.required_byte_length || !options->target_pool ||
      !source->sources.count || iree_string_view_is_empty(source->policy)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter bank requires exact reflected extent, "
                            "sources, policy and target pool");
  }
  IREE_RETURN_IF_ERROR(loom_run_hal_parameter_loader_retire(loader));
  loom_model_file_t* files = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(loader->host_allocator, source->sources.count,
                                  sizeof(*files), (void**)&files));
  for (iree_host_size_t i = 0; i < source->sources.count; ++i) {
    files[i].path =
        loom_string_table_get(&module->strings, source->sources.values[i]);
  }
  const loom_model_file_list_t shards = {source->sources.count, files};
  const uint32_t ordinal = 0;
  const loom_runtime_preparation_parameter_t declaration = {
      .binding = root.fixed_buffer_index,
      .source_count = 1,
      .sources = &shards,
      .policy = source->policy,
      .source_ordinals = &ordinal,
  };
  const loom_runtime_sources_t sources = {
      .base_directory = IREE_SV("."),
      .count = 1,
      .values = &source->policy,
  };
  iree_status_t status = loom_runtime_parameter_sources_create(
      NULL, &sources, 1, &shards, loader->host_allocator, &loader->sources);
  if (iree_status_is_ok(status)) {
    memset(&loader->report, 0, sizeof(loader->report));
    status = loom_runtime_jit_create(
        loader->runtime.device, loader->runtime.dispatch_queue, loader->host,
        &sources, loader->has_sanitizer ? &loader->sanitizer : NULL,
        &loader->report, loader->host_allocator, &loader->jit);
  }
  iree_hal_buffer_t* buffer = NULL;
  const loom_runtime_weight_root_t selected = {program, root, &buffer};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_weights_allocate(
        loader->runtime.device, loader->runtime.transfer_queue,
        loader->runtime.dispatch_queue, loader->runtime.staging_pool, NULL,
        (loom_runtime_memory_geometry_t){0}, NULL, loader->workspace, 0, 1,
        &selected, loader->host_allocator, &loader->weights);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_runtime_weights_prepare(loader->weights, loader->host, loader->jit,
                                     IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
                                     &sources, &declaration, loader->sources);
  }
  if (iree_status_is_ok(status)) {
    // Reflected padding is not checkpoint content. Define it before activation
    // so independent realizations do not compare uninitialized bank gaps.
    iree_hal_buffer_mapping_t mapping = {0};
    status = iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
        IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, byte_length, &mapping);
    if (iree_status_is_ok(status)) {
      memset(mapping.contents.data, 0, mapping.contents.data_length);
      status = iree_hal_buffer_unmap_range(&mapping);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_weights_activate(loader->weights);
    // Even failed activation may have accepted producers. Join their ownership
    // before releasing the root or copying any successfully loaded data.
    status =
        iree_status_join(status, loom_runtime_weights_await(loader->weights));
  }
  if (iree_status_is_ok(status)) {
    const iree_device_size_t alignment =
        iree_max(root.minimum_alignment, options->min_alignment);
    status = loom_run_hal_parameter_copy(loader, options, buffer, byte_length,
                                         alignment, out_view);
  }
  iree_hal_buffer_release(buffer);
  status =
      iree_status_join(status, loom_run_hal_parameter_loader_retire(loader));
  iree_allocator_free(loader->host_allocator, files);
  if (!iree_status_is_ok(status)) {
    iree_hal_buffer_view_release(*out_view);
    *out_view = NULL;
  }
  return status;
}
