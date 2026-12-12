// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdio.h>
#include <stdlib.h>

#include "iree/async/proactor.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/tooling/flags.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/tooling/cli/help.h"
#include "loom/tools/loom-router/configuration.h"
#include "loom/tools/loom-router/router.h"
#include "loom/tools/loom-serve/signals.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

IREE_FLAG(string, config, "",
          "Router configuration JSON: listen address, placement policy and the "
          "loom-serve instances to route between.");

static iree_status_t loom_router_main_ready(
    loom_serve_http_listener_t* listener,
    const loom_router_configuration_t* configuration) {
  char storage[IREE_ASYNC_ADDRESS_MAX_FORMAT_LENGTH];
  iree_string_view_t address;
  IREE_RETURN_IF_ERROR(
      iree_async_address_format(loom_serve_http_listener_address(listener),
                                sizeof(storage), storage, &address));
  loom_output_stream_t stream;
  loom_output_stream_for_file(stderr, &stream);
  IREE_RETURN_IF_ERROR(loom_output_stream_write_cstring(
      &stream, "{\"event\":\"ready\",\"address\":"));
  IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(&stream, address));
  IREE_RETURN_IF_ERROR(loom_output_stream_write_format(
      &stream, ",\"instances\":%zu}\n", configuration->instance_count));
  if (fflush(stderr) != 0) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "failed to flush router readiness record");
  }
  return iree_ok_status();
}

static void loom_router_main_shutdown_requested(void* user_data,
                                                iree_async_signal_t signal) {
  loom_serve_http_server_request_stop(user_data);
}

static int loom_router_main_agents_markdown(void) {
  return fputs(
             "# loom-router\n\n"
             "Routes OpenAI-compatible HTTP requests across several "
             "loom-serve processes. A conversation stays on the instance "
             "holding its prefix; sessions and checkpoints stay on the "
             "instance that holds them; requests only reach instances serving "
             "their model.\n\n"
             "```sh\n"
             "loom-router --config=router.json\n"
             "curl http://127.0.0.1:8000/router/status\n"
             "```\n\n"
             "```json\n"
             "{\n"
             "  \"listen\": \"127.0.0.1:8000\",\n"
             "  \"instances\": [\n"
             "    {\"name\": \"a\", \"address\": \"127.0.0.1:8001\", "
             "\"models\": [\"tp0\"]},\n"
             "    {\"name\": \"b\", \"address\": \"127.0.0.1:8002\"}\n"
             "  ]\n"
             "}\n"
             "```\n\n"
             "Optional fields: `max_skew`, `reprefill_tokens`, "
             "`affinity_capacity`, `timeout_ms`, `cooloff_ms`, "
             "`probe_interval_ms`, `token_scale`, `connections`, and "
             "per-instance `weight`. Each instance is probed at `/v1/status` "
             "for health, readiness and queued/active/held requests.\n",
             stdout) == EOF
             ? EXIT_FAILURE
             : EXIT_SUCCESS;
}

int main(int argc, char** argv) {
  iree_flags_set_usage(
      "loom-router",
      "Routes HTTP requests across loom-serve instances.\n"
      "\n"
      "Usage:\n"
      "  loom-router --config=router.json\n"
      "  loom-router --agents_md\n"
      "\n"
      "The configuration names the listen address, the placement policy and\n"
      "each instance's address, models and weight. GET /router/status reports\n"
      "the router's view of every instance.\n");
  for (int i = 1; i < argc; ++i) {
    if (loom_tooling_cli_is_agents_markdown_arg(argv[i])) {
      return loom_router_main_agents_markdown();
    }
  }
  loom_tooling_cli_set_default_help_filter();
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  if (argc > 1) {
    fprintf(stderr, "Unexpected positional argument '%s'; use --config=path.\n",
            argv[1]);
    return EXIT_FAILURE;
  }
  if (!FLAG_config[0]) {
    fprintf(stderr, "--config=path is required.\n");
    return EXIT_FAILURE;
  }
  const iree_allocator_t host_allocator = iree_allocator_system();
  loom_router_configuration_t configuration = {0};
  iree_status_t status = loom_router_configuration_load(
      iree_make_cstring_view(FLAG_config), host_allocator, &configuration);
  if (iree_status_is_ok(status)) {
    status = iree_async_signal_block_default();
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_signal_ignore_broken_pipe();
  }
  iree_async_proactor_pool_t* proactor_pool = NULL;
  loom_serve_http_server_t* server = NULL;
  loom_router_t* router = NULL;
  loom_serve_signals_t* signals = NULL;
  loom_serve_http_listener_t* listener = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_async_proactor_pool_create(
        1, NULL, iree_async_proactor_pool_options_default(), host_allocator,
        &proactor_pool);
  }
  if (iree_status_is_ok(status)) {
    loom_serve_http_server_options_t options =
        loom_serve_http_server_options_default();
    options.connection_capacity = configuration.connections;
    status = loom_serve_http_server_allocate(proactor_pool, &options,
                                             host_allocator, &server);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_router_allocate(&configuration, server, host_allocator, &router);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_signals_allocate(
        proactor_pool,
        (iree_async_signal_callback_t){loom_router_main_shutdown_requested,
                                       server},
        host_allocator, &signals);
  }
  if (iree_status_is_ok(status)) {
    loom_serve_http_listener_options_t options =
        loom_serve_http_listener_options_default();
    options.address = configuration.listen;
    options.backlog = (int)configuration.connections;
    status = loom_serve_http_listener_allocate(server, &options, host_allocator,
                                               &listener);
  }
  if (iree_status_is_ok(status)) {
    status = loom_router_main_ready(listener, &configuration);
  }
  if (iree_status_is_ok(status)) {
    status = loom_router_run(router);
  }
  loom_serve_signals_free(signals);
  status = iree_status_join(status, loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  loom_router_free(router);
  iree_async_proactor_pool_release(proactor_pool);
  loom_router_configuration_deinitialize(&configuration);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
