// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-serve/main.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#include "iree/async/proactor.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/device_event.h"
#include "iree/tooling/device_profiling.h"
#include "loom/serve/server/configuration.h"
#include "loom/serve/server/device_log.h"
#include "loom/serve/server/model_registration.h"
#include "loom/serve/server/router.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/tooling/cli/help.h"
#include "loom/tooling/io/device_output.h"
#include "loom/tooling/io/file.h"
#include "loom/tools/loom-serve/signals.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

IREE_FLAG_LIST(
    string, model,
    "Model card, serving deployment JSON, or directory containing model.json. "
    "Repeat to add models alongside any --model_catalog. Relative arguments "
    "use the working directory. Paths within each document use its directory.");
IREE_FLAG(string, model_catalog, "",
          "Managed deployment catalog from GET /v1/config. Read once at "
          "startup; may be combined with --model.");
IREE_FLAG(string, preset, "",
          "Named preset for a single --model card. Fetched cards retain their "
          "selected preset. Deployment documents select their own presets.");
IREE_FLAG(int32_t, model_capacity, 32,
          "Maximum registered models, including drained, failed and removing "
          "entries.");
IREE_FLAG_LIST(
    string, listen,
    "HTTP binding: IPv4 host:port, [IPv6]:port, or unix:path. "
    "Prefix an address with grants and @, e.g. telemetry@127.0.0.1:8080. "
    "Combine conversation, management, telemetry or API-only infer, "
    "manage, observe with +. Repeat for independent listeners.");
IREE_FLAG_LIST(string, http_allowed_origin,
               "Additional exact browser origin allowed for HTTP upgrades. "
               "Local same-origin dashboards and trusted Unix relays work "
               "without this flag. Repeat for named or cross-origin clients; "
               "this is not authentication or a CORS policy.");
IREE_FLAG(int32_t, connections, 64,
          "Maximum simultaneous HTTP connections across all listeners.");
IREE_FLAG(int32_t, held_requests, -1,
          "Requests held behind drained model gates; -1 uses half the "
          "connection capacity. Must be below connection capacity.");
IREE_FLAG(int32_t, request_body_bytes, 8 * 1024 * 1024,
          "Maximum HTTP request body bytes per connection.");
IREE_FLAG(int32_t, heartbeat_ms, 1000,
          "Per-model history heartbeat interval in milliseconds. "
          "Zero disables periodic records.");

static iree_status_t loom_serve_main_write_stderr(iree_string_view_t text) {
  if (fwrite(text.data, 1, text.size, stderr) != text.size ||
      fflush(stderr) != 0) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "failed to write to stderr (errno %d)", errno);
  }
  return iree_ok_status();
}

// A broken private destination cannot report its own failure. Publish only
// the operation and code and return the original status to the process owner.
static iree_status_t loom_serve_main_write_device_output(
    void* user_data, iree_string_view_t text) {
  iree_status_t status = loom_serve_main_write_stderr(text);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_server_record_error(
        user_data, IREE_SV("device diagnostic output stopped"),
        iree_status_code(status));
  }
  return status;
}

static iree_status_t loom_serve_main_ready(loom_serve_http_listener_t* listener,
                                           iree_host_size_t model_count) {
  char storage[IREE_ASYNC_ADDRESS_MAX_FORMAT_LENGTH];
  iree_string_view_t address;
  IREE_RETURN_IF_ERROR(
      iree_async_address_format(loom_serve_http_listener_address(listener),
                                sizeof(storage), storage, &address));
  // Device reports can arrive during startup. Write the parent process's
  // readiness handshake in one piece, allowing six bytes per JSON escape.
  char record[6 * IREE_ASYNC_ADDRESS_MAX_FORMAT_LENGTH + 64];
  iree_string_builder_t builder;
  iree_string_builder_initialize_with_storage(record, sizeof(record), &builder);
  loom_output_stream_t stream;
  loom_output_stream_for_builder(&builder, &stream);
  IREE_RETURN_IF_ERROR(loom_output_stream_write_cstring(
      &stream, "{\"event\":\"ready\",\"address\":"));
  IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(&stream, address));
  IREE_RETURN_IF_ERROR(loom_output_stream_write_format(
      &stream, ",\"models\":%zu}\n", model_count));
  return loom_serve_main_write_stderr(iree_string_builder_view(&builder));
}

static void loom_serve_main_shutdown_requested(void* user_data,
                                               iree_async_signal_t signal) {
  loom_serve_http_server_request_stop(user_data);
}

// This section is appended to AGENTS.md. Keep it focused on operating the
// server, with one chat example and links to the per-service HTTP reference.
static int loom_serve_main_agents_markdown(void) {
  static const char kMarkdown[] =
      "## loom-serve\n"
      "\n"
      "Start an empty server on the local CPU with all three dashboard pages.\n"
      "\n"
      "```sh\n"
      "loom-serve --device=task --pool_backing=fixed \\\n"
      "  --listen=conversation+management+telemetry@127.0.0.1:8080\n"
      "```\n"
      "\n"
      "- Repeat `--model=path` for model directories, cards, or deployments.\n"
      "  Choose a device the model supports. For named devices and pools,\n"
      "  replace `--device` and `--pool_backing` with "
      "`--devices=devices.json`.\n"
      "  Run `loom-serve --help` for launch options.\n"
      "- Restrict access to trusted clients and load trusted models only.\n"
      "  The server executes model code and has no built-in authentication.\n"
      "- Use [Management](http://127.0.0.1:8080/dashboard/management) to\n"
      "  register, drain, reopen, or remove models. Save the catalog with\n"
      "  `GET /v1/config` and restore it with "
      "`--model_catalog=loom-models.json`.\n"
      "- Check `/readyz` for server availability. `/ready` succeeds once at\n"
      "  least one model accepts inference. Inspect `/v1/status` for loading\n"
      "  progress and errors, and `/v1/models` for models and capabilities.\n"
      "- Open [Telemetry](http://127.0.0.1:8080/dashboard/telemetry) to\n"
      "  monitor requests and memory use.\n"
      "- Stop with Ctrl-C and wait for the process to exit.\n"
      "\n"
      "### Try a chat request\n"
      "\n"
      "In another terminal, replace `scout` with the ID of a ready text model\n"
      "from `/v1/models`.\n"
      "\n"
      "```sh\n"
      "curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \\\n"
      "  -H 'Content-Type: application/json' \\\n"
      "  -d '{\"model\":\"scout\",\"messages\":["
      "{\"role\":\"user\",\"content\":\"Hi\"}]}'\n"
      "```\n"
      "\n"
      "### Serving guides\n"
      "\n"
      "- [Launch options](https://rocm.github.io/hrx-system/loom/serving/)\n"
      "- [Fetch and serve a model](https://rocm.github.io/hrx-system/"
      "loom/serving/workflows/fetch-and-serve/)\n"
      "- [Administer the server](https://rocm.github.io/hrx-system/"
      "loom/serving/workflows/operate-model-server/)\n"
      "- [Update models live](https://rocm.github.io/hrx-system/"
      "loom/serving/workflows/live-model-development/)\n"
      "- [Text generation](https://rocm.github.io/hrx-system/"
      "loom/serving/http-profiles/#text-generation)\n"
      "- [Image generation](https://rocm.github.io/hrx-system/"
      "loom/serving/http-profiles/#image-generation)\n"
      "- [Embeddings](https://rocm.github.io/hrx-system/"
      "loom/serving/http-profiles/#embeddings)\n"
      "- [Finite decisions](https://rocm.github.io/hrx-system/"
      "loom/serving/http-profiles/#finite-decisions)\n"
      "- [Speech synthesis](https://rocm.github.io/hrx-system/"
      "loom/serving/http-profiles/#speech-synthesis)\n"
      "- [Audio transcription](https://rocm.github.io/hrx-system/"
      "loom/serving/http-profiles/#audio-transcription)\n";
  return fputs(kMarkdown, stdout) == EOF ? EXIT_FAILURE : EXIT_SUCCESS;
}

static int loom_serve_main_version(
    const loom_serve_build_identity_t* build_identity) {
  return fprintf(stdout, "loom-serve %.*s (commit %.*s)\n",
                 (int)build_identity->version_length, build_identity->version,
                 (int)build_identity->commit_length, build_identity->commit) < 0
             ? EXIT_FAILURE
             : EXIT_SUCCESS;
}

static iree_status_t loom_serve_main_load_model(
    iree_string_view_t path, iree_string_view_t preset,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_configuration) {
  bool is_directory = false;
  IREE_RETURN_IF_ERROR(
      loom_tooling_file_path_is_directory(path, host_allocator, &is_directory));
  char* document_path = NULL;
  if (is_directory) {
    IREE_RETURN_IF_ERROR(loom_tooling_file_path_join(
        path, IREE_SV("model.json"), host_allocator, &document_path));
    path = iree_make_cstring_view(document_path);
  }
  iree_status_t status = loom_serve_model_configuration_load(
      path, preset, host_allocator, out_configuration);
  iree_allocator_free(host_allocator, document_path);
  return status;
}

int loom_serve_main(int argc, char** argv,
                    const loom_serve_configuration_t* configuration) {
  static char usage[4096];
  const int usage_length = snprintf(
      usage, sizeof(usage),
      "loom-serve %.*s (commit %.*s)\n"
      "\n"
      "Serves source-defined models over HTTP with shared devices and "
      "workers.\n"
      "\n"
      "Usage:\n"
      "  loom-serve --device=URI [--model=path ...] [options]\n"
      "  loom-serve --devices=devices.json [--model=path/deployment.json ...]\n"
      "  loom-serve --device=task --pool_backing=fixed "
      "--listen=127.0.0.1:8080\n"
      "  loom-serve --flagfile=serve.flags\n"
      "  loom-serve --version\n"
      "  loom-serve --agents_md\n"
      "\n"
      "Use one --device URI or --devices JSON containing named devices and "
      "pools.\n"
      "Omit --model to start empty and register models over HTTP. Startup and\n"
      "HTTP registration use the same JSON model document; .loom and .loombc\n"
      "programs are loaded at runtime. No model implementation is built in.\n"
      "Repeated --listen bindings can scope pages and API access. /v1/status "
      "reports model\n"
      "readiness; /v1/models lists prepared deployments and capabilities.\n"
      "HTTP and model loading assume trusted clients and source packages.\n",
      (int)configuration->build_identity.version_length,
      configuration->build_identity.version,
      (int)configuration->build_identity.commit_length,
      configuration->build_identity.commit);
  if (usage_length < 0 || (iree_host_size_t)usage_length >= sizeof(usage)) {
    fprintf(stderr, "loom-serve build identity exceeds help capacity.\n");
    return EXIT_FAILURE;
  }
  iree_flags_set_usage("loom-serve", usage);
  for (int i = 1; i < argc; ++i) {
    if (loom_tooling_cli_is_agents_markdown_arg(argv[i])) {
      return loom_serve_main_agents_markdown();
    }
    if (iree_string_view_equal(iree_make_cstring_view(argv[i]),
                               IREE_SV("--version"))) {
      return loom_serve_main_version(&configuration->build_identity);
    }
  }
  loom_tooling_cli_set_default_help_filter();
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  if (argc > 1) {
    fprintf(stderr,
            "Unexpected positional argument '%s'; use --model=path or "
            "--flagfile=path.\n",
            argv[1]);
    return EXIT_FAILURE;
  }
  if (FLAG_model_capacity < 1 || FLAG_connections < 1 ||
      FLAG_held_requests < -1 || FLAG_held_requests >= FLAG_connections ||
      FLAG_request_body_bytes < 1 || FLAG_heartbeat_ms < 0) {
    fprintf(stderr,
            "Provide positive model/connection/body capacities and nonnegative "
            "heartbeat interval; held_requests must be -1 or below "
            "connection capacity.\n");
    return EXIT_FAILURE;
  }
  const iree_allocator_t host_allocator = iree_allocator_system();
  const iree_flag_string_list_t bindings = FLAG_listen_list();
  const iree_string_view_t default_binding = IREE_SV("127.0.0.1:8080");
  const iree_host_size_t listener_count = bindings.count ? bindings.count : 1;
  const iree_string_view_t* addresses =
      bindings.count ? bindings.values : &default_binding;
  const iree_flag_string_list_t models = FLAG_model_list();
  loom_serve_model_configuration_t* configurations = NULL;
  iree_status_t status = iree_ok_status();
  if (FLAG_preset[0] && models.count != 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--preset requires exactly one --model card");
  }
  if (iree_status_is_ok(status) &&
      models.count > (iree_host_size_t)FLAG_model_capacity) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "startup models exceed model_capacity");
  }
  iree_host_size_t model_count = 0;
  if (iree_status_is_ok(status) && FLAG_model_catalog[0]) {
    status = loom_serve_model_catalog_load(
        iree_make_cstring_view(FLAG_model_catalog),
        (iree_host_size_t)FLAG_model_capacity - models.count, host_allocator,
        &model_count, &configurations);
  }
  if (iree_status_is_ok(status) && models.count) {
    status = iree_allocator_realloc_array(
        host_allocator, model_count + models.count, sizeof(*configurations),
        (void**)&configurations);
  }
  for (iree_host_size_t i = 0; i < models.count && iree_status_is_ok(status);
       ++i) {
    status = loom_serve_main_load_model(
        models.values[i], iree_make_cstring_view(FLAG_preset), host_allocator,
        &configurations[model_count]);
    if (iree_status_is_ok(status)) {
      ++model_count;
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_signal_block_default();
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_signal_ignore_broken_pipe();
  }
  loom_runtime_device_group_t* group = NULL;
  iree_hal_profiling_from_flags_t* profiling = NULL;
  loom_serve_device_configuration_t devices = {0};
  loom_serve_device_log_t* device_logs = NULL;
  loom_tooling_device_output_t* device_output = NULL;
  loom_runtime_host_t* host = NULL;
  loom_serve_http_server_t* server = NULL;
  loom_serve_http_listener_t** listeners = NULL;
  loom_serve_signals_t* signals = NULL;
  loom_serve_registry_t* registry = NULL;
  loom_serve_model_registration_options_t registration_options = {0};
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        host_allocator, listener_count, sizeof(*listeners), (void**)&listeners);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_host_create_from_flags(configuration->compiler_options,
                                               host_allocator, &host);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_device_configuration_initialize_from_flags(
        host_allocator, &devices);
  }
  // Drivers can publish before the first listener opens and after the router
  // joins. Keep their bindings and the shared history alive across both.
  if (iree_status_is_ok(status)) {
    loom_serve_http_server_options_t options =
        loom_serve_http_server_options_default();
    options.connection_capacity = (iree_host_size_t)FLAG_connections;
    options.allowed_origins = FLAG_http_allowed_origin_list();
    options.request_limits.body_byte_capacity =
        (iree_host_size_t)FLAG_request_body_bytes;
    status =
        loom_serve_http_server_allocate(loom_runtime_host_proactor_pool(host),
                                        &options, host_allocator, &server);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc_array(host_allocator, devices.count,
                                    sizeof(*device_logs), (void**)&device_logs);
  }
  if (iree_status_is_ok(status)) {
    const loom_output_stream_t stream = {
        .write = loom_serve_main_write_device_output, .user_data = server};
    status = loom_tooling_device_output_allocate(stream, host_allocator,
                                                 &device_output);
  }
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < devices.count; ++i) {
      device_logs[i] = (loom_serve_device_log_t){
          .server = server,
          .device_index = i,
          .details = loom_tooling_device_output_sink(device_output)};
      devices.options[i].event_sink =
          loom_serve_device_log_sink(&device_logs[i]);
    }
    status = loom_serve_device_group_allocate(
        host, configuration->driver_registry, &devices, host_allocator, &group,
        &profiling);
  }
  if (iree_status_is_ok(status)) {
    registration_options.device_group = group;
    registration_options.heartbeat_interval =
        (iree_duration_t)FLAG_heartbeat_ms * 1000000;
    status = loom_serve_registry_allocate(
        0, NULL, (iree_host_size_t)FLAG_model_capacity,
        loom_serve_model_registration_factory(&registration_options),
        host_allocator, &registry);
  }
  for (iree_host_size_t i = 0; i < model_count && iree_status_is_ok(status);
       ++i) {
    loom_serve_model_configuration_t* entry = &configurations[i];
    iree_host_size_t index = 0;
    status = loom_serve_registry_register(registry, entry, &index);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_signals_allocate(
        loom_runtime_host_proactor_pool(host),
        (iree_async_signal_callback_t){loom_serve_main_shutdown_requested,
                                       server},
        host_allocator, &signals);
  }
  for (iree_host_size_t i = 0; i < listener_count && iree_status_is_ok(status);
       ++i) {
    loom_serve_http_listener_options_t options =
        loom_serve_http_listener_options_default();
    options.backlog = FLAG_connections;
    status = loom_serve_http_listener_parse_binding(addresses[i], &options);
    if (iree_status_is_ok(status)) {
      status = loom_serve_http_listener_allocate(server, &options,
                                                 host_allocator, &listeners[i]);
    }
  }
  for (iree_host_size_t i = 0; i < listener_count && iree_status_is_ok(status);
       ++i) {
    status = loom_serve_main_ready(listeners[i], model_count);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_router_run(
        loom_runtime_host_executor(host), server, registry,
        (loom_serve_router_options_t){
            .request_quota = (iree_host_size_t)FLAG_connections,
            .resources = {.device_group = group,
                          .idle_policy_count = devices.pool_count,
                          .idle_policies = devices.idle,
                          .listener_count = listener_count,
                          .listeners = listeners},
            .holding_capacity = (iree_host_size_t)(FLAG_held_requests < 0
                                                       ? FLAG_connections / 2
                                                       : FLAG_held_requests)},
        host_allocator);
  }
  loom_serve_signals_free(signals);
  for (iree_host_size_t i = 0; listeners && i < listener_count; ++i) {
    status =
        iree_status_join(status, loom_serve_http_listener_free(listeners[i]));
  }
  iree_allocator_free(host_allocator, listeners);
  iree_status_t registry_status = loom_serve_registry_free(registry);
  bool retained_resources = !iree_status_is_ok(registry_status);
  status = iree_status_join(status, registry_status);
  // A failed platform release retains its parents until process exit. It does
  // not authorize destroying a shared device or invalidating borrowed names.
  if (!retained_resources) {
    status =
        iree_status_join(status, iree_hal_end_profiling_from_flags(profiling));
    iree_status_t group_status = loom_runtime_device_group_free(group);
    retained_resources = !iree_status_is_ok(group_status);
    status = iree_status_join(status, group_status);
  }
  if (!retained_resources) {
    iree_allocator_free(host_allocator, device_logs);
    status = iree_status_join(status,
                              loom_tooling_device_output_free(device_output));
    loom_serve_http_server_free(server);
    loom_serve_device_configuration_deinitialize(&devices);
    loom_runtime_host_release(host);
  }
  for (iree_host_size_t i = 0; configurations && i < model_count; ++i) {
    loom_serve_model_configuration_deinitialize(&configurations[i]);
  }
  iree_allocator_free(host_allocator, configurations);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
