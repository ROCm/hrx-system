// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/dashboard/assets.h"

#include "loom/serve/dashboard/etags.h"
#include "loom/serve/dashboard/files.h"
#include "loom/serve/server/http/response.h"

static const iree_file_toc_t* loom_serve_dashboard_lookup(
    iree_string_view_t name) {
  const iree_file_toc_t* files = loom_serve_dashboard_files_create();
  for (iree_host_size_t i = 0; i < loom_serve_dashboard_files_size(); ++i) {
    if (iree_string_view_equal(name, iree_make_cstring_view(files[i].name))) {
      return &files[i];
    }
  }
  return NULL;
}

// Only a positive RFC 9110 qvalue permits the compressed representation.
// Invalid weights cannot accidentally turn an explicit refusal into acceptance.
static bool loom_serve_dashboard_positive_quality(iree_string_view_t value) {
  if (!value.size || value.size > 5 ||
      (value.data[0] != '0' && value.data[0] != '1') ||
      (value.size > 1 && value.data[1] != '.')) {
    return false;
  }
  bool positive = value.data[0] == '1';
  for (iree_host_size_t i = 2; i < value.size; ++i) {
    const char digit = value.data[i];
    if (digit < '0' || digit > '9' || (value.data[0] == '1' && digit != '0')) {
      return false;
    }
    positive |= digit != '0';
  }
  return positive;
}

static bool loom_serve_dashboard_accepts_gzip(
    const loom_serve_http_request_t* request) {
  iree_string_view_t remaining;
  if (!loom_serve_http_request_lookup_header(
          request, IREE_SV("Accept-Encoding"), &remaining)) {
    return true;
  }
  // An explicit coding overrides '*'; a refusal wins among repeated entries.
  int gzip = -1;
  int wildcard = -1;
  while (remaining.size) {
    iree_string_view_t entry, coding, weight;
    iree_string_view_split(remaining, ',', &entry, &remaining);
    const bool has_weight =
        iree_string_view_split(entry, ';', &coding, &weight) >= 0;
    coding = iree_string_view_trim(coding);
    int* accepted = NULL;
    if (iree_string_view_equal_case(coding, IREE_SV("gzip")) ||
        iree_string_view_equal_case(coding, IREE_SV("x-gzip"))) {
      accepted = &gzip;
    } else if (iree_string_view_equal(coding, IREE_SV("*"))) {
      accepted = &wildcard;
    } else {
      continue;
    }
    bool positive = true;
    if (has_weight) {
      iree_string_view_t name, value;
      iree_string_view_split(weight, '=', &name, &value);
      positive =
          iree_string_view_equal_case(iree_string_view_trim(name),
                                      IREE_SV("q")) &&
          loom_serve_dashboard_positive_quality(iree_string_view_trim(value));
    }
    *accepted = positive && *accepted != 0;
  }
  return (gzip >= 0 ? gzip : wildcard) > 0;
}

// If-None-Match compares opaque tags weakly, including when a quoted tag
// contains a comma. A syntactically incomplete list cannot validate a body.
static bool loom_serve_dashboard_matches(
    const loom_serve_http_request_t* request, iree_string_view_t etag) {
  iree_string_view_t field;
  if (!loom_serve_http_request_lookup_header(request, IREE_SV("If-None-Match"),
                                             &field)) {
    return false;
  }
  field = iree_string_view_trim(field);
  if (iree_string_view_equal(field, IREE_SV("*"))) {
    return true;
  }
  bool matched = false;
  while (field.size) {
    if (iree_string_view_consume_prefix_char(&field, ',')) {
      field = iree_string_view_trim(field);
      continue;
    }
    iree_string_view_consume_prefix(&field, IREE_SV("W/"));
    if (!iree_string_view_consume_prefix_char(&field, '"')) {
      return false;
    }
    iree_string_view_t item;
    if (iree_string_view_split(field, '"', &item, &field) < 0) {
      return false;
    }
    matched |= iree_string_view_equal(item, etag);
    field = iree_string_view_trim(field);
    if (field.size && !iree_string_view_starts_with_char(field, ',')) {
      return false;
    }
  }
  return matched;
}

// Each page admits the exact decoded module, shell sheet, and page sheets.
// Model-authored code executes only inside the separate tool documents.
#define LOOM_SERVE_DASHBOARD_PAGE_POLICY                                      \
  "default-src 'none'; script-src 'self' " LOOM_SERVE_DASHBOARD_SCRIPT_SOURCE \
  "; style-src " LOOM_SERVE_DASHBOARD_STYLE_SOURCE                            \
  " " LOOM_SERVE_DASHBOARD_PAGE_STYLE_SOURCE "; connect-src 'self'; "

static const char loom_serve_dashboard_chat_policy[] =
    LOOM_SERVE_DASHBOARD_PAGE_POLICY
    "img-src blob:; frame-src 'self'; worker-src 'self'; "
    "form-action 'none'; base-uri 'none'; frame-ancestors 'none'";

static const char loom_serve_dashboard_page_policy[] =
    LOOM_SERVE_DASHBOARD_PAGE_POLICY "base-uri 'none'; frame-ancestors 'none'";

typedef struct loom_serve_dashboard_page_t {
  // Canonical path component below /dashboard/.
  const char* name;
  // Former document name accepted for bookmarked links.
  const char* alias;
  // Listener grant required for both names.
  loom_serve_http_access_t grant;
  // Content policy for this use of the shared HTML shell.
  const char* policy;
} loom_serve_dashboard_page_t;

static const loom_serve_dashboard_page_t* loom_serve_dashboard_find_page(
    iree_string_view_t name, loom_serve_http_access_t access) {
  // Landing preference is independent of the visual tab order.
  static const loom_serve_dashboard_page_t pages[] = {
      {"telemetry", "index.html", LOOM_SERVE_HTTP_PAGE_TELEMETRY,
       loom_serve_dashboard_page_policy},
      {"conversation", "chat.html", LOOM_SERVE_HTTP_PAGE_CONVERSATION,
       loom_serve_dashboard_chat_policy},
      {"management", "management.html", LOOM_SERVE_HTTP_PAGE_MANAGEMENT,
       loom_serve_dashboard_page_policy},
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(pages); ++i) {
    const loom_serve_dashboard_page_t* page = &pages[i];
    if ((!name.size && (access & page->grant)) ||
        iree_string_view_equal(name, IREE_SV(page->name)) ||
        iree_string_view_equal(name, IREE_SV(page->alias))) {
      return page;
    }
  }
  return NULL;
}

static const char* loom_serve_dashboard_asset_policy(iree_string_view_t name) {
  if (iree_string_view_equal(name, IREE_SV("mcp-worker.js"))) {
    return "default-src 'none'; script-src 'self'; connect-src https: http:";
  }
  if (iree_string_view_equal(name, IREE_SV("code.html"))) {
    // The embedding iframe owns its sandbox. Local workers inherit this
    // policy, and a CSP sandbox with the origin restriction blocks startup.
    return "default-src 'none'; worker-src data:; "
           "script-src 'unsafe-inline' 'unsafe-eval'; base-uri 'none'; "
           "form-action 'none'; frame-ancestors 'self'; webrtc 'block'";
  }
  if (iree_string_view_equal(name, IREE_SV("preview.html"))) {
    // The shell embeds only an opaque srcdoc. That document inherits this
    // policy, including the closed frame and connection destinations.
    return "default-src 'none'; script-src 'unsafe-inline'; "
           "style-src 'unsafe-inline'; img-src data: blob:; media-src data: "
           "blob:; "
           "font-src data:; form-action 'none'; base-uri 'none'; "
           "frame-ancestors 'self'; webrtc 'block'";
  }
  return "default-src 'none'; script-src 'self'; "
         "style-src " LOOM_SERVE_DASHBOARD_STYLE_SOURCE
         "; "
         "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'";
}

// Navigation responses never cache a listener's page grants.
static bool loom_serve_dashboard_navigate(loom_serve_http_server_t* server,
                                          loom_serve_http_claim_t* claim,
                                          iree_string_view_t location) {
  const iree_string_pair_t fields[] = {
      {.key = IREE_SV("Cache-Control"), .value = IREE_SV("no-store")},
      {.key = IREE_SV("Location"), .value = location},
  };
  const loom_serve_http_response_head_t head = {
      .status = location.size ? LOOM_SERVE_HTTP_STATUS_FOUND
                              : LOOM_SERVE_HTTP_STATUS_FORBIDDEN,
      .fields = {location.size ? 2 : 1, fields},
  };
  bool delivered = false;
  iree_status_t status = loom_serve_http_response_send(
      claim, &head, iree_string_view_empty(), &delivered);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_server_record_error(
        server, IREE_SV("dashboard redirect failed"), iree_status_code(status));
    iree_status_free(status);
  }
  return true;
}

bool loom_serve_dashboard_try_send(loom_serve_http_server_t* server,
                                   loom_serve_http_claim_t* claim,
                                   iree_string_builder_t* output) {
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  iree_string_view_t name = request->path;
  const bool root = iree_string_view_equal(name, IREE_SV("/")) ||
                    iree_string_view_equal(name, IREE_SV("/dashboard"));
  if (root) {
    name = iree_string_view_empty();
  } else if (!iree_string_view_consume_prefix(&name, IREE_SV("/dashboard/"))) {
    return false;
  }
  const loom_serve_http_access_t access = loom_serve_http_claim_access(claim);
  const loom_serve_dashboard_page_t* page =
      loom_serve_dashboard_find_page(name, access);
  if (!name.size && !page) {
    return loom_serve_dashboard_navigate(server, claim,
                                         iree_string_view_empty());
  }
  const iree_file_toc_t* file =
      loom_serve_dashboard_lookup(page ? IREE_SV("index.html") : name);
  if (!file) {
    return false;
  }
  // The shared application imports the event parser on every page.
  const bool shared = iree_string_view_equal(name, IREE_SV("app.js")) ||
                      iree_string_view_equal(name, IREE_SV("events.js"));
  const loom_serve_http_access_t asset_grants =
      shared ? LOOM_SERVE_HTTP_PAGES : LOOM_SERVE_HTTP_PAGE_CONVERSATION;
  if (!(access & (page ? page->grant : asset_grants))) {
    return loom_serve_dashboard_navigate(server, claim,
                                         iree_string_view_empty());
  }
  iree_string_builder_reset(output);
  if (page && !iree_string_view_equal(name, IREE_SV(page->name))) {
    // Relative destinations retain a relay mount. The browser carries the
    // fragment, and the original encoded query stays intact.
    iree_status_t status = iree_string_builder_append_format(
        output, "%s%s", root ? "dashboard/" : "", page->name);
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          output,
          iree_string_view_remove_prefix(request->target, request->path.size));
    }
    if (!iree_status_is_ok(status)) {
      loom_serve_http_claim_abort(claim);
      loom_serve_http_server_record_error(server,
                                          IREE_SV("dashboard redirect failed"),
                                          iree_status_code(status));
      iree_status_free(status);
      return true;
    }
    return loom_serve_dashboard_navigate(server, claim,
                                         iree_string_builder_view(output));
  }
  if (!loom_serve_dashboard_accepts_gzip(request)) {
    const iree_string_pair_t fields[] = {
        {.key = IREE_SV("Vary"), .value = IREE_SV("Accept-Encoding")},
        {.key = IREE_SV("Cache-Control"), .value = IREE_SV("no-cache")},
    };
    const loom_serve_http_response_head_t head = {
        .status = LOOM_SERVE_HTTP_STATUS_NOT_ACCEPTABLE,
        .fields = {IREE_ARRAYSIZE(fields), fields},
    };
    bool delivered = false;
    iree_status_t status = loom_serve_http_response_send(
        claim, &head, iree_string_view_empty(), &delivered);
    if (!iree_status_is_ok(status)) {
      loom_serve_http_server_record_error(
          server, IREE_SV("dashboard reply failed"), iree_status_code(status));
      iree_status_free(status);
    }
    return true;
  }
  const char* content_type = "text/html; charset=utf-8";
  if (iree_string_view_ends_with(name, IREE_SV(".js"))) {
    content_type = "text/javascript; charset=utf-8";
  }
  const char* etag =
      loom_serve_dashboard_etags[file - loom_serve_dashboard_files_create()];
  const bool cached =
      loom_serve_dashboard_matches(request, iree_make_cstring_view(etag));
  iree_status_t status =
      iree_string_builder_append_format(output, "\"%s\"", etag);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_claim_abort(claim);
    loom_serve_http_server_record_error(
        server, IREE_SV("dashboard header failed"), iree_status_code(status));
    iree_status_free(status);
    return true;
  }
  iree_string_pair_t fields[] = {
      {.key = IREE_SV("ETag"), .value = iree_string_builder_view(output)},
      {.key = IREE_SV("Vary"), .value = IREE_SV("Accept-Encoding")},
      {.key = IREE_SV("Cache-Control"), .value = IREE_SV("no-cache")},
      {.key = IREE_SV("X-Content-Type-Options"), .value = IREE_SV("nosniff")},
      {.key = IREE_SV("Content-Security-Policy"),
       .value = iree_make_cstring_view(
           page ? page->policy : loom_serve_dashboard_asset_policy(name))},
      {.key = IREE_SV("Content-Encoding"), .value = IREE_SV("gzip")},
  };
  const loom_serve_http_response_head_t head = {
      .status = cached ? LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED
                       : LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = cached ? iree_string_view_empty()
                             : iree_make_cstring_view(content_type),
      .fields = {cached ? IREE_ARRAYSIZE(fields) - 1 : IREE_ARRAYSIZE(fields),
                 fields},
  };
  iree_async_span_t body_span =
      iree_async_span_from_ptr((void*)file->data, cached ? 0 : file->size);
  const loom_serve_http_packet_t body = {
      .borrowed_data = cached ? iree_async_span_list_empty()
                              : iree_async_span_list_make(&body_span, 1),
  };
  bool delivered = false;
  status = loom_serve_http_claim_reply(claim, &head, &body, &delivered);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_server_record_error(
        server, IREE_SV("dashboard reply failed"), iree_status_code(status));
    iree_status_free(status);
  }
  return true;
}
