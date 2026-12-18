// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/client.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stddef.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

typedef enum loom_router_client_chunk_state_e {
  LOOM_ROUTER_CLIENT_CHUNK_SIZE = 0,
  LOOM_ROUTER_CLIENT_CHUNK_DATA,
  LOOM_ROUTER_CLIENT_CHUNK_DATA_END,
  LOOM_ROUTER_CLIENT_CHUNK_TRAILER,
  LOOM_ROUTER_CLIENT_CHUNK_DONE,
} loom_router_client_chunk_state_t;

static iree_status_t loom_router_client_errno(const char* operation,
                                              int error_number) {
  return iree_make_status(iree_status_code_from_errno(error_number), "%s: %s",
                          operation, strerror(error_number));
}

void loom_router_client_initialize(int cancel_descriptor,
                                   iree_duration_t timeout,
                                   loom_router_client_t* out_client) {
  memset(out_client, 0, offsetof(loom_router_client_t, buffer));
  out_client->descriptor = -1;
  out_client->cancel_descriptor = cancel_descriptor;
  out_client->timeout = timeout;
}

void loom_router_client_watch(loom_router_client_t* client,
                              bool (*alive)(void* user_data), void* user_data) {
  client->alive = alive;
  client->alive_user_data = user_data;
}

void loom_router_client_deinitialize(loom_router_client_t* client) {
  loom_router_client_close(client);
}

// A reset fails the instance connection at once, cancelling its request; an
// orderly close would leave the instance to discover the loss by writing.
void loom_router_client_close(loom_router_client_t* client) {
  if (client->descriptor >= 0) {
    const struct linger reset = {1, 0};
    setsockopt(client->descriptor, SOL_SOCKET, SO_LINGER, &reset,
               sizeof(reset));
    close(client->descriptor);
    client->descriptor = -1;
  }
}

static iree_status_t loom_router_client_wait(loom_router_client_t* client,
                                             short events) {
  struct pollfd descriptors[] = {
      {client->descriptor, events, 0},
      {client->cancel_descriptor, POLLIN, 0},
  };
  const int64_t timeout_ms = client->timeout / 1000000;
  // A watched wait is cut into slices so that a client that went away is
  // noticed while the instance is still silent.
  const int64_t slice_ms = client->alive ? 100 : timeout_ms;
  int64_t waited_ms = 0;
  int result;
  for (;;) {
    const int64_t wait_ms = iree_min(slice_ms, timeout_ms - waited_ms);
    do {
      result = poll(descriptors, client->cancel_descriptor >= 0 ? 2 : 1,
                    wait_ms > INT_MAX ? INT_MAX : (int)wait_ms);
    } while (result < 0 && errno == EINTR);
    if (result != 0) {
      break;
    }
    waited_ms += wait_ms;
    if (client->alive && !client->alive(client->alive_user_data)) {
      return iree_make_status(IREE_STATUS_CANCELLED, "client disconnected");
    }
    if (waited_ms >= timeout_ms) {
      break;
    }
  }
  if (result < 0) {
    return loom_router_client_errno("poll", errno);
  }
  if (result == 0) {
    return iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED,
                            "no progress within %" PRId64 " ms", timeout_ms);
  }
  if (descriptors[1].revents) {
    return iree_make_status(IREE_STATUS_CANCELLED, "router is stopping");
  }
  return iree_ok_status();
}

static iree_status_t loom_router_client_connect(
    loom_router_client_t* client, const iree_async_address_t* address) {
  const struct sockaddr* native = (const struct sockaddr*)address->storage;
  client->descriptor =
      socket(native->sa_family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (client->descriptor < 0) {
    return loom_router_client_errno("socket", errno);
  }
  if (native->sa_family != AF_UNIX) {
    const int enable = 1;
    setsockopt(client->descriptor, IPPROTO_TCP, TCP_NODELAY, &enable,
               sizeof(enable));
  }
  if (connect(client->descriptor, native, (socklen_t)address->length) == 0) {
    return iree_ok_status();
  }
  if (errno != EINPROGRESS && errno != EINTR) {
    return loom_router_client_errno("connect", errno);
  }
  IREE_RETURN_IF_ERROR(loom_router_client_wait(client, POLLOUT));
  int error_number = 0;
  socklen_t length = sizeof(error_number);
  if (getsockopt(client->descriptor, SOL_SOCKET, SO_ERROR, &error_number,
                 &length) < 0) {
    return loom_router_client_errno("getsockopt", errno);
  }
  return error_number ? loom_router_client_errno("connect", error_number)
                      : iree_ok_status();
}

static iree_status_t loom_router_client_send(loom_router_client_t* client,
                                             iree_string_view_t bytes) {
  while (bytes.size) {
    const ssize_t count =
        send(client->descriptor, bytes.data, bytes.size, MSG_NOSIGNAL);
    if (count > 0) {
      bytes = iree_string_view_remove_prefix(bytes, (iree_host_size_t)count);
    } else if (count < 0 && errno == EINTR) {
      continue;
    } else if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      IREE_RETURN_IF_ERROR(loom_router_client_wait(client, POLLOUT));
    } else {
      return loom_router_client_errno("send", count < 0 ? errno : EPIPE);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_router_client_receive(loom_router_client_t* client,
                                                char* buffer,
                                                iree_host_size_t capacity,
                                                iree_host_size_t* out_length) {
  for (;;) {
    const ssize_t count = recv(client->descriptor, buffer, capacity, 0);
    if (count >= 0) {
      *out_length = (iree_host_size_t)count;
      return iree_ok_status();
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno != EAGAIN && errno != EWOULDBLOCK) {
      return loom_router_client_errno("recv", errno);
    }
    IREE_RETURN_IF_ERROR(loom_router_client_wait(client, POLLIN));
  }
}

// Appends received bytes to the buffer. Zero |out_length| reports EOF.
static iree_status_t loom_router_client_fill(loom_router_client_t* client,
                                             iree_host_size_t* out_length) {
  if (client->begin == client->end) {
    client->begin = client->end = 0;
  } else if (client->end == sizeof(client->buffer) && client->begin) {
    memmove(client->buffer, client->buffer + client->begin,
            client->end - client->begin);
    client->end -= client->begin;
    client->begin = 0;
  }
  if (client->end == sizeof(client->buffer)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "response framing line exceeds %zu bytes",
                            sizeof(client->buffer));
  }
  IREE_RETURN_IF_ERROR(loom_router_client_receive(
      client, client->buffer + client->end,
      sizeof(client->buffer) - client->end, out_length));
  client->end += *out_length;
  return iree_ok_status();
}

// Finds a buffered line ending in LF; the view excludes the CRLF.
static bool loom_router_client_find_line(loom_router_client_t* client,
                                         iree_string_view_t* out_line,
                                         iree_host_size_t* out_consumed) {
  const char* start = client->buffer + client->begin;
  const char* newline = memchr(start, '\n', client->end - client->begin);
  if (!newline) {
    return false;
  }
  iree_host_size_t length = (iree_host_size_t)(newline - start);
  *out_consumed = length + 1;
  if (length && start[length - 1] == '\r') {
    --length;
  }
  *out_line = iree_make_string_view(start, length);
  return true;
}

static iree_status_t loom_router_client_read_line(
    loom_router_client_t* client, iree_string_view_t* out_line) {
  iree_host_size_t consumed = 0;
  while (!loom_router_client_find_line(client, out_line, &consumed)) {
    iree_host_size_t length = 0;
    IREE_RETURN_IF_ERROR(loom_router_client_fill(client, &length));
    if (!length) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "instance closed the connection mid-response");
    }
  }
  client->begin += consumed;
  return iree_ok_status();
}

static iree_status_t loom_router_client_parse_status(
    loom_router_client_t* client, iree_string_view_t line) {
  if (!iree_string_view_consume_prefix(&line, IREE_SV("HTTP/1.")) ||
      line.size < 5 || line.data[1] != ' ' || line.data[2] < '1' ||
      line.data[2] > '5' || line.data[3] < '0' || line.data[3] > '9' ||
      line.data[4] < '0' || line.data[4] > '9' ||
      (line.size > 5 && line.data[5] != ' ')) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "malformed response status line");
  }
  client->status_code = (line.data[2] - '0') * 100 + (line.data[3] - '0') * 10 +
                        (line.data[4] - '0');
  client->reason =
      iree_string_view_trim(iree_string_view_remove_prefix(line, 5));
  return iree_ok_status();
}

static iree_status_t loom_router_client_parse_header(
    loom_router_client_t* client, iree_string_view_t line) {
  const iree_host_size_t colon = iree_string_view_find_char(line, ':', 0);
  if (colon == IREE_STRING_VIEW_NPOS || !colon) {
    return iree_make_status(IREE_STATUS_DATA_LOSS, "malformed response header");
  }
  if (client->header_count == LOOM_ROUTER_CLIENT_HEADER_CAPACITY) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "response exceeds %d headers",
                            LOOM_ROUTER_CLIENT_HEADER_CAPACITY);
  }
  client->headers[client->header_count++] = (iree_string_pair_t){
      .key = iree_string_view_substr(line, 0, colon),
      .value = iree_string_view_trim(
          iree_string_view_remove_prefix(line, colon + 1))};
  return iree_ok_status();
}

static iree_status_t loom_router_client_read_head(loom_router_client_t* client,
                                                  bool head_request) {
  do {
    client->header_count = 0;
    iree_string_view_t line;
    IREE_RETURN_IF_ERROR(loom_router_client_read_line(client, &line));
    IREE_RETURN_IF_ERROR(loom_router_client_parse_status(client, line));
    for (;;) {
      IREE_RETURN_IF_ERROR(loom_router_client_read_line(client, &line));
      if (!line.size) {
        break;
      }
      IREE_RETURN_IF_ERROR(loom_router_client_parse_header(client, line));
    }
  } while (client->status_code < 200 && client->status_code != 101);
  iree_string_view_t value;
  client->framing = LOOM_ROUTER_CLIENT_FRAMING_CLOSE;
  if (head_request || client->status_code == 204 ||
      client->status_code == 304 || client->status_code < 200) {
    client->framing = LOOM_ROUTER_CLIENT_FRAMING_NONE;
  } else if (loom_router_client_lookup_header(
                 client, IREE_SV("Transfer-Encoding"), &value) &&
             iree_string_view_equal_case(
                 iree_string_view_trim(iree_string_view_substr(
                     value,
                     iree_string_view_find_last_of(value, IREE_SV(","),
                                                   IREE_HOST_SIZE_MAX) +
                         1,
                     IREE_HOST_SIZE_MAX)),
                 IREE_SV("chunked"))) {
    client->framing = LOOM_ROUTER_CLIENT_FRAMING_CHUNKED;
    client->chunk_state = LOOM_ROUTER_CLIENT_CHUNK_SIZE;
  } else if (loom_router_client_lookup_header(client, IREE_SV("Content-Length"),
                                              &value)) {
    uint64_t length = 0;
    if (!iree_string_view_atoi_uint64(value, &length)) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "malformed response Content-Length");
    }
    client->framing = LOOM_ROUTER_CLIENT_FRAMING_LENGTH;
    client->remaining = length;
  }
  return iree_ok_status();
}

iree_status_t loom_router_client_exchange(loom_router_client_t* client,
                                          const iree_async_address_t* address,
                                          iree_string_view_t head,
                                          iree_string_view_t body,
                                          bool head_request) {
  loom_router_client_close(client);
  client->begin = client->end = 0;
  client->header_count = 0;
  iree_status_t status = loom_router_client_connect(client, address);
  if (iree_status_is_ok(status)) {
    status = loom_router_client_send(client, head);
  }
  if (iree_status_is_ok(status)) {
    status = loom_router_client_send(client, body);
  }
  if (iree_status_is_ok(status)) {
    status = loom_router_client_read_head(client, head_request);
  }
  if (!iree_status_is_ok(status)) {
    loom_router_client_close(client);
  }
  return status;
}

bool loom_router_client_lookup_header(const loom_router_client_t* client,
                                      iree_string_view_t name,
                                      iree_string_view_t* out_value) {
  for (iree_host_size_t i = 0; i < client->header_count; ++i) {
    if (iree_string_view_equal_case(client->headers[i].key, name)) {
      *out_value = client->headers[i].value;
      return true;
    }
  }
  *out_value = iree_string_view_empty();
  return false;
}

// Moves up to |capacity| body bytes, buffered first. Zero means EOF.
static iree_status_t loom_router_client_take(loom_router_client_t* client,
                                             char* buffer,
                                             iree_host_size_t capacity,
                                             iree_host_size_t* out_length) {
  const iree_host_size_t buffered = client->end - client->begin;
  if (buffered) {
    *out_length = buffered < capacity ? buffered : capacity;
    memcpy(buffer, client->buffer + client->begin, *out_length);
    client->begin += *out_length;
    return iree_ok_status();
  }
  return loom_router_client_receive(client, buffer, capacity, out_length);
}

static iree_status_t loom_router_client_need(loom_router_client_t* client,
                                             iree_host_size_t count) {
  while (client->end - client->begin < count) {
    iree_host_size_t length = 0;
    IREE_RETURN_IF_ERROR(loom_router_client_fill(client, &length));
    if (!length) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "instance closed the connection mid-chunk");
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_router_client_read_chunked(
    loom_router_client_t* client, char* buffer, iree_host_size_t capacity,
    iree_host_size_t* out_length) {
  for (;;) {
    iree_string_view_t line;
    switch (client->chunk_state) {
      case LOOM_ROUTER_CLIENT_CHUNK_SIZE: {
        IREE_RETURN_IF_ERROR(loom_router_client_read_line(client, &line));
        const iree_host_size_t extension =
            iree_string_view_find_char(line, ';', 0);
        uint64_t size = 0;
        if (!iree_string_view_atoi_uint64_base(
                iree_string_view_trim(
                    iree_string_view_substr(line, 0, extension)),
                16, &size)) {
          return iree_make_status(IREE_STATUS_DATA_LOSS,
                                  "malformed response chunk size");
        }
        client->remaining = size;
        client->chunk_state = size ? LOOM_ROUTER_CLIENT_CHUNK_DATA
                                   : LOOM_ROUTER_CLIENT_CHUNK_TRAILER;
        break;
      }
      case LOOM_ROUTER_CLIENT_CHUNK_DATA: {
        if (!client->remaining) {
          client->chunk_state = LOOM_ROUTER_CLIENT_CHUNK_DATA_END;
          break;
        }
        IREE_RETURN_IF_ERROR(loom_router_client_take(
            client, buffer,
            capacity < client->remaining ? capacity
                                         : (iree_host_size_t)client->remaining,
            out_length));
        if (!*out_length) {
          return iree_make_status(IREE_STATUS_DATA_LOSS,
                                  "instance closed the connection mid-chunk");
        }
        client->remaining -= *out_length;
        return iree_ok_status();
      }
      case LOOM_ROUTER_CLIENT_CHUNK_DATA_END:
        IREE_RETURN_IF_ERROR(loom_router_client_need(client, 2));
        if (memcmp(client->buffer + client->begin, "\r\n", 2) != 0) {
          return iree_make_status(IREE_STATUS_DATA_LOSS,
                                  "response chunk lacks its terminator");
        }
        client->begin += 2;
        client->chunk_state = LOOM_ROUTER_CLIENT_CHUNK_SIZE;
        break;
      case LOOM_ROUTER_CLIENT_CHUNK_TRAILER:
        IREE_RETURN_IF_ERROR(loom_router_client_read_line(client, &line));
        if (!line.size) {
          client->chunk_state = LOOM_ROUTER_CLIENT_CHUNK_DONE;
        }
        break;
      default:
        *out_length = 0;
        return iree_ok_status();
    }
  }
}

iree_status_t loom_router_client_read(loom_router_client_t* client,
                                      char* buffer, iree_host_size_t capacity,
                                      iree_host_size_t* out_length) {
  *out_length = 0;
  switch (client->framing) {
    case LOOM_ROUTER_CLIENT_FRAMING_LENGTH:
      if (!client->remaining) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_router_client_take(
          client, buffer,
          capacity < client->remaining ? capacity
                                       : (iree_host_size_t)client->remaining,
          out_length));
      if (!*out_length) {
        return iree_make_status(IREE_STATUS_DATA_LOSS,
                                "instance closed the connection with %" PRIu64
                                " body bytes outstanding",
                                client->remaining);
      }
      client->remaining -= *out_length;
      return iree_ok_status();
    case LOOM_ROUTER_CLIENT_FRAMING_CHUNKED:
      return loom_router_client_read_chunked(client, buffer, capacity,
                                             out_length);
    case LOOM_ROUTER_CLIENT_FRAMING_CLOSE:
      return loom_router_client_take(client, buffer, capacity, out_length);
    default:
      return iree_ok_status();
  }
}
