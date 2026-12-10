// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/testing/tcp_client.h"

#include <utility>

#include "iree/async/operations/net.h"
#include "iree/async/proactor_platform.h"

namespace loom_serve::testing {
namespace {

struct OperationCompletion {
  ~OperationCompletion() { iree_status_ignore(status); }

  iree_status_t TakeStatus() { return std::exchange(status, iree_ok_status()); }

  // Owned operation status after completion.
  iree_status_t status = iree_ok_status();
  // True after the one-shot callback has run.
  bool completed = false;
};

void OperationCompleted(void* user_data, iree_async_operation_t*,
                        iree_status_t status, iree_async_completion_flags_t) {
  auto* completion = static_cast<OperationCompletion*>(user_data);
  completion->status = status;
  completion->completed = true;
}

iree_status_t Await(iree_async_proactor_t* proactor,
                    OperationCompletion* completion) {
  while (!completion->completed) {
    IREE_RETURN_IF_ERROR(iree_async_proactor_poll(
        proactor, iree_infinite_timeout(), /*out_completed_count=*/nullptr));
  }
  return completion->TakeStatus();
}

}  // namespace

TcpClient::~TcpClient() {
  iree_async_socket_release(socket_);
  iree_async_proactor_release(proactor_);
}

iree_status_t TcpClient::Connect(const iree_async_address_t* address) {
  if (proactor_ || socket_) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "TCP client is already initialized");
  }
  iree_status_t status =
      iree_async_proactor_create_platform(iree_async_proactor_options_default(),
                                          iree_allocator_system(), &proactor_);
  if (iree_status_is_ok(status)) {
    status =
        iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                                 IREE_ASYNC_SOCKET_OPTION_NO_DELAY, &socket_);
  }
  if (iree_status_is_ok(status)) {
    iree_async_socket_connect_operation_t connect = {};
    OperationCompletion completion;
    iree_async_operation_initialize(
        &connect.base, IREE_ASYNC_OPERATION_TYPE_SOCKET_CONNECT,
        IREE_ASYNC_OPERATION_FLAG_NONE, OperationCompleted, &completion);
    connect.socket = socket_;
    connect.address = *address;
    status = iree_async_proactor_submit_one(proactor_, &connect.base);
    if (iree_status_is_ok(status)) {
      status = Await(proactor_, &completion);
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_async_socket_release(socket_);
    socket_ = nullptr;
    iree_async_proactor_release(proactor_);
    proactor_ = nullptr;
  }
  return status;
}

iree_status_t TcpClient::Send(iree_string_view_t bytes) {
  if (!socket_) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "TCP client is not connected");
  }
  iree_host_size_t offset = 0;
  while (offset < bytes.size) {
    iree_async_span_t span = iree_async_span_from_ptr(
        const_cast<char*>(bytes.data + offset), bytes.size - offset);
    iree_async_socket_send_operation_t send = {};
    OperationCompletion completion;
    iree_async_operation_initialize(
        &send.base, IREE_ASYNC_OPERATION_TYPE_SOCKET_SEND,
        IREE_ASYNC_OPERATION_FLAG_NONE, OperationCompleted, &completion);
    send.socket = socket_;
    send.buffers = iree_async_span_list_make(&span, 1);
    IREE_RETURN_IF_ERROR(iree_async_proactor_submit_one(proactor_, &send.base));
    IREE_RETURN_IF_ERROR(Await(proactor_, &completion));
    if (!send.bytes_sent || send.bytes_sent > bytes.size - offset) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "TCP send made invalid progress");
    }
    offset += send.bytes_sent;
  }
  return iree_ok_status();
}

iree_status_t TcpClient::ShutdownWrite() {
  if (!socket_) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "TCP client is not connected");
  }
  return iree_async_socket_shutdown(socket_, IREE_ASYNC_SOCKET_SHUTDOWN_WRITE);
}

iree_status_t TcpClient::Receive(std::string* output, bool* out_eof) {
  *out_eof = false;
  char storage[4096];
  iree_async_span_t span =
      iree_async_span_from_ptr(storage, IREE_ARRAYSIZE(storage));
  iree_async_socket_recv_operation_t receive = {};
  OperationCompletion completion;
  iree_async_operation_initialize(
      &receive.base, IREE_ASYNC_OPERATION_TYPE_SOCKET_RECV,
      IREE_ASYNC_OPERATION_FLAG_NONE, OperationCompleted, &completion);
  receive.socket = socket_;
  receive.buffers = iree_async_span_list_make(&span, 1);
  IREE_RETURN_IF_ERROR(
      iree_async_proactor_submit_one(proactor_, &receive.base));
  IREE_RETURN_IF_ERROR(Await(proactor_, &completion));
  if (!receive.bytes_received) {
    *out_eof = true;
  } else {
    output->append(storage, receive.bytes_received);
  }
  return iree_ok_status();
}

iree_status_t TcpClient::ReadAtLeast(iree_host_size_t minimum_length,
                                     std::string* output) {
  while (output->size() < minimum_length) {
    bool eof = false;
    IREE_RETURN_IF_ERROR(Receive(output, &eof));
    if (eof) {
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "TCP peer closed after %zu of at least %zu requested bytes",
          output->size(), minimum_length);
    }
  }
  return iree_ok_status();
}

iree_status_t TcpClient::ReadToEnd(std::string* output) {
  bool eof = false;
  while (!eof) {
    IREE_RETURN_IF_ERROR(Receive(output, &eof));
  }
  return iree_ok_status();
}

}  // namespace loom_serve::testing
