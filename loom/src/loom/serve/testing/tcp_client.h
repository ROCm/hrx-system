// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TESTING_TCP_CLIENT_H_
#define LOOM_SERVE_TESTING_TCP_CLIENT_H_

#include <string>

#include "iree/async/address.h"
#include "iree/async/proactor.h"
#include "iree/async/socket.h"

namespace loom_serve::testing {

// Synchronous test client backed by the platform async TCP implementation.
// Each operation is driven to its native completion before returning. The
// outer test harness remains responsible for detecting a genuine hang.
class TcpClient {
 public:
  TcpClient() = default;
  ~TcpClient();
  TcpClient(const TcpClient&) = delete;
  TcpClient& operator=(const TcpClient&) = delete;

  // Connects one IPv4 TCP socket to |address|. May be called once.
  iree_status_t Connect(const iree_async_address_t* address);

  // Sends every byte before returning. The source is borrowed for the call.
  iree_status_t Send(iree_string_view_t bytes);

  // Sends FIN without closing the receive direction.
  iree_status_t ShutdownWrite();

  // Appends received bytes until |output| reaches |minimum_length|. EOF before
  // that length is a failure. Existing output bytes count toward the minimum.
  iree_status_t ReadAtLeast(iree_host_size_t minimum_length,
                            std::string* output);

  // Appends received bytes through orderly EOF.
  iree_status_t ReadToEnd(std::string* output);

 private:
  // Receives one native completion and reports orderly EOF separately.
  iree_status_t Receive(std::string* output, bool* out_eof);

  // Caller-driven platform progress for this client only.
  iree_async_proactor_t* proactor_ = nullptr;
  // Owned connected TCP socket, or NULL before Connect succeeds.
  iree_async_socket_t* socket_ = nullptr;
};

}  // namespace loom_serve::testing

#endif  // LOOM_SERVE_TESTING_TCP_CLIENT_H_
