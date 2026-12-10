// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Windows-specific socket CTS tests.
//
// Tests that require Windows socket APIs (winsock2.h, etc.) for setup or
// verification. These tests validate platform-specific behavior like SOCKET
// handle import and socket option verification via Windows getsockopt().

#include "iree/base/api.h"

#if defined(IREE_PLATFORM_WINDOWS)

// Windows headers must be included in specific order.
// clang-format off
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
// clang-format on

#include "iree/async/cts/util/registry.h"
#include "iree/async/cts/util/socket_test_base.h"
#include "iree/async/operations/net.h"
#include "iree/async/socket.h"

namespace iree::async::cts {

class SocketWin32Test : public SocketTestBase<> {
 protected:
  // Ensures Winsock is initialized before tests run.
  static void SetUpTestSuite() {
    WSADATA wsa_data;
    int result = WSAStartup(MAKEWORD(2, 2), &wsa_data);
    ASSERT_EQ(result, 0) << "WSAStartup failed with error: " << result;
  }

  static void TearDownTestSuite() { WSACleanup(); }
};

//===----------------------------------------------------------------------===//
// Socket type support
//===----------------------------------------------------------------------===//

TEST_P(SocketWin32Test, CreateSocket_UnixUnavailable) {
  for (auto type : {IREE_ASYNC_SOCKET_TYPE_UNIX_STREAM,
                    IREE_ASYNC_SOCKET_TYPE_UNIX_DGRAM}) {
    SCOPED_TRACE(type);
    iree_async_socket_t* socket = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNAVAILABLE,
        iree_async_socket_create(proactor_, type, IREE_ASYNC_SOCKET_OPTION_NONE,
                                 &socket));
    EXPECT_EQ(socket, nullptr);
    iree_async_socket_release(socket);
  }
}

//===----------------------------------------------------------------------===//
// Import tests: wrapping Winsock SOCKET handles
//===----------------------------------------------------------------------===//

// Native AF_UNIX availability does not imply proactor lifecycle support. A
// rejected import must leave the caller's handle open and unassociated.
TEST_P(SocketWin32Test, ImportSocket_UnixUnavailablePreservesOwnership) {
  SOCKET raw_socket =
      WSASocketW(AF_UNIX, SOCK_STREAM, 0, nullptr, 0, WSA_FLAG_OVERLAPPED);
  ASSERT_NE(raw_socket, INVALID_SOCKET) << WSAGetLastError();

  iree_async_socket_t* socket = nullptr;
  iree_status_t status = iree_async_socket_import(
      proactor_, iree_async_primitive_from_win32_handle((uintptr_t)raw_socket),
      IREE_ASYNC_SOCKET_TYPE_UNIX_STREAM, IREE_ASYNC_SOCKET_FLAG_NONE, &socket);
  const bool imported = iree_status_is_ok(status);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, status);
  EXPECT_EQ(socket, nullptr);
  if (imported) {
    iree_async_socket_release(socket);
    return;
  }

  int socket_type = 0;
  int socket_type_length = sizeof(socket_type);
  EXPECT_EQ(getsockopt(raw_socket, SOL_SOCKET, SO_TYPE, (char*)&socket_type,
                       &socket_type_length),
            0);
  EXPECT_EQ(socket_type, SOCK_STREAM);

  // Association is irreversible. Success with a different completion port
  // proves the rejected import did not bind the socket to its proactor.
  HANDLE completion_port =
      CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
  EXPECT_NE(completion_port, nullptr) << GetLastError();
  if (completion_port) {
    EXPECT_EQ(CreateIoCompletionPort((HANDLE)raw_socket, completion_port, 0, 0),
              completion_port)
        << GetLastError();
  }
  EXPECT_EQ(closesocket(raw_socket), 0);
  if (completion_port) {
    EXPECT_TRUE(CloseHandle(completion_port));
  }
}

// Import a raw Winsock SOCKET and verify it works with the proactor.
TEST_P(SocketWin32Test, ImportSocket_FromWinsock) {
  // Create a raw TCP socket using Winsock APIs.
  SOCKET raw_socket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  ASSERT_NE(raw_socket, INVALID_SOCKET)
      << "Failed to create raw socket: " << WSAGetLastError();

  // Import into the proactor.
  // On Windows, SOCKET is stored as win32_handle (both are pointer-sized).
  iree_async_primitive_t primitive;
  primitive.type = IREE_ASYNC_PRIMITIVE_TYPE_WIN32_HANDLE;
  primitive.value.win32_handle = (uintptr_t)raw_socket;

  iree_async_socket_t* socket = nullptr;
  IREE_ASSERT_OK(
      iree_async_socket_import(proactor_, primitive, IREE_ASYNC_SOCKET_TYPE_TCP,
                               IREE_ASYNC_SOCKET_FLAG_NONE, &socket));

  ASSERT_NE(socket, nullptr);
  EXPECT_EQ(iree_async_socket_query_state(socket),
            IREE_ASYNC_SOCKET_STATE_CREATED);

  // Verify the imported socket can be used for bind.
  iree_async_address_t address;
  IREE_ASSERT_OK(
      iree_async_address_from_ipv4(iree_string_view_empty(), 0, &address));
  IREE_EXPECT_OK(iree_async_socket_bind(socket, &address));

  // Release closes the underlying socket.
  iree_async_socket_release(socket);
}

// Import with INVALID_SOCKET should fail.
TEST_P(SocketWin32Test, ImportSocket_InvalidHandle) {
  iree_async_primitive_t primitive;
  primitive.type = IREE_ASYNC_PRIMITIVE_TYPE_WIN32_HANDLE;
  primitive.value.win32_handle = (uintptr_t)INVALID_SOCKET;

  iree_async_socket_t* socket = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_async_socket_import(proactor_, primitive, IREE_ASYNC_SOCKET_TYPE_TCP,
                               IREE_ASYNC_SOCKET_FLAG_NONE, &socket));
  EXPECT_EQ(socket, nullptr);
}

// Import a closed socket handle should fail gracefully.
TEST_P(SocketWin32Test, ImportSocket_ClosedHandle) {
  // Create and immediately close a socket to get a stale handle.
  SOCKET raw_socket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  ASSERT_NE(raw_socket, INVALID_SOCKET);
  closesocket(raw_socket);

  iree_async_primitive_t primitive;
  primitive.type = IREE_ASYNC_PRIMITIVE_TYPE_WIN32_HANDLE;
  primitive.value.win32_handle = (uintptr_t)raw_socket;

  // Import should fail (handle is no longer valid).
  iree_async_socket_t* socket = nullptr;
  iree_status_t status =
      iree_async_socket_import(proactor_, primitive, IREE_ASYNC_SOCKET_TYPE_TCP,
                               IREE_ASYNC_SOCKET_FLAG_NONE, &socket);

  // Either INVALID_ARGUMENT (detected bad handle) or the import succeeds but
  // subsequent operations fail. Either behavior is acceptable.
  if (iree_status_is_ok(status)) {
    // Import succeeded - socket should fail on first operation.
    iree_async_address_t address;
    IREE_ASSERT_OK(
        iree_async_address_from_ipv4(iree_string_view_empty(), 0, &address));
    IREE_EXPECT_NOT_OK(iree_async_socket_bind(socket, &address));
    iree_async_socket_release(socket);
  } else {
    // Import failed as expected.
    iree_status_ignore(status);
    EXPECT_EQ(socket, nullptr);
  }
}

//===----------------------------------------------------------------------===//
// Socket option verification via getsockopt()
//===----------------------------------------------------------------------===//

// Helper to get a boolean socket option on Windows.
static bool GetSocketOptBool(SOCKET sock, int level, int optname) {
  BOOL value = FALSE;
  int len = sizeof(value);
  if (getsockopt(sock, level, optname, (char*)&value, &len) == SOCKET_ERROR) {
    return false;
  }
  return value != FALSE;
}

// Verify SO_REUSEADDR is applied to the underlying socket.
TEST_P(SocketWin32Test, VerifyOption_ReuseAddr) {
  iree_async_socket_t* socket = nullptr;
  IREE_ASSERT_OK(iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                                          IREE_ASYNC_SOCKET_OPTION_REUSE_ADDR,
                                          &socket));

  SOCKET sock = (SOCKET)socket->primitive.value.win32_handle;
  EXPECT_TRUE(GetSocketOptBool(sock, SOL_SOCKET, SO_REUSEADDR))
      << "SO_REUSEADDR should be set";

  iree_async_socket_release(socket);
}

// Verify unsupported SO_REUSEPORT is rejected instead of silently changing to
// Windows SO_REUSEADDR semantics.
TEST_P(SocketWin32Test, VerifyOption_ReusePortRejected) {
  iree_async_socket_t* socket = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNAVAILABLE,
      iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                               IREE_ASYNC_SOCKET_OPTION_REUSE_PORT, &socket));
  EXPECT_EQ(socket, nullptr);
}

// Verify Internet sockets prevent address takeover unless reuse was explicit.
TEST_P(SocketWin32Test, VerifyOption_ExclusiveAddrUseByDefault) {
  iree_async_socket_t* socket = nullptr;
  IREE_ASSERT_OK(iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                                          IREE_ASYNC_SOCKET_OPTION_NONE,
                                          &socket));

  SOCKET sock = (SOCKET)socket->primitive.value.win32_handle;
  EXPECT_TRUE(GetSocketOptBool(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE))
      << "SO_EXCLUSIVEADDRUSE should be set";

  iree_async_socket_release(socket);
}

// Verify TCP_NODELAY is applied to the underlying socket.
TEST_P(SocketWin32Test, VerifyOption_NoDelay) {
  iree_async_socket_t* socket = nullptr;
  IREE_ASSERT_OK(iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                                          IREE_ASYNC_SOCKET_OPTION_NO_DELAY,
                                          &socket));

  SOCKET sock = (SOCKET)socket->primitive.value.win32_handle;
  EXPECT_TRUE(GetSocketOptBool(sock, IPPROTO_TCP, TCP_NODELAY))
      << "TCP_NODELAY should be set";

  iree_async_socket_release(socket);
}

// Verify SO_KEEPALIVE is applied to the underlying socket.
TEST_P(SocketWin32Test, VerifyOption_KeepAlive) {
  iree_async_socket_t* socket = nullptr;
  IREE_ASSERT_OK(iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                                          IREE_ASYNC_SOCKET_OPTION_KEEP_ALIVE,
                                          &socket));

  SOCKET sock = (SOCKET)socket->primitive.value.win32_handle;
  EXPECT_TRUE(GetSocketOptBool(sock, SOL_SOCKET, SO_KEEPALIVE))
      << "SO_KEEPALIVE should be set";

  iree_async_socket_release(socket);
}

// Verify LINGER_ZERO option is applied correctly (SO_LINGER with l_linger=0).
TEST_P(SocketWin32Test, VerifyOption_LingerZero) {
  iree_async_socket_t* socket = nullptr;
  IREE_ASSERT_OK(iree_async_socket_create(proactor_, IREE_ASYNC_SOCKET_TYPE_TCP,
                                          IREE_ASYNC_SOCKET_OPTION_LINGER_ZERO,
                                          &socket));

  SOCKET sock = (SOCKET)socket->primitive.value.win32_handle;
  struct linger linger_opt;
  int linger_len = sizeof(linger_opt);
  ASSERT_EQ(
      getsockopt(sock, SOL_SOCKET, SO_LINGER, (char*)&linger_opt, &linger_len),
      0)
      << "getsockopt SO_LINGER failed: " << WSAGetLastError();

  EXPECT_NE(linger_opt.l_onoff, 0) << "l_onoff should be non-zero (enabled)";
  EXPECT_EQ(linger_opt.l_linger, 0) << "l_linger should be 0 (immediate RST)";

  iree_async_socket_release(socket);
}

// Winsock has one event selection per socket. A second operation must
// leave the first selection armed, including on its own error cleanup.
TEST_P(SocketWin32Test, WaitSendClosedDuplicatePreservesRegistration) {
  iree_async_socket_t* client = nullptr;
  iree_async_socket_t* server = nullptr;
  iree_async_socket_t* listener = nullptr;
  EstablishConnection(&client, &server, &listener);
  iree_async_socket_release(listener);
  IREE_ASSERT_OK(
      iree_async_socket_shutdown(client, IREE_ASYNC_SOCKET_SHUTDOWN_WRITE));
  uint8_t byte;
  ASSERT_EQ(RecvAll(server, &byte, 1), 0u);

  CompletionTracker completions[2];
  iree_async_socket_wait_send_closed_operation_t waits[2] = {};
  for (int i = 0; i < 2; ++i) {
    iree_async_operation_initialize(
        &waits[i].base, IREE_ASYNC_OPERATION_TYPE_SOCKET_WAIT_SEND_CLOSED,
        IREE_ASYNC_OPERATION_FLAG_NONE, CompletionTracker::Callback,
        &completions[i]);
    waits[i].socket = server;
    IREE_ASSERT_OK(iree_async_proactor_submit_one(proactor_, &waits[i].base));
  }
  PollUntilCondition([&] { return completions[1].call_count != 0; });
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        completions[1].ConsumeStatus());
  ASSERT_EQ(completions[0].call_count, 0);
  iree_async_socket_release(client);
  int result = send((SOCKET)server->primitive.value.win32_handle, "x", 1, 0);
  if (result == SOCKET_ERROR) {
    int error = WSAGetLastError();
    ASSERT_TRUE(error == WSAECONNRESET || error == WSAECONNABORTED) << error;
  } else {
    ASSERT_EQ(result, 1);
  }
  PollUntilCondition([&] { return completions[0].call_count != 0; });
  IREE_EXPECT_OK(completions[0].ConsumeStatus());
  EXPECT_EQ(completions[0].call_count, 1);
  EXPECT_EQ(completions[1].call_count, 1);
  iree_async_socket_release(server);
}

CTS_REGISTER_TEST_SUITE(SocketWin32Test);

}  // namespace iree::async::cts

#endif  // IREE_PLATFORM_WINDOWS
