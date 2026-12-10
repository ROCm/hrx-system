// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/router.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/tools/loom-router/configuration.h"

namespace {

constexpr int kStreamEvents = 5;

ssize_t Receive(int descriptor, char* buffer, size_t capacity) {
  ssize_t count;
  do {
    count = recv(descriptor, buffer, capacity, 0);
  } while (count < 0 && errno == EINTR);
  return count;
}

void SendAll(int descriptor, const std::string& bytes) {
  size_t offset = 0;
  while (offset < bytes.size()) {
    const ssize_t count = send(descriptor, bytes.data() + offset,
                               bytes.size() - offset, MSG_NOSIGNAL);
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      return;
    }
    offset += count;
  }
}

std::string Lowercase(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

// One loom-serve stand-in on an ephemeral port. Each connection carries one
// request and a response, as loom-serve does.
class MockInstance {
 public:
  struct Model {
    std::string id;
    bool ready;
  };

  explicit MockInstance(std::string name) : name_(std::move(name)) {
    listener_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(address);
    if (bind(listener_, reinterpret_cast<sockaddr*>(&address), length) != 0 ||
        listen(listener_, 256) != 0 ||
        getsockname(listener_, reinterpret_cast<sockaddr*>(&address),
                    &length) != 0) {
      ADD_FAILURE() << "mock listener setup failed";
    }
    port_ = ntohs(address.sin_port);
    stop_ = eventfd(0, EFD_CLOEXEC);
    models_ = {{"m", true}};
    thread_ = std::thread([this] { Accept(); });
  }

  ~MockInstance() { Stop(); }

  // Closes the listener so later connections are refused.
  void Stop() {
    if (stopped_.exchange(true)) {
      return;
    }
    const uint64_t value = 1;
    ASSERT_EQ(write(stop_, &value, sizeof(value)), (ssize_t)sizeof(value));
    thread_.join();
    close(listener_);
    close(stop_);
    std::vector<std::thread> connections;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      connections.swap(connections_);
    }
    for (std::thread& connection : connections) {
      connection.join();
    }
  }

  int port() const { return port_; }
  std::string address() const { return "127.0.0.1:" + std::to_string(port_); }

  void SetReport(int pending, std::vector<Model> models = {{"m", true}},
                 int status_code = 200) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ = pending;
    models_ = std::move(models);
    status_code_ = status_code;
  }

  std::string last_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_request_;
  }

  std::atomic<int> hits{0};
  std::atomic<int> delay_ms{0};
  std::atomic<int> event_delay_ms{20};
  std::atomic<int> refuse_with{0};
  // Requests whose router connection closed while the mock was still delaying.
  std::atomic<int> abandoned{0};

 private:
  void Accept() {
    for (;;) {
      pollfd descriptors[] = {{listener_, POLLIN, 0}, {stop_, POLLIN, 0}};
      const int result = poll(descriptors, 2, -1);
      if (result < 0 && errno == EINTR) {
        continue;
      }
      if (result < 0 || descriptors[1].revents) {
        return;
      }
      const int connection = accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC);
      if (connection < 0) {
        continue;
      }
      std::lock_guard<std::mutex> lock(mutex_);
      connections_.emplace_back([this, connection] {
        Handle(connection);
        close(connection);
      });
    }
  }

  static bool ReadRequest(int descriptor, std::string* out_head,
                          std::string* out_body) {
    std::string bytes;
    size_t head_end = std::string::npos;
    char buffer[4096];
    while (head_end == std::string::npos) {
      const ssize_t count = Receive(descriptor, buffer, sizeof(buffer));
      if (count <= 0) {
        return false;
      }
      bytes.append(buffer, count);
      head_end = bytes.find("\r\n\r\n");
    }
    *out_head = bytes.substr(0, head_end + 2);
    *out_body = bytes.substr(head_end + 4);
    size_t length = 0;
    const std::string lower = Lowercase(*out_head);
    const size_t field = lower.find("\r\ncontent-length:");
    if (field != std::string::npos) {
      length = std::stoul(lower.substr(field + 17));
    }
    while (out_body->size() < length) {
      const ssize_t count = Receive(descriptor, buffer, sizeof(buffer));
      if (count <= 0) {
        return false;
      }
      out_body->append(buffer, count);
    }
    return true;
  }

  static void Reply(int descriptor, int code, const std::string& body) {
    SendAll(descriptor, "HTTP/1.1 " + std::to_string(code) +
                            " Mock\r\nContent-Type: application/json\r\n"
                            "Keep-Alive: timeout=5\r\nContent-Length: " +
                            std::to_string(body.size()) +
                            "\r\nConnection: close\r\n\r\n" + body);
  }

  std::string Report() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string data;
    for (const Model& model : models_) {
      data += std::string(data.empty() ? "" : ",") + "{\"id\":\"" + model.id +
              "\",\"loom\":{\"kind\":\"text\",\"registration\":\"" +
              (model.ready ? "ready" : "preparing") +
              "\"},\"status\":{\"phase\":\"idle\",\"queued_requests\":" +
              std::to_string(pending_) +
              ",\"active_requests\":0,\"admission\":\"open\","
              "\"held_requests\":0}}";
    }
    return "{\"object\":\"list\",\"data\":[" + data + "],\"server\":{}}";
  }

  void Stream(int descriptor) {
    SendAll(descriptor,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Transfer-Encoding: chunked\r\n\r\n");
    for (int i = 0; i < kStreamEvents; ++i) {
      const std::string event =
          "data: " + name_ + "-" + std::to_string(i) + "\n\n";
      char size[16];
      snprintf(size, sizeof(size), "%zx\r\n", event.size());
      SendAll(descriptor, size + event + "\r\n");
      std::this_thread::sleep_for(std::chrono::milliseconds(event_delay_ms));
    }
    SendAll(descriptor, "0\r\n\r\n");
  }

  void Handle(int descriptor) {
    std::string head;
    std::string body;
    if (!ReadRequest(descriptor, &head, &body)) {
      return;
    }
    const std::string method = head.substr(0, head.find(' '));
    const size_t target_begin = head.find(' ') + 1;
    const std::string target =
        head.substr(target_begin, head.find(' ', target_begin) - target_begin);
    if (method == "GET" && target == "/v1/status") {
      int code;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        code = status_code_;
      }
      Reply(descriptor, code, Report());
      return;
    }
    if (method == "GET") {
      Reply(descriptor, 200,
            "{\"backend\":\"" + name_ + "\",\"path\":\"" + target + "\"}");
      return;
    }
    ++hits;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      last_request_ = head;
    }
    if (const int code = refuse_with.load()) {
      Reply(descriptor, code,
            "{\"backend\":\"" + name_ + "\",\"error\":\"refused\"}");
      return;
    }
    pollfd peer = {descriptor, POLLIN, 0};
    char probe = 0;
    if (poll(&peer, 1, delay_ms) > 0 &&
        recv(descriptor, &probe, 1, MSG_PEEK) <= 0) {
      ++abandoned;
      return;
    }
    if (body.find("\"stream\":true") != std::string::npos) {
      Stream(descriptor);
    } else {
      Reply(descriptor, 200,
            "{\"backend\":\"" + name_ + "\",\"path\":\"" + target + "\"}");
    }
  }

  const std::string name_;
  int listener_ = -1;
  int stop_ = -1;
  int port_ = 0;
  std::atomic<bool> stopped_{false};
  std::thread thread_;
  std::mutex mutex_;
  std::vector<std::thread> connections_;
  std::string last_request_;
  int pending_ = 0;
  int status_code_ = 200;
  std::vector<Model> models_;
};

struct Response {
  int status = 0;
  std::string head;
  std::string body;
  // Milliseconds from sending until the first body byte and until EOF.
  double first_body_ms = 0;
  double total_ms = 0;
};

std::string Message(const char* role, const std::string& content) {
  return std::string("{\"role\":\"") + role + "\",\"content\":\"" + content +
         "\"}";
}

std::string Padding(int tokens) {
  return "," + Message("assistant", std::string(tokens * 4, 'x'));
}

std::string Chat(const std::string& user, const std::string& history = "",
                 bool stream = false, const std::string& model = "m") {
  return "{\"model\":\"" + model + "\",\"messages\":[" +
         Message("system", "sys") + "," + Message("user", user) + history +
         "],\"stream\":" + (stream ? "true" : "false") + "}";
}

// Returns the scalar after |key| at or beyond |from|, without quotes.
std::string Scalar(const std::string& json, const std::string& key,
                   size_t from = 0) {
  const std::string field = "\"" + key + "\":";
  size_t begin = json.find(field, from);
  if (begin == std::string::npos) {
    return "";
  }
  begin += field.size();
  const bool quoted = json[begin] == '"';
  begin += quoted ? 1 : 0;
  const size_t end = json.find_first_of(quoted ? "\"" : ",}", begin);
  return json.substr(begin, end - begin);
}

std::string Backend(const Response& response) {
  return Scalar(response.body, "backend");
}

class RouterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    a_ = std::make_unique<MockInstance>("A");
    b_ = std::make_unique<MockInstance>("B");
  }

  void TearDown() override {
    if (thread_.joinable()) {
      loom_serve_http_server_request_stop(server_);
      thread_.join();
      IREE_EXPECT_OK(run_status_);
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    loom_router_free(router_);
    iree_async_proactor_pool_release(pool_);
    loom_router_configuration_deinitialize(&configuration_);
    a_.reset();
    b_.reset();
  }

  void Start(int cooloff_ms = 60000, const std::string& a_fields = "",
             const std::string& b_fields = "") {
    const std::string json =
        "{\"listen\":\"127.0.0.1:0\",\"max_skew\":1,\"reprefill_tokens\":100,"
        "\"affinity_capacity\":100,\"timeout_ms\":10000,\"cooloff_ms\":" +
        std::to_string(cooloff_ms) +
        ",\"probe_interval_ms\":3600000,\"instances\":[{\"name\":\"a\","
        "\"address\":\"" +
        a_->address() + "\"" + a_fields + "},{\"name\":\"b\",\"address\":\"" +
        b_->address() + "\"" + b_fields + "}]}";
    IREE_ASSERT_OK(loom_router_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_allocator_system(), &configuration_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    auto server_options = loom_serve_http_server_options_default();
    server_options.connection_capacity = configuration_.connections;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool_, &server_options, iree_allocator_system(), &server_));
    IREE_ASSERT_OK(loom_router_allocate(&configuration_, server_,
                                        iree_allocator_system(), &router_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = configuration_.listen;
    listener_options.backlog = 128;
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, iree_allocator_system(), &listener_));
    const auto* address = loom_serve_http_listener_address(listener_);
    port_ =
        ntohs(reinterpret_cast<const sockaddr_in*>(address->storage)->sin_port);
    thread_ = std::thread([this] { run_status_ = loom_router_run(router_); });
    // Requests are claimed only after the initial probe completes.
    ASSERT_EQ(Request("GET", "/router/status").status, 200);
  }

  Response Request(const std::string& method, const std::string& target,
                   const std::string& body = "",
                   const std::string& headers = "") {
    Response response;
    const auto begin = std::chrono::steady_clock::now();
    const int client = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port_);
    timeval timeout = {30, 0};
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    if (connect(client, reinterpret_cast<sockaddr*>(&address),
                sizeof(address)) != 0) {
      ADD_FAILURE() << "connect to router failed";
      close(client);
      return response;
    }
    SendAll(client, method + " " + target +
                        " HTTP/1.1\r\nHost: router\r\n"
                        "Content-Type: application/json\r\n" +
                        headers + "Content-Length: " +
                        std::to_string(body.size()) + "\r\n\r\n" + body);
    std::string bytes;
    char buffer[4096];
    size_t head_end = std::string::npos;
    for (;;) {
      const ssize_t count = Receive(client, buffer, sizeof(buffer));
      if (count <= 0) {
        break;
      }
      bytes.append(buffer, count);
      if (head_end == std::string::npos) {
        head_end = bytes.find("\r\n\r\n");
      }
      if (head_end != std::string::npos && !response.first_body_ms &&
          bytes.size() > head_end + 4) {
        response.first_body_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count();
      }
    }
    close(client);
    response.total_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
    if (head_end == std::string::npos || bytes.size() < 12) {
      return response;
    }
    response.status = std::stoi(bytes.substr(9, 3));
    response.head = bytes.substr(0, head_end + 2);
    response.body = bytes.substr(head_end + 4);
    return response;
  }

  Response PostChat(const std::string& user, const std::string& history = "",
                    const std::string& headers = "", bool stream = false,
                    const std::string& model = "m") {
    return Request("POST", "/v1/chat/completions",
                   Chat(user, history, stream, model), headers);
  }

  std::string ServedBy(const std::string& user, const std::string& history = "",
                       const std::string& headers = "") {
    const Response response = PostChat(user, history, headers);
    EXPECT_EQ(response.status, 200) << response.body;
    return Backend(response);
  }

  std::string Status() { return Request("GET", "/router/status").body; }

  // Reads one numeric or boolean field of an instance's status entry.
  std::string Field(const std::string& name, const std::string& field) {
    const std::string status = Status();
    const size_t entry = status.find("\"name\":\"" + name + "\"");
    return entry == std::string::npos ? "" : Scalar(status, field, entry);
  }

  MockInstance* Mock(const std::string& name) {
    return name == "A" ? a_.get() : b_.get();
  }
  static std::string Other(const std::string& name) {
    return name == "A" ? "B" : "A";
  }

  std::unique_ptr<MockInstance> a_;
  std::unique_ptr<MockInstance> b_;
  loom_router_configuration_t configuration_ = {};
  iree_async_proactor_pool_t* pool_ = nullptr;
  loom_serve_http_server_t* server_ = nullptr;
  loom_router_t* router_ = nullptr;
  loom_serve_http_listener_t* listener_ = nullptr;
  int port_ = 0;
  std::thread thread_;
  iree_status_t run_status_ = iree_ok_status();
};

TEST_F(RouterTest, NewConversationsSpreadAcrossInstances) {
  Start();
  a_->delay_ms = b_->delay_ms = 300;
  std::vector<std::string> names(4);
  std::vector<std::thread> clients;
  for (int i = 0; i < 4; ++i) {
    clients.emplace_back(
        [this, i, &names] { names[i] = ServedBy("q" + std::to_string(i)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  for (std::thread& client : clients) {
    client.join();
  }
  std::sort(names.begin(), names.end());
  EXPECT_EQ(names, (std::vector<std::string>{"A", "A", "B", "B"}));
}

TEST_F(RouterTest, ReturningConversationSticksAsHistoryGrows) {
  Start();
  const std::string first = ServedBy("hello");
  for (int turns = 1; turns < 4; ++turns) {
    EXPECT_EQ(ServedBy("hello", Padding(turns)), first);
  }
  const std::string status = Status();
  EXPECT_NE(status.find("\"affinity_size\":1,"), std::string::npos) << status;
}

TEST_F(RouterTest, SessionIdOverridesContentHash) {
  Start();
  const std::string home = ServedBy("same", Padding(400));
  Mock(home)->SetReport(5);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("same", Padding(400)), home);
  const std::string session =
      ServedBy("same", Padding(400), "X-Session-Id: s2\r\n");
  EXPECT_EQ(session, Other(home));
  EXPECT_EQ(ServedBy("different", "", "X-Session-Id: s2\r\n"), session);
}

TEST_F(RouterTest, SkewMovesASmallReturningConversation) {
  Start();
  const std::string home = ServedBy("small");
  Mock(home)->SetReport(5);
  loom_router_probe(router_);
  const std::string moved = ServedBy("small", Padding(10));
  EXPECT_EQ(moved, Other(home));
  Mock(home)->SetReport(0);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("small", Padding(10)), moved);
}

TEST_F(RouterTest, SkewKeepsALargeReturningConversation) {
  Start();
  const std::string home = ServedBy("large");
  Mock(home)->SetReport(5);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("large", Padding(4000)), home);
}

TEST_F(RouterTest, ReportedRequestsPlaceNewConversations) {
  Start();
  a_->SetReport(3);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("n0"), "B");
  EXPECT_EQ(Field("a", "pending"), "3");
  a_->SetReport(0);
  b_->SetReport(2);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("n1"), "A");
}

TEST_F(RouterTest, WeightScalesReportedLoad) {
  Start(60000, ",\"weight\":4");
  a_->SetReport(3);
  b_->SetReport(1);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("w0"), "A");
  a_->SetReport(5);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("w1"), "B");
}

TEST_F(RouterTest, FailedProbeMarksInstanceUnhealthy) {
  Start();
  a_->SetReport(0, {{"m", true}}, 500);
  loom_router_probe(router_);
  EXPECT_EQ(Field("a", "healthy"), "false");
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(ServedBy("p" + std::to_string(i)), "B");
  }
  a_->SetReport(0);
  loom_router_probe(router_);
  EXPECT_EQ(Field("a", "healthy"), "true");
  EXPECT_EQ(ServedBy("p9"), "A");
}

TEST_F(RouterTest, UnreadyModelIsAvoided) {
  Start();
  a_->SetReport(0, {{"m", false}});
  loom_router_probe(router_);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(ServedBy("u" + std::to_string(i)), "B");
  }
}

TEST_F(RouterTest, ConnectionErrorFailsOverAndCoolsOff) {
  Start();
  a_->Stop();
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(ServedBy("d" + std::to_string(i)), "B");
  }
  EXPECT_EQ(Field("a", "healthy"), "false");
  EXPECT_EQ(Field("a", "errors"), "1");
  EXPECT_EQ(Field("b", "healthy"), "true");
}

TEST_F(RouterTest, CooloffExpires) {
  Start(200);
  a_->refuse_with = 500;
  EXPECT_EQ(ServedBy("c0"), "B");
  EXPECT_EQ(Field("a", "healthy"), "false");
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_EQ(Field("a", "healthy"), "true");
}

TEST_F(RouterTest, ServerErrorIsRetriedElsewhere) {
  Start();
  a_->refuse_with = 500;
  EXPECT_EQ(ServedBy("e"), "B");
  EXPECT_EQ(a_->hits + b_->hits, 2);
  EXPECT_EQ(Field("a", "healthy"), "false");
}

TEST_F(RouterTest, ServiceUnavailableIsRetriedOnTheOtherInstance) {
  Start();
  a_->refuse_with = 503;
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(ServedBy("r" + std::to_string(i)), "B");
  }
  EXPECT_EQ(Field("a", "healthy"), "true");
  EXPECT_EQ(Field("a", "refusals"), "3");
}

TEST_F(RouterTest, TooManyRequestsIsRetriedOnTheOtherInstance) {
  Start();
  b_->refuse_with = 429;
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(ServedBy("t" + std::to_string(i)), "A");
  }
}

TEST_F(RouterTest, RefusalReachesTheClientOnlyWhenBothRefuse) {
  Start();
  a_->refuse_with = b_->refuse_with = 503;
  const Response response = PostChat("both");
  EXPECT_EQ(response.status, 503);
  EXPECT_NE(response.body.find("\"error\":\"refused\""), std::string::npos)
      << response.body;
  EXPECT_NE(response.head.find("Content-Type: application/json"),
            std::string::npos);
}

TEST_F(RouterTest, AllInstancesDownNamesEachInstance) {
  Start();
  a_->Stop();
  b_->Stop();
  const Response response = PostChat("none");
  EXPECT_EQ(response.status, 502);
  EXPECT_NE(response.body.find(a_->address()), std::string::npos)
      << response.body;
  EXPECT_NE(response.body.find(b_->address()), std::string::npos);
  EXPECT_NE(response.body.find("loom_route_error"), std::string::npos);
}

TEST_F(RouterTest, StreamChunksArriveInOrderAsProduced) {
  Start();
  a_->event_delay_ms = b_->event_delay_ms = 200;
  const Response response = PostChat("s", "", "", /*stream=*/true);
  EXPECT_EQ(response.status, 200);
  EXPECT_NE(response.head.find("Content-Type: text/event-stream"),
            std::string::npos);
  EXPECT_EQ(response.head.find("Transfer-Encoding"), std::string::npos);
  const std::string backend = response.body.substr(6, 1);
  std::string expected;
  for (int i = 0; i < kStreamEvents; ++i) {
    expected += "data: " + backend + "-" + std::to_string(i) + "\n\n";
  }
  EXPECT_EQ(response.body, expected);
  EXPECT_LT(response.first_body_ms + 500, response.total_ms);
}

// A client that goes away while its instance is still silent closes the
// router's connection to that instance, which is what cancels the request.
TEST_F(RouterTest, AClientThatGoesAwayClosesItsInstanceConnection) {
  Start();
  a_->delay_ms = b_->delay_ms = 10000;
  for (const bool stream : {false, true}) {
    const int before = a_->abandoned + b_->abandoned;
    const int client = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port_);
    ASSERT_EQ(connect(client, reinterpret_cast<sockaddr*>(&address),
                      sizeof(address)),
              0);
    const std::string body = Chat("gone", "", stream, "m");
    SendAll(client,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: router\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body);
    while (a_->hits + b_->hits == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const struct linger reset = {1, 0};
    ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
              0);
    close(client);
    const auto begin = std::chrono::steady_clock::now();
    while (a_->abandoned + b_->abandoned == before &&
           std::chrono::steady_clock::now() - begin <
               std::chrono::seconds(5)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(a_->abandoned + b_->abandoned, before + 1) << stream;
    a_->hits = b_->hits = 0;
  }
}

TEST_F(RouterTest, GetPathsGoToAnInstanceUnchanged) {
  Start();
  const Response response = Request("GET", "/v1/models?x=1");
  EXPECT_EQ(response.status, 200);
  EXPECT_NE(response.body.find("\"path\":\"/v1/models?x=1\""),
            std::string::npos)
      << response.body;
  EXPECT_EQ(response.head.find("Keep-Alive"), std::string::npos);
}

TEST_F(RouterTest, ForwardedRequestCarriesEndToEndHeadersOnly) {
  Start();
  PostChat("h", "", "X-Custom: 7\r\nProxy-Authorization: x\r\n");
  const std::string head =
      a_->last_request().empty() ? b_->last_request() : a_->last_request();
  EXPECT_NE(head.find("X-Custom: 7\r\n"), std::string::npos) << head;
  EXPECT_EQ(head.find("Proxy-Authorization"), std::string::npos);
  EXPECT_EQ(head.find("Host: router"), std::string::npos);
  EXPECT_NE(head.find("Connection: close\r\n"), std::string::npos);
}

TEST_F(RouterTest, RouterStatusReportsInstancesAndAffinity) {
  Start();
  ServedBy("x");
  const std::string status = Status();
  const int requests =
      std::stoi(Field("a", "requests")) + std::stoi(Field("b", "requests"));
  EXPECT_EQ(requests, 1);
  EXPECT_NE(status.find("\"affinity_size\":1,\"affinity_capacity\":100"),
            std::string::npos)
      << status;
  for (const char* field :
       {"\"inflight\":", "\"healthy\":", "\"requests\":", "\"errors\":",
        "\"refusals\":", "\"pending\":", "\"probe\":{\"reachable\":true"}) {
    EXPECT_NE(status.find(field), std::string::npos) << field;
  }
}

TEST_F(RouterTest, DeclaredModelsRestrictPlacement) {
  Start(60000, ",\"models\":[\"tp0\"]", ",\"models\":[\"other\"]");
  a_->SetReport(5, {{"tp0", true}});
  b_->SetReport(0, {{"other", true}});
  loom_router_probe(router_);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(Backend(PostChat("m" + std::to_string(i), "", "", false, "tp0")),
              "A");
  }
  EXPECT_EQ(Backend(PostChat("o", "", "", false, "other")), "B");
  const Response missing = PostChat("x", "", "", false, "absent");
  EXPECT_EQ(missing.status, 404);
  EXPECT_NE(missing.body.find("model_not_found"), std::string::npos)
      << missing.body;
  EXPECT_NE(missing.body.find("absent"), std::string::npos);
  EXPECT_EQ(Request("GET", "/v1/models").status, 200);
  EXPECT_EQ(
      Backend(Request("GET", "/v1/models/tp0", "", "X-Loom-Model: tp0\r\n")),
      "A");
}

TEST_F(RouterTest, UndeclaredModelsAreLearnedFromProbes) {
  Start();
  a_->SetReport(0, {{"tp0", true}});
  b_->SetReport(0, {{"m", true}});
  loom_router_probe(router_);
  EXPECT_EQ(Backend(PostChat("l0", "", "", false, "tp0")), "A");
  EXPECT_EQ(Backend(PostChat("l1", "", "", false, "m")), "B");
  EXPECT_EQ(PostChat("l2", "", "", false, "zz").status, 404);
}

TEST_F(RouterTest, SessionsAndCheckpointsStayWithTheirHolder) {
  Start();
  const std::string holder = ServedBy("chat", "", "X-Loom-Session: s1\r\n");
  Mock(holder)->SetReport(9);
  loom_router_probe(router_);
  EXPECT_EQ(ServedBy("next", "", "X-Loom-Session: s1\r\n"), holder);
  const Response pin =
      Request("POST", "/v1/checkpoints/c1", "", "X-Loom-Session: s1\r\n");
  EXPECT_EQ(Backend(pin), holder);
  EXPECT_EQ(
      ServedBy("fork", "", "X-Loom-Checkpoint: c1\r\nX-Loom-Session: s2\r\n"),
      holder);
  EXPECT_EQ(ServedBy("fork2", "", "X-Loom-Session: s2\r\n"), holder);
  EXPECT_EQ(Backend(Request("POST", "/v1/checkpoints/c1/suspend")), holder);
  EXPECT_EQ(Backend(Request("DELETE", "/v1/checkpoints/c1")), holder);
  EXPECT_EQ(ServedBy("after", "", "X-Loom-Checkpoint: c1\r\n"), Other(holder));
  const std::string forwarded = Mock(holder)->last_request();
  EXPECT_NE(forwarded.find("DELETE /v1/checkpoints/c1 HTTP/1.1"),
            std::string::npos)
      << forwarded;
}

TEST_F(RouterTest, SixtyFourSimultaneousClientsAreAllAnswered) {
  Start();
  a_->delay_ms = b_->delay_ms = 50;
  std::vector<Response> responses(64);
  std::vector<std::thread> clients;
  for (int i = 0; i < 64; ++i) {
    clients.emplace_back([this, i, &responses] {
      responses[i] = PostChat("c" + std::to_string(i));
    });
  }
  for (std::thread& client : clients) {
    client.join();
  }
  std::vector<std::string> names;
  for (const Response& response : responses) {
    EXPECT_EQ(response.status, 200);
    names.push_back(Backend(response));
  }
  EXPECT_NE(std::find(names.begin(), names.end(), "A"), names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "B"), names.end());
  EXPECT_EQ(a_->hits + b_->hits, 64);
  EXPECT_EQ(Field("a", "inflight"), "0");
  EXPECT_EQ(Field("b", "inflight"), "0");
}

}  // namespace
