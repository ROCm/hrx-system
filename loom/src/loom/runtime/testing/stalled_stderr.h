// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_TESTING_STALLED_STDERR_H_
#define LOOM_RUNTIME_TESTING_STALLED_STDERR_H_

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <utility>

#include "iree/testing/gtest.h"

namespace loom_runtime::testing {

// A genuinely full inherited stderr pipe reproduces the serving boundary: any
// synchronous diagnostic write on the only worker prevents inference progress.
// Restoration drains accepted writes before closing the read end, including on
// a failed assertion. The outer test harness owns the deadlock guard.
class StalledStderr {
 public:
  void Begin() {
    ASSERT_EQ(pipe2(pipe_, O_CLOEXEC | O_NONBLOCK), 0);
    saved_ = dup(STDERR_FILENO);
    ASSERT_GE(saved_, 0);
    const char bytes[4096] = {};
    ssize_t result;
    do {
      result = write(pipe_[1], bytes, sizeof(bytes));
      if (result > 0) {
        padding_ += static_cast<size_t>(result);
      }
    } while (result > 0 || (result < 0 && errno == EINTR));
    ASSERT_EQ(result, -1);
    ASSERT_EQ(errno, EAGAIN);
    ASSERT_EQ(fcntl(pipe_[1], F_SETFL, 0), 0);
    ASSERT_EQ(fcntl(pipe_[0], F_SETFL, 0), 0);
    ASSERT_EQ(dup2(pipe_[1], STDERR_FILENO), STDERR_FILENO);
    ASSERT_EQ(close(std::exchange(pipe_[1], -1)), 0);
  }

  // Drains just the initial padding. A bounded report can then finish and
  // its writer can join before the destructor restores process stderr.
  void Resume() {
    char bytes[4096];
    while (padding_) {
      const ssize_t count =
          read(pipe_[0], bytes, std::min(sizeof(bytes), padding_));
      if (count < 0 && errno == EINTR) {
        continue;
      }
      ASSERT_GT(count, 0);
      padding_ -= static_cast<size_t>(count);
    }
  }

  // Restores stderr and returns application bytes left in the pipe. After
  // Resume, join writers before ending capture.
  std::string End() {
    std::string output;
    if (saved_ >= 0) {
      EXPECT_EQ(dup2(saved_, STDERR_FILENO), STDERR_FILENO);
      EXPECT_EQ(close(std::exchange(saved_, -1)), 0);
    }
    if (pipe_[1] >= 0) {
      EXPECT_EQ(close(std::exchange(pipe_[1], -1)), 0);
    }
    if (pipe_[0] >= 0) {
      char bytes[4096];
      ssize_t result;
      do {
        result = read(pipe_[0], bytes, sizeof(bytes));
        if (result > 0) {
          const size_t count = static_cast<size_t>(result);
          const size_t skip = std::min(count, padding_);
          padding_ -= skip;
          output.append(bytes + skip, count - skip);
        }
      } while (result > 0 || (result < 0 && errno == EINTR));
      EXPECT_EQ(result, 0);
      EXPECT_EQ(close(std::exchange(pipe_[0], -1)), 0);
    }
    return output;
  }

  ~StalledStderr() { End(); }

 private:
  // Owned saved process stderr, restored before draining the full pipe.
  int saved_ = -1;
  // Owned read and write handles; the write handle moves into stderr.
  int pipe_[2] = {-1, -1};
  // Initial filler bytes still ahead of application output in the pipe.
  size_t padding_ = 0;
};

}  // namespace loom_runtime::testing

#endif  // LOOM_RUNTIME_TESTING_STALLED_STDERR_H_
