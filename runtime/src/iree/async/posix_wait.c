// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // ppoll
#endif

#include "iree/async/posix_wait.h"

#if defined(IREE_PLATFORM_APPLE) || defined(IREE_PLATFORM_BSD)
#include <errno.h>
#include <fcntl.h>
#include <sys/event.h>
#include <unistd.h>

int iree_async_posix_kqueue(void) {
#if defined(IREE_PLATFORM_APPLE)
  // XNU creates every kqueue close-on-exec and close-on-fork.
  return kqueue();
#elif defined(IREE_PLATFORM_NETBSD) || defined(KQUEUE_CLOEXEC)
  return kqueue1(O_CLOEXEC);
#else
  int fd = kqueue();
  if (fd >= 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
    int error = errno;
    close(fd);
    errno = error;
    return -1;
  }
  return fd;
#endif
}

iree_status_t iree_async_posix_send_closed_monitor_open(
    int socket_fd, iree_async_primitive_t* out_monitor) {
  int fd = iree_async_posix_kqueue();
  if (fd < 0) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "kqueue for stream send closure");
  }
  struct kevent change;
  EV_SET(&change, socket_fd, EVFILT_WRITE, EV_ADD | EV_CLEAR, 0, 0, NULL);
  if (kevent(fd, &change, 1, NULL, 0, NULL) < 0) {
    int error = errno;
    close(fd);
    return iree_make_status(iree_status_code_from_errno(error),
                            "registering stream write filter");
  }
  *out_monitor = iree_async_primitive_from_fd(fd);
  return iree_ok_status();
}

iree_status_t iree_async_posix_send_closed_monitor_check(int monitor_fd,
                                                         bool* out_closed) {
  struct kevent event;
  struct timespec timeout = {0, 0};
  int count = kevent(monitor_fd, NULL, 0, &event, 1, &timeout);
  if (count < 0 && errno != EINTR) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "kevent for stream send closure");
  }
  if (count > 0 && (event.flags & EV_ERROR)) {
    return iree_make_status(iree_status_code_from_errno((int)event.data),
                            "servicing stream write filter");
  }
  // EV_CLEAR drains ordinary writability. Only EOF on the write filter
  // means further writes are impossible.
  *out_closed = count > 0 && (event.flags & EV_EOF);
  return iree_ok_status();
}

#elif defined(IREE_PLATFORM_LINUX)
#include <errno.h>
#include <sys/epoll.h>
#include <unistd.h>

iree_status_t iree_async_posix_send_closed_monitor_open(
    int socket_fd, iree_async_primitive_t* out_monitor) {
  int fd = epoll_create1(EPOLL_CLOEXEC);
  if (fd < 0) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "epoll_create1 for stream send closure");
  }
  // Older io_uring kernels add EPOLLRDHUP even when it was not requested.
  // Filter down to the implicit HUP and ERR before exposing any readiness.
  struct epoll_event event = {.events = EPOLLET};
  if (epoll_ctl(fd, EPOLL_CTL_ADD, socket_fd, &event) != 0) {
    int error = errno;
    close(fd);
    return iree_make_status(iree_status_code_from_errno(error),
                            "epoll_ctl for stream send closure");
  }
  *out_monitor = iree_async_primitive_from_fd(fd);
  return iree_ok_status();
}

iree_status_t iree_async_posix_send_closed_monitor_check(int monitor_fd,
                                                         bool* out_closed) {
  struct epoll_event event;
  int count = epoll_wait(monitor_fd, &event, 1, 0);
  if (count < 0 && errno != EINTR) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "epoll_wait for stream send closure");
  }
  // An advisory error-queue entry can produce EPOLLERR alone. EPOLLET
  // prevents a busy loop without consuming the entry or clearing SO_ERROR.
  *out_closed = count > 0 && (event.events & EPOLLHUP);
  return iree_ok_status();
}
#endif  // POSIX platforms

#if defined(IREE_PLATFORM_APPLE)
int iree_async_darwin_poll_until(struct pollfd* fds, nfds_t count,
                                 iree_time_t deadline_ns, int timer_fd) {
  if (deadline_ns == IREE_TIME_INFINITE_FUTURE) {
    return poll(fds, count, -1);
  }
  int result = poll(fds, count, 0);
  if (result != 0 || deadline_ns == IREE_TIME_INFINITE_PAST) {
    return result;
  }
  iree_duration_t remaining_ns =
      iree_absolute_deadline_to_timeout_ns(deadline_ns);
  if (remaining_ns == 0) {
    return 0;
  }

  bool owns_timer = timer_fd < 0;
  if (owns_timer) {
    timer_fd = iree_async_posix_kqueue();
    if (timer_fd < 0) {
      return -1;
    }
    remaining_ns = iree_absolute_deadline_to_timeout_ns(deadline_ns);
    if (remaining_ns == 0) {
      close(timer_fd);
      return poll(fds, count, 0);
    }
  }
  // The timer represents an explicit wait deadline. Ordinary EVFILT_TIMER
  // coalescing can sleep longer than even the corresponding millisecond poll.
  struct kevent64_s timer;
  EV_SET64(&timer, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT,
           NOTE_NSECONDS | NOTE_CRITICAL | NOTE_MACH_CONTINUOUS_TIME,
           remaining_ns, 0, 0, 0);
  result = kevent64(timer_fd, &timer, 1, NULL, 0, 0, NULL);
  if (result == 0) {
    fds[count] = (struct pollfd){.fd = timer_fd, .events = POLLIN};
    result = poll(fds, count + 1, -1);
    if (result > 0 && fds[count].revents) {
      --result;
    }
    if (!owns_timer) {
      // poll observes readability without consuming the timer. Remove it
      // whether I/O, expiry, or interruption ended this wait.
      int error = errno;
      timer.flags = EV_DELETE;
      if (kevent64(timer_fd, &timer, 1, NULL, 0, 0, NULL) < 0) {
        return -1;
      }
      if (result < 0) {
        errno = error;
      }
    }
  }
  if (owns_timer) {
    int error = errno;
    close(timer_fd);
    if (result < 0) {
      errno = error;
    }
  }
  return result;
}
#elif defined(IREE_PLATFORM_LINUX) || defined(IREE_PLATFORM_BSD)

int iree_async_posix_poll_until(struct pollfd* fds, nfds_t count,
                                iree_time_t deadline_ns) {
  if (deadline_ns == IREE_TIME_INFINITE_PAST) {
    return poll(fds, count, 0);
  }
  if (deadline_ns == IREE_TIME_INFINITE_FUTURE) {
    return poll(fds, count, -1);
  }
  struct timespec storage;
  const struct timespec* timeout = iree_async_posix_timeout_timespec(
      iree_absolute_deadline_to_timeout_ns(deadline_ns), &storage);
#if defined(IREE_PLATFORM_NETBSD)
  return pollts(fds, count, timeout, NULL);
#else
  return ppoll(fds, count, timeout, NULL);
#endif  // IREE_PLATFORM_NETBSD
}

#endif  // POSIX platforms
