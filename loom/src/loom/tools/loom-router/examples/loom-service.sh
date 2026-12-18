#!/bin/sh
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -eu

root="$HOME/loom"
router=loom-router.service

usage() {
  echo "usage: ${0##*/} start|stop|restart|status|logs [replica...]" >&2
  exit 64
}

start() {
  for replica; do
    set -- "$@" "loom-serve@$replica.service"
    shift
  done
  for unit in "$@" "$router"; do
    systemctl --user reset-failed "$unit" 2>/dev/null || true
  done
  systemctl --user start "$@"
  systemctl --user start "$router"
}

stop() {
  for replica; do
    set -- "$@" "loom-serve@$replica.service"
    shift
  done
  if [ "$all" = 1 ]; then
    systemctl --user stop "$router"
  fi
  systemctl --user stop "$@"
}

fetch() {
  if command -v curl >/dev/null 2>&1; then
    curl --silent --fail --max-time 5 "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -t 1 -T 5 -O - "$1"
  else
    echo "status needs curl or wget" >&2
    return 1
  fi
}

state() {
  printf '%-28s %-10s' "$1" "$(systemctl --user is-active "$1" || true)"
}

status() {
  for replica; do
    listen=$(sed -n 's/^LOOM_SERVE_LISTEN=//p' "$root/$replica/env" | tr -d "\"'")
    state "loom-serve@$replica.service"
    if models=$(fetch "http://$listen/v1/models"); then
      ids=$(printf '%s' "$models" | tr ',' '\n' |
        sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' |
        tr '\n' ' ')
      if [ -n "$ids" ]; then
        printf ' %s ready %s\n' "$listen" "${ids% }"
      else
        printf ' %s loading\n' "$listen"
      fi
    else
      printf ' %s unreachable\n' "$listen"
    fi
  done
  listen=$(sed -n 's/.*"listen"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    "$root/router.json" | head -n 1)
  state "$router"
  if body=$(fetch "http://$listen/router/status"); then
    printf ' %s\n%s\n' "$listen" "$body"
  else
    printf ' %s unreachable\n' "$listen"
  fi
}

logs() {
  for replica; do
    set -- "$@" "$root/$replica/loom-serve.log"
    shift
  done
  if [ "$all" = 1 ]; then
    set -- "$@" "$root/router.log"
  fi
  tail -n 50 "$@"
}

[ "$#" -ge 1 ] || usage
command=$1
shift
case $command in
  start | stop | restart | status | logs) ;;
  *) usage ;;
esac

all=0
if [ "$#" -eq 0 ]; then
  all=1
  for env in "$root"/*/env; do
    [ -f "$env" ] || continue
    replica=${env%/env}
    set -- "$@" "${replica##*/}"
  done
  if [ "$#" -eq 0 ]; then
    echo "no replicas: $root/*/env not found" >&2
    exit 1
  fi
fi
for replica; do
  case $replica in
    '' | *[!A-Za-z0-9_.-]*)
      echo "invalid replica name '$replica'" >&2
      exit 64
      ;;
  esac
  if [ ! -f "$root/$replica/env" ]; then
    echo "no replica '$replica': $root/$replica/env not found" >&2
    exit 1
  fi
done

case $command in
  start) start "$@" ;;
  stop) stop "$@" ;;
  restart)
    stop "$@"
    start "$@"
    ;;
  status) status "$@" ;;
  logs) logs "$@" ;;
esac
