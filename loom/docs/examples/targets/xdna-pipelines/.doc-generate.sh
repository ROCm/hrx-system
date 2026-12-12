#!/usr/bin/env bash
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=loom/docs/examples/example.shlib
source "${LOOM_EXAMPLE_LIBRARY:-${script_dir}/../../example.shlib}"
repo_root="${LOOM_EXAMPLE_REPO_ROOT}"
loom_example_configure_inputs \
  --config=loom-importer-cxx \
  tool:loom-format \
  tool:loom-import-cxx \
  tool:loom-compile

output_dir="${1:-${TEST_UNDECLARED_OUTPUTS_DIR:-${repo_root}/build/loom-docs/examples/targets/xdna-pipelines}}"
mkdir -p -- "${output_dir}"
source_file="${repo_root}/loom/docs/examples/targets/xdna-pipelines/gated-projection.cxx"
temporary_root="$(mktemp -d "${TMPDIR:-/tmp}/loom-doc-xdna-pipeline.XXXXXX")"
cleanup() {
  rm -r -- "${temporary_root}"
}
trap cleanup EXIT

# The website publishes both lowerings. Each test needs only its own backend.
architectures=(aie2p aie4)
if [[ -n "${LOOM_EXAMPLE_XDNA_ARCH:-}" ]]; then
  architectures=("${LOOM_EXAMPLE_XDNA_ARCH}")
fi

# Publish source and complete compiler-produced IR, without executable caches.
cp -- "${source_file}" "${output_dir}/gated-projection.cxx"
cp -- "${repo_root}/loom/target/amd/xdna/test/native/gated_projection.loom" \
  "${output_dir}/projection-check.loom"
for architecture in "${architectures[@]}"; do
  case "${architecture}" in
    aie2p) profiles=(amd.xdna.strix.17f0_10 amd.xdna.strix_halo.17f0_11) ;;
    aie4) profiles=(1x6) ;;
    *) printf 'unknown XDNA architecture %s\n' "${architecture}" >&2; exit 1 ;;
  esac
  for profile in "${profiles[@]}"; do
    directory="${temporary_root}/${profile}"
    "${repo_root}/loom/docs/examples/targets/xdna-pipelines/run.sh" \
      "${source_file}" "${directory}" "amd.xdna.${architecture}:${profile}"
  done
  # The last profile supplies the downloadable module for this architecture.
  cp -- "${directory}/${architecture}-lower-pipeline.loom" "${output_dir}/"
  if [[ "${architecture}" == "${architectures[0]}" ]]; then
    cp -- "${directory}/imported.loom" "${output_dir}/gated-projection.loom"
    sed -n '/^pipeline.def/,$p' "${directory}/imported.loom" >"${output_dir}/pipeline.loom"
    cp -- "${directory}/outline-pipeline-strands.loom" "${output_dir}/"
  fi
done
