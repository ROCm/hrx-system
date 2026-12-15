// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef HRX_CTS_CORE_AMDGPU_TEST_DATA_HPP_
#define HRX_CTS_CORE_AMDGPU_TEST_DATA_HPP_

#include <cstddef>
#include <string>
#include <utility>

namespace hrx_cts {

// Embedded fixtures use the same exact-to-generic mapping as the loader.
inline constexpr std::pair<const char*, const char*> kAmdgpuCodeObjects[] = {
#define IREE_AMDGPU_TARGET_MAPPING(target, code_object, ...) \
  {target, code_object},
#include "build_tools/amdgpu/identity_catalog.inl"
#undef IREE_AMDGPU_TARGET_MAPPING
};

// One embedded fixture compatible with an AMDGPU architecture.
template <typename File>
struct AmdgpuTestImage {
  // Embedded file containing the code-object bytes.
  const File* file = nullptr;
  // Canonical AMDGPU target key implemented by the code object.
  std::string target_key;
};

template <typename File>
inline const File* FindAmdgpuTestImageForTarget(
    const std::string& target_key, const std::string& filename_prefix,
    const File* files, size_t file_count) {
  std::string filename = filename_prefix;
  for (char c : target_key) {
    filename += (c == '-' || c == '.') ? '_' : c;
  }
  filename += ".so";
  for (size_t i = 0; i < file_count; ++i) {
    if (filename == files[i].name) {
      return &files[i];
    }
  }
  return nullptr;
}

// Finds the exact or generic code object selected for |architecture|.
template <typename File>
inline AmdgpuTestImage<File> FindAmdgpuTestImage(
    std::string architecture, const std::string& filename_prefix,
    const File* files, size_t file_count) {
  const size_t feature_position = architecture.find(':');
  if (feature_position != std::string::npos) {
    architecture.resize(feature_position);
  }
  if (const File* file = FindAmdgpuTestImageForTarget(
          architecture, filename_prefix, files, file_count)) {
    return AmdgpuTestImage<File>{file, architecture};
  }
  for (const auto& [target, code_object] : kAmdgpuCodeObjects) {
    if (architecture != target || architecture == code_object) {
      continue;
    }
    if (const File* file = FindAmdgpuTestImageForTarget(
            code_object, filename_prefix, files, file_count)) {
      return AmdgpuTestImage<File>{file, code_object};
    }
    break;
  }
  return {};
}

}  // namespace hrx_cts

#endif  // HRX_CTS_CORE_AMDGPU_TEST_DATA_HPP_
