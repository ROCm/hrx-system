// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/features.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/target/arch/spirv/features_tables.inl"

loom_spirv_feature_bits_t loom_spirv_feature_atom_bit(
    loom_spirv_feature_atom_t atom) {
  if (atom <= LOOM_SPIRV_FEATURE_ATOM_UNKNOWN ||
      atom >= LOOM_SPIRV_FEATURE_ATOM_COUNT) {
    return 0;
  }
  return UINT64_C(1) << ((uint32_t)atom % 64);
}

loom_spirv_feature_atom_t loom_spirv_feature_bits_first_atom(
    loom_spirv_feature_bits_t bits) {
  if (bits == 0) {
    return LOOM_SPIRV_FEATURE_ATOM_UNKNOWN;
  }
  const uint32_t position = iree_math_count_trailing_zeros_u64(bits);
  return (loom_spirv_feature_atom_t)(position == 0 ? 64 : position);
}

const loom_spirv_feature_atom_descriptor_t* loom_spirv_feature_atom_descriptor(
    loom_spirv_feature_atom_t atom) {
  if (atom <= LOOM_SPIRV_FEATURE_ATOM_UNKNOWN ||
      atom >= LOOM_SPIRV_FEATURE_ATOM_COUNT) {
    return NULL;
  }
  return &kSpirvFeatureAtoms[atom];
}

iree_string_view_t loom_spirv_feature_atom_name(
    loom_spirv_feature_atom_t atom) {
  const loom_spirv_feature_atom_descriptor_t* descriptor =
      loom_spirv_feature_atom_descriptor(atom);
  return descriptor ? descriptor->name : IREE_SV("unknown");
}

loom_spirv_feature_bits_t loom_spirv_known_feature_bits(void) {
  return LOOM_SPIRV_FEATURE_KNOWN_BITS;
}

loom_spirv_feature_bits_t loom_spirv_feature_bits_with_float_modes(
    loom_spirv_feature_bits_t required, loom_spirv_feature_bits_t available) {
  static const struct {
    // Independently requested F16/F64 modes.
    loom_spirv_feature_bits_t narrow_wide;
    // The F32 mode, which can be independent of F16/F64.
    loom_spirv_feature_bits_t single;
    // A target-supported paired F16/F64 mode.
    loom_spirv_feature_bits_t pair;
    // A target that requires the same mode on all three widths.
    loom_spirv_feature_bits_t all;
  } groups[] = {
      {LOOM_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE |
           LOOM_SPIRV_FEATURE_FLOAT64_DENORM_PRESERVE,
       LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE,
       LOOM_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE,
       LOOM_SPIRV_FEATURE_FLOAT_ALL_DENORM_PRESERVE},
      {LOOM_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE |
           LOOM_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE,
       LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE,
       LOOM_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE,
       LOOM_SPIRV_FEATURE_FLOAT_ALL_ROUNDING_RTE},
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(groups); ++i) {
    if ((required & groups[i].narrow_wide) && (available & groups[i].pair)) {
      required |= groups[i].pair;
    }
    if ((required &
         (groups[i].narrow_wide | groups[i].single | groups[i].pair)) &&
        (available & groups[i].all)) {
      required |= groups[i].pair | groups[i].single;
    }
  }
  return required;
}

loom_spirv_feature_bits_t loom_spirv_feature_bits_with_dependencies(
    loom_spirv_feature_bits_t atom_bits) {
  loom_spirv_feature_bits_t closed_atom_bits = atom_bits;
  for (uint32_t i = LOOM_SPIRV_FEATURE_ATOM_UNKNOWN + 1;
       i < LOOM_SPIRV_FEATURE_ATOM_COUNT; ++i) {
    const loom_spirv_feature_atom_t atom = (loom_spirv_feature_atom_t)i;
    if (iree_any_bit_set(atom_bits, loom_spirv_feature_atom_bit(atom))) {
      closed_atom_bits |= kSpirvFeatureAtoms[atom].required_atom_bits;
    }
  }
  return closed_atom_bits;
}

bool loom_spirv_feature_set_has_atom(
    const loom_spirv_feature_set_t* feature_set,
    loom_spirv_feature_atom_t atom) {
  IREE_ASSERT_ARGUMENT(feature_set);
  return iree_any_bit_set(feature_set->atom_bits,
                          loom_spirv_feature_atom_bit(atom));
}

static bool loom_spirv_feature_set_has_extension(
    const loom_spirv_feature_set_t* feature_set, iree_string_view_t name) {
  for (uint8_t i = 0; i < feature_set->extension_count; ++i) {
    if (iree_string_view_equal(feature_set->extension_names[i], name)) {
      return true;
    }
  }
  return false;
}

static void loom_spirv_feature_set_append_extension(
    loom_spirv_feature_set_t* feature_set, iree_string_view_t name) {
  if (loom_spirv_feature_set_has_extension(feature_set, name)) {
    return;
  }
  feature_set->extension_names[feature_set->extension_count++] = name;
}

static bool loom_spirv_feature_set_has_uint32(const uint32_t* values,
                                              uint8_t count, uint32_t value) {
  for (uint8_t i = 0; i < count; ++i) {
    if (values[i] == value) {
      return true;
    }
  }
  return false;
}

static void loom_spirv_feature_set_append_uint32(uint32_t* values,
                                                 uint8_t* count,
                                                 uint32_t value) {
  if (loom_spirv_feature_set_has_uint32(values, *count, value)) {
    return;
  }
  values[(*count)++] = value;
}

static void loom_spirv_feature_set_apply_models(
    const loom_spirv_feature_atom_descriptor_t* descriptor,
    loom_spirv_feature_set_t* feature_set) {
  if (descriptor->addressing_model != LOOM_SPIRV_ADDRESSING_MODEL_UNSPECIFIED) {
    feature_set->addressing_model = descriptor->addressing_model;
  }
  if (feature_set->memory_model == LOOM_SPIRV_MEMORY_MODEL_UNSPECIFIED) {
    feature_set->memory_model = descriptor->memory_model;
  }
}

static void loom_spirv_feature_set_apply_atom(
    const loom_spirv_feature_atom_descriptor_t* descriptor,
    loom_spirv_feature_set_t* feature_set) {
  feature_set->minimum_spirv_version = iree_max(
      feature_set->minimum_spirv_version, descriptor->minimum_spirv_version);
  loom_spirv_feature_set_apply_models(descriptor, feature_set);
  if (descriptor->atom == LOOM_SPIRV_FEATURE_ATOM_VULKAN_SHADER &&
      feature_set->memory_model == LOOM_SPIRV_MEMORY_MODEL_GLSL450) {
    // GLSL450 uses the Shader capability without VulkanMemoryModel or its
    // corresponding extension.
    loom_spirv_feature_set_append_uint32(feature_set->capabilities,
                                         &feature_set->capability_count,
                                         LOOM_SPIRV_CAPABILITY_SHADER);
    return;
  }
  for (uint8_t i = 0; i < descriptor->extension_count; ++i) {
    loom_spirv_feature_set_append_extension(feature_set,
                                            descriptor->extension_names[i]);
  }
  for (uint8_t i = 0; i < descriptor->capability_count; ++i) {
    loom_spirv_feature_set_append_uint32(feature_set->capabilities,
                                         &feature_set->capability_count,
                                         descriptor->capabilities[i]);
  }
  for (uint8_t i = 0; i < descriptor->opcode_count; ++i) {
    loom_spirv_feature_set_append_uint32(feature_set->opcodes,
                                         &feature_set->opcode_count,
                                         descriptor->opcodes[i]);
  }
  for (uint8_t i = 0; i < descriptor->storage_class_count; ++i) {
    loom_spirv_feature_set_append_uint32(feature_set->storage_classes,
                                         &feature_set->storage_class_count,
                                         descriptor->storage_classes[i]);
  }
  for (uint8_t i = 0; i < descriptor->decoration_count; ++i) {
    loom_spirv_feature_set_append_uint32(feature_set->decorations,
                                         &feature_set->decoration_count,
                                         descriptor->decorations[i]);
  }
}

void loom_spirv_feature_set_prepare(
    loom_spirv_feature_bits_t requested_atom_bits,
    loom_spirv_memory_model_t preferred_model,
    loom_spirv_feature_set_t* out_feature_set) {
  requested_atom_bits =
      loom_spirv_feature_bits_with_dependencies(requested_atom_bits);
  memset(out_feature_set, 0, sizeof(*out_feature_set));
  out_feature_set->atom_bits = requested_atom_bits;
  out_feature_set->addressing_model = LOOM_SPIRV_ADDRESSING_MODEL_UNSPECIFIED;
  out_feature_set->memory_model =
      iree_any_bit_set(requested_atom_bits,
                       LOOM_SPIRV_FEATURE_REQUIRES_VULKAN_MEMORY_MODEL)
          ? LOOM_SPIRV_MEMORY_MODEL_VULKAN
          : preferred_model;
  for (uint32_t i = LOOM_SPIRV_FEATURE_ATOM_UNKNOWN + 1;
       i < LOOM_SPIRV_FEATURE_ATOM_COUNT; ++i) {
    const loom_spirv_feature_atom_t atom = (loom_spirv_feature_atom_t)i;
    if (!iree_any_bit_set(requested_atom_bits,
                          loom_spirv_feature_atom_bit(atom))) {
      continue;
    }
    loom_spirv_feature_set_apply_atom(&kSpirvFeatureAtoms[atom],
                                      out_feature_set);
  }
  if (out_feature_set->addressing_model ==
      LOOM_SPIRV_ADDRESSING_MODEL_UNSPECIFIED) {
    out_feature_set->addressing_model = LOOM_SPIRV_ADDRESSING_MODEL_LOGICAL;
  }
  if (out_feature_set->memory_model == LOOM_SPIRV_MEMORY_MODEL_UNSPECIFIED) {
    out_feature_set->memory_model = LOOM_SPIRV_MEMORY_MODEL_GLSL450;
  }
}
