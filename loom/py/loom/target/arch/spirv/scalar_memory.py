# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source-of-truth rows for ordinary SPIR-V storage-buffer memory carriers."""

from __future__ import annotations

from dataclasses import dataclass

from loom.target.arch.spirv.features import feature_bits_value
from loom.target.arch.spirv.ordinary_vector import NATIVE_ORDINARY_VECTOR_LANE_COUNTS
from loom.target.arch.spirv.scalar_alu import BYTE_FLOAT_TYPES, HALF_FLOAT_TYPES


@dataclass(frozen=True, slots=True)
class StorageBufferScalar:
    # Loom element type of the source view.
    source_type: str
    # Name of the physical scalar in SPIR-V descriptor keys.
    suffix: str
    # SPIR-V packet type emitted for this representation.
    scalar_enum: str
    # Bytes occupied by one element in memory.
    byte_width: int
    # Features required to transport and use the ordinary register type.
    feature_atoms: tuple[str, ...] = ()
    # Whether a typed source load/store may select this row directly.
    source_rule_enabled: bool = True

    @property
    def minimum_alignment(self) -> int:
        return self.byte_width

    @property
    def source_types(self) -> tuple[str, ...]:
        # Both FP8 formats use the signed-byte carrier for registers and memory.
        if self.source_type == "i8":
            return ("i8", *BYTE_FLOAT_TYPES)
        if self is STORAGE_BUFFER_HALFWORD:
            return ("i16", *HALF_FLOAT_TYPES)
        return (self.source_type,)

    @property
    def feature_bits(self) -> int:
        return feature_bits_value(self.feature_atoms)

    @property
    def storage_feature_bits(self) -> int:
        if self in STORAGE_PAYLOAD_SCALARS:
            return self.feature_bits & ~self.register_feature_bits
        return self.feature_bits

    @property
    def register_feature_bits(self) -> int:
        return feature_bits_value(
            atom
            for atom in self.feature_atoms
            if not atom.startswith("storage_buffer_")
        )

    @property
    def numeric_format_c_expression(self) -> str | None:
        return _NUMERIC_FORMAT_C_EXPRESSIONS.get(self.suffix)


_NUMERIC_FORMAT_C_EXPRESSIONS = {
    "i8": "LOOM_VALUE_FACT_NUMERIC_FORMAT_I8",
    "u8": "LOOM_VALUE_FACT_NUMERIC_FORMAT_U8",
    "i16": "LOOM_VALUE_FACT_NUMERIC_FORMAT_I16",
    "u16": "LOOM_VALUE_FACT_NUMERIC_FORMAT_U16",
    "i32": "LOOM_VALUE_FACT_NUMERIC_FORMAT_I32",
    "u32": "LOOM_VALUE_FACT_NUMERIC_FORMAT_U32",
    "f16": "LOOM_VALUE_FACT_NUMERIC_FORMAT_F16",
    "bf16": "LOOM_VALUE_FACT_NUMERIC_FORMAT_BF16",
    "f32": "LOOM_VALUE_FACT_NUMERIC_FORMAT_F32",
    "f64": "LOOM_VALUE_FACT_NUMERIC_FORMAT_F64",
}


# Physical memory can carry these integers without general Int8 or Int16
# arithmetic. Keep the narrower capability on the memory edge: Workgroup
# storage and non-conversion register operations still use the native rows.
STORAGE_BUFFER_BYTE = StorageBufferScalar(
    source_type="i8",
    suffix="u8",
    scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U8",
    byte_width=1,
    feature_atoms=("int8", "storage_buffer_8bit_access"),
    source_rule_enabled=False,
)

STORAGE_BUFFER_HALFWORD = StorageBufferScalar(
    source_type="i16",
    suffix="u16",
    scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U16",
    byte_width=2,
    feature_atoms=("int16", "storage_buffer_16bit_access"),
    source_rule_enabled=False,
)

STORAGE_PAYLOAD_SCALARS = (STORAGE_BUFFER_BYTE, STORAGE_BUFFER_HALFWORD)

STORAGE_BUFFER_SCALARS = (
    StorageBufferScalar(
        source_type="i8",
        suffix="i8",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S8",
        byte_width=1,
        feature_atoms=("int8", "storage_buffer_8bit_access"),
    ),
    STORAGE_BUFFER_BYTE,
    StorageBufferScalar(
        source_type="i16",
        suffix="i16",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S16",
        byte_width=2,
        feature_atoms=("int16", "storage_buffer_16bit_access"),
    ),
    STORAGE_BUFFER_HALFWORD,
    StorageBufferScalar(
        source_type="i32",
        suffix="i32",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S32",
        byte_width=4,
    ),
    StorageBufferScalar(
        source_type="i32",
        suffix="u32",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U32",
        byte_width=4,
        source_rule_enabled=False,
    ),
    StorageBufferScalar(
        source_type="i64",
        suffix="i64",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S64",
        byte_width=8,
        feature_atoms=("int64",),
    ),
    StorageBufferScalar(
        source_type="i64",
        suffix="u64",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U64",
        byte_width=8,
        feature_atoms=("int64",),
        source_rule_enabled=False,
    ),
    StorageBufferScalar(
        source_type="f16",
        suffix="f16",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_F16",
        byte_width=2,
        feature_atoms=("float16", "storage_buffer_16bit_access"),
    ),
    StorageBufferScalar(
        source_type="bf16",
        suffix="bf16",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_BF16",
        byte_width=2,
        feature_atoms=("bfloat16_type_khr", "storage_buffer_16bit_access"),
    ),
    StorageBufferScalar(
        source_type="f32",
        suffix="f32",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_F32",
        byte_width=4,
    ),
    StorageBufferScalar(
        source_type="f64",
        suffix="f64",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_F64",
        byte_width=8,
        feature_atoms=("float64",),
    ),
)

SOURCE_STORAGE_BUFFER_SCALARS = tuple(
    scalar for scalar in STORAGE_BUFFER_SCALARS if scalar.source_rule_enabled
)
_SCALARS_BY_SUFFIX = {scalar.suffix: scalar for scalar in STORAGE_BUFFER_SCALARS}


@dataclass(frozen=True, slots=True)
class StorageBufferVector:
    """Physical vector transfer with alignment determined by its component."""

    # Scalar component type, including its storage and arithmetic capabilities.
    component: StorageBufferScalar
    # Number of components captured by the transfer.
    lane_count: int

    @property
    def suffix(self) -> str:
        return f"v{self.lane_count}{self.component.suffix}"

    @property
    def scalar_enum(self) -> str:
        return self.component.scalar_enum

    @property
    def register_component(self) -> StorageBufferScalar:
        # Storage-only integers must widen before composite construction.
        if self.component in STORAGE_PAYLOAD_SCALARS:
            return _SCALARS_BY_SUFFIX["i32"]
        return self.component

    @property
    def minimum_alignment(self) -> int:
        return self.component.byte_width

    @property
    def byte_width(self) -> int:
        return self.component.byte_width * self.lane_count

    @property
    def storage_feature_bits(self) -> int:
        return self.component.storage_feature_bits


# Integer packets covering a 16-, 32-, or 64-bit payload with narrower
# components. A physical pointer's alignment follows its largest scalar
# component, so these carriers preserve exact under-aligned word accesses.
PACKED_STORAGE_BUFFER_VECTORS = tuple(
    StorageBufferVector(scalar, byte_width // scalar.byte_width)
    for scalar in SOURCE_STORAGE_BUFFER_SCALARS
    if scalar.source_type in ("i8", "i16", "i32")
    for byte_width in (2, 4, 8)
    if byte_width % scalar.byte_width == 0 and 2 <= byte_width // scalar.byte_width <= 4
)


def storage_buffer_scalar_by_source_type(
    source_type: str,
) -> StorageBufferScalar | None:
    for row in SOURCE_STORAGE_BUFFER_SCALARS:
        if row.source_type == source_type:
            return row
    return None


def storage_buffer_scalar_by_suffix(suffix: str) -> StorageBufferScalar | None:
    return _SCALARS_BY_SUFFIX.get(suffix)


# Storage-only vectors convert to one word per component.
STORAGE_PAYLOAD_VECTORS = tuple(
    StorageBufferVector(scalar, lanes)
    for scalar in STORAGE_PAYLOAD_SCALARS
    for lanes in NATIVE_ORDINARY_VECTOR_LANE_COUNTS
)
STORAGE_BUFFER_BYTE_PAIR = StorageBufferVector(STORAGE_BUFFER_BYTE, 2)
# PhysicalStorageBuffer64 permits bitcasting a two-word vector to a pointer.
STORAGE_BUFFER_ADDRESS_WORDS = StorageBufferVector(_SCALARS_BY_SUFFIX["i32"], 2)
# Transport untyped roots in words. Only conversion to or from an integer
# carrier changes the SPIR-V value type and requires Int64.
STORAGE_BUFFER_ADDRESS_CASTS = (
    (STORAGE_BUFFER_ADDRESS_WORDS, "copy_object"),
    (_SCALARS_BY_SUFFIX["i64"], "bitcast"),
)
# Native vector types also cover the integer packets used to repack
# under-aligned scalars and narrow vectors.
NATIVE_STORAGE_BUFFER_VECTORS = tuple(
    StorageBufferVector(scalar, lanes)
    for scalar in SOURCE_STORAGE_BUFFER_SCALARS
    for lanes in NATIVE_ORDINARY_VECTOR_LANE_COUNTS
)
STORAGE_BUFFER_TRANSFERS = (
    *STORAGE_BUFFER_SCALARS,
    *NATIVE_STORAGE_BUFFER_VECTORS,
    *STORAGE_PAYLOAD_VECTORS,
)

StorageBufferType = StorageBufferScalar | StorageBufferVector


def storage_buffer_index_opcodes(packet: StorageBufferType) -> tuple[str, ...]:
    """Root-relative address forms in selection order."""
    if packet.byte_width == 1:
        return ("in_bounds_access_chain", "ptr_access_chain")
    return ("ptr_access_chain",)


def storage_payload_conversions() -> tuple[
    tuple[StorageBufferScalar, StorageBufferScalar], ...
]:
    """Width-only bridges for scalar storage values."""
    signed_word = _SCALARS_BY_SUFFIX["i32"]
    unsigned_word = _SCALARS_BY_SUFFIX["u32"]
    return tuple(
        pair
        for narrow in STORAGE_PAYLOAD_SCALARS
        for pair in ((narrow, unsigned_word), (signed_word, narrow))
    )
