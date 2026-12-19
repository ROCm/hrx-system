# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source-memory constraints attached to generated descriptor emits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, unique

from loom.dsl import MemoryAccessInterface, Op
from loom.target.contracts.guards import GuardDiagnostic
from loom.target.contracts.memory_spaces import MEMORY_SPACE_NAMES
from loom.target.low_descriptors import Descriptor, OperandRole

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1
_U32_MAX = 2**32 - 1
_U16_MAX = 2**16 - 1
_U8_MAX = 2**8 - 1


@unique
class SourceMemoryOperation(Enum):
    """Target-independent source memory operation kind."""

    LOAD = "load"
    STORE = "store"
    PREFETCH = "prefetch"
    ATOMIC_REDUCE = "atomic_reduce"
    ATOMIC_RMW = "atomic_rmw"
    ATOMIC_CMPXCHG = "atomic_cmpxchg"
    VIEW_CARRIER = "view_carrier"


@unique
class SourceMemoryDynamicIndexSource(Enum):
    """Source provenance required for a dynamic memory index term."""

    NONE = "none"
    VALUE = "value"
    WORKITEM_ID = "workitem_id"
    WORKGROUP_ID = "workgroup_id"


@unique
class SourceMemoryRootKind(Enum):
    """Source provenance required for the root memory value."""

    ANY = "any"
    BLOCK_ARGUMENT = "block_argument"
    ALLOCA = "alloca"


@unique
class SourceMemoryAddressLayout(Enum):
    """Address-layout classification required by a source-memory row."""

    ANY = "any"
    COMPACT_ROW_MAJOR = "compact_row_major"
    ROW_MAJOR = "row_major"
    COLUMN_MAJOR = "column_major"


@unique
class SourceMemoryAddressBase(Enum):
    """Source-memory value used as the base of a complete target address.

    ROOT uses the base paired with canonical byte coordinates, including a
    materialized view carrier. BUFFER requires that base to be a buffer.
    BASE_VIEW uses the retained view resource. These selections leave the
    plan's storage identity for alias analysis unchanged.
    """

    ROOT = "root"
    BASE_VIEW = "base_view"
    BUFFER = "buffer"


@unique
class SourceMemoryAddressCoordinateType(Enum):
    """Semantic source type carried by a materialized address coordinate."""

    OFFSET = "offset"
    INDEX = "index"


@dataclass(frozen=True, slots=True)
class SourceMemoryIntegerConversion:
    """Converts a canonical integer term to the address arithmetic carrier.

    Canonical terms preserve numeric values: i1 is zero/one and the other
    fixed-width integers are signed. Narrowing preserves the low carrier bits;
    source-memory matching proves representability of the complete address.
    A unary descriptor performs numeric conversion. An i1 descriptor with three
    inputs selects between carrier constants one and zero using the predicate.
    """

    source_type: str
    descriptor: Descriptor
    immediate: tuple[str, int] | None = None

    @property
    def input_count(self) -> int:
        return sum(
            operand.role
            in (OperandRole.OPERAND, OperandRole.PREDICATE, OperandRole.RESOURCE)
            for operand in self.descriptor.operands
        )


@dataclass(frozen=True, slots=True)
class SourceMemoryByteOffsetMaterializer:
    """Defines target arithmetic for canonical source-memory byte offsets.

    Integer conversions establish the carrier for canonical terms whether a
    term is consumed directly by a target descriptor or composed into a
    complete byte offset with the arithmetic descriptors. ``multiply_add``
    optionally accumulates the plan's static bias into one multiplied term;
    ``static_bias`` optionally gives that semantic bias its target-specific
    materialization instead of using the ordinary arithmetic constant. An
    ``increment`` descriptor lets shared loop planning advance a carried byte
    offset by a constant without rebuilding its canonical terms.
    The same arithmetic also supports carried authored index products in their
    original units, including when a memory instruction consumes them directly.

    Increment-capable materializers using the same physical carrier must agree
    on their constant, add, and increment recipe within a composed target
    policy. The contract-index generator enforces that shared-lowering
    invariant.

    Both constant forms bind ``constant_immediate`` so that a target cannot
    accidentally encode the same byte offset with different immediate fields.
    """

    constant: Descriptor
    add: Descriptor
    multiply: Descriptor
    shift_left: Descriptor | None
    increment: Descriptor | None = None
    multiply_add: Descriptor | None = None
    static_bias: Descriptor | None = None
    constant_immediate: str = "value"
    increment_immediate: str | None = None
    integer_conversions: tuple[SourceMemoryIntegerConversion, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceMemoryAddressMaterializer:
    """Low descriptors and policies for one complete source-memory address."""

    const_coordinate: Descriptor
    add_coordinate: Descriptor
    mul_coordinate: Descriptor
    address: Descriptor
    base: SourceMemoryAddressBase = SourceMemoryAddressBase.ROOT
    coordinate_type: SourceMemoryAddressCoordinateType = (
        SourceMemoryAddressCoordinateType.OFFSET
    )
    coordinate_unit_byte_count: int = 1
    coordinate_minimum: int = _I64_MIN
    coordinate_maximum: int = _I64_MAX
    # The accepted coordinate range bounds the sum in the unsigned carrier.
    # Use this add only with a nonnegative accumulator and positive bias.
    add_coordinate_nuw: Descriptor | None = None
    # Advances an already materialized address by a nonnegative distance
    # in coordinate units. Requires the same features as address.
    advance_address: Descriptor | None = None
    # Convert a typed address back to the buffer root carrier. Other
    # bounded recipes can start at that position using their own stride.
    address_to_base: Descriptor | None = None
    shl_coordinate: Descriptor | None = None
    index_to_coordinate: Descriptor | None = None
    integer_conversions: tuple[SourceMemoryIntegerConversion, ...] = ()
    const_coordinate_immediate: str = "value"
    diagnostic: GuardDiagnostic | None = None

    @property
    def minimum_byte_offset(self) -> int:
        return self.coordinate_minimum * self.coordinate_unit_byte_count

    @property
    def maximum_byte_offset(self) -> int:
        return self.coordinate_maximum * self.coordinate_unit_byte_count

    def __post_init__(self) -> None:
        if not isinstance(self.base, SourceMemoryAddressBase):
            raise ValueError(
                "source-memory address base must be a SourceMemoryAddressBase"
            )
        if not isinstance(
            self.coordinate_type,
            SourceMemoryAddressCoordinateType,
        ):
            raise ValueError(
                "source-memory address coordinate type must be a "
                "SourceMemoryAddressCoordinateType"
            )
        if not 0 < self.coordinate_unit_byte_count <= _U16_MAX:
            raise ValueError(
                "source-memory address coordinate unit byte count must fit in a "
                "positive u16"
            )
        if (
            self.coordinate_type == SourceMemoryAddressCoordinateType.OFFSET
            and self.coordinate_unit_byte_count != 1
        ):
            raise ValueError("offset-coordinate source-memory addresses use byte units")
        minimum = self.minimum_byte_offset
        maximum = self.maximum_byte_offset
        if minimum > maximum:
            raise ValueError("source-memory address coordinate range is empty")
        if minimum < _I64_MIN or maximum > _I64_MAX:
            raise ValueError("source-memory address byte range must fit in i64")
        advance = self.advance_address
        if advance is not None:
            # An unrestricted carrier admits a wrapping sum. A pointer step
            # needs a bounded sum and must accept every distance down to zero.
            bounded = (minimum, maximum) != (_I64_MIN, _I64_MAX)
            if not bounded or not minimum <= 0 <= maximum:
                raise ValueError(
                    "address advance requires a bounded range containing zero"
                )
            if advance.feature_mask_words != self.address.feature_mask_words:
                raise ValueError("address advance must share the address features")
        if self.address_to_base is not None:
            if advance is None:
                raise ValueError("address to base requires a bounded advance")
            if (
                self.address_to_base.feature_mask_words
                != self.address.feature_mask_words
            ):
                raise ValueError("address to base must share the address features")
        if (
            self.coordinate_type == SourceMemoryAddressCoordinateType.INDEX
            and self.index_to_coordinate is not None
        ):
            raise ValueError(
                "index-coordinate source-memory addresses use the mapped index "
                "carrier directly"
            )
        if (
            self.coordinate_type == SourceMemoryAddressCoordinateType.OFFSET
            and self.index_to_coordinate is None
        ):
            raise ValueError(
                "offset-coordinate source-memory addresses need an index "
                "conversion descriptor"
            )


@dataclass(frozen=True, slots=True)
class SourceMemoryConstraint:
    """Target-independent memory-access shape required by an emit row."""

    operation: SourceMemoryOperation
    root_kind: SourceMemoryRootKind
    address_layout: SourceMemoryAddressLayout
    memory_spaces: tuple[str, ...]
    element_byte_count: int
    # Exact logical lane count, or None when the rule guards the source shape.
    vector_lane_count: int | None
    vector_lane_byte_stride: int
    static_byte_offset_minimum: int
    static_byte_offset_maximum: int
    # Alignment of the origin and each row/column start for matrix layouts.
    minimum_alignment: int = 0
    # Unsigned element-stride width for row/column layouts, or zero if unconstrained.
    element_stride_unsigned_bit_count: int = 0
    dynamic_term_count: int | None = 0
    dynamic_term_count_minimum: int = 0
    dynamic_view_base_term_count: int | None = None
    dynamic_index_source: SourceMemoryDynamicIndexSource = (
        SourceMemoryDynamicIndexSource.NONE
    )
    dynamic_byte_stride: int | None = 0
    allow_dynamic_stride_values: bool = False
    preserve_source_index: bool = False
    # Reuse complete multi-term view bases; static constraints and projections
    # describe only the residual displacement outside the retained SSA value.
    reuse_view_base: bool = False
    # Split repeated affine addresses into a shared register offset and a
    # signed byte displacement of this width. Zero keeps the original bias.
    shared_displacement_bit_count: int = 0
    # The complete origin and every retained stride are subgroup-uniform.
    require_subgroup_uniform: bool = False
    # Register width of the complete displacement: [-2^(N-1), 2^N-1].
    # Zero leaves the width unconstrained.
    byte_offset_bit_count: int = 0
    # Unsigned width excluding the selected recipe's displacement, or zero if
    # unconstrained. A retained view base includes its own bias.
    dynamic_offset_unsigned_bit_count: int = 0
    # Diagnostic emitted only when the minimum-alignment predicate rejects.
    alignment_diagnostic: GuardDiagnostic | None = None
    byte_offset_diagnostic: GuardDiagnostic | None = None
    address_layout_diagnostic: GuardDiagnostic | None = None
    diagnostic: GuardDiagnostic | None = None

    def __init__(
        self,
        *,
        operation: SourceMemoryOperation,
        root_kind: SourceMemoryRootKind = SourceMemoryRootKind.ANY,
        address_layout: SourceMemoryAddressLayout = SourceMemoryAddressLayout.ANY,
        memory_spaces: Sequence[str],
        element_byte_count: int,
        vector_lane_count: int | None,
        vector_lane_byte_stride: int,
        static_byte_offset: int | None = None,
        static_byte_offset_minimum: int | None = None,
        static_byte_offset_maximum: int | None = None,
        minimum_alignment: int = 0,
        element_stride_unsigned_bit_count: int = 0,
        dynamic_term_count: int | None = 0,
        dynamic_term_count_minimum: int = 0,
        dynamic_view_base_term_count: int | None = None,
        dynamic_index_source: SourceMemoryDynamicIndexSource = (
            SourceMemoryDynamicIndexSource.NONE
        ),
        dynamic_byte_stride: int | None = 0,
        allow_dynamic_stride_values: bool = False,
        preserve_source_index: bool = False,
        reuse_view_base: bool = False,
        shared_displacement_bit_count: int = 0,
        require_subgroup_uniform: bool = False,
        byte_offset_bit_count: int = 0,
        dynamic_offset_unsigned_bit_count: int = 0,
        alignment_diagnostic: GuardDiagnostic | None = None,
        byte_offset_diagnostic: GuardDiagnostic | None = None,
        address_layout_diagnostic: GuardDiagnostic | None = None,
        diagnostic: GuardDiagnostic | None = None,
    ) -> None:
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "root_kind", root_kind)
        object.__setattr__(self, "address_layout", address_layout)
        object.__setattr__(self, "memory_spaces", tuple(memory_spaces))
        object.__setattr__(self, "element_byte_count", element_byte_count)
        object.__setattr__(self, "vector_lane_count", vector_lane_count)
        object.__setattr__(self, "vector_lane_byte_stride", vector_lane_byte_stride)
        minimum, maximum = _resolve_static_byte_offset_range(
            static_byte_offset,
            static_byte_offset_minimum,
            static_byte_offset_maximum,
        )
        object.__setattr__(self, "static_byte_offset_minimum", minimum)
        object.__setattr__(self, "static_byte_offset_maximum", maximum)
        object.__setattr__(self, "minimum_alignment", minimum_alignment)
        object.__setattr__(
            self, "element_stride_unsigned_bit_count", element_stride_unsigned_bit_count
        )
        object.__setattr__(self, "dynamic_term_count", dynamic_term_count)
        object.__setattr__(
            self,
            "dynamic_term_count_minimum",
            dynamic_term_count_minimum,
        )
        object.__setattr__(
            self,
            "dynamic_view_base_term_count",
            dynamic_view_base_term_count,
        )
        object.__setattr__(self, "dynamic_index_source", dynamic_index_source)
        object.__setattr__(self, "dynamic_byte_stride", dynamic_byte_stride)
        object.__setattr__(
            self,
            "allow_dynamic_stride_values",
            allow_dynamic_stride_values,
        )
        object.__setattr__(self, "preserve_source_index", preserve_source_index)
        object.__setattr__(self, "reuse_view_base", reuse_view_base)
        object.__setattr__(
            self, "shared_displacement_bit_count", shared_displacement_bit_count
        )
        object.__setattr__(self, "require_subgroup_uniform", require_subgroup_uniform)
        object.__setattr__(
            self,
            "byte_offset_bit_count",
            byte_offset_bit_count,
        )
        object.__setattr__(
            self,
            "dynamic_offset_unsigned_bit_count",
            dynamic_offset_unsigned_bit_count,
        )
        object.__setattr__(
            self,
            "alignment_diagnostic",
            alignment_diagnostic,
        )
        object.__setattr__(
            self,
            "byte_offset_diagnostic",
            byte_offset_diagnostic,
        )
        object.__setattr__(
            self,
            "address_layout_diagnostic",
            address_layout_diagnostic,
        )
        object.__setattr__(self, "diagnostic", diagnostic)
        self._validate_shape()

    def _validate_shape(self) -> None:
        if not isinstance(self.root_kind, SourceMemoryRootKind):
            raise ValueError("source memory root kind must be a SourceMemoryRootKind")
        if not isinstance(self.address_layout, SourceMemoryAddressLayout):
            raise ValueError(
                "source memory address layout must be a SourceMemoryAddressLayout"
            )
        if (
            self.address_layout == SourceMemoryAddressLayout.ANY
            and self.address_layout_diagnostic is not None
        ):
            raise ValueError(
                "unconstrained source memory cannot have an address-layout diagnostic"
            )
        if not self.memory_spaces:
            raise ValueError("source memory constraint needs a memory space")
        for memory_space in self.memory_spaces:
            if memory_space not in MEMORY_SPACE_NAMES:
                raise ValueError(f"unknown source memory space '{memory_space}'")
        if not 0 < self.element_byte_count <= _U32_MAX:
            raise ValueError(
                "source memory element byte count must fit in a positive u32"
            )
        if (
            self.vector_lane_count is not None
            and not 0 < self.vector_lane_count <= _U32_MAX
        ):
            raise ValueError(
                "source memory vector lane count must fit in a positive u32"
            )
        if not _I64_MIN <= self.vector_lane_byte_stride <= _I64_MAX:
            raise ValueError("source memory vector lane byte stride must fit in i64")
        if self.vector_lane_byte_stride == 0:
            raise ValueError("source memory vector lane byte stride must be non-zero")
        self._validate_byte_offsets()
        if not 0 <= self.element_stride_unsigned_bit_count <= 64:
            raise ValueError("source memory element stride width must be in [0, 64]")
        if self.element_stride_unsigned_bit_count and self.address_layout not in (
            SourceMemoryAddressLayout.ROW_MAJOR,
            SourceMemoryAddressLayout.COLUMN_MAJOR,
        ):
            raise ValueError(
                "source memory element stride width requires a row/column layout"
            )
        if not 0 <= self.minimum_alignment <= _U32_MAX:
            raise ValueError("source memory minimum alignment must fit in u32")
        if self.minimum_alignment != 0 and (
            self.minimum_alignment & (self.minimum_alignment - 1)
        ):
            raise ValueError("source memory minimum alignment must be a power of two")
        if self.minimum_alignment == 0 and self.alignment_diagnostic is not None:
            raise ValueError(
                "unconstrained source memory cannot have an alignment diagnostic"
            )
        dynamic_term_count = self.dynamic_term_count
        if dynamic_term_count is None:
            if not 0 <= self.dynamic_term_count_minimum < _U8_MAX:
                raise ValueError(
                    "source memory minimum dynamic term count must fit in u8"
                )
            if self.dynamic_index_source != SourceMemoryDynamicIndexSource.NONE:
                raise ValueError(
                    "source memory with any dynamic term count cannot require "
                    "a dynamic index source"
                )
            if self.dynamic_byte_stride != 0:
                raise ValueError(
                    "source memory with any dynamic term count cannot require "
                    "a dynamic stride"
                )
        elif self.dynamic_term_count_minimum != 0:
            raise ValueError(
                "source memory with a fixed dynamic term count cannot also "
                "require a minimum"
            )
        elif not 0 <= dynamic_term_count < _U8_MAX:
            raise ValueError("source memory dynamic term count must be non-negative")
        elif dynamic_term_count == 0:
            if self.dynamic_index_source != SourceMemoryDynamicIndexSource.NONE:
                raise ValueError("static source memory cannot require a dynamic index")
            if self.dynamic_byte_stride != 0:
                raise ValueError("static source memory cannot require a dynamic stride")
        elif self.dynamic_index_source == SourceMemoryDynamicIndexSource.NONE:
            raise ValueError("dynamic source memory needs an index source")
        elif self.dynamic_byte_stride == 0:
            raise ValueError("dynamic source memory stride must be non-zero")
        if self.dynamic_view_base_term_count is not None and not (
            0 <= self.dynamic_view_base_term_count < _U8_MAX
        ):
            raise ValueError(
                "source memory dynamic view-base term count must fit in u8"
            )
        if self.allow_dynamic_stride_values and dynamic_term_count == 0:
            raise ValueError(
                "dynamic source memory stride values require a dynamic-capable recipe"
            )
        if self.preserve_source_index:
            if dynamic_term_count == 0 or (
                dynamic_term_count is None and self.dynamic_term_count_minimum == 0
            ):
                raise ValueError(
                    "source-index preservation requires dynamic source memory"
                )
            if self.dynamic_view_base_term_count != 0:
                raise ValueError(
                    "source-index preservation requires zero dynamic view-base terms"
                )
        if self.reuse_view_base and (
            dynamic_term_count is not None
            or self.dynamic_view_base_term_count is not None
            or self.preserve_source_index
        ):
            raise ValueError(
                "view-base reuse requires unrestricted dynamic terms and view bases"
            )

    def _validate_byte_offsets(self) -> None:
        if self.shared_displacement_bit_count:
            if not 1 <= self.shared_displacement_bit_count <= 31:
                raise ValueError("shared displacement width must be in [1, 31]")
            if self.preserve_source_index or not (
                self.dynamic_term_count or self.dynamic_term_count_minimum
            ):
                raise ValueError("shared displacement requires dynamic byte terms")
            half = 1 << (self.shared_displacement_bit_count - 1)
            if (
                self.static_byte_offset_minimum != -half
                or not 0 <= self.static_byte_offset_maximum < half
                or self.byte_offset_bit_count <= self.shared_displacement_bit_count
            ):
                raise ValueError("shared displacement must fit its address recipe")
        if not _I64_MIN <= self.static_byte_offset_minimum <= _I64_MAX:
            raise ValueError("source memory minimum static byte offset must fit in i64")
        if not _I64_MIN <= self.static_byte_offset_maximum <= _I64_MAX:
            raise ValueError("source memory maximum static byte offset must fit in i64")
        if self.static_byte_offset_minimum > self.static_byte_offset_maximum:
            raise ValueError("source memory static byte offset range is empty")
        if self.dynamic_byte_stride is not None and not (
            _I64_MIN <= self.dynamic_byte_stride <= _I64_MAX
        ):
            raise ValueError("source memory dynamic byte stride must fit in i64")
        if not 0 <= self.byte_offset_bit_count <= 64:
            raise ValueError("source memory byte offset width must be in [0, 64]")
        if not 0 <= self.dynamic_offset_unsigned_bit_count <= 64:
            raise ValueError(
                "source memory dynamic byte offset width must be in [0, 64]"
            )

    def validate(self, source_op: Op) -> None:
        if not self.preserve_source_index:
            return
        memory_access = next(
            (
                interface
                for interface in source_op.interfaces
                if isinstance(interface, MemoryAccessInterface)
            ),
            None,
        )
        if memory_access is None or memory_access.indices is None:
            raise ValueError(
                f"{source_op.name}: source-index preservation requires a "
                "memory-access index operand"
            )


def _resolve_static_byte_offset_range(
    exact: int | None,
    minimum: int | None,
    maximum: int | None,
) -> tuple[int, int]:
    if exact is not None:
        if minimum is not None or maximum is not None:
            raise ValueError(
                "source memory static byte offset cannot mix exact and range"
            )
        return exact, exact
    if minimum is None or maximum is None:
        raise ValueError("source memory static byte offset needs exact or range")
    return minimum, maximum
