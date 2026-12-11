# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AMD XDNA AIE2P vector structural selection rules."""

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.lanes import pair_extracts
from loom.target.arch.amd.xdna.aie.vector_views import register_slice
from loom.target.arch.amd.xdna.aie2p.contracts.accumulator_structural import (
    _ACCUMULATOR_BITCAST_TYPE_GROUPS,
    _ACCUMULATOR_CONCAT_RULES,
    _ACCUMULATOR_VECTOR_EXTRACT_RULES,
    _ACCUMULATOR_VECTOR_SLICE_RULES,
    _F32X32_ACCUMULATOR,
)
from loom.target.arch.amd.xdna.aie2p.contracts.carrier import (
    BITCAST_VECTOR_CARRIER_SPECS,
    VECTOR_CARRIER_SPECS,
    VECTOR_VIEWS,
)
from loom.target.arch.amd.xdna.aie2p.contracts.dynamic_slice import (
    AIE2P_DYNAMIC_VECTOR_SLICE_RULES,
)
from loom.target.arch.amd.xdna.aie2p.contracts.predicate_concat import (
    AIE2P_PREDICATE_CONCAT_RULES,
)
from loom.target.arch.amd.xdna.aie2p.contracts.predicate_slice import (
    AIE2P_PREDICATE_SLICE_RULES,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    ContractEmit,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_I1_VECTOR = Vector("i1", minimum_lanes=1, maximum_lanes=64)
_WIDE_PREDICATE_VECTOR = Vector("i1", minimum_lanes=65, maximum_lanes=128)
_PREDICATE_VECTOR = Vector("i1", minimum_static_elements=1, maximum_static_elements=128)

# Every value matching these patterns and mapped to the ordinary vector file
# occupies the same ordered pair of X carriers. The mapped-class guards on the
# alias rules distinguish shaped 32-lane F32 values from flat vector<32xf32>,
# whose source type maps to the accumulator file.
_WIDE_VECTOR_BITCAST_TYPES = tuple(
    Vector(
        element_types,
        minimum_static_elements=64 // element_byte_count + 1,
        maximum_static_elements=128 // element_byte_count,
    )
    for element_types, element_byte_count, _ in BITCAST_VECTOR_CARRIER_SPECS
)

# Exact 1024-bit ordinary vector-file values that can cross the flat F32x32
# accumulator boundary through two 512-bit register moves.
_ORDINARY_1024_BITCAST_TYPES = tuple(
    Vector(
        element_types,
        minimum_static_elements=128 // element_byte_count,
        maximum_static_elements=128 // element_byte_count,
    )
    for element_types, element_byte_count, _ in BITCAST_VECTOR_CARRIER_SPECS
)

# Ordinary source vectors wider than one 512-bit X register are carried as two
# consecutive X registers. F32 excludes vector<32xf32>, which is an accumulator
# fragment with a distinct physical contract.
_WIDE_VECTOR_EXTRACT_SPECS = tuple(
    (
        Vector(
            element,
            minimum_static_elements=64 // size + 1,
            maximum_static_elements=maximum,
        ),
        Scalar(element),
        64 // size,
        f"i{8 * size}",
    )
    for elements, size, maximum in VECTOR_CARRIER_SPECS
    for element in elements
)


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, key)


def _wide_vector_bitcast_alias_rules() -> tuple[ValueAliasRule, ...]:
    # Equal-width bitcasts preserve the ordered four-W payload independently
    # of logical shape and element interpretation. Register-class guards keep
    # the flat F32x32 accumulator out of this ordinary vector-file alias set.
    return tuple(
        ValueAliasRule(
            source_op=vector.vector_bitcast,
            source=ValueRef.operand("input"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("input", source_type),
                Guard.value_type("result", result_type),
                Guard.low_value_register_class("input", "aie2p.vec256"),
                Guard.low_value_register_class("result", "aie2p.vec256"),
                Guard.low_value_register_unit_count_eq("input", "result"),
            ),
        )
        for source_type in _WIDE_VECTOR_BITCAST_TYPES
        for result_type in _WIDE_VECTOR_BITCAST_TYPES
    )


def _predicate_bitcast_alias_rule() -> ValueAliasRule:
    # Predicate shape changes preserve the same eL bits and never cross into
    # the ordinary vector register file.
    return ValueAliasRule(
        source_op=vector.vector_bitcast,
        source=ValueRef.operand("input"),
        result=ValueRef.result("result"),
        guards=(
            Guard.value_type("input", _PREDICATE_VECTOR),
            Guard.value_type("result", _PREDICATE_VECTOR),
            Guard.low_value_register_class("input", "aie2p.elpredicate"),
            Guard.low_value_register_class("result", "aie2p.elpredicate"),
            Guard.low_value_register_unit_count_eq("input", "result"),
        ),
    )


def _index_shape_bitcast_alias_rules() -> tuple[ValueAliasRule, ...]:
    # Index and offset have narrower target carriers than their semantic width.
    # Same-element bitcasts preserve the verified element count and therefore
    # the carrier, without admitting reinterpretation as numeric payload bits.
    return tuple(
        ValueAliasRule(
            source_op=vector.vector_bitcast,
            source=ValueRef.operand("input"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("input", source_type),
                Guard.value_type("result", source_type),
            ),
        )
        for element_type in ("index", "offset")
        for source_type in (
            Vector(element_type, minimum_static_elements=1, maximum_static_elements=64),
        )
    )


def _accumulator_bitcast_alias_rules() -> tuple[ValueAliasRule, ...]:
    # Equal-width accumulator forms retain the same ordered MBMS units. The
    # 2048-bit group includes the F32, I32, and I64 logical interpretations.
    return tuple(
        ValueAliasRule(
            source_op=vector.vector_bitcast,
            source=ValueRef.operand("input"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("input", source_type),
                Guard.value_type("result", result_type),
                Guard.low_value_register_class("input", "aie2p.mbms"),
                Guard.low_value_register_class("result", "aie2p.mbms"),
                Guard.low_value_register_unit_count_eq("input", "result"),
            ),
        )
        for type_group in _ACCUMULATOR_BITCAST_TYPE_GROUPS
        for source_type in type_group
        for result_type in type_group
    )


def _accumulator_to_vector_bitcast_rule(result_type: TypePattern) -> DescriptorRule:
    move = _descriptor("amd.xdna.aie2p.move.accumulator512.to.vector512")
    source = ValueRef.operand("input")
    emits: list[ContractEmit] = []
    vector_units: list[ValueRef] = []
    for unit_index in range(2):
        accumulator_unit = ValueRef.temporary(f"accumulator_unit_{unit_index}")
        vector_unit = ValueRef.temporary(f"vector_unit_{unit_index}")
        emits.extend(
            (
                EmitRegisterSlice(
                    source=source,
                    result=accumulator_unit,
                    unit_offset=unit_index,
                    unit_count=1,
                ),
                EmitDescriptorOp(
                    descriptor=move,
                    operands={"src": accumulator_unit},
                    results={"dst": vector_unit},
                    result_types={"dst": DescriptorResultType()},
                    form=DescriptorEmitForm.OP,
                ),
            )
        )
        vector_units.append(vector_unit)
    emits.append(
        EmitRegisterConcat(
            sources=vector_units,
            result=ValueRef.result("result"),
        )
    )
    return DescriptorRule(
        source_op=vector.vector_bitcast,
        descriptor=move,
        guards=(
            Guard.value_type("input", _F32X32_ACCUMULATOR),
            Guard.value_type("result", result_type),
            Guard.low_value_register_class("input", "aie2p.mbms"),
            Guard.low_value_register_class("result", "aie2p.vec256"),
            Guard.low_value_register_unit_count("input", 2),
            Guard.low_value_register_unit_count("result", 4),
        ),
        emit=tuple(emits),
    )


def _vector_to_accumulator_bitcast_rule(source_type: TypePattern) -> DescriptorRule:
    move = _descriptor("amd.xdna.aie2p.move.vector512.to.accumulator512")
    source = ValueRef.operand("input")
    emits: list[ContractEmit] = []
    accumulator_units: list[ValueRef] = []
    for unit_index in range(2):
        vector_unit = ValueRef.temporary(f"vector_unit_{unit_index}")
        accumulator_unit = ValueRef.temporary(f"accumulator_unit_{unit_index}")
        emits.extend(
            (
                EmitRegisterSlice(
                    source=source,
                    result=vector_unit,
                    unit_offset=2 * unit_index,
                    unit_count=2,
                ),
                EmitDescriptorOp(
                    descriptor=move,
                    operands={"src": vector_unit},
                    results={"dst": accumulator_unit},
                    result_types={"dst": DescriptorResultType()},
                    form=DescriptorEmitForm.OP,
                ),
            )
        )
        accumulator_units.append(accumulator_unit)
    emits.append(
        EmitRegisterConcat(
            sources=accumulator_units,
            result=ValueRef.result("result"),
        )
    )
    return DescriptorRule(
        source_op=vector.vector_bitcast,
        descriptor=move,
        guards=(
            Guard.value_type("input", source_type),
            Guard.value_type("result", _F32X32_ACCUMULATOR),
            Guard.low_value_register_class("input", "aie2p.vec256"),
            Guard.low_value_register_class("result", "aie2p.mbms"),
            Guard.low_value_register_unit_count("input", 4),
            Guard.low_value_register_unit_count("result", 2),
        ),
        emit=tuple(emits),
    )


AIE2P_STRUCTURAL_RULES = (
    register_slice(_I1_VECTOR, _I1_VECTOR, 0),
    register_slice(_WIDE_PREDICATE_VECTOR, _WIDE_PREDICATE_VECTOR, 0),
    register_slice(_WIDE_PREDICATE_VECTOR, _I1_VECTOR, 0, unit=0),
    register_slice(_WIDE_PREDICATE_VECTOR, _I1_VECTOR, 64, unit=1),
    *AIE2P_PREDICATE_SLICE_RULES,
    *(
        rule
        for source, result, lanes, storage in _WIDE_VECTOR_EXTRACT_SPECS
        for rule in pair_extracts(
            source,
            result,
            lanes,
            _descriptor(f"amd.xdna.aie2p.extract.{storage}.immediate"),
            _descriptor(f"amd.xdna.aie2p.extract.{storage}.register"),
            move=_descriptor("amd.xdna.aie2p.constant.i32.short"),
            bitwise_and=_descriptor("amd.xdna.aie2p.and.i32"),
            select=_descriptor("amd.xdna.aie2p.select.nonzero.i32"),
        )
    ),
    *_ACCUMULATOR_VECTOR_EXTRACT_RULES,
    *AIE2P_DYNAMIC_VECTOR_SLICE_RULES,
    *_ACCUMULATOR_VECTOR_SLICE_RULES,
    *(rule for spec in VECTOR_CARRIER_SPECS for rule in VECTOR_VIEWS.slices(*spec)),
    *AIE2P_PREDICATE_CONCAT_RULES,
    *_ACCUMULATOR_CONCAT_RULES,
    *(rule for spec in VECTOR_CARRIER_SPECS for rule in VECTOR_VIEWS.concats(*spec)),
    *(
        _accumulator_to_vector_bitcast_rule(result_type)
        for result_type in _ORDINARY_1024_BITCAST_TYPES
    ),
    *(
        _vector_to_accumulator_bitcast_rule(source_type)
        for source_type in _ORDINARY_1024_BITCAST_TYPES
    ),
    *_accumulator_bitcast_alias_rules(),
    *_wide_vector_bitcast_alias_rules(),
    _predicate_bitcast_alias_rule(),
    *_index_shape_bitcast_alias_rules(),
)
