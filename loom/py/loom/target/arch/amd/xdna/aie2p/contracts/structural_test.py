# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for AMD XDNA AIE2P structural vector contracts."""

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie2p.contracts.carrier import (
    VECTOR_CARRIER_SPECS,
)
from loom.target.arch.amd.xdna.aie2p.contracts.structural import (
    _ACCUMULATOR_BITCAST_TYPE_GROUPS,
    _F32X32_ACCUMULATOR,
    _I1_VECTOR,
    _ORDINARY_1024_BITCAST_TYPES,
    _PREDICATE_VECTOR,
    _WIDE_PREDICATE_VECTOR,
    _WIDE_VECTOR_BITCAST_TYPES,
    _WIDE_VECTOR_EXTRACT_SPECS,
    AIE2P_STRUCTURAL_RULES,
)
from loom.target.contracts import (
    AttrProject,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    ValueAliasRule,
    ValueRef,
    ValueTypeProject,
    Vector,
)


def _wide_extract_rule(
    source_type,
    result_type,
    *index_guards: Guard,
) -> DescriptorRule:
    return next(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, DescriptorRule)
        and rule.source_op is vector.vector_extract
        and Guard.value_type("source", source_type) in rule.guards
        and Guard.value_type("result", result_type) in rule.guards
        and all(guard in rule.guards for guard in index_guards)
    )


def test_wide_static_extracts_select_and_normalize_each_half() -> None:
    for source_type, result_type, half_lanes, storage in _WIDE_VECTOR_EXTRACT_SPECS:
        low_rule = _wide_extract_rule(
            source_type,
            result_type,
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_element_range("static_indices", 0, 0, half_lanes - 1),
        )
        high_rule = _wide_extract_rule(
            source_type,
            result_type,
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_element_range(
                "static_indices", 0, half_lanes, 2 * half_lanes - 1
            ),
        )

        assert low_rule.descriptor.key == (
            f"amd.xdna.aie2p.extract.{storage}.immediate"
        )
        assert isinstance(low_rule.emit[0], EmitRegisterSlice)
        assert low_rule.emit[0].unit_offset == 0
        assert low_rule.emit[0].unit_count == 2
        assert isinstance(low_rule.emit[1], EmitDescriptorOp)
        assert low_rule.emit[1].immediates == {
            "idx": AttrProject.i64_array_element("static_indices", element=0)
        }

        assert isinstance(high_rule.emit[0], EmitRegisterSlice)
        assert high_rule.emit[0].unit_offset == 2
        assert high_rule.emit[0].unit_count == 2
        assert isinstance(high_rule.emit[1], EmitDescriptorOp)
        assert high_rule.emit[1].immediates == {
            "idx": AttrProject.i64_array_element_plus_literal(
                "static_indices", element=0, literal=-half_lanes
            )
        }


def test_wide_dynamic_extract_selects_one_physical_half() -> None:
    source_type, result_type, half_lanes, storage = next(
        spec for spec in _WIDE_VECTOR_EXTRACT_SPECS if spec[1].element == "i32"
    )
    rule = _wide_extract_rule(
        source_type,
        result_type,
        Guard.operand_segment_count("indices", 1),
    )

    assert [
        emit.descriptor.key for emit in rule.emit if isinstance(emit, EmitDescriptorOp)
    ] == [
        "amd.xdna.aie2p.constant.i32.short",
        "amd.xdna.aie2p.constant.i32.short",
        "amd.xdna.aie2p.and.i32",
        "amd.xdna.aie2p.and.i32",
        f"amd.xdna.aie2p.extract.{storage}.register",
        f"amd.xdna.aie2p.extract.{storage}.register",
        "amd.xdna.aie2p.select.nonzero.i32",
    ]
    assert rule.emit[2].immediates == {"i": half_lanes - 1}
    assert rule.emit[3].immediates == {"i": half_lanes}


def test_wide_pair_extract_selects_each_scalar_word() -> None:
    source_type, result_type, _, _ = next(
        spec for spec in _WIDE_VECTOR_EXTRACT_SPECS if spec[1].element == "i64"
    )
    rule = _wide_extract_rule(
        source_type,
        result_type,
        Guard.operand_segment_count("indices", 1),
    )

    assert isinstance(rule.emit[-1], EmitRegisterConcat)
    slices = {
        step.result: step for step in rule.emit if isinstance(step, EmitRegisterSlice)
    }
    selects = {
        step.results["d0"]: step.operands
        for step in rule.emit
        if isinstance(step, EmitDescriptorOp)
        and step.descriptor.key == "amd.xdna.aie2p.select.nonzero.i32"
    }
    low, high = (selects[word] for word in rule.emit[-1].sources)
    assert low["s2"] == high["s2"]
    for field in ("s0", "s1"):
        assert slices[low[field]].source == slices[high[field]].source
        assert (slices[low[field]].unit_offset, slices[high[field]].unit_offset) == (
            0,
            1,
        )


def _slice_rule(
    source_type,
    result_type,
    offset_minimum: int,
    offset_maximum: int,
):
    return next(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if rule.source_op is vector.vector_slice
        and Guard.value_type("source", source_type) in rule.guards
        and Guard.value_type("result", result_type) in rule.guards
        and Guard.i64_array_element_range(
            "static_offsets", 0, offset_minimum, offset_maximum
        )
        in rule.guards
    )


def test_static_slices_project_logical_lanes_into_physical_carriers() -> None:
    for element_types, element_byte_count, wide_lane_maximum in VECTOR_CARRIER_SPECS:
        carrier_lane_count = 64 // element_byte_count
        narrow_type = Vector(
            element_types,
            minimum_lanes=1,
            maximum_lanes=carrier_lane_count,
        )
        wide_type = Vector(
            element_types,
            minimum_lanes=carrier_lane_count + 1,
            maximum_lanes=wide_lane_maximum,
        )

        narrow_low = _slice_rule(narrow_type, narrow_type, 0, 0)
        assert isinstance(narrow_low, ValueAliasRule)
        narrow_shift = _slice_rule(
            narrow_type,
            narrow_type,
            1,
            carrier_lane_count - 1,
        )
        assert narrow_shift.emit[0].immediates == {
            "i": AttrProject.i64_array_lane_byte_offset(
                "static_offsets",
                element=0,
                bytes_per_lane=element_byte_count,
            )
        }

        wide_low = _slice_rule(wide_type, narrow_type, 0, 0)
        assert isinstance(wide_low.emit[0], EmitRegisterSlice)
        assert wide_low.emit[0].unit_offset == 0
        wide_crossing = _slice_rule(
            wide_type,
            narrow_type,
            1,
            carrier_lane_count - 1,
        )
        assert [emit.unit_offset for emit in wide_crossing.emit[:2]] == [0, 2]
        wide_high = _slice_rule(
            wide_type,
            narrow_type,
            carrier_lane_count,
            carrier_lane_count,
        )
        assert wide_high.emit[0].unit_offset == 2
        high_shift = _slice_rule(
            wide_type,
            narrow_type,
            carrier_lane_count + 1,
            wide_lane_maximum - 1,
        )
        assert high_shift.emit[1].immediates == {
            "i": AttrProject.i64_array_lane_byte_offset(
                "static_offsets",
                element=0,
                bytes_per_lane=element_byte_count,
                base_byte_offset=-64,
            )
        }

        wide_alias = _slice_rule(wide_type, wide_type, 0, 0)
        assert isinstance(wide_alias, ValueAliasRule)
        wide_shift = _slice_rule(
            wide_type,
            wide_type,
            1,
            carrier_lane_count - 1,
        )
        assert [type(emit) for emit in wide_shift.emit] == [
            EmitRegisterSlice,
            EmitRegisterSlice,
            EmitDescriptorOp,
            EmitDescriptorOp,
            EmitDescriptorOp,
            EmitRegisterConcat,
        ]
        assert wide_shift.emit[2].immediates == {
            "i": AttrProject.i64_array_lane_byte_offset(
                "static_offsets",
                element=0,
                bytes_per_lane=element_byte_count,
            )
        }


def test_wide_predicate_packet_slices_project_el_carriers() -> None:
    wide_alias = _slice_rule(
        _WIDE_PREDICATE_VECTOR,
        _WIDE_PREDICATE_VECTOR,
        0,
        0,
    )
    assert isinstance(wide_alias, ValueAliasRule)

    for offset, unit_offset in ((0, 0), (64, 1)):
        rule = _slice_rule(
            _WIDE_PREDICATE_VECTOR,
            _I1_VECTOR,
            offset,
            offset,
        )
        assert isinstance(rule, DescriptorRule)
        assert rule.emit == (
            EmitRegisterSlice(
                source=ValueRef.operand("source"),
                result=ValueRef.result("result"),
                unit_offset=unit_offset,
            ),
        )


def test_wide_predicate_concat_preserves_ordered_el_carriers() -> None:
    rule = _concat_rule(Vector("i1", lanes=64), _WIDE_PREDICATE_VECTOR)
    assert rule.emit == (
        EmitRegisterConcat(
            sources=(
                ValueRef.operand("inputs", element=0),
                ValueRef.operand("inputs", element=1),
            ),
            result=ValueRef.result("result"),
        ),
    )


def _concat_rule(
    input_type,
    result_type,
    *,
    right_type=None,
) -> DescriptorRule:
    return next(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, DescriptorRule)
        and rule.source_op is vector.vector_concat
        and Guard.value_type("inputs", input_type) in rule.guards
        and (
            right_type is None
            or Guard.value_type("inputs", right_type, element=1) in rule.guards
        )
        and Guard.value_type("result", result_type) in rule.guards
    )


def test_partial_concat_projects_one_verified_byte_cut_per_element_width() -> None:
    for element_types, element_byte_count, maximum in VECTOR_CARRIER_SPECS:
        carrier_lane_count = 64 // element_byte_count
        left = ValueRef.operand("inputs", element=0)
        shift_rule = _concat_rule(
            Vector(
                element_types,
                minimum_lanes=1,
                maximum_lanes=carrier_lane_count - 1,
            ),
            Vector(
                element_types,
                minimum_lanes=2,
                maximum_lanes=carrier_lane_count,
            ),
        )
        assert [emit.descriptor.key for emit in shift_rule.emit] == [
            "amd.xdna.aie2p.constant.i32.mova",
            "amd.xdna.aie2p.shift.bytes.x.configured",
            "amd.xdna.aie2p.constant.i32.mova",
            "amd.xdna.aie2p.shift.bytes.x.configured",
        ]
        assert shift_rule.emit[0].immediates == {
            "i": ValueTypeProject.static_dim_scaled(
                left,
                scale=element_byte_count,
            )
        }
        assert shift_rule.emit[2].immediates == {
            "i": ValueTypeProject.literal_minus_static_dim_scaled(
                left,
                scale=element_byte_count,
                literal=64,
            )
        }

        half_lane_count = 32 // element_byte_count
        half_rule = _concat_rule(
            Vector(element_types, lanes=half_lane_count),
            Vector(
                element_types,
                minimum_lanes=half_lane_count + 1,
                maximum_lanes=carrier_lane_count,
            ),
        )
        assert half_rule.priority == 1
        assert [type(emit) for emit in half_rule.emit] == [
            EmitRegisterSlice,
            EmitRegisterSlice,
            EmitRegisterConcat,
        ]
        assert [emit.source.element for emit in half_rule.emit[:2]] == [0, 1]
        assert all(emit.unit_count == 1 for emit in half_rule.emit[:2])

        wide_rule = _concat_rule(
            Vector(element_types, lanes=carrier_lane_count),
            Vector(
                element_types,
                minimum_lanes=carrier_lane_count + 1,
                maximum_lanes=maximum,
            ),
        )
        assert len(wide_rule.emit) == 1
        assert isinstance(wide_rule.emit[0], EmitRegisterConcat)
        assert [source.element for source in wide_rule.emit[0].sources] == [0, 1]


def test_split_carrier_concat_covers_each_binary_input_partition() -> None:
    for element_types, element_byte_count, wide_lane_maximum in VECTOR_CARRIER_SPECS:
        carrier_lane_count = 64 // element_byte_count
        narrow_left = Vector(
            element_types,
            minimum_lanes=1,
            maximum_lanes=carrier_lane_count - 1,
        )
        narrow_right = Vector(
            element_types,
            minimum_lanes=1,
            maximum_lanes=carrier_lane_count,
        )
        partial_right = Vector(
            element_types,
            minimum_lanes=1,
            maximum_lanes=carrier_lane_count - 1,
        )
        wide_operand = Vector(
            element_types,
            minimum_lanes=carrier_lane_count + 1,
            maximum_lanes=wide_lane_maximum - 1,
        )

        narrow_pair_rule = _concat_rule(
            narrow_left,
            Vector(
                element_types,
                minimum_lanes=carrier_lane_count + 1,
                maximum_lanes=wide_lane_maximum,
            ),
            right_type=narrow_right,
        )
        assert [type(emit) for emit in narrow_pair_rule.emit] == [
            EmitDescriptorOp,
            EmitDescriptorOp,
            EmitDescriptorOp,
            EmitDescriptorOp,
            EmitDescriptorOp,
            EmitRegisterConcat,
        ]
        assert narrow_pair_rule.emit[0].immediates == {
            "i": ValueTypeProject.static_dim_scaled(
                ValueRef.operand("inputs"),
                scale=element_byte_count,
            )
        }
        assert narrow_pair_rule.emit[2].immediates == {
            "i": ValueTypeProject.literal_minus_static_dim_scaled(
                ValueRef.operand("inputs"),
                scale=element_byte_count,
                literal=64,
            )
        }

        narrow_wide_rule = _concat_rule(
            narrow_left,
            Vector(
                element_types,
                minimum_lanes=carrier_lane_count + 2,
                maximum_lanes=wide_lane_maximum,
            ),
            right_type=wide_operand,
        )
        assert [type(emit) for emit in narrow_wide_rule.emit[:2]] == [
            EmitRegisterSlice,
            EmitRegisterSlice,
        ]
        assert [emit.source.element for emit in narrow_wide_rule.emit[:2]] == [
            1,
            1,
        ]
        assert [emit.unit_offset for emit in narrow_wide_rule.emit[:2]] == [0, 2]
        assert isinstance(narrow_wide_rule.emit[-1], EmitRegisterConcat)

        wide_narrow_rule = _concat_rule(
            wide_operand,
            Vector(
                element_types,
                minimum_lanes=carrier_lane_count + 2,
                maximum_lanes=wide_lane_maximum,
            ),
            right_type=partial_right,
        )
        assert [type(emit) for emit in wide_narrow_rule.emit[:2]] == [
            EmitRegisterSlice,
            EmitRegisterSlice,
        ]
        assert [emit.source.element for emit in wide_narrow_rule.emit[:2]] == [
            0,
            0,
        ]
        assert wide_narrow_rule.emit[2].immediates == {
            "i": ValueTypeProject.static_dim_scaled(
                ValueRef.operand("inputs"),
                scale=element_byte_count,
                addend=-64,
            )
        }
        assert wide_narrow_rule.emit[4].immediates == {
            "i": ValueTypeProject.literal_minus_static_dim_scaled(
                ValueRef.operand("inputs"),
                scale=element_byte_count,
                literal=128,
            )
        }
        assert isinstance(wide_narrow_rule.emit[-1], EmitRegisterConcat)


def test_wide_bitcast_aliases_preserve_ordinary_y_carriers() -> None:
    assert _WIDE_VECTOR_BITCAST_TYPES == (
        Vector(
            ("i8", "f8E4M3", "f8E5M2"),
            minimum_static_elements=65,
            maximum_static_elements=128,
        ),
        Vector(
            ("i16", "f16", "bf16"),
            minimum_static_elements=33,
            maximum_static_elements=64,
        ),
        Vector("i32", minimum_static_elements=17, maximum_static_elements=32),
        Vector("f32", minimum_static_elements=17, maximum_static_elements=32),
        Vector(
            ("i64", "f64"),
            minimum_static_elements=9,
            maximum_static_elements=16,
        ),
    )
    rules = tuple(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, ValueAliasRule)
        and rule.source_op is vector.vector_bitcast
        and Guard.low_value_register_class("input", "aie2p.vec256") in rule.guards
    )
    assert len(rules) == len(_WIDE_VECTOR_BITCAST_TYPES) ** 2
    assert [rule.guards for rule in rules] == [
        (
            Guard.value_type("input", source_type),
            Guard.value_type("result", result_type),
            Guard.low_value_register_class("input", "aie2p.vec256"),
            Guard.low_value_register_class("result", "aie2p.vec256"),
            Guard.low_value_register_unit_count_eq("input", "result"),
        )
        for source_type in _WIDE_VECTOR_BITCAST_TYPES
        for result_type in _WIDE_VECTOR_BITCAST_TYPES
    ]
    assert all(rule.source.field == "input" for rule in rules)
    assert all(rule.result.field == "result" for rule in rules)


def test_predicate_shape_bitcast_aliases_preserve_el_carriers() -> None:
    rule = next(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, ValueAliasRule)
        and rule.source_op is vector.vector_bitcast
        and Guard.value_type("input", _PREDICATE_VECTOR) in rule.guards
    )
    assert rule.guards == (
        Guard.value_type("input", _PREDICATE_VECTOR),
        Guard.value_type("result", _PREDICATE_VECTOR),
        Guard.low_value_register_class("input", "aie2p.elpredicate"),
        Guard.low_value_register_class("result", "aie2p.elpredicate"),
        Guard.low_value_register_unit_count_eq("input", "result"),
    )
    assert rule.source == ValueRef.operand("input")
    assert rule.result == ValueRef.result("result")


def test_accumulator_bitcast_aliases_preserve_mbms_units() -> None:
    rules = tuple(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, ValueAliasRule)
        and rule.source_op is vector.vector_bitcast
        and Guard.low_value_register_class("input", "aie2p.mbms") in rule.guards
    )
    expected_pairs = tuple(
        (source_type, result_type)
        for type_group in _ACCUMULATOR_BITCAST_TYPE_GROUPS
        for source_type in type_group
        for result_type in type_group
    )
    assert len(rules) == len(expected_pairs)
    assert [rule.guards for rule in rules] == [
        (
            Guard.value_type("input", source_type),
            Guard.value_type("result", result_type),
            Guard.low_value_register_class("input", "aie2p.mbms"),
            Guard.low_value_register_class("result", "aie2p.mbms"),
            Guard.low_value_register_unit_count_eq("input", "result"),
        )
        for source_type, result_type in expected_pairs
    ]


def test_index_shape_aliases_preserve_the_semantic_element_type() -> None:
    index_types = tuple(
        Vector(element_type, minimum_static_elements=1, maximum_static_elements=64)
        for element_type in ("index", "offset")
    )
    rules = tuple(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, ValueAliasRule)
        and rule.source_op is vector.vector_bitcast
        and rule.guards[0].type_pattern in index_types
    )
    assert len(rules) == 2
    for rule, source_type in zip(rules, index_types, strict=True):
        assert rule.guards == (
            Guard.value_type("input", source_type),
            Guard.value_type("result", source_type),
        )
        assert rule.source == ValueRef.operand("input")
        assert rule.result == ValueRef.result("result")


def test_f32x32_bitcasts_move_each_unit_across_register_files() -> None:
    assert _ORDINARY_1024_BITCAST_TYPES == (
        Vector(
            ("i8", "f8E4M3", "f8E5M2"),
            minimum_static_elements=128,
            maximum_static_elements=128,
        ),
        Vector(
            ("i16", "f16", "bf16"),
            minimum_static_elements=64,
            maximum_static_elements=64,
        ),
        Vector("i32", minimum_static_elements=32, maximum_static_elements=32),
        Vector("f32", minimum_static_elements=32, maximum_static_elements=32),
        Vector(
            ("i64", "f64"),
            minimum_static_elements=16,
            maximum_static_elements=16,
        ),
    )
    conversion_rules = tuple(
        rule
        for rule in AIE2P_STRUCTURAL_RULES
        if isinstance(rule, DescriptorRule) and rule.source_op is vector.vector_bitcast
    )
    assert len(conversion_rules) == 2 * len(_ORDINARY_1024_BITCAST_TYPES)

    for ordinary_type in _ORDINARY_1024_BITCAST_TYPES:
        to_vector = next(
            rule
            for rule in conversion_rules
            if Guard.value_type("input", _F32X32_ACCUMULATOR) in rule.guards
            and Guard.value_type("result", ordinary_type) in rule.guards
            and Guard.low_value_register_class("result", "aie2p.vec256") in rule.guards
        )
        assert Guard.low_value_register_unit_count("input", 2) in to_vector.guards
        assert Guard.low_value_register_unit_count("result", 4) in to_vector.guards
        assert [type(emit) for emit in to_vector.emit] == [
            EmitRegisterSlice,
            EmitDescriptorOp,
            EmitRegisterSlice,
            EmitDescriptorOp,
            EmitRegisterConcat,
        ]
        assert [to_vector.emit[index].unit_offset for index in (0, 2)] == [0, 1]
        assert [to_vector.emit[index].unit_count for index in (0, 2)] == [1, 1]
        assert all(
            to_vector.emit[index].descriptor.key
            == "amd.xdna.aie2p.move.accumulator512.to.vector512"
            for index in (1, 3)
        )

        to_accumulator = next(
            rule
            for rule in conversion_rules
            if Guard.value_type("input", ordinary_type) in rule.guards
            and Guard.value_type("result", _F32X32_ACCUMULATOR) in rule.guards
            and Guard.low_value_register_class("input", "aie2p.vec256") in rule.guards
        )
        assert Guard.low_value_register_unit_count("input", 4) in to_accumulator.guards
        assert Guard.low_value_register_unit_count("result", 2) in to_accumulator.guards
        assert [type(emit) for emit in to_accumulator.emit] == [
            EmitRegisterSlice,
            EmitDescriptorOp,
            EmitRegisterSlice,
            EmitDescriptorOp,
            EmitRegisterConcat,
        ]
        assert [to_accumulator.emit[index].unit_offset for index in (0, 2)] == [
            0,
            2,
        ]
        assert [to_accumulator.emit[index].unit_count for index in (0, 2)] == [
            2,
            2,
        ]
        assert all(
            to_accumulator.emit[index].descriptor.key
            == "amd.xdna.aie2p.move.vector512.to.accumulator512"
            for index in (1, 3)
        )
