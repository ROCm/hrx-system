# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.dialect.scalar import conversion
from loom.dialect.scf import defs as scf
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.bfloat import bfloat_to_f32_emits
from loom.target.arch.spirv.contracts.float8 import float8_narrow_rules
from loom.target.arch.spirv.contracts.logical_core import (
    SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT,
)
from loom.target.arch.spirv.contracts.narrow_payload import narrow_payload_memory_rules
from loom.target.arch.spirv.descriptors import SPIRV_LOGICAL_CORE_DESCRIPTOR_SET
from loom.target.arch.spirv.features import feature_bits_value
from loom.target.contracts import (
    DescriptorRule,
    GuardKind,
    SourceMemoryAddressBase,
    SourceMemoryAddressCoordinateType,
    SourceMemoryOperation,
    ValueProjectKind,
    ValueRef,
)


def _payload_rules(source_op, field, *, kind="scalar", lanes=None):
    rules = {}
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule) or rule.source_op is not source_op:
            continue
        for guard in rule.guards:
            if guard.kind is not GuardKind.VALUE_TYPE or guard.field != field:
                continue
            pattern = guard.type_pattern
            if pattern.kind != kind or (kind == "vector" and pattern.lanes != lanes):
                continue
            for element in pattern.elements:
                rules.setdefault(element, []).append(rule)
    return rules


def test_float_constants_and_selection_cover_native_and_payload_types() -> None:
    constants = _payload_rules(conversion.scalar_constant, "result")
    selects = _payload_rules(scf.scf_select, "result")
    expected = {
        "f8E4M3": ("i8", "i32"),
        "f8E5M2": ("i8", "i32"),
        "f16": ("f16", "i32"),
        "bf16": ("bf16", "i32"),
        "f32": ("f32",),
        "f64": ("f64",),
    }
    for source_type, carriers in expected.items():
        # Native rows must precede software rows when both are applicable.
        assert tuple(rule.descriptor.key for rule in selects[source_type]) == tuple(
            f"spirv.op_select.{carrier}" for carrier in carriers
        )
        assert len(constants[source_type]) == len(carriers)
        for rule in constants[source_type]:
            immediate = next(iter(rule.emit[0].immediates.values()))
            assert immediate.kind is ValueProjectKind.FLOAT_BITS


def test_singleton_constants_and_selection_preserve_native_feature_priority() -> None:
    for source_op in (vector.vector_splatf, scf.scf_select):
        rules = _payload_rules(source_op, "result", kind="vector", lanes=1)
        for optional, byte, half, brain in (
            ((), "i32", "i32", "i32"),
            (("int8", "float16"), "i8", "f16", "i32"),
            (("bfloat16_type_khr",), "i32", "i32", "bf16"),
        ):
            features = feature_bits_value(("vulkan_shader", "float64", *optional))
            for element, carrier in (
                ("f8E4M3", byte),
                ("f8E5M2", byte),
                ("bf16", brain),
                ("f16", half),
                ("f32", "f32"),
                ("f64", "f64"),
            ):
                applicable = tuple(
                    rule
                    for rule in rules[element]
                    if all(
                        not mask & ~features
                        for guard in rule.guards
                        if guard.kind is GuardKind.DESCRIPTOR_AVAILABLE
                        for mask in guard.descriptor.feature_mask_words
                    )
                )
                selected = applicable[0]
                selected.validate(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET)
                assert selected.emit[-1].descriptor.key.endswith(f".{carrier}")
                if source_op is vector.vector_splatf:
                    immediate = next(iter(selected.emit[0].immediates.values()))
                    assert immediate.kind is ValueProjectKind.FLOAT_BITS


def test_payload_memory_conversions_follow_the_storage_class() -> None:
    rules = narrow_payload_memory_rules()
    seen = {}
    for rule in rules:
        memory = next(step for step in rule.emit if step.source_memory is not None)
        constraint = memory.source_memory
        is_load = constraint.operation is SourceMemoryOperation.LOAD
        size = constraint.element_byte_count
        key = (rule.source_op.name, "workgroup" in constraint.memory_spaces, size)
        address = memory.source_memory_address_materializer
        seen.setdefault(key, []).append(
            (address.coordinate_type, constraint.dynamic_term_count_minimum)
        )
        if address.base is SourceMemoryAddressBase.BUFFER:
            assert size == 1 and constraint.dynamic_term_count_minimum == 1
            assert address.coordinate_minimum == 0
            assert address.coordinate_maximum == 2**31 - 1
            assert address.address.key == (
                "spirv.op_in_bounds_access_chain.storage_buffer.u8.address_index"
            )
        assert constraint.minimum_alignment == size
        if "workgroup" not in constraint.memory_spaces:
            suffix = f"u{size * 8}"
            assert memory.descriptor.key.endswith(f".storage_buffer.{suffix}")
            if is_load:
                assert tuple(step.descriptor.key for step in rule.emit[1:]) == (
                    f"spirv.op_u_convert.storage_buffer.{suffix}.u32",
                    "spirv.op_bitcast.u32.i32",
                )
            else:
                assert (
                    rule.emit[0].descriptor.key
                    == f"spirv.op_u_convert.storage_buffer.i32.{suffix}"
                )
            continue
        assert memory.descriptor.key.endswith(".workgroup.i16")
        if is_load:
            assert tuple(step.descriptor.key for step in rule.emit[1:]) == (
                "spirv.op_bitcast.i16.u16",
                "spirv.op_u_convert.u16.u32",
                "spirv.op_bitcast.u32.i32",
            )
        else:
            assert rule.emit[0].descriptor.key == "spirv.op_s_convert.i32.i16"
    assert set(seen) == {
        (op, local, size)
        for op in ("view.load", "view.store")
        for local, size in ((False, 1), (False, 2), (True, 2))
    } | {("buffer.load.i8.u", False, 1), ("buffer.store.i8", False, 1)}
    index = SourceMemoryAddressCoordinateType.INDEX
    offset = SourceMemoryAddressCoordinateType.OFFSET
    for (_, _, size), coordinates in seen.items():
        assert coordinates == ([(index, 1)] if size == 1 else []) + [
            (index, 0),
            (offset, 0),
        ]


def test_bfloat_widening_preserves_payloads_without_optional_float_controls() -> None:
    # Check selection order in the assembled contract. IEEE float controls
    # cannot guarantee that OpFConvert preserves a BF16 source subnormal.
    for lanes in (None, 1, 2, 3, 4):
        rules = _payload_rules(
            conversion.scalar_extf if lanes is None else vector.vector_extf,
            "input",
            kind="scalar" if lanes is None else "vector",
            lanes=lanes,
        )["bf16"]
        assert len(rules) == 2
        for native_input in (False, True):
            features = feature_bits_value(
                ("vulkan_shader",) + (("bfloat16_type_khr",) if native_input else ())
            )
            rule = next(
                rule
                for rule in rules
                if all(
                    not mask & ~features
                    for guard in rule.guards
                    if guard.kind is GuardKind.DESCRIPTOR_AVAILABLE
                    for mask in guard.descriptor.feature_mask_words
                )
            )
            rule.validate(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET)
            assert rule.emit[-1].results == {"dst": ValueRef.result("result")}
            if native_input:
                assert rule.emit[0].immediates == {"bf16_bits": 0}
                # Zero occupies the low half of each resulting F32.
                if lanes in (None, 1):
                    assert rule.emit[1].operands["component1"] == ValueRef.operand(
                        "input"
                    )
                    assert rule.emit[-1].descriptor.key == "spirv.op_bitcast.v2bf16.f32"
                else:
                    pairs = [
                        step
                        for step in rule.emit
                        if "bf16" in step.descriptor.key
                        and step.immediates
                        and "selector0" in step.immediates
                    ]
                    indices = [
                        index for pair in pairs for index in pair.immediates.values()
                    ]
                    assert indices[: lanes * 2 : 2] == list(range(lanes))
                    assert indices[1 : lanes * 2 : 2] == list(range(lanes, 2 * lanes))
            else:
                prefix = "" if lanes in (None, 1) else f"v{lanes}"
                assert rule.emit[0].immediates == {"i32_value": 16}
                assert (
                    rule.emit[-2].descriptor.key
                    == f"spirv.op_shift_left_logical.{prefix}i32"
                )
                assert (
                    rule.emit[-1].descriptor.key
                    == f"spirv.op_bitcast.{prefix}i32.{prefix}f32"
                )


def test_bfloat_to_float8_reuses_the_exact_widening_path() -> None:
    rules = tuple(
        rule
        for rule in float8_narrow_rules()
        if rule.report_key.startswith("exact_bfloat16_")
    )
    seen = set()
    for rule in rules:
        rule.validate(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET)
        native_input = rule.emit[0].descriptor.key == "spirv.op_constant.bf16"
        prefix = bfloat_to_f32_emits(
            ValueRef.operand("input"),
            ValueRef.temporary("wide_input"),
            native_input=native_input,
        )
        assert rule.emit[: len(prefix)] == prefix
        seen.add((rule.report_key, native_input, rule.descriptor.key.endswith(".i8")))
    assert seen == {
        (f"exact_bfloat16_to_{fmt}", native, byte)
        for fmt in ("f8e4m3", "f8e5m2")
        for native in (False, True)
        for byte in (False, True)
    }
