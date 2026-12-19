# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.target.arch.spirv.contracts.extrema import (
    float_extrema_rules,
    integer_extrema_rules,
)
from loom.target.arch.spirv.descriptors import SPIRV_LOGICAL_CORE_DESCRIPTOR_SET
from loom.target.arch.spirv.features import feature_bits_value
from loom.target.contracts import GuardKind, Scalar, ValueRef, Vector


def _pattern(rule):
    return next(
        guard.type_pattern
        for guard in rule.guards
        if guard.kind is GuardKind.VALUE_TYPE and guard.field == "result"
    )


def _mode(rule):
    return next(
        (
            guard.enum_keyword
            for guard in rule.guards
            if guard.kind is GuardKind.ENUM_ATTR_EQUALS
        ),
        None,
    )


def _permissions(rule):
    return {
        guard.enum_keyword
        for guard in rule.guards
        if guard.kind is GuardKind.INSTANCE_FLAGS_HAS_ALL
    }


def test_integer_extrema_keep_order_and_select_the_original_carriers() -> None:
    rules = integer_extrema_rules()
    matrix = {(rule.source_op.name, _pattern(rule)): rule for rule in rules}
    assert len(matrix) == len(rules)
    for width in (8, 16, 32, 64):
        for lanes in (0, 1, 2, 3, 4):
            element = f"i{width}"
            pattern = Vector(element, lanes=lanes) if lanes else Scalar(element)
            dialect = "vector" if lanes else "scalar"
            prefix = f"v{lanes}" if lanes > 1 else ""
            carrier = f"{prefix}{element}"
            for operation, comparison in (
                ("minsi", "s_less_than"),
                ("maxsi", "s_greater_than"),
                ("minui", "u_less_than"),
                ("maxui", "u_greater_than"),
            ):
                rule = matrix.pop((f"{dialect}.{operation}", pattern))
                rule.validate(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET)
                *views, compare, select = rule.emit
                inputs = {name: ValueRef.operand(name) for name in ("lhs", "rhs")}
                ordered = carrier
                if operation in ("minui", "maxui"):
                    ordered = f"{prefix}u{width}"
                    for name, view in zip(inputs, views, strict=True):
                        assert (
                            view.descriptor.key
                            == f"spirv.op_bitcast.{carrier}.{ordered}"
                        )
                        assert view.operands == {"input": inputs[name]}
                        assert compare.operands[name] == view.results["dst"]
                else:
                    assert not views
                    assert compare.operands == inputs
                assert compare.descriptor.key == f"spirv.op_{comparison}.{ordered}"
                assert select.descriptor.key == f"spirv.op_select.{carrier}"
                assert select.operands == {
                    "condition": compare.results["dst"],
                    "true_value": inputs["lhs"],
                    "false_value": inputs["rhs"],
                }
                assert select.results == {"dst": ValueRef.result("result")}
                assert {
                    guard.descriptor.key
                    for guard in rule.guards
                    if guard.kind is GuardKind.DESCRIPTOR_AVAILABLE
                } == {
                    emit.descriptor.key
                    for emit in rule.emit
                    if emit.descriptor.feature_mask_words
                }
    assert not matrix


def test_extrema_covers_all_formats_modes_and_native_shapes() -> None:
    actual = set()
    for rule in float_extrema_rules():
        rule.validate(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET)
        pattern = _pattern(rule)
        actual.add(
            (
                rule.source_op.name,
                _mode(rule),
                pattern.kind,
                pattern.elements,
                pattern.lanes,
            )
        )
    expected = set()
    for operation in ("minimumf", "maximumf", "minnumf", "maxnumf", "clampf"):
        for mode in ("ordered", "number", "ieee") if operation == "clampf" else (None,):
            for element in ("f16", "bf16", "f32", "f64", "f8E4M3", "f8E5M2"):
                expected.add((f"scalar.{operation}", mode, "scalar", (element,), None))
                if element not in ("f8E4M3", "f8E5M2"):
                    for lanes in (1, 2, 3, 4):
                        expected.add(
                            (f"vector.{operation}", mode, "vector", (element,), lanes)
                        )
    assert actual == expected


def test_portable_extrema_never_depend_on_floating_arithmetic_or_controls() -> None:
    for rule in float_extrema_rules():
        if not rule.report_key:
            continue
        assert rule.report_key == "integer_float_extrema"
        for step in rule.emit:
            key = step.descriptor.key.removeprefix("spirv.op_")
            assert key.startswith(
                (
                    "constant.",
                    "composite_construct.",
                    "composite_extract.",
                    "bitcast.",
                    "bitwise_",
                    "logical_",
                    "shift_left_logical.",
                    "s_less_than.",
                    "s_greater_than.",
                    "i_equal.",
                    "select.",
                )
            ), key
            optional_controls = feature_bits_value(
                (
                    "float16_denorm_preserve",
                    "float32_denorm_preserve",
                    "float64_denorm_preserve",
                    "float16_64_denorm_preserve",
                    "float16_signed_zero_inf_nan_preserve",
                    "float32_signed_zero_inf_nan_preserve",
                    "float64_signed_zero_inf_nan_preserve",
                )
            )
            assert not any(
                mask & optional_controls for mask in step.descriptor.feature_mask_words
            )


def test_extrema_carriers_do_not_infer_int16_from_native_half_support() -> None:
    rules = float_extrema_rules()
    for element, optional_features, expected_suffix in (
        ("f16", ("float16",), "f16"),
        ("f16", ("float16", "int16"), "f16"),
        ("bf16", (), "i32"),
        ("bf16", ("int16",), "i32"),
        ("bf16", ("bfloat16_type_khr",), "bf16"),
        ("bf16", ("bfloat16_type_khr", "int16"), "bf16"),
        ("f32", (), "f32"),
        ("f64", ("float64", "int64"), "f64"),
        ("f8E4M3", ("int8",), "i8"),
        ("f8E5M2", ("int8",), "i8"),
    ):
        features = feature_bits_value(("vulkan_shader", *optional_features))
        selected = {}
        for rule in rules:
            if (
                not rule.source_op.name.startswith("scalar.")
                or _pattern(rule).elements != (element,)
                or _permissions(rule)
            ):
                continue
            if any(
                mask & ~features
                for guard in rule.guards
                if guard.kind is GuardKind.DESCRIPTOR_AVAILABLE
                for mask in guard.descriptor.feature_mask_words
            ):
                continue
            selected.setdefault((rule.source_op.name, _mode(rule)), rule)
        assert len(selected) == 7, (element, optional_features)
        for rule in selected.values():
            assert rule.descriptor.key.endswith(f".{expected_suffix}")
            if element in ("f16", "bf16") and "int16" not in optional_features:
                assert all(".i16" not in step.descriptor.key for step in rule.emit)


def test_ordered_clamp_retains_short_core_comparisons_with_required_controls() -> None:
    rules = [
        rule
        for rule in float_extrema_rules()
        if not rule.report_key and not _permissions(rule)
    ]
    assert len(rules) == 3 * 5
    for rule in rules:
        assert _mode(rule) == "ordered"
        assert len(rule.emit) == 4
        assert "f_ord_less_than.preserve" in rule.emit[0].descriptor.key
        assert "f_ord_greater_than.preserve" in rule.emit[2].descriptor.key
        element = _pattern(rule).elements[0]
        required = feature_bits_value(
            (
                f"float{element[1:]}_denorm_preserve",
                f"float{element[1:]}_signed_zero_inf_nan_preserve",
            )
        )
        for step in (rule.emit[0], rule.emit[2]):
            assert any(
                mask & required == required
                for mask in step.descriptor.feature_mask_words
            )


def test_native_extrema_require_precise_permissions_and_preserve_denormals() -> None:
    native = [rule for rule in float_extrema_rules() if _permissions(rule)]
    assert len(native) == 3 * 5 * 7
    for rule in native:
        assert _permissions(rule) == {"nnan", "ninf", "nsz"}
        element = _pattern(rule).elements[0]
        denorm = feature_bits_value((f"float{element[1:]}_denorm_preserve",))
        assert all(
            any(mask & denorm for mask in step.descriptor.feature_mask_words)
            for step in rule.emit
        )
        assert not rule.report_key
        if rule.source_op.name.endswith("clampf"):
            assert len(rule.emit) == 2
            assert "maxnumf" in rule.emit[0].descriptor.key
            assert "minnumf" in rule.emit[1].descriptor.key
        else:
            assert len(rule.emit) == 1
