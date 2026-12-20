# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Width-aware integer bit recipes shared by scalar, vector and index ops."""

from loom.dialect.scalar import bitwise as scalar
from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    native_integer_patterns,
)
from loom.target.contracts import (
    AttrProject,
    ContractCase,
    DescriptorEmitForm,
    DescriptorRule,
    Guard,
    Scalar,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    Vector,
)


def _suffix(width: int, lanes: int) -> str:
    return f"i{width}" if lanes == 1 else f"v{lanes}i{width}"


def _words(recipe: IntegerRecipe, value: ValueRef) -> tuple[ValueRef, ...]:
    """Separates the authored bits into zero-filled 32-bit words, low first."""
    if recipe.integer_width == 32:
        return (value,)
    suffix = recipe.integer_suffix
    word_suffix = _suffix(32, recipe.lanes)
    if recipe.integer_width < 32:
        extended = recipe.emit(f"s_convert.{suffix}.{word_suffix}", {"input": value})
        mask = recipe.constant((1 << recipe.integer_width) - 1, bit_width=32)
        word = recipe.emit(f"bitwise_and.{word_suffix}", {"lhs": extended, "rhs": mask})
        return (word,)
    high = recipe.binary("shift_right_logical", value, recipe.constant(32))
    return tuple(
        recipe.emit(f"s_convert.{suffix}.{word_suffix}", {"input": part})
        for part in (value, high)
    )


def leading_zeros(
    recipe: IntegerRecipe, value: ValueRef, *, result: ValueRef | None = None
) -> ValueRef:
    width = recipe.integer_width
    suffix = recipe.integer_suffix
    word_suffix = _suffix(32, recipe.lanes)
    last_bit = recipe.constant(width - 1, bit_width=32)
    words = _words(recipe, value)
    word = words[0]
    if width == 64:
        # FindUMsb only accepts 32-bit components. Select the significant word
        # before scanning it, so each lane needs just one scan even for I64.
        low_word, high_word = words
        high_nonzero = recipe.emit(
            f"i_not_equal.{word_suffix}",
            {"lhs": high_word, "rhs": recipe.constant(0, bit_width=32)},
        )
        word = recipe.emit(
            f"select.{word_suffix}",
            {
                "condition": high_nonzero,
                "true_value": high_word,
                "false_value": low_word,
            },
        )
        last_bit = recipe.emit(
            f"select.{word_suffix}",
            {
                "condition": high_nonzero,
                "true_value": recipe.constant(31, bit_width=32),
                "false_value": last_bit,
            },
        )
    highest_bit = recipe.emit(
        f"ext_inst.glsl_std_450.find_umsb.{word_suffix}", {"input": word}
    )
    # FindUMsb(0) is -1, giving exactly the input width for an all-zero value.
    # Keep the count arithmetic in I32, even when the source carrier is I64.
    count = recipe.emit(
        f"isub.{word_suffix}",
        {"lhs": last_bit, "rhs": highest_bit},
        result=result if width == 32 else None,
    )
    if width == 32:
        return count
    return recipe.emit(
        f"s_convert.{word_suffix}.{suffix}", {"input": count}, result=result
    )


def bit_field_extract(
    recipe: IntegerRecipe,
    mode: str,
    base: ValueRef,
    offset: AttrProject | int,
    width: AttrProject | int,
    *,
    result: ValueRef | None = None,
) -> ValueRef:
    """Extracts the same field from all lanes using scalar field bounds."""
    operands = {"base": base}
    for name, bound in (("offset", offset), ("count", width)):
        operands[name] = recipe.emit(
            "constant.i32",
            {},
            immediates={"i32_value": bound},
            form=DescriptorEmitForm.CONST,
        )
    return recipe.emit(
        f"bit_field_{mode}_extract.{recipe.integer_suffix}", operands, result=result
    )


def bit_field_extract_rules() -> tuple[DescriptorRule, ...]:
    """Maps fixed i32 fields to the native scalar and vector operations."""
    rules = []
    for lanes in (0, 1, 2, 3, 4):
        pattern = Vector("i32", lanes=lanes) if lanes else Scalar("i32")
        for mode in ("s", "u"):
            source = (
                getattr(vector, f"vector_bitfield_extract{mode}")
                if lanes
                else getattr(scalar, f"scalar_bitfield_extract{mode}")
            )
            recipe = IntegerRecipe(32, max(1, lanes))
            bit_field_extract(
                recipe,
                mode,
                ValueRef.operand("source"),
                AttrProject.direct("offset"),
                AttrProject.direct("width"),
                result=ValueRef.result("result"),
            )
            rules.append(
                recipe.rule(
                    source,
                    Guard.value_type("source", pattern),
                    Guard.value_type("result", pattern),
                )
            )
    return tuple(rules)


def bit_count_rule(
    source_op: Op, pattern: TypePattern, width: int, lanes: int = 1
) -> DescriptorRule:
    """Lowers a payload or index count, including its defined all-zero result."""
    recipe = IntegerRecipe(width, lanes)
    value = ValueRef.operand("input")
    if source_op.name.endswith("ctlzi"):
        leading_zeros(recipe, value, result=ValueRef.result("result"))
    else:
        if source_op.name.endswith("cttzi"):
            negated = recipe.binary("isub", recipe.constant(0), value)
            low_bit = recipe.binary("bitwise_and", value, negated)
            # Subtraction wraps for zero, producing an all-one mask.
            value = recipe.binary("isub", low_bit, recipe.constant(1))
        word_suffix = _suffix(32, lanes)
        counts = [
            recipe.emit(
                f"bit_count.{word_suffix}",
                {"input": word},
                result=ValueRef.result("result") if width == 32 else None,
            )
            for word in _words(recipe, value)
        ]
        count = counts[0]
        if width == 64:
            count = recipe.emit(f"iadd.{word_suffix}", {"lhs": count, "rhs": counts[1]})
        if width != 32:
            recipe.emit(
                f"s_convert.{word_suffix}.{recipe.integer_suffix}",
                {"input": count},
                result=ValueRef.result("result"),
            )
    return recipe.rule(
        source_op,
        Guard.value_type("input", pattern),
        Guard.value_type("result", pattern),
        report_key="integer_bit_count" if len(recipe.emits) > 1 else "",
    )


def _boolean_count_rule(
    source_op: Op, pattern: TypePattern, lanes: int
) -> ContractCase:
    guards = (
        Guard.value_type("input", pattern),
        Guard.value_type("result", pattern),
    )
    if source_op.name.endswith("ctpopi"):
        return ValueAliasRule(
            source_op=source_op,
            source=ValueRef.operand("input"),
            result=ValueRef.result("result"),
            guards=guards,
        )
    recipe = IntegerRecipe(32, lanes)
    true = recipe.emit("constant_true.bool", {}, form=DescriptorEmitForm.CONST)
    suffix = "bool" if lanes == 1 else f"v{lanes}bool"
    if lanes != 1:
        true = recipe.emit(
            f"composite_construct.{suffix}",
            {f"component{lane}": true for lane in range(lanes)},
        )
    recipe.emit(
        f"logical_not_equal.{suffix}",
        {"lhs": ValueRef.operand("input"), "rhs": true},
        result=ValueRef.result("result"),
    )
    return recipe.rule(source_op, *guards)


def bit_count_rules() -> tuple[ContractCase, ...]:
    rules: list[ContractCase] = []
    for width, pattern in native_integer_patterns():
        lanes = pattern.lanes or 1
        for scalar_op, vector_op in (
            (scalar.scalar_ctlzi, vector.vector_ctlzi),
            (scalar.scalar_cttzi, vector.vector_cttzi),
            (scalar.scalar_ctpopi, vector.vector_ctpopi),
        ):
            op = vector_op if pattern.lanes else scalar_op
            rules.append(
                _boolean_count_rule(op, pattern, lanes)
                if width == 1
                else bit_count_rule(op, pattern, width, lanes)
            )
    return tuple(rules)


def rotation_rule(
    source_op: Op, pattern: TypePattern, width: int, lanes: int = 1
) -> ContractCase:
    """Lowers a modulo-width rotation without any full-width shift."""
    guards = tuple(
        Guard.value_type(field, pattern) for field in ("lhs", "rhs", "result")
    )
    if width == 1:
        return ValueAliasRule(
            source_op=source_op,
            source=ValueRef.operand("lhs"),
            result=ValueRef.result("result"),
            guards=guards,
        )
    recipe = IntegerRecipe(width, lanes)
    value = ValueRef.operand("lhs")
    mask = recipe.constant(width - 1)
    amount = recipe.binary("bitwise_and", ValueRef.operand("rhs"), mask)
    complement = recipe.binary("isub", recipe.constant(0), amount)
    # SPIR-V shifts are undefined for counts at least the component width.
    # Mask both counts so a zero rotation never shifts by the full width.
    reverse_amount = recipe.binary("bitwise_and", complement, mask)
    left_amount, right_amount = (
        (amount, reverse_amount)
        if source_op.name.endswith("rotli")
        else (reverse_amount, amount)
    )
    left = recipe.binary("shift_left_logical", value, left_amount)
    right = recipe.binary("shift_right_logical", value, right_amount)
    recipe.emit(
        f"bitwise_or.{recipe.integer_suffix}",
        {"lhs": left, "rhs": right},
        result=ValueRef.result("result"),
    )
    return recipe.rule(source_op, *guards, report_key="integer_rotation")


def rotation_rules() -> tuple[ContractCase, ...]:
    return tuple(
        rotation_rule(
            vector_op if pattern.lanes else scalar_op,
            pattern,
            width,
            pattern.lanes or 1,
        )
        for width, pattern in native_integer_patterns()
        for scalar_op, vector_op in (
            (scalar.scalar_rotli, vector.vector_rotli),
            (scalar.scalar_rotri, vector.vector_rotri),
        )
    )
