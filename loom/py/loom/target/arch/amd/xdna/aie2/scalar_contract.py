# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 scalar completeness: division, doubleword, and carry recipes."""

from __future__ import annotations

from loom.dialect.index import defs as index
from loom.dialect.scalar import arithmetic as arithmetic
from loom.dialect.scalar import bitwise as bitwise
from loom.dialect.scalar import comparison as comparison
from loom.dialect.scalar import conversion as conversion
from loom.dialect.scf import defs as scf
from loom.target.arch.amd.xdna.aie import word_pairs
from loom.target.arch.amd.xdna.aie.arithmetic import register_op
from loom.target.arch.amd.xdna.aie.word_division import WordDivider
from loom.target.arch.amd.xdna.aie2.core_descriptors import AIE2_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterCopy,
    Guard,
    Scalar,
    ValueProject,
    ValueRef,
    descriptor_by_key,
)

_I1 = Scalar("i1")
_I32 = Scalar("i32")
_I64 = Scalar("i64")
_INDEX = Scalar("index")
_OFFSET = Scalar("offset")


def _d(name: str):
    return descriptor_by_key(AIE2_CORE_DESCRIPTOR_SET, f"amd.xdna.aie2.{name}")


_MOVXM = _d("movxm.lng.cg.bank.mmvscldstcg.er")
_SHORT = _d("mov.mv.cg.bank.dst.er")
_ADD = _d("add")
_SUB = _d("sub")
_MUL = _d("mul.mul.r.rr")
_AND = _d("and")
_OR = _d("or")
_XOR = _d("xor")
_LSHL = _d("lshl")
_EQ = _d("eq")
_NE = _d("ne")
_EQZ = _d("eqz")
_LT = _d("lt")
_LTU = _d("ltu")
_GE = _d("ge")
_GEU = _d("geu")
_EXTENDU16 = _d("extendu16")
_ASHL = _d("ashl")


def _const(descriptor, result: ValueRef, bits) -> EmitDescriptorOp:
    output = descriptor.operands[0].field_name
    (immediate,) = descriptor.immediates
    return EmitDescriptorOp(
        descriptor=descriptor,
        results={output: result},
        result_types={output: DescriptorResultType()},
        immediates={immediate.field_name: bits},
        form=DescriptorEmitForm.CONST,
    )


DIVIDER = WordDivider(
    arithmetic_shift=_ASHL,
    bit_xor=_XOR,
    subtract=_SUB,
    initialize=_d("move.to.division-state"),
    step=_d("divs"),
    quotient=_d("move.from.division-state"),
    constant=_SHORT,
)


def division_rules() -> tuple[DescriptorRule, ...]:
    rules = list(DIVIDER.scalar_rules())
    rules.extend(
        (
            DIVIDER.rule(index.index_div, _INDEX, quotient="result"),
            DIVIDER.rule(index.index_rem, _INDEX, remainder="result"),
            DIVIDER.rule(
                index.index_divrem,
                _INDEX,
                quotient="quotient",
                remainder="remainder",
            ),
        )
    )
    return tuple(rules)


def _select_emits(
    name: str,
    true_value: ValueRef,
    false_value: ValueRef,
    condition: ValueRef,
    result: ValueRef,
    *,
    words: int = 1,
) -> tuple[EmitDescriptorOp, ...]:
    """Selects canonical words using an arithmetic zero/one mask."""
    one = ValueRef.temporary(f"{name}_one")
    inverse = ValueRef.temporary(f"{name}_inverse")
    emits = [
        _const(_SHORT, one, 1),
        register_op(_SUB, inverse, one, condition),
    ]
    if words == 1:
        true_mask = ValueRef.temporary(f"{name}_true")
        false_mask = ValueRef.temporary(f"{name}_false")
        emits.extend(
            (
                register_op(_AND, true_mask, true_value, condition),
                register_op(_AND, false_mask, false_value, inverse),
                register_op(_OR, result, true_mask, false_mask),
            )
        )
        return tuple(emits)
    left = word_pairs.split(true_value, f"{name}_true")
    right = word_pairs.split(false_value, f"{name}_false")
    emits.extend(left[0])
    emits.extend(right[0])
    lows = []
    highs = []
    for word_index, (true_word, false_word) in enumerate(
        ((left[1], right[1]), (left[2], right[2]))
    ):
        true_mask = ValueRef.temporary(f"{name}_true_mask_{word_index}")
        false_mask = ValueRef.temporary(f"{name}_false_mask_{word_index}")
        word = ValueRef.temporary(f"{name}_word_{word_index}")
        emits.extend(
            (
                register_op(_AND, true_mask, true_word, condition),
                register_op(_AND, false_mask, false_word, inverse),
                register_op(_OR, word, true_mask, false_mask),
            )
        )
        (lows if word_index == 0 else highs).append(word)
    emits.append(word_pairs._join(lows[0], highs[0], result))
    return tuple(emits)


def _i64_mask_select_rules() -> tuple[DescriptorRule, ...]:
    return (
        DescriptorRule(
            source_op=conversion.scalar_constant,
            descriptor=_MOVXM,
            guards=(
                Guard.value_type("result", _I64),
                Guard.value_exact_i64("result"),
            ),
            emit=_i64_literal(ValueRef.result("result")),
        ),
        DescriptorRule(
            source_op=scf.scf_select,
            descriptor=_OR,
            guards=(
                Guard.value_type("condition", _I1),
                Guard.value_type("true_value", _I64),
                Guard.value_type("false_value", _I64),
                Guard.value_type("result", _I64),
            ),
            emit=_select_emits(
                "select",
                ValueRef.operand("true_value"),
                ValueRef.operand("false_value"),
                ValueRef.operand("condition"),
                ValueRef.result("result"),
                words=2,
            ),
        ),
    )


def _i64_literal(result: ValueRef) -> tuple[EmitDescriptorOp, ...]:
    low = ValueRef.temporary("constant_low")
    high = ValueRef.temporary("constant_high")
    return (
        _const(
            _MOVXM,
            low,
            ValueProject.exact_i64_i32_word("result", word_index=0),
        ),
        _const(
            _MOVXM,
            high,
            ValueProject.exact_i64_i32_word("result", word_index=1),
        ),
        word_pairs._join(low, high, result),
    )


def _i64_bitwise_rules() -> tuple[DescriptorRule, ...]:
    left = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    right = word_pairs.split(ValueRef.operand("rhs"), "rhs")
    low = ValueRef.temporary("low")
    high = ValueRef.temporary("high")
    rules = []
    for source_op, descriptor in (
        (bitwise.scalar_andi, _AND),
        (bitwise.scalar_ori, _OR),
        (bitwise.scalar_xori, _XOR),
    ):
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=descriptor,
                guards=(Guard.value_type("result", _I64),),
                emit=(
                    *left[0],
                    *right[0],
                    register_op(descriptor, low, left[1], right[1]),
                    register_op(descriptor, high, left[2], right[2]),
                    word_pairs._join(low, high, ValueRef.result("result")),
                ),
            )
        )
    return tuple(rules)


def _i64_carry_rules() -> tuple[DescriptorRule, ...]:
    return tuple(
        word_pairs.carry_chains(
            add=_d("add.carry_out.i32"),
            add_carry=_d("add.carry.i32"),
            subtract=_d("sub.borrow_out.i32"),
            subtract_borrow=_d("sub.borrow.i32"),
            read_flag=_d("move.carry-to-scalar"),
        )
    )


def _i64_compare_rules() -> tuple[DescriptorRule, ...]:
    left = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    right = word_pairs.split(ValueRef.operand("rhs"), "rhs")
    low_lhs, high_lhs = left[1], left[2]
    low_rhs, high_rhs = right[1], right[2]
    rules = []
    guards = (
        Guard.value_type("lhs", _I64),
        Guard.value_type("rhs", _I64),
        Guard.value_type("result", _I1),
    )

    def emit_for(predicate, emit):
        final = tuple(left[0]) + tuple(right[0]) + tuple(emit)
        return DescriptorRule(
            source_op=comparison.scalar_cmpi,
            descriptor=next(
                emit.descriptor
                for emit in reversed(final)
                if hasattr(emit, "descriptor")
            ),
            guards=(Guard.enum_attr_equals("predicate", predicate), *guards),
            emit=final,
        )

    rules.append(
        emit_for(
            "eq",
            (
                register_op(_EQ, ValueRef.temporary("low_eq"), low_lhs, low_rhs),
                register_op(_EQ, ValueRef.temporary("high_eq"), high_lhs, high_rhs),
                register_op(
                    _AND,
                    ValueRef.result("result"),
                    ValueRef.temporary("low_eq"),
                    ValueRef.temporary("high_eq"),
                ),
            ),
        )
    )
    # Rebuild eq/ne with shared temporaries so validation sees defined uses.
    rules.pop()
    low_eq = ValueRef.temporary("low_eq")
    high_eq = ValueRef.temporary("high_eq")
    rules.append(
        emit_for(
            "eq",
            (
                register_op(_EQ, low_eq, low_lhs, low_rhs),
                register_op(_EQ, high_eq, high_lhs, high_rhs),
                register_op(_AND, ValueRef.result("result"), low_eq, high_eq),
            ),
        )
    )
    rules.append(
        emit_for(
            "ne",
            (
                register_op(_NE, low_eq, low_lhs, low_rhs),
                register_op(_NE, high_eq, high_lhs, high_rhs),
                register_op(_OR, ValueRef.result("result"), low_eq, high_eq),
            ),
        )
    )
    for prefix, high_less_desc in (("s", _LT), ("u", _LTU)):
        high_less = ValueRef.temporary("high_less")
        low_less = ValueRef.temporary("low_less")
        high_equal_order = ValueRef.temporary("high_equal_order")
        less = ValueRef.temporary("less")
        eq_cond = ValueRef.temporary("eq_cond")
        low_eq2 = ValueRef.temporary("low_eq2")
        high_eq2 = ValueRef.temporary("high_eq2")
        one = ValueRef.temporary("one")
        le = ValueRef.temporary("le")
        order = (
            register_op(high_less_desc, high_less, high_lhs, high_rhs),
            register_op(_LTU, low_less, low_lhs, low_rhs),
            register_op(_EQ, high_equal_order, high_lhs, high_rhs),
            *_select_emits("order", low_less, high_less, high_equal_order, less),
        )
        eq_words = (
            register_op(_EQ, low_eq2, low_lhs, low_rhs),
            register_op(_EQ, high_eq2, high_lhs, high_rhs),
            register_op(_AND, eq_cond, low_eq2, high_eq2),
        )
        rules.append(
            emit_for(
                prefix + "lt",
                (
                    *order,
                    EmitRegisterCopy(source=less, result=ValueRef.result("result")),
                ),
            )
        )
        rules.append(
            emit_for(
                prefix + "le",
                (
                    *order,
                    *eq_words,
                    register_op(_OR, ValueRef.result("result"), less, eq_cond),
                ),
            )
        )
        rules.append(
            emit_for(
                prefix + "ge",
                (
                    *order,
                    _const(_SHORT, one, 1),
                    register_op(_XOR, ValueRef.result("result"), less, one),
                ),
            )
        )
        rules.append(
            emit_for(
                prefix + "gt",
                (
                    *order,
                    *eq_words,
                    _const(_SHORT, one, 1),
                    register_op(_OR, le, less, eq_cond),
                    register_op(_XOR, ValueRef.result("result"), le, one),
                ),
            )
        )
    return tuple(rules)


def _i64_multiply_rule() -> DescriptorRule:
    left = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    right = word_pairs.split(ValueRef.operand("rhs"), "rhs")
    low_lhs = left[1]
    low_rhs = right[1]
    emits = [*left[0], *right[0]]
    right_shift = ValueRef.temporary("right16")
    emits.append(_const(_SHORT, right_shift, -16))
    mask = ValueRef.temporary("half_mask")
    emits.append(_const(_MOVXM, mask, 0xFFFF))
    a0 = ValueRef.temporary("a0")
    a1 = ValueRef.temporary("a1")
    b0 = ValueRef.temporary("b0")
    b1 = ValueRef.temporary("b1")
    p0 = ValueRef.temporary("p0")
    p1 = ValueRef.temporary("p1")
    p2 = ValueRef.temporary("p2")
    p3 = ValueRef.temporary("p3")
    p1_lo = ValueRef.temporary("p1_lo")
    p1_hi = ValueRef.temporary("p1_hi")
    p2_lo = ValueRef.temporary("p2_lo")
    p2_hi = ValueRef.temporary("p2_hi")
    p0_hi = ValueRef.temporary("p0_hi")
    middle0 = ValueRef.temporary("middle0")
    middle = ValueRef.temporary("middle")
    middle_high = ValueRef.temporary("middle_high")
    high0 = ValueRef.temporary("high0")
    high1 = ValueRef.temporary("high1")
    high = ValueRef.temporary("high")
    low = ValueRef.temporary("low")
    emits.extend(
        (
            register_op(_EXTENDU16, a0, low_lhs),
            register_op(_LSHL, a1, low_lhs, right_shift),
            register_op(_EXTENDU16, b0, low_rhs),
            register_op(_LSHL, b1, low_rhs, right_shift),
            register_op(_MUL, p0, a0, b0),
            register_op(_MUL, p1, a0, b1),
            register_op(_MUL, p2, a1, b0),
            register_op(_MUL, p3, a1, b1),
            register_op(_AND, p1_lo, p1, mask),
            register_op(_LSHL, p1_hi, p1, right_shift),
            register_op(_AND, p2_lo, p2, mask),
            register_op(_LSHL, p2_hi, p2, right_shift),
            register_op(_LSHL, p0_hi, p0, right_shift),
            register_op(_ADD, middle0, p0_hi, p1_lo),
            register_op(_ADD, middle, middle0, p2_lo),
            register_op(_ADD, high0, p3, p1_hi),
            register_op(_ADD, high1, high0, p2_hi),
            register_op(_LSHL, middle_high, middle, right_shift),
            register_op(_ADD, high, high1, middle_high),
            register_op(_MUL, low, low_lhs, low_rhs),
            word_pairs._join(low, high, ValueRef.result("result")),
        )
    )
    return DescriptorRule(
        source_op=arithmetic.scalar_muli,
        descriptor=_MUL,
        guards=(
            Guard.value_type("lhs", _I64),
            Guard.value_type("rhs", _I64),
            Guard.value_type("result", _I64),
        ),
        emit=tuple(emits),
    )


def scalar_completeness_rules() -> tuple[DescriptorRule, ...]:
    return (
        *division_rules(),
        *_i64_mask_select_rules(),
        *_i64_bitwise_rules(),
        *_i64_carry_rules(),
        *_i64_compare_rules(),
        _i64_multiply_rule(),
    )
