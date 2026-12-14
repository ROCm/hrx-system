# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Doubleword scalar and vector contracts for AMD XDNA AIE2P."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie import word_pairs
from loom.target.arch.amd.xdna.aie.lanes import view_extracts
from loom.target.arch.amd.xdna.aie2p.contracts.integer_division import (
    append_runtime_unsigned_division_steps,
)
from loom.target.arch.amd.xdna.aie2p.contracts.predicate_words import complete_low_word
from loom.target.arch.amd.xdna.aie2p.contracts.scalar_program import ScalarProgram
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_I64 = Scalar("i64")
_F64 = Scalar("f64")
_INDEX = Scalar("index")
_I64_VECTOR = Vector("i64", minimum_static_elements=1, maximum_static_elements=8)
_F64_VECTOR = Vector("f64", minimum_static_elements=1, maximum_static_elements=8)


class _PairVectorConstantCarrier(Enum):
    NATIVE = "native"
    WIDE = "wide"
    ACCUMULATOR = "accumulator"


AIE2P_PAIR_VECTOR_TYPES = (_I64_VECTOR, _F64_VECTOR)


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, key)


def _typed_guards(
    fields: Sequence[str], type_pattern: TypePattern
) -> tuple[Guard, ...]:
    return tuple(Guard.value_type(field, type_pattern) for field in fields)


def _pair_vector_binary_rule(source_op: Op, descriptor_key: str) -> DescriptorRule:
    descriptor = _descriptor(descriptor_key)
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=_typed_guards(("lhs", "rhs", "result"), _I64_VECTOR),
        emit=(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands={
                    "s1": ValueRef.operand("lhs"),
                    "s2": ValueRef.operand("rhs"),
                },
                results={"d": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


def _pair_vector_xor_rule() -> DescriptorRule:
    bitwise_or = _descriptor("amd.xdna.aie2p.or.bits512")
    bitwise_and = _descriptor("amd.xdna.aie2p.and.bits512")
    subtract = _descriptor("amd.xdna.aie2p.sub.i32x16")
    return DescriptorRule(
        source_op=vector.vector_xori,
        descriptor=subtract,
        guards=_typed_guards(("lhs", "rhs", "result"), _I64_VECTOR),
        emit=(
            EmitDescriptorOp(
                descriptor=bitwise_or,
                operands={
                    "s1": ValueRef.operand("lhs"),
                    "s2": ValueRef.operand("rhs"),
                },
                results={"d": ValueRef.temporary("union")},
                result_types={"d": ValueRef.operand("lhs")},
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                descriptor=bitwise_and,
                operands={
                    "s1": ValueRef.operand("lhs"),
                    "s2": ValueRef.operand("rhs"),
                },
                results={"d": ValueRef.temporary("intersection")},
                result_types={"d": ValueRef.operand("lhs")},
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                descriptor=subtract,
                operands={
                    "s1": ValueRef.temporary("union"),
                    "s2": ValueRef.temporary("intersection"),
                },
                results={"d": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


def _pair_vector_constant_rule(
    result_type: TypePattern,
    source_op: Op,
    exact_guard: Guard,
    carrier: _PairVectorConstantCarrier,
) -> DescriptorRule:
    descriptor = _descriptor("amd.xdna.aie2p.splat.i64x8")
    packet = (
        ValueRef.result("result")
        if carrier is _PairVectorConstantCarrier.NATIVE
        else ValueRef.temporary("packet")
    )
    scalar = ValueRef.temporary("scalar")
    emits = list(
        word_pairs.literal(
            _descriptor("amd.xdna.aie2p.constant.i32"), result_type.element, scalar
        )
    )
    emits.append(
        EmitDescriptorOp(
            descriptor=descriptor,
            operands={"src": scalar},
            results={"dst": packet},
            result_types={"dst": DescriptorResultType()},
            form=DescriptorEmitForm.OP,
        )
    )
    if carrier is _PairVectorConstantCarrier.WIDE:
        emits.append(
            EmitRegisterConcat(
                sources=(packet, packet),
                result=ValueRef.result("result"),
            )
        )
    elif carrier is _PairVectorConstantCarrier.ACCUMULATOR:
        accumulator_unit = ValueRef.temporary("accumulator_unit")
        emits.extend(
            (
                EmitDescriptorOp(
                    descriptor=_descriptor(
                        "amd.xdna.aie2p.move.vector512.to.accumulator512"
                    ),
                    operands={"src": packet},
                    results={"dst": accumulator_unit},
                    result_types={"dst": DescriptorResultType()},
                    form=DescriptorEmitForm.OP,
                ),
                EmitRegisterConcat(
                    sources=(accumulator_unit,) * 4,
                    result=ValueRef.result("result"),
                ),
            )
        )
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=(
            Guard.value_type("result", result_type),
            exact_guard,
        ),
        emit=tuple(emits),
    )


def _pair_vector_constant_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    for native_type, source_op, exact_guard in (
        (_I64_VECTOR, vector.vector_splati, Guard.value_exact_i64),
        (_F64_VECTOR, vector.vector_splatf, Guard.value_exact_float),
    ):
        for result_type, carrier in (
            (native_type, _PairVectorConstantCarrier.NATIVE),
            (
                Vector(
                    native_type.element,
                    minimum_static_elements=9,
                    maximum_static_elements=16,
                ),
                _PairVectorConstantCarrier.WIDE,
            ),
        ):
            rules.append(
                _pair_vector_constant_rule(
                    result_type,
                    source_op,
                    exact_guard("result"),
                    carrier,
                )
            )
    rules.append(
        _pair_vector_constant_rule(
            Vector("i64", lanes=32),
            vector.vector_splati,
            Guard.value_exact_i64("result"),
            _PairVectorConstantCarrier.ACCUMULATOR,
        )
    )
    return tuple(rules)


def _pair_unsigned_division_by_word_rule(
    source_op: Op, *, divisor_maximum: int
) -> DescriptorRule:
    """Continues the native divider state across both dividend words."""
    has_quotient = source_op != scalar_arithmetic.scalar_remui
    has_remainder = source_op != scalar_arithmetic.scalar_divui
    paired = source_op == scalar_arithmetic.scalar_divremui
    result_names = ("quotient", "remainder") if paired else ("result",)
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    divisor = ValueRef.temporary("divisor")
    zero = ValueRef.temporary("zero")
    move_to_state = _descriptor("amd.xdna.aie2p.move.to.division-state")
    move_from_state = _descriptor("amd.xdna.aie2p.move.from.division-state")
    divide_step = _descriptor("amd.xdna.aie2p.divide.step.unsigned.i32")
    zero_descriptor = _descriptor("amd.xdna.aie2p.constant.i32.short")
    emits: list[EmitRegisterSlice | EmitDescriptorOp | EmitRegisterConcat] = [
        *lhs_emits,
        EmitRegisterSlice(source=ValueRef.operand("rhs"), result=divisor, unit_count=1),
        EmitDescriptorOp(
            descriptor=zero_descriptor,
            results={"dst": zero},
            result_types={"dst": DescriptorResultType()},
            immediates={"i": 0},
            form=DescriptorEmitForm.CONST,
        ),
    ]

    remainder = zero
    for word_name, word in (("high", lhs_high), ("low", lhs_low)):
        state = ValueRef.temporary(f"{word_name}_division_state_0")
        emits.append(
            EmitDescriptorOp(
                descriptor=move_to_state,
                operands={"src": word},
                results={"dst": state},
                result_types={"dst": DescriptorResultType()},
                form=DescriptorEmitForm.OP,
            )
        )
        state, remainder, quotient_correction = append_runtime_unsigned_division_steps(
            emits,
            initial_state=state,
            initial_remainder=remainder,
            divisor=divisor,
            temporary_prefix=f"{word_name}_division_",
            full_remainder=word_name == "low" and divisor_maximum > 2**31,
            return_quotient=has_quotient,
        )
        if has_quotient:
            quotient_name = f"quotient_{word_name}"
            raw_quotient = ValueRef.temporary(
                f"raw_{quotient_name}" if quotient_correction else quotient_name
            )
            emits.append(
                EmitDescriptorOp(
                    descriptor=move_from_state,
                    operands={"src": state},
                    results={"dst": raw_quotient},
                    result_types={"dst": DescriptorResultType()},
                    form=DescriptorEmitForm.OP,
                )
            )
            if quotient_correction:
                program = ScalarProgram()
                program.binary(
                    quotient_name, "or.i32", raw_quotient, quotient_correction
                )
                emits.extend(program.emits)
    if has_quotient:
        emits.append(
            EmitRegisterConcat(
                sources=(
                    ValueRef.temporary("quotient_low"),
                    ValueRef.temporary("quotient_high"),
                ),
                result=ValueRef.result("quotient" if paired else "result"),
            )
        )
    if has_remainder:
        emits.append(
            EmitRegisterConcat(
                sources=(remainder, zero),
                result=ValueRef.result("remainder" if paired else "result"),
            )
        )
    return DescriptorRule(
        source_op=source_op,
        descriptor=divide_step,
        priority=2 if divisor_maximum <= 2**31 else 1,
        guards=(
            *_typed_guards(("lhs", "rhs", *result_names), _I64),
            Guard.value_i64_range("rhs", 1, divisor_maximum),
        ),
        emit=tuple(emits),
    )


def _pair_insert_rule(
    scalar_type: TypePattern,
    vector_type: TypePattern,
    *,
    dynamic: bool,
    zero: bool = False,
) -> DescriptorRule:
    descriptor = _descriptor(
        "amd.xdna.aie2p.insert.i64.zero"
        if zero
        else "amd.xdna.aie2p.insert.i64.register"
    )
    index_emits: tuple[EmitDescriptorOp, ...] = ()
    if dynamic:
        index_guards = (
            Guard.value_type("indices", _INDEX),
            Guard.operand_segment_count("indices", 1),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices",
                element=0,
                minimum=-(2**63),
                maximum=-(2**63),
            ),
        )
        index = ValueRef.operand("indices")
    elif zero:
        index_guards = (
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices", element=0, minimum=0, maximum=0
            ),
        )
        index = None
    else:
        index_guards = (
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices", element=0, minimum=1, maximum=7
            ),
        )
        index = ValueRef.temporary("index")
        constant = _descriptor("amd.xdna.aie2p.constant.i32.short")
        index_emits = (
            EmitDescriptorOp(
                descriptor=constant,
                results={"dst": index},
                result_types={"dst": DescriptorResultType()},
                immediates={
                    "i": AttrProject.i64_array_element("static_indices", element=0)
                },
                form=DescriptorEmitForm.CONST,
            ),
        )
    operands = {
        "s1": ValueRef.operand("dest"),
        "src": ValueRef.operand("value"),
    }
    if index is not None:
        operands["idx"] = index
    return DescriptorRule(
        source_op=vector.vector_insert,
        descriptor=descriptor,
        guards=(
            Guard.value_type("value", scalar_type),
            Guard.value_type("dest", vector_type),
            Guard.value_type("result", vector_type),
            *index_guards,
        ),
        emit=(
            *index_emits,
            EmitDescriptorOp(
                descriptor=descriptor,
                operands=operands,
                results={"dst": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
                copy_operands=(() if zero else ("idx",)),
            ),
        ),
    )


def _pair_splat_rule(
    scalar_type: TypePattern,
    vector_type: TypePattern,
) -> DescriptorRule:
    descriptor = _descriptor("amd.xdna.aie2p.splat.i64x8")
    return DescriptorRule(
        source_op=vector.vector_splat,
        descriptor=descriptor,
        guards=(
            Guard.value_type("scalar", scalar_type),
            Guard.value_type("result", vector_type),
        ),
        emit=(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands={"src": ValueRef.operand("scalar")},
                results={"dst": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


AIE2P_I64_RULES = (
    *word_pairs.rules(
        move=_descriptor("amd.xdna.aie2p.constant.i32"),
        bit_and=_descriptor("amd.xdna.aie2p.and.i32"),
        bit_or=_descriptor("amd.xdna.aie2p.or.i32"),
        bit_xor=_descriptor("amd.xdna.aie2p.xor.i32"),
        compare=lambda mode: _descriptor(f"amd.xdna.aie2p.cmp.{mode}.i32"),
        select=_descriptor("amd.xdna.aie2p.select.nonzero.i32"),
    ),
    *_pair_vector_constant_rules(),
    _pair_vector_binary_rule(vector.vector_andi, "amd.xdna.aie2p.and.bits512"),
    _pair_vector_binary_rule(vector.vector_ori, "amd.xdna.aie2p.or.bits512"),
    _pair_vector_xor_rule(),
    *word_pairs.carry_chains(
        add=_descriptor("amd.xdna.aie2p.add.carry_out.i32"),
        add_carry=_descriptor("amd.xdna.aie2p.add.carry.i32"),
        subtract=_descriptor("amd.xdna.aie2p.sub.borrow_out.i32"),
        subtract_borrow=_descriptor("amd.xdna.aie2p.sub.borrow.i32"),
        read_flag=_descriptor("amd.xdna.aie2p.move.carry-to-scalar"),
    ),
    *(
        _pair_unsigned_division_by_word_rule(source_op, divisor_maximum=divisor_maximum)
        for source_op in (
            scalar_arithmetic.scalar_divui,
            scalar_arithmetic.scalar_remui,
            scalar_arithmetic.scalar_divremui,
        )
        for divisor_maximum in (2**31, 2**32 - 1)
    ),
    word_pairs.multiply(
        move=_descriptor("amd.xdna.aie2p.constant.i32.short"),
        halfword=_descriptor("amd.xdna.aie2p.extend.unsigned.i16"),
        shift=_descriptor("amd.xdna.aie2p.lshl.i32"),
        product=_descriptor("amd.xdna.aie2p.mul.i32"),
        accumulate=_descriptor("amd.xdna.aie2p.madd.i32"),
        add=_descriptor("amd.xdna.aie2p.add.no-carry.i32"),
    ),
    *word_pairs.shifts(
        move=_descriptor("amd.xdna.aie2p.constant.i32.short"),
        logical=_descriptor("amd.xdna.aie2p.lshl.i32"),
        signed=_descriptor("amd.xdna.aie2p.ashl.i32"),
        subtract=_descriptor("amd.xdna.aie2p.sub.i32"),
        add_immediate=_descriptor("amd.xdna.aie2p.add.no-carry.i32.immediate"),
        bit_and=_descriptor("amd.xdna.aie2p.and.i32"),
        bit_or=_descriptor("amd.xdna.aie2p.or.i32"),
        less_than=_descriptor("amd.xdna.aie2p.cmp.ult.i32"),
        select=_descriptor("amd.xdna.aie2p.select.nonzero.i32"),
    ),
    # AIE2P exposes logical predicates as register pairs. Intermediate
    # word masks never leave a packet and fit in one scalar register.
    *word_pairs.vector_rules(
        1,
        8,
        words=word_pairs.WordMask(
            eqz=_descriptor("amd.xdna.aie2p.cmp.eqz.i32x16.native"),
            lt=_descriptor("amd.xdna.aie2p.cmp.lt.unsigned.i32x16.native"),
            select=_descriptor("amd.xdna.aie2p.select.i32x16"),
        ),
        lanes=word_pairs.WordMask(
            eqz=_descriptor("amd.xdna.aie2p.cmp.eqz.i32x16.el.low32"),
            lt=_descriptor("amd.xdna.aie2p.cmp.lt.unsigned.i32x16.el.low32"),
            select=_descriptor("amd.xdna.aie2p.select.i32x16.mask64"),
        ),
        move=_descriptor("amd.xdna.aie2p.constant.i32.short"),
        move_sign=_descriptor("amd.xdna.aie2p.constant.i32"),
        splat_word=_descriptor("amd.xdna.aie2p.splat.i32x16"),
        splat_pair=_descriptor("amd.xdna.aie2p.splat.i64x8"),
        difference=_descriptor("amd.xdna.aie2p.sub.i32x16"),
        select_half=_descriptor("amd.xdna.aie2p.select.i16x32.native"),
        eqz_half=_descriptor("amd.xdna.aie2p.cmp.eqz.i16x32.native"),
        ge_lane=_descriptor("amd.xdna.aie2p.cmp.ge.unsigned.i32x16.el.low32"),
        complete=complete_low_word,
    ),
    *(
        rule
        for vector_type, scalar_type in (
            (_I64_VECTOR, _I64),
            (_F64_VECTOR, _F64),
        )
        for rule in (
            *view_extracts(
                vector_type,
                scalar_type,
                8,
                _descriptor("amd.xdna.aie2p.extract.i64.immediate"),
                _descriptor("amd.xdna.aie2p.extract.i64.register"),
            ),
            _pair_insert_rule(scalar_type, vector_type, dynamic=False, zero=True),
            _pair_insert_rule(scalar_type, vector_type, dynamic=False),
            _pair_insert_rule(scalar_type, vector_type, dynamic=True),
        )
    ),
    *(
        _pair_splat_rule(scalar_type, vector_type)
        for scalar_type, vector_type in (
            (_I64, _I64_VECTOR),
            (_F64, _F64_VECTOR),
        )
    ),
)
