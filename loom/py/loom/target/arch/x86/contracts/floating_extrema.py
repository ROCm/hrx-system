# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""x86 IEEE floating-point extrema composition."""

from __future__ import annotations

from collections.abc import Iterator

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.rule_builders import (
    DescriptorLookup,
    VectorCarrier,
    emit_descriptor_op,
    value_type_guards,
    vector_carriers,
)
from loom.target.arch.x86.vector_families import (
    AVX2_FLOAT_COMPARE_MNEMONICS,
    AVX2_FLOAT_VECTOR_BIT_WIDTHS,
    AVX2_SCALAR_FLOAT_EXTREMA_MNEMONICS,
    AVX512_FLOAT_COMPARE_MNEMONICS,
    AVX512_FP16_FLOAT_COMPARE_MNEMONIC,
    AVX512_FP16_FLOAT_EXTREMA_MNEMONICS,
    AVX512_FP16_SCALAR_FLOAT_COMPARE_MNEMONIC,
    AVX512_FP16_SCALAR_FLOAT_EXTREMA_MNEMONICS,
    AVX512_FP16_VECTOR_BIT_WIDTHS,
    AVX512_SELECT_MNEMONICS,
    AVX512_VECTOR_BIT_WIDTHS,
    FLOAT_ELEMENTS,
    FLOAT_EXTREMA_MNEMONICS,
    FLOAT_EXTREMA_OPERATIONS,
    FP16_ELEMENT,
    X86_FLOAT_COMPARE_IMMEDIATES,
    VectorElement,
)
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor

_SCALAR_SOURCE_OPS = {
    "minimumf": scalar_arithmetic.scalar_minimumf,
    "maximumf": scalar_arithmetic.scalar_maximumf,
    "minnumf": scalar_arithmetic.scalar_minnumf,
    "maxnumf": scalar_arithmetic.scalar_maxnumf,
}
_VECTOR_SOURCE_OPS = {
    "minimumf": vector.vector_minimumf,
    "maximumf": vector.vector_maximumf,
    "minnumf": vector.vector_minnumf,
    "maxnumf": vector.vector_maxnumf,
}


def _extrema_chain(
    native: Descriptor,
    compare: Descriptor,
    tie: Descriptor,
    select: Descriptor,
    bit_or: Descriptor,
    ones: Descriptor | None,
    *,
    number: bool,
) -> tuple[EmitDescriptorOp, ...]:
    """Composes x86's right-biased min/max into a commutative IEEE operation."""
    lhs, rhs = ValueRef.operand("lhs"), ValueRef.operand("rhs")
    result = ValueRef.result("result")
    emits: list[EmitDescriptorOp] = []

    def emit(
        descriptor: Descriptor,
        dst: ValueRef,
        *,
        predicate: str | None = None,
        **operands: ValueRef,
    ) -> ValueRef:
        emits.append(
            emit_descriptor_op(
                descriptor=descriptor,
                operands=operands,
                results={"dst": dst},
                result_types=None if dst == result else {"dst": DescriptorResultType()},
                immediates=(
                    {"predicate": X86_FLOAT_COMPARE_IMMEDIATES[predicate]}
                    if predicate
                    else None
                ),
            )
        )
        return dst

    temp = ValueRef.temporary

    def quiet_nan(dst: ValueRef, value: ValueRef, nan: ValueRef) -> ValueRef:
        # A true VEX lane is already an all-ones quiet NaN. EVEX uses
        # one bit per lane in a K register, so blend with all ones.
        if ones is None:
            return emit(bit_or, dst, lhs=value, rhs=nan)
        quiet = emit(ones, temp("quiet"))
        return emit(select, dst, false_value=value, true_value=quiet, mask=nan)

    forward = emit(native, temp("forward"), lhs=lhs, rhs=rhs)
    reverse = emit(native, temp("reverse"), lhs=rhs, rhs=lhs)
    # On ordered inputs the two directions agree bit for bit except
    # for opposite zeros. OR picks -0 for min and AND picks +0 for max.
    ordered = emit(tie, temp("ordered"), lhs=forward, rhs=reverse)
    if number:
        # A NaN on the left selects rhs. A NaN on the right instead
        # selects lhs, quieted in case both operands are NaNs.
        lhs_nan = emit(compare, temp("lhs_nan"), lhs=lhs, rhs=lhs, predicate="uno")
        rhs_nan = emit(compare, temp("rhs_nan"), lhs=rhs, rhs=rhs, predicate="uno")
        fallback = quiet_nan(temp("fallback"), lhs, lhs_nan)
        candidate = emit(
            select, temp("candidate"), false_value=ordered, true_value=rhs, mask=lhs_nan
        )
        emit(select, result, false_value=candidate, true_value=fallback, mask=rhs_nan)
    else:
        unordered = emit(compare, temp("unordered"), lhs=lhs, rhs=rhs, predicate="uno")
        quiet_nan(result, ordered, unordered)
    return tuple(emits)


def _extrema_rules(
    lookup: DescriptorLookup,
    element: VectorElement,
    carrier: VectorCarrier | None,
) -> Iterator[DescriptorRule]:
    """Generates both policies for one scalar or packed register carrier."""
    suffix = carrier.descriptor_suffix if carrier else "xmm"
    source_type = carrier.value_type if carrier else Scalar(element.name)
    source_ops = _VECTOR_SOURCE_OPS if carrier else _SCALAR_SOURCE_OPS
    types = value_type_guards(("lhs", "rhs", "result"), source_type)
    half = element == FP16_ELEMENT
    if half:
        family = "x86.avx512_fp16"
        compare_mnemonic = (
            AVX512_FP16_FLOAT_COMPARE_MNEMONIC
            if carrier
            else AVX512_FP16_SCALAR_FLOAT_COMPARE_MNEMONIC
        )
        mnemonics = (
            AVX512_FP16_FLOAT_EXTREMA_MNEMONICS
            if carrier
            else AVX512_FP16_SCALAR_FLOAT_EXTREMA_MNEMONICS
        )
    else:
        family = "x86.avx512" if suffix == "zmm" else "x86.avx2"
        compare_mnemonic = (
            AVX512_FLOAT_COMPARE_MNEMONICS
            if suffix == "zmm"
            else AVX2_FLOAT_COMPARE_MNEMONICS
        )[element.name]
        operations = (
            FLOAT_EXTREMA_MNEMONICS if carrier else AVX2_SCALAR_FLOAT_EXTREMA_MNEMONICS
        )
        mnemonics = {op: names[element.name] for op, names in operations.items()}
    compare = lookup(f"{family}.{compare_mnemonic}.{suffix}")
    if suffix == "zmm":
        bit_or = lookup("x86.avx512.vpord.zmm")
        bit_and = lookup("x86.avx512.vpandd.zmm")
    else:
        bit_or = lookup(f"x86.avx2.vpor.{suffix}")
        bit_and = lookup(f"x86.avx2.vpand.{suffix}")
    if half or suffix == "zmm":
        select = lookup(f"x86.avx512.{AVX512_SELECT_MNEMONICS[element.name]}.{suffix}")
        ones = lookup(f"x86.avx512.vpternlogd.ones.{suffix}")
    else:
        select = lookup(f"x86.avx2.vpblendvb.{suffix}")
        ones = None

    priority = 1 if half else 0
    for operation in FLOAT_EXTREMA_OPERATIONS:
        native = lookup(f"{family}.{mnemonics[operation]}.{suffix}")
        yield DescriptorRule(
            source_op=source_ops[operation],
            descriptor=native,
            guards=(
                Guard.instance_flags_has_all("fastmath", "nnan"),
                Guard.instance_flags_has_all("fastmath", "nsz"),
                *types,
            ),
            emit=(
                emit_descriptor_op(
                    descriptor=native,
                    operands={
                        "lhs": ValueRef.operand("lhs"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.result("result")},
                ),
            ),
            priority=priority + 1,
        )
        emits = _extrema_chain(
            native,
            compare,
            bit_or if operation in ("minimumf", "minnumf") else bit_and,
            select,
            bit_or,
            ones,
            number=operation in ("minnumf", "maxnumf"),
        )
        dependencies = dict.fromkeys(step.descriptor for step in emits)
        yield DescriptorRule(
            source_op=source_ops[operation],
            descriptor=native,
            guards=(
                *types,
                *(
                    Guard.descriptor_available(descriptor)
                    for descriptor in dependencies
                    if descriptor != native
                ),
            ),
            emit=emits,
            priority=priority,
        )


def avx2_float_extrema_rules(
    descriptor_lookup: DescriptorLookup,
) -> tuple[DescriptorRule, ...]:
    """Generates scalar and packed F32/F64 IEEE extrema families."""
    return tuple(
        rule
        for element in FLOAT_ELEMENTS
        for carrier in (
            None,
            *vector_carriers(element, (32, *AVX2_FLOAT_VECTOR_BIT_WIDTHS)),
        )
        for rule in _extrema_rules(descriptor_lookup, element, carrier)
    )


def avx512_float_extrema_rules(
    descriptor_lookup: DescriptorLookup,
) -> tuple[DescriptorRule, ...]:
    """Generates packed F32/F64 ZMM IEEE extrema families."""
    return tuple(
        rule
        for element in FLOAT_ELEMENTS
        for carrier in vector_carriers(element, AVX512_VECTOR_BIT_WIDTHS)
        for rule in _extrema_rules(descriptor_lookup, element, carrier)
    )


def avx512_fp16_float_extrema_rules(
    descriptor_lookup: DescriptorLookup,
) -> tuple[DescriptorRule, ...]:
    """Generates scalar and packed AVX512-FP16 extrema families."""
    return tuple(
        rule
        for carrier in (
            None,
            *vector_carriers(FP16_ELEMENT, (16, *AVX512_FP16_VECTOR_BIT_WIDTHS)),
        )
        for rule in _extrema_rules(descriptor_lookup, FP16_ELEMENT, carrier)
    )
