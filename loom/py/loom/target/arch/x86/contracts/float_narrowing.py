# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact scalar and packed float-narrowing rules for x86 SIMD profiles."""

from collections.abc import Callable
from dataclasses import replace

from loom.dialect.scalar import conversion as scalar_conversion
from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.rule_builders import (
    SimdProgram,
    VectorCarrier,
    emit_descriptor_op,
    vector_carriers,
)
from loom.target.arch.x86.contracts.vector_integer_conversion import (
    integer_narrowing_emits,
    integer_narrowing_family,
)
from loom.target.arch.x86.vector_families import (
    AVX2_CARRIER_VECTOR_BIT_WIDTHS,
    AVX512_CARRIER_VECTOR_BIT_WIDTHS,
    FLOAT_ELEMENTS,
    FP16_ELEMENT,
)
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
)
from loom.target.emit.float_narrowing import (
    BF16_FORMAT,
    BF16_SOURCE_FORMAT,
    F8E4M3_FORMAT,
    F8E5M2_FORMAT,
    F16_FORMAT,
    F16_SOURCE_FORMAT,
    F32_FORMAT,
    F64_FORMAT,
    BinaryFloatFormat,
    FloatNarrowing,
    IntegerNarrowingDescriptors,
    IntegerNarrowingImmediateForms,
    NarrowFloatFormat,
    build_integer_bits_to_narrow_float_emits,
)
from loom.target.low_descriptors import Descriptor

_DescriptorLookup = Callable[[str], Descriptor]

_F8E4M3 = Scalar("f8E4M3")
_F8E5M2 = Scalar("f8E5M2")
_F16 = Scalar("f16")
_BF16 = Scalar("bf16")
_F32 = Scalar("f32")
_F64 = Scalar("f64")

_VARIABLE_SHIFT_DESCRIPTOR_KEYS = frozenset(
    f"x86.scalar.{operation}.cl.gpr{bit_width}"
    for operation in ("shl", "shr")
    for bit_width in (32, 64)
)


def _packed_fraction_rule(
    descriptor_lookup: _DescriptorLookup,
    carrier: VectorCarrier,
    source: BinaryFloatFormat,
    destination: NarrowFloatFormat,
    element: str,
    report_key: str,
    *,
    evex: bool,
    preserve_nan: bool,
) -> DescriptorRule:
    program = SimdProgram(descriptor_lookup, carrier.register_bit_width)
    suffix = program.suffix
    lanes = program.width // source.bit_width
    unit = {16: "w", 32: "d"}[source.bit_width]
    shift = source.mantissa_bits - destination.mantissa_bits
    bitwise_and = "vpandd" if suffix == "zmm" else "vpand"
    bitwise_or = "vpord" if suffix == "zmm" else "vpor"

    def splat(name: str, value: int) -> ValueRef:
        return program.literal(
            name, value.to_bytes(source.bit_width // 8, "little") * lanes
        )

    one = splat("one", 1)
    halfway = splat("rounding_bias", (1 << (shift - 1)) - 1)
    if preserve_nan:
        signless = splat("nonsign_mask", source.sign_mask - 1)
        infinity = splat("infinity_bits", source.infinity_bits)
        fraction = splat("quiet_nan_bits", destination.nan_fraction_mask)

    # The exponent range and bias are unchanged. Round the signed encoding
    # at the retained low bit, for both normal and subnormal inputs.
    bits = ValueRef.operand("input")
    upper = program.shift("upper", f"vpsrl{unit}", bits, shift)
    odd = program.binary("retained_lsb", bitwise_and, upper, one)
    bias = program.binary("bias", f"vpadd{unit}", odd, halfway)
    rounded = program.binary("rounded", f"vpadd{unit}", bits, bias)
    selected = program.shift("finite", f"vpsrl{unit}", rounded, shift)
    if preserve_nan:
        # Removing the sign makes a signed comparison valid. Form NaNs from
        # the original high bits so rounding cannot carry into the sign.
        magnitude = program.binary("magnitude", bitwise_and, bits, signless)
        compare = (
            descriptor_lookup(f"x86.avx512.vpcmp{unit}.{suffix}")
            if evex
            else program.instruction(f"vpcmpgt{unit}")
        )
        is_nan = program.emit(
            "is_nan",
            compare,
            {"lhs": magnitude, "rhs": infinity},
            {"predicate": 6} if evex else None,
        )
        nan = program.binary("nan", bitwise_or, upper, fraction)
        blend = (
            descriptor_lookup(f"x86.avx512.vpblendm{unit}.{suffix}")
            if evex
            else program.instruction("vpblendvb")
        )
        selected = program.emit(
            "selected",
            blend,
            {"mask": is_nan, "true_value": nan, "false_value": selected},
        )

    packing, _ = integer_narrowing_emits(
        integer_narrowing_family(source.bit_width, destination.bit_width),
        lanes,
        descriptor_lookup,
        evex=evex,
        source=selected,
        result=ValueRef.result("result"),
        result_type=None,
        temporary_prefix="pack",
    )
    return DescriptorRule(
        source_op=vector.vector_fptrunc,
        descriptor=packing[-1].descriptor,
        guards=(
            Guard.value_type("input", carrier.value_type),
            Guard.low_value_register_class("input", carrier.register_class),
            Guard.value_type(
                "result", replace(carrier.value_type, element=None, elements=(element,))
            ),
            Guard.value_static_element_count_eq("input", "result"),
            *((Guard.value_not_nan("input"),) if not preserve_nan else ()),
        ),
        emit=(*program.emits, *packing),
        priority=int(evex),
        report_key=report_key,
    )


def packed_fraction_narrowing_rules(
    descriptor_lookup: _DescriptorLookup, *, evex: bool
) -> tuple[DescriptorRule, ...]:
    """Keeps equal-exponent conversions in packed integer lanes."""

    widths = (
        AVX512_CARRIER_VECTOR_BIT_WIDTHS if evex else AVX2_CARRIER_VECTOR_BIT_WIDTHS
    )
    return tuple(
        _packed_fraction_rule(
            descriptor_lookup,
            carrier,
            source,
            destination,
            result,
            f"exact_packed_binary{source.bit_width}_to_{name}",
            evex=evex,
            preserve_nan=preserve_nan,
        )
        for element, source, destination, result, name in (
            (FLOAT_ELEMENTS[0], F32_FORMAT, BF16_FORMAT, "bf16", "bfloat16"),
            (FP16_ELEMENT, F16_SOURCE_FORMAT, F8E5M2_FORMAT, "f8E5M2", "float8_e5m2"),
        )
        for carrier in vector_carriers(element, widths)
        for preserve_nan in (False, True)
    )


def _integer_narrowing_descriptors(
    descriptor_lookup: _DescriptorLookup,
    integer_bit_width: int,
) -> IntegerNarrowingDescriptors:
    register_suffix = f"gpr{integer_bit_width}"

    def descriptor(operation: str) -> Descriptor:
        return descriptor_lookup(f"x86.scalar.{operation}.{register_suffix}")

    return IntegerNarrowingDescriptors(
        integer_bit_width=integer_bit_width,
        integer_constant=descriptor("movimm"),
        integer_add=descriptor("add"),
        integer_subtract=descriptor("sub"),
        integer_shift_left=descriptor("shl.cl"),
        integer_shift_right_logical=descriptor("shr.cl"),
        integer_bitwise_and=descriptor("and"),
        integer_bitwise_or=descriptor("or"),
        integer_less_than_nonnegative=descriptor("cmp.slt"),
        integer_greater_than_equal_nonnegative=descriptor("cmp.sge"),
        integer_greater_than_nonnegative=descriptor("cmp.sgt"),
        integer_select=descriptor("select"),
        immediate_forms=IntegerNarrowingImmediateForms(
            add=descriptor("add.imm"),
            subtract=descriptor("sub.imm"),
            shift_left=descriptor("shl.imm"),
            shift_right_logical=descriptor("shr.imm"),
            bitwise_and=descriptor("and.imm"),
            bitwise_or=descriptor("or.imm"),
            less_than_nonnegative=(
                descriptor("cmp.slt.imm") if integer_bit_width == 32 else None
            ),
            greater_than_equal_nonnegative=descriptor("cmp.sge.imm"),
            greater_than_nonnegative=descriptor("cmp.sgt.imm"),
        ),
    )


def _float_bits_emit(
    descriptor_lookup: _DescriptorLookup, source_bit_width: int
) -> EmitDescriptorOp:
    mnemonic = {32: "vmovd", 64: "vmovq"}[source_bit_width]
    return EmitDescriptorOp(
        descriptor=descriptor_lookup(f"x86.avx2.{mnemonic}.gpr{source_bit_width}.xmm"),
        operands={"input": ValueRef.operand("input")},
        results={"dst": ValueRef.temporary("input_bits")},
        result_types={"dst": DescriptorResultType()},
    )


def _rule(
    source_type: TypePattern,
    result_type: TypePattern,
    emits: tuple[EmitDescriptorOp, ...],
    report_key: str,
    *,
    fact_guards: tuple[Guard, ...] = (),
) -> DescriptorRule:
    # Variable x86 shifts consume their count through ECX. Bind that physical
    # register only at the shift use so the computed count remains an ordinary
    # GPR value for its other uses.
    emits = tuple(
        replace(emit, copy_operands=("rhs",))
        if emit.descriptor.key in _VARIABLE_SHIFT_DESCRIPTOR_KEYS
        else emit
        for emit in emits
    )
    return DescriptorRule(
        source_op=scalar_conversion.scalar_fptrunc,
        descriptor=emits[-1].descriptor,
        guards=(
            Guard.value_type("input", source_type),
            Guard.value_type("result", result_type),
            *fact_guards,
        ),
        emit=emits,
        report_key=report_key,
    )


def _f32_to_narrow_rule(
    descriptor_lookup: _DescriptorLookup,
    descriptors: IntegerNarrowingDescriptors,
    result_type: TypePattern,
    result_format: NarrowFloatFormat,
    result_name: str,
    narrowing: FloatNarrowing = FloatNarrowing.RNE_PRESERVE_NAN,
) -> DescriptorRule:
    emits = (
        _float_bits_emit(descriptor_lookup, 32),
        *build_integer_bits_to_narrow_float_emits(
            descriptors,
            F32_FORMAT,
            result_format,
            ValueRef.temporary("input_bits"),
            ValueRef.result("result"),
            narrowing=narrowing,
        ),
    )
    return _rule(
        _F32,
        result_type,
        emits,
        narrowing.report_key("binary32", result_name),
        fact_guards=narrowing.fact_guards(),
    )


def _f64_to_narrow_rule(
    descriptor_lookup: _DescriptorLookup,
    descriptors: IntegerNarrowingDescriptors,
    result_type: TypePattern,
    result_format: NarrowFloatFormat,
    result_name: str,
) -> DescriptorRule:
    carrier = ValueRef.temporary("carrier")
    truncate = descriptor_lookup("x86.scalar.mov.trunc.gpr32.gpr64")
    emits = (
        _float_bits_emit(descriptor_lookup, 64),
        *build_integer_bits_to_narrow_float_emits(
            descriptors,
            F64_FORMAT,
            result_format,
            ValueRef.temporary("input_bits"),
            carrier,
        ),
        emit_descriptor_op(
            descriptor=truncate,
            operands={"src": carrier},
            results={"dst": ValueRef.result("result")},
        ),
    )
    return _rule(_F64, result_type, emits, f"exact_binary64_to_{result_name}")


def _integer_carrier_to_float8_rule(
    descriptors: IntegerNarrowingDescriptors,
    source_type: TypePattern,
    source_format: BinaryFloatFormat,
    source_name: str,
    result_type: TypePattern,
    result_format: NarrowFloatFormat,
    result_name: str,
) -> DescriptorRule:
    emits = build_integer_bits_to_narrow_float_emits(
        descriptors,
        source_format,
        result_format,
        ValueRef.operand("input"),
        ValueRef.result("result"),
    )
    return _rule(
        source_type,
        result_type,
        emits,
        f"exact_{source_name}_to_{result_name}",
    )


def x86_float_narrowing_rules(
    descriptor_lookup: _DescriptorLookup,
) -> tuple[DescriptorRule, ...]:
    """Returns the exact narrow-float matrix supported by x86 carriers."""

    i32_descriptors = _integer_narrowing_descriptors(descriptor_lookup, 32)
    i64_descriptors = _integer_narrowing_descriptors(descriptor_lookup, 64)
    f16 = (_F16, F16_FORMAT, "binary16")
    bf16 = (_BF16, BF16_FORMAT, "bfloat16")
    float8 = (
        (_F8E4M3, F8E4M3_FORMAT, "float8_e4m3"),
        (_F8E5M2, F8E5M2_FORMAT, "float8_e5m2"),
    )
    return (
        *(
            _f32_to_narrow_rule(descriptor_lookup, i32_descriptors, *bf16, narrowing)
            for narrowing in FloatNarrowing
        ),
        *(
            _f32_to_narrow_rule(descriptor_lookup, i32_descriptors, *destination)
            for destination in (f16, *float8)
        ),
        *(
            _integer_carrier_to_float8_rule(i32_descriptors, *source, *destination)
            for source in (
                (_F16, F16_SOURCE_FORMAT, "binary16"),
                (_BF16, BF16_SOURCE_FORMAT, "bfloat16"),
            )
            for destination in float8
        ),
        *(
            _f64_to_narrow_rule(descriptor_lookup, i64_descriptors, *destination)
            for destination in (f16, bf16, *float8)
        ),
    )
