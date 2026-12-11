# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact scalar-to-FP8 conversion rules using SPIR-V integer carriers."""

from loom.dialect.scalar import conversion
from loom.target.arch.spirv.contracts.bfloat import bfloat_to_f32_emits
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    float_narrowing_descriptors,
    logical_core_descriptor,
)
from loom.target.arch.spirv.contracts.float_width import f16_bits_in_i32
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueRef,
)
from loom.target.emit.float_narrowing import (
    F8E4M3_FORMAT,
    F8E5M2_FORMAT,
    F16_SOURCE_FORMAT,
    F32_FORMAT,
    F64_FORMAT,
    BinaryFloatFormat,
    FloatNarrowingDescriptors,
    NarrowFloatFormat,
    NarrowFloatSubnormalRounding,
    build_float_to_narrow_float_emits,
    build_integer_bits_to_narrow_float_emits,
)


def _float8_narrow_rule(
    source_type: str,
    source_format: BinaryFloatFormat,
    descriptors: FloatNarrowingDescriptors,
    input_ref: ValueRef,
    prefix: tuple[EmitDescriptorOp, ...],
    result_type: str,
    result_format: NarrowFloatFormat,
    word_result: bool,
) -> DescriptorRule:
    source_integer = f"i{descriptors.integer.integer_bit_width}"
    destination_integer = "i32" if word_result else "i8"
    result = ValueRef.result("result")
    carrier = (
        result
        if source_integer == destination_integer
        else ValueRef.temporary("carrier")
    )
    if source_format.bit_width < descriptors.integer.integer_bit_width:
        rounding = build_integer_bits_to_narrow_float_emits(
            descriptors.integer, source_format, result_format, input_ref, carrier
        )
    else:
        rounding = build_float_to_narrow_float_emits(
            descriptors,
            source_format,
            result_format,
            input_ref,
            carrier,
            subnormal_rounding=NarrowFloatSubnormalRounding.INTEGER,
        )
    emits = (*prefix, *rounding)
    if carrier != result:
        emits += (
            emit_descriptor_op(
                descriptor=logical_core_descriptor(
                    f"spirv.op_s_convert.{source_integer}.{destination_integer}"
                ),
                operands={"input": carrier},
                results={"dst": result},
            ),
        )
    source_name = "bfloat16" if source_type == "bf16" else f"binary{source_type[1:]}"
    return DescriptorRule(
        source_op=conversion.scalar_fptrunc,
        descriptor=emits[-1].descriptor,
        guards=(
            Guard.value_type("input", Scalar(source_type)),
            Guard.value_type("result", Scalar(result_type)),
            *descriptor_feature_guards(*(step.descriptor for step in emits)),
        ),
        emit=emits,
        report_key=f"exact_{source_name}_to_{result_type.lower()}",
    )


def float8_narrow_rules() -> tuple[DescriptorRule, ...]:
    """Rounds each source to both FP8 encodings in an integer register."""
    input_ref = ValueRef.operand("input")
    wide_input = ValueRef.temporary("wide_input")
    f32_descriptors = float_narrowing_descriptors("i32", "f32")
    f64_descriptors = float_narrowing_descriptors("i64", "f64")
    native_widen = emit_descriptor_op(
        descriptor=logical_core_descriptor("spirv.op_f_convert.f16.f32"),
        operands={"input": input_ref},
        results={"dst": wide_input},
        result_types={"dst": DescriptorResultType()},
    )
    # Float16 arithmetic does not imply a subnormal-preserving OpFConvert.
    # Packing two halves exposes the low encoding even without shader Int16.
    packed = IntegerRecipe(32, 1)
    half_bits = f16_bits_in_i32(packed, input_ref)
    sources = (
        ("f64", F64_FORMAT, f64_descriptors, input_ref, ()),
        ("f32", F32_FORMAT, f32_descriptors, input_ref, ()),
        ("f16", F32_FORMAT, f32_descriptors, wide_input, (native_widen,)),
        ("f16", F16_SOURCE_FORMAT, f32_descriptors, half_bits, tuple(packed.emits)),
        ("f16", F16_SOURCE_FORMAT, f32_descriptors, input_ref, ()),
        *(
            (
                "bf16",
                F32_FORMAT,
                f32_descriptors,
                wide_input,
                bfloat_to_f32_emits(input_ref, wide_input, native_input=native),
            )
            for native in (True, False)
        ),
    )
    return tuple(
        _float8_narrow_rule(
            source_type,
            source_format,
            descriptors,
            value,
            prefix,
            result_type,
            result_format,
            word_result,
        )
        for word_result in (False, True)
        for source_type, source_format, descriptors, value, prefix in sources
        for result_type, result_format in (
            ("f8E4M3", F8E4M3_FORMAT),
            ("f8E5M2", F8E5M2_FORMAT),
        )
    )
