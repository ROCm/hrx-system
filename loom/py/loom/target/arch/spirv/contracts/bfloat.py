# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""BF16 rounding and bit-preserving transport through native or integer carriers."""

from loom.dialect.scalar import conversion
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    float_narrowing_descriptors,
    logical_core_descriptor,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueRef,
    Vector,
)
from loom.target.emit.float_narrowing import (
    BF16_FORMAT,
    F32_FORMAT,
    F64_FORMAT,
    BfloatNarrowing,
    BinaryFloatFormat,
    FloatNarrowingDescriptors,
    NarrowFloatSubnormalRounding,
    build_f32_to_bf16_emits,
    build_float_to_narrow_float_emits,
)


def bfloat_to_f32_emits(
    source: ValueRef, result: ValueRef, *, native_input: bool, lanes: int = 1
) -> tuple[EmitDescriptorOp, ...]:
    """Widens BF16 by preserving its payload, without floating-point controls."""
    recipe = IntegerRecipe(32, lanes)
    if native_input:
        # DenormPreserve applies to IEEE encodings. Even an F32 result
        # guarantee cannot protect a BF16 OpFConvert input. Its encoding
        # already supplies the high half of F32, including every NaN bit.
        zero = recipe.emit(
            "constant.bf16",
            {},
            immediates={"bf16_bits": 0},
            form=DescriptorEmitForm.CONST,
        )
        recipe.join_lane_bits(
            "bf16", recipe.splat("bf16", zero), source, "f32", result=result
        )
    else:
        bits = recipe.binary("shift_left_logical", source, recipe.constant(16))
        suffix = "f32" if lanes == 1 else f"v{lanes}f32"
        recipe.emit(
            f"bitcast.{recipe.integer_suffix}.{suffix}", {"input": bits}, result=result
        )
    return tuple(recipe.emits)


def _conversion_guards(source: str, result: str, lanes: int) -> tuple[Guard, ...]:
    return tuple(
        Guard.value_type(
            field, Vector(element, lanes=lanes) if lanes else Scalar(element)
        )
        for field, element in (("input", source), ("result", result))
    )


def bfloat_widen_rules(lanes: int = 0) -> tuple[DescriptorRule, ...]:
    """Returns native and software BF16-to-F32 payload conversion rules."""
    rules = []
    for native_input in (True, False):
        emits = bfloat_to_f32_emits(
            ValueRef.operand("input"),
            ValueRef.result("result"),
            native_input=native_input,
            lanes=max(1, lanes),
        )
        rules.append(
            DescriptorRule(
                source_op=vector.vector_extf if lanes else conversion.scalar_extf,
                descriptor=emits[-1].descriptor,
                guards=(
                    *_conversion_guards("bf16", "f32", lanes),
                    *descriptor_feature_guards(*(step.descriptor for step in emits)),
                ),
                emit=emits,
                report_key="exact_bfloat16_to_binary32",
            )
        )
    return tuple(rules)


def _bfloat_narrow_rule(
    *,
    source_format: BinaryFloatFormat,
    descriptors: FloatNarrowingDescriptors,
    native_result: bool,
    lanes: int,
    narrowing: BfloatNarrowing,
) -> DescriptorRule:
    """Rounds one binary source format to BF16 with exact RNE semantics."""
    width = source_format.bit_width
    direct_carrier_result = not native_result and width == 32
    carrier_ref = (
        ValueRef.result("result")
        if direct_carrier_result
        else ValueRef.temporary("carrier")
    )

    # Binary32 and BF16 have the same exponent field, so the compact bias-add
    # recipe avoids the general normal/subnormal selection.
    if source_format == F32_FORMAT:
        emits = list(
            build_f32_to_bf16_emits(
                descriptors,
                ValueRef.operand("input"),
                carrier_ref,
                narrowing=narrowing,
            )
        )
    else:
        emits = list(
            build_float_to_narrow_float_emits(
                descriptors,
                source_format,
                BF16_FORMAT,
                ValueRef.operand("input"),
                carrier_ref,
                subnormal_rounding=NarrowFloatSubnormalRounding.INTEGER,
                preserve_nan=narrowing.preserve_nan,
            )
        )

    if native_result:
        # Native BF16 does not imply Int16. Select the low halfword of each
        # rounded lane by repartitioning words, independent of integer features.
        recipe = IntegerRecipe(width, max(1, lanes))
        recipe.export_float_bits(carrier_ref, "bf16", 16)
        emits.extend(recipe.emits)
    elif not direct_carrier_result:
        emits.append(
            emit_descriptor_op(
                descriptor=logical_core_descriptor("spirv.op_s_convert.i64.i32"),
                operands={"input": carrier_ref},
                results={"dst": ValueRef.result("result")},
            )
        )

    return DescriptorRule(
        source_op=vector.vector_fptrunc if lanes else conversion.scalar_fptrunc,
        descriptor=emits[-1].descriptor,
        guards=(
            *_conversion_guards(f"f{width}", "bf16", lanes),
            *narrowing.fact_guards(),
            *descriptor_feature_guards(*(step.descriptor for step in emits)),
        ),
        emit=tuple(emits),
        report_key=narrowing.report_key(f"binary{width}"),
    )


def bfloat_narrow_rules(lanes: int = 0) -> tuple[DescriptorRule, ...]:
    """Rounds F32 packets or scalar F64 to native or word-carried BF16."""
    rules = []
    for source_format in (F32_FORMAT,) if lanes else (F64_FORMAT, F32_FORMAT):
        width = source_format.bit_width
        descriptors = float_narrowing_descriptors(
            f"i{width}", f"f{width}", lanes=max(1, lanes)
        )
        rules.extend(
            _bfloat_narrow_rule(
                source_format=source_format,
                descriptors=descriptors,
                native_result=native_result,
                lanes=lanes,
                narrowing=narrowing,
            )
            for narrowing in BfloatNarrowing
            if source_format == F32_FORMAT or not narrowing.exact_finite_values
            for native_result in (True, False)
        )
    return tuple(rules)
