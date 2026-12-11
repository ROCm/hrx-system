# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Binary16 conversions for scalar GPR and packed SIMD carriers."""

from loom.dialect.scalar import ALL_SCALAR_OPS, conversion
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.rule_builders import (
    DescriptorLookup,
    emit_descriptor_op,
)
from loom.target.arch.x86.descriptors import X86_AVX2_FEATURES_DESCRIPTOR_SET
from loom.target.contracts import (
    ContractFragment,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    ReadOnlyDataLiteral,
    Scalar,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_REGISTER_SUFFIXES = {128: "xmm", 256: "ymm", 512: "zmm"}


def avx2_half_widening_rule(
    descriptor_lookup: DescriptorLookup, lanes: int, result_element: str
) -> DescriptorRule:
    scalar = lanes == 1
    word_width = max(128, lanes * 32)
    suffix = _REGISTER_SUFFIXES[word_width]
    emits: list[EmitDescriptorOp] = []

    def emit(
        name: str | None,
        instruction: str,
        operands: dict[str, ValueRef] | None = None,
        immediates: dict[str, int | ReadOnlyDataLiteral] | None = None,
    ) -> ValueRef:
        result = ValueRef.result("result") if name is None else ValueRef.temporary(name)
        emits.append(
            emit_descriptor_op(
                descriptor=descriptor_lookup(f"x86.avx2.{instruction}"),
                operands=operands,
                results={"dst": result},
                result_types={"dst": DescriptorResultType()}
                if name is not None
                else None,
                immediates=immediates,
            )
        )
        return result

    def splat(name: str, bits: int) -> ValueRef:
        literal = bits.to_bytes(4, "little") * (word_width // 32)
        return emit(
            name,
            f"vmovdqu.rodata.{suffix}",
            immediates={"data": ReadOnlyDataLiteral(literal)},
        )

    def binary(
        name: str | None, mnemonic: str, lhs: ValueRef, rhs: ValueRef
    ) -> ValueRef:
        return emit(name, f"{mnemonic}.{suffix}", {"lhs": lhs, "rhs": rhs})

    source = ValueRef.operand("input")
    if scalar:
        source = emit("half", "vmovd.xmm.gpr32", {"input": source})
    words = emit("words", f"vpmovsxwd.{suffix}.xmm", {"source": source})
    sign = binary("sign", "vpand", words, splat("sign_mask", 0x80000000))
    magnitude = binary("magnitude", "vpand", words, splat("magnitude_mask", 0x7FFF))

    # Position the exponent and fraction, biasing the half exponent 31 to
    # binary32 exponent 255. Scaling by 2^-112 restores every finite normal
    # exactly and leaves infinity and NaN in their original class.
    fields = emit("fields", f"vpslld.{suffix}", {"source": magnitude}, {"shift": 13})
    biased = binary("biased", "vpaddd", fields, splat("exponent_bias", 224 << 23))
    normal = binary(
        "normal", "vmulps", biased, splat("normal_scale", (127 - 112) << 23)
    )

    # A half subnormal is its integer fraction times 2^-24. Every nonzero
    # intermediate is a normal binary32, including the smallest half payload.
    fraction = emit("fraction", f"vcvtdq2ps.{suffix}.{suffix}", {"input": magnitude})
    tiny = binary("tiny", "vmulps", fraction, splat("fraction_scale", (127 - 24) << 23))
    is_tiny = binary("is_tiny", "vpcmpgtd", splat("first_normal", 1 << 10), magnitude)
    selected = emit(
        "selected",
        f"vblendvps.{suffix}",
        {"mask": is_tiny, "true_value": tiny, "false_value": normal},
    )
    wide = binary(None if result_element == "f32" else "wide", "vpor", selected, sign)
    if result_element == "f64":
        double_suffix = _REGISTER_SUFFIXES[lanes * 64]
        emit(None, f"vcvtps2pd.{double_suffix}.{suffix}", {"input": wide})

    if scalar:
        guards = (
            Guard.value_type("input", Scalar("f16")),
            Guard.value_type("result", Scalar(result_element)),
            Guard.low_value_register_class("input", "x86.gpr32"),
        )
    else:
        guards = (
            Guard.value_type("input", Vector("f16", lanes=lanes)),
            Guard.value_type("result", Vector(result_element, lanes=lanes)),
        )
    return DescriptorRule(
        source_op=conversion.scalar_extf if scalar else vector.vector_extf,
        descriptor=emits[-1].descriptor,
        guards=guards,
        emit=tuple(emits),
    )


def half_conversion_rules(
    descriptor_lookup: DescriptorLookup, *, evex: bool
) -> tuple[DescriptorRule, ...]:
    feature = "avx512" if evex else "f16c"
    transfer_prefix = "x86.avx512" if evex else "x86.avx2"
    rules = []
    for narrow in (False, True):
        mnemonic = "vcvtps2ph" if narrow else "vcvtph2ps"
        input_element, result_element = ("f32", "f16") if narrow else ("f16", "f32")
        descriptor = descriptor_lookup(f"x86.{feature}.{mnemonic}.xmm.xmm")
        move = descriptor_lookup(
            f"{transfer_prefix}.vmovd.gpr32.xmm"
            if narrow
            else f"{transfer_prefix}.vmovd.xmm.gpr32"
        )
        conversion_emit = emit_descriptor_op(
            descriptor=descriptor,
            operands={
                "input": ValueRef.operand("input")
                if narrow
                else ValueRef.temporary("bits")
            },
            results={
                "dst": ValueRef.temporary("bits")
                if narrow
                else ValueRef.result("result")
            },
            result_types={"dst": Vector("f16", lanes=2)} if narrow else None,
            immediates={"rounding": 0} if narrow else None,
        )
        move_emit = emit_descriptor_op(
            descriptor=move,
            operands={
                "input": ValueRef.temporary("bits")
                if narrow
                else ValueRef.operand("input")
            },
            results={
                "dst": ValueRef.result("result")
                if narrow
                else ValueRef.temporary("bits")
            },
            result_types=None if narrow else {"dst": Vector("f16", lanes=2)},
        )
        rules.append(
            DescriptorRule(
                source_op=conversion.scalar_fptrunc
                if narrow
                else conversion.scalar_extf,
                descriptor=descriptor,
                guards=(
                    Guard.value_type("input", Scalar(input_element)),
                    Guard.value_type("result", Scalar(result_element)),
                    Guard.low_value_register_class(
                        "result" if narrow else "input", "x86.gpr32"
                    ),
                    Guard.descriptor_available(descriptor),
                ),
                emit=(conversion_emit, move_emit)
                if narrow
                else (move_emit, conversion_emit),
                priority=1,
            )
        )
        for lane_count in (2, 4, 8, 16) if evex else (2, 4, 8):
            input_suffix = _REGISTER_SUFFIXES[
                max(128, lane_count * (32 if narrow else 16))
            ]
            result_suffix = _REGISTER_SUFFIXES[
                max(128, lane_count * (16 if narrow else 32))
            ]
            descriptor = descriptor_lookup(
                f"x86.{feature}.{mnemonic}.{result_suffix}.{input_suffix}"
            )
            rules.append(
                DescriptorRule(
                    source_op=vector.vector_fptrunc if narrow else vector.vector_extf,
                    descriptor=descriptor,
                    guards=(
                        Guard.value_type(
                            "input", Vector(input_element, lanes=lane_count)
                        ),
                        Guard.value_type(
                            "result", Vector(result_element, lanes=lane_count)
                        ),
                        Guard.descriptor_available(descriptor),
                    ),
                    emit=(
                        emit_descriptor_op(
                            descriptor=descriptor,
                            operands={"input": ValueRef.operand("input")},
                            results={"dst": ValueRef.result("result")},
                            immediates={"rounding": 0} if narrow else None,
                        ),
                    ),
                )
            )
    for lane_count in (2, 4, 8) if evex else (2, 4):
        input_suffix = _REGISTER_SUFFIXES[max(128, lane_count * 16)]
        float_suffix = _REGISTER_SUFFIXES[max(128, lane_count * 32)]
        double_suffix = _REGISTER_SUFFIXES[lane_count * 64]
        half = descriptor_lookup(
            f"x86.{feature}.vcvtph2ps.{float_suffix}.{input_suffix}"
        )
        double_feature = "avx512" if evex else "avx2"
        double = descriptor_lookup(
            f"x86.{double_feature}.vcvtps2pd.{double_suffix}.{float_suffix}"
        )
        rules.append(
            DescriptorRule(
                source_op=vector.vector_extf,
                descriptor=half,
                guards=(
                    Guard.value_type("input", Vector("f16", lanes=lane_count)),
                    Guard.value_type("result", Vector("f64", lanes=lane_count)),
                    Guard.descriptor_available(half),
                ),
                emit=(
                    emit_descriptor_op(
                        descriptor=half,
                        operands={"input": ValueRef.operand("input")},
                        results={"dst": ValueRef.temporary("wide")},
                        result_types={"dst": Vector("f32", lanes=lane_count)},
                    ),
                    emit_descriptor_op(
                        descriptor=double,
                        operands={"input": ValueRef.temporary("wide")},
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        )
    return tuple(rules)


def _avx2_feature_descriptor(key: str) -> Descriptor:
    return descriptor_by_key(X86_AVX2_FEATURES_DESCRIPTOR_SET, key)


# Wider ISAs keep their native packet and scalar decomposition choices.
# This fragment is shared only by the plain and feature-enabled AVX2 targets.
X86_AVX2_HALF_CONTRACT_DIALECT_OPS = {
    "scalar": ALL_SCALAR_OPS,
    "vector": ALL_VECTOR_OPS,
}

X86_AVX2_HALF_CONTRACT_FRAGMENT = ContractFragment(
    name="x86.avx2.half",
    descriptor_set=X86_AVX2_FEATURES_DESCRIPTOR_SET,
    public_header="loom/target/arch/x86/contracts/avx2_half.h",
    cases=(
        *half_conversion_rules(_avx2_feature_descriptor, evex=False),
        *(
            avx2_half_widening_rule(_avx2_feature_descriptor, lanes, result_element)
            for result_element, lane_counts in (("f32", (2, 4, 8)), ("f64", (2, 4)))
            for lanes in lane_counts
        ),
    ),
)
