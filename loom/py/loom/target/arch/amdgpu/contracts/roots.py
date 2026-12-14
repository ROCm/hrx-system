# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Range-preserving square roots and explicitly approximate native roots."""

from loom.dialect.scalar import math as scalar_math
from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.amdgpu.contracts.materializers import REGISTERS_VGPR_MATERIALIZER
from loom.target.contracts import (
    ContractEmit,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    RecipeRule,
    Scalar,
    TypePattern,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import DescriptorSet


class _SquareRootSequence:
    """Builds the scalar or per-lane instructions of a rounded square root."""

    def __init__(
        self, descriptors: DescriptorSet, source_op: Op, type_pattern: TypePattern
    ):
        self.descriptors = descriptors
        self.source_op = source_op
        self.type_pattern = type_pattern
        self.form = (
            DescriptorEmitForm.PER_LANE
            if type_pattern.kind == "vector"
            else DescriptorEmitForm.OP
        )
        self.emit: list[ContractEmit] = []
        self.required = {}

    def instruction(
        self,
        name: str,
        result: str | ValueRef,
        *,
        role: str = "dst",
        immediate: int | None = None,
        **operands: ValueRef,
    ) -> ValueRef:
        descriptor = descriptor_by_key(self.descriptors, f"amdgpu.{name}")
        self.required[name] = descriptor
        value = ValueRef.temporary(result) if isinstance(result, str) else result
        self.emit.append(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands=operands,
                immediates={descriptor.immediates[0].field_name: immediate}
                if immediate is not None
                else {},
                results={role: value},
                result_types={role: DescriptorResultType()}
                if isinstance(result, str)
                else {},
                form=self.form if operands else DescriptorEmitForm.AUTO,
            )
        )
        return value

    def rule(self, native: str, strategy: str, *domain: Guard) -> DescriptorRule:
        operation = self.source_op.name.replace(".", "_")
        return DescriptorRule(
            source_op=self.source_op,
            descriptor=self.required[native],
            report_key=f"amdgpu.{operation}.strategy.{strategy}",
            guards=(
                *(
                    Guard.value_type(field, self.type_pattern)
                    for field in ("input", "result")
                ),
                Guard.instance_flags_has_none("fastmath", "afn"),
                *domain,
                Guard.value_materializable("input", REGISTERS_VGPR_MATERIALIZER.name),
                *(
                    Guard.descriptor_available(descriptor)
                    for descriptor in self.required.values()
                ),
            ),
            emit=tuple(self.emit),
        )


def _sqrtf_exact_f32_rule(
    descriptors: DescriptorSet,
    source_op: Op,
    type_pattern: TypePattern,
    *,
    scale_subnormals: bool,
) -> DescriptorRule:
    # V_SQRT_F32 is within one ULP on normal inputs. As in LLVM AMDGPU
    # lowerFSQRTF32, test the products of the estimate and its neighbors
    # to select the correctly rounded root.
    sequence = _SquareRootSequence(descriptors, source_op, type_pattern)
    instruction = sequence.instruction
    source = ValueRef.operand("input", materializer=REGISTERS_VGPR_MATERIALIZER.name)
    x = source
    if scale_subnormals:
        classes = instruction("s_mov_b32", "subnormal_classes", immediate=0x90)
        subnormal = instruction(
            "v_cmp_class_f32", "subnormal", role="mask", input=source, classes=classes
        )
        scaled = instruction(
            "v_mul_f32.lit", "scaled", rhs=source, immediate=0x4B800000
        )  # 2^24
        x = instruction(
            "v_cndmask_b32", "x", false_value=source, true_value=scaled, mask=subnormal
        )
    root = instruction("v_sqrt_f32", "root", input=x)
    low = instruction("v_add_u32.lit", "low", rhs=root, immediate=0xFFFFFFFF)
    high = instruction("v_add_u32.src0_inline", "high", rhs=root, immediate=1)
    # FMA rounds an exact cancellation to +0 and a tiny negative residual
    # to -0. Testing the sign class retains the midpoint decision even when
    # the residual underflows. Only subnormal *inputs* need scaling.
    negative_x = instruction("v_xor_b32.lit", "negative_x", rhs=x, immediate=0x80000000)
    low_residual = instruction("v_fma_f32", "low_residual", a=low, b=root, c=negative_x)
    high_residual = instruction(
        "v_fma_f32", "high_residual", a=high, b=root, c=negative_x
    )
    nonnegative = instruction("s_mov_b32", "nonnegative_classes", immediate=0x3C0)
    negative = instruction("s_mov_b32", "negative_classes", immediate=0x3C)
    round_down = instruction(
        "v_cmp_class_f32",
        "round_down",
        role="mask",
        input=low_residual,
        classes=nonnegative,
    )
    round_up = instruction(
        "v_cmp_class_f32",
        "round_up",
        role="mask",
        input=high_residual,
        classes=negative,
    )
    # The ordered class masks exclude NaNs. Both zero signs, positive
    # infinity, and invalid inputs thus retain their native result.
    lower = instruction(
        "v_cndmask_b32", "lower", false_value=root, true_value=low, mask=round_down
    )
    result = ValueRef.result("result")
    rounded = instruction(
        "v_cndmask_b32",
        "rounded" if scale_subnormals else result,
        false_value=lower,
        true_value=high,
        mask=round_up,
    )
    if scale_subnormals:
        restored = instruction(
            "v_mul_f32.lit", "restored", rhs=rounded, immediate=0x39800000
        )  # 2^-12
        instruction(
            "v_cndmask_b32",
            result,
            false_value=rounded,
            true_value=restored,
            mask=subnormal,
        )
        return sequence.rule("v_sqrt_f32", "exact_f32")
    return sequence.rule(
        "v_sqrt_f32", "exact_normal_f32", Guard.value_not_subnormal("input")
    )


def _sqrtf_exact_f64_rule(descriptor_set: DescriptorSet) -> DescriptorRule:
    # LLVM AMDGPU lowerFSQRTF64 refines the reciprocal-root estimate with
    # Goldschmidt iterations. Scaling below 2^-767 keeps the fused residuals
    # out of the subnormal range.
    sequence = _SquareRootSequence(
        descriptor_set, scalar_math.scalar_sqrtf, Scalar("f64")
    )
    instruction = sequence.instruction
    emit = sequence.emit
    source = ValueRef.operand("input", materializer=REGISTERS_VGPR_MATERIALIZER.name)
    temp = ValueRef.temporary

    def constant(name: str, bits: int, *, move: str = "v_mov_b32") -> ValueRef:
        return instruction(move, name, immediate=bits)

    zero = constant("zero", 0)
    threshold_high = constant("threshold_high", 0x10000000)
    half_high = constant("half_high", 0x3FE00000)
    for name, high in (("threshold", threshold_high), ("half", half_high)):
        emit.append(
            EmitRegisterConcat(
                sources=(zero, high),
                result=temp(name),
                result_type=ValueRef.result("result"),
            )
        )
    scaling = instruction(
        "v_cmp_olt_f64", "scaling", role="mask", lhs=source, rhs=temp("threshold")
    )
    up = constant("up", 256)
    up_exponent = instruction(
        "v_cndmask_b32", "up_exponent", false_value=zero, true_value=up, mask=scaling
    )
    x = instruction("v_ldexp_f64", "scaled_input", input=source, exponent=up_exponent)
    y = instruction("v_rsq_f64", "reciprocal_root", input=x)
    s0 = instruction("v_mul_f64", "s0", lhs=x, rhs=y)
    h0 = instruction("v_mul_f64", "h0", lhs=y, rhs=temp("half"))
    r0 = instruction("v_fma_f64.neg_a", "r0", a=h0, b=s0, c=temp("half"))
    h1 = instruction("v_fma_f64", "h1", a=h0, b=r0, c=h0)
    s1 = instruction("v_fma_f64", "s1", a=s0, b=r0, c=s0)
    d0 = instruction("v_fma_f64.neg_a", "d0", a=s1, b=s1, c=x)
    s2 = instruction("v_fma_f64", "s2", a=d0, b=h1, c=s1)
    d1 = instruction("v_fma_f64.neg_a", "d1", a=s2, b=s2, c=x)
    rounded = instruction("v_fma_f64", "rounded", a=d1, b=h1, c=s2)
    down = constant("down", 0xFFFFFF80)  # signed exponent -128
    down_exponent = instruction(
        "v_cndmask_b32",
        "down_exponent",
        false_value=zero,
        true_value=down,
        mask=scaling,
    )
    root = instruction("v_ldexp_f64", "root", input=rounded, exponent=down_exponent)
    classes = constant("classes", 0x260, move="s_mov_b32")  # -0, +0, +infinity
    special = instruction(
        "v_cmp_class_f64", "special", role="mask", input=x, classes=classes
    )
    selected = []
    for unit in range(2):
        for name, value in (("root", root), ("input", x)):
            emit.append(
                EmitRegisterSlice(
                    source=value,
                    result=temp(f"{name}_{unit}"),
                    unit_offset=unit,
                    unit_count=1,
                )
            )
        selected.append(
            instruction(
                "v_cndmask_b32",
                f"selected_{unit}",
                false_value=temp(f"root_{unit}"),
                true_value=temp(f"input_{unit}"),
                mask=special,
            )
        )
    emit.append(EmitRegisterConcat(sources=selected, result=ValueRef.result("result")))
    return sequence.rule("v_rsq_f64", "exact_f64")


def root_rules(descriptors: DescriptorSet) -> tuple[DescriptorRule | RecipeRule, ...]:
    rules = []
    f32_lanes = Vector(
        "f32",
        minimum_static_elements=1,
        maximum_static_elements="LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES",
    )
    f64_lanes = Vector(
        "f64",
        minimum_static_elements=1,
        maximum_static_elements="(LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES / 2u)",
    )
    for source_op, type_pattern, width, reciprocal in (
        (scalar_math.scalar_sqrtf, Scalar("f32"), 32, False),
        (scalar_math.scalar_rsqrtf, Scalar("f32"), 32, True),
        (scalar_math.scalar_sqrtf, Scalar("f64"), 64, False),
        (scalar_math.scalar_rsqrtf, Scalar("f64"), 64, True),
        (vector.vector_sqrtf, f32_lanes, 32, False),
        (vector.vector_rsqrtf, f32_lanes, 32, True),
        (vector.vector_sqrtf, f64_lanes, 64, False),
        (vector.vector_rsqrtf, f64_lanes, 64, True),
    ):
        descriptor = descriptor_by_key(
            descriptors, f"amdgpu.v_{'rsq' if reciprocal else 'sqrt'}_f{width}"
        )
        strategy = f"afn_f{width}"
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=descriptor,
                report_key=(
                    f"amdgpu.{source_op.name.replace('.', '_')}.strategy.{strategy}"
                ),
                guards=(
                    *(
                        Guard.value_type(field, type_pattern)
                        for field in ("input", "result")
                    ),
                    Guard.instance_flags_has_all("fastmath", "afn"),
                    Guard.descriptor_available(descriptor),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={"input": ValueRef.operand("input")},
                        results={"dst": ValueRef.result("result")},
                        form=DescriptorEmitForm.PER_LANE
                        if type_pattern.kind == "vector"
                        else DescriptorEmitForm.OP,
                    ),
                ),
            )
        )
        if width == 32 and not reciprocal:
            rules.extend(
                _sqrtf_exact_f32_rule(
                    descriptors, source_op, type_pattern, scale_subnormals=scale
                )
                for scale in (False, True)
            )
    # Project rounded roots to register-sized packets before expanding the
    # scalar recipes. AFN packets use the native descriptor rows above.
    rules.extend(
        RecipeRule(
            source_op=op,
            guards=(
                Guard.value_type("input", f64_lanes),
                Guard.value_type("result", f64_lanes),
                Guard.instance_flags_has_none("fastmath", "afn"),
            ),
        )
        for op in (vector.vector_sqrtf, vector.vector_rsqrtf)
    )
    rules.append(_sqrtf_exact_f64_rule(descriptors))
    return tuple(rules)
