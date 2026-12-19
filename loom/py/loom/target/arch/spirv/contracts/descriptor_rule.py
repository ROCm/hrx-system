# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Builders for rules using the SPIR-V logical core descriptor set."""

from collections.abc import Iterator

from loom.dsl import Op
from loom.scalar_type import scalar_type_name
from loom.target.arch.spirv.descriptors import SPIRV_LOGICAL_CORE_DESCRIPTOR_SET
from loom.target.arch.spirv.ordinary_vector import NATIVE_ORDINARY_VECTOR_LANE_COUNTS
from loom.target.arch.spirv.ordinary_vector_bit_layout import (
    ORDINARY_VECTOR_BIT_LAYOUT_DIRECT_CASES,
)
from loom.target.arch.spirv.scalar_alu import INTEGER_SCALAR_ALU_TYPE_PAIRS
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    ResultTypeBinding,
    Scalar,
    SourceMemoryAddressMaterializer,
    SourceMemoryConstraint,
    SourceMemoryProject,
    SourceOpProject,
    SourceValueKind,
    TypePattern,
    ValueProject,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.emit.float_narrowing import (
    FloatNarrowingDescriptors,
    IntegerNarrowingDescriptors,
)
from loom.target.low_descriptors import Descriptor


def native_integer_patterns() -> Iterator[tuple[int, TypePattern]]:
    """Predicates and integer payloads that occupy one shader value."""
    elements = (
        (1, "i1"),
        *((pair.bit_width, pair.source_type) for pair in INTEGER_SCALAR_ALU_TYPE_PAIRS),
    )
    for width, element in elements:
        yield width, Scalar(element)
        for lanes in (1, *NATIVE_ORDINARY_VECTOR_LANE_COUNTS):
            yield width, Vector(element, lanes=lanes)


class IntegerRecipe:
    """Builds scalar or native-vector packets with shared literal operands."""

    def __init__(self, integer_width: int, lanes: int) -> None:
        self.integer_width = integer_width
        self.lanes = lanes
        self.integer_suffix = (
            f"i{integer_width}" if lanes == 1 else f"v{lanes}i{integer_width}"
        )
        self.emits: list[EmitDescriptorOp] = []
        self.constants: dict[tuple[int, int], ValueRef] = {}
        # Exact semantic types of synthesized values, retained for later emits.
        self.value_types: dict[ValueRef, TypePattern] = {}

    def rule(
        self, source_op: Op, *guards: Guard, report_key: str = ""
    ) -> DescriptorRule:
        """Binds the final packet and requires the features of every step."""
        return DescriptorRule(
            source_op=source_op,
            descriptor=self.emits[-1].descriptor,
            guards=(
                *guards,
                *descriptor_feature_guards(*(step.descriptor for step in self.emits)),
            ),
            emit=tuple(self.emits),
            report_key=report_key,
        )

    def emit(
        self,
        key: str,
        operands: dict[str, ValueRef],
        *,
        immediates: dict[str, AttrProject | ValueProject | int] | None = None,
        result: ValueRef | None = None,
        form: DescriptorEmitForm = DescriptorEmitForm.OP,
    ) -> ValueRef:
        result = result or ValueRef.temporary(f"bit_pattern_{len(self.emits)}")
        descriptor = logical_core_descriptor(f"spirv.op_{key}")
        result_type = recipe_result_type(descriptor)
        type_binding = result_type
        if result.kind is SourceValueKind.TEMPORARY and isinstance(
            result_type, TypePattern
        ):
            # Reuse an input's known type so the generated behavior row remains
            # shared across element types. The value is already an operand.
            type_binding = next(
                (
                    value
                    for value in operands.values()
                    if self.value_types.get(value) == result_type
                ),
                result_type,
            )
            self.value_types[result] = result_type
        self.emits.append(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands=operands,
                results={"dst": result},
                result_types=(
                    {"dst": type_binding}
                    if result.kind is SourceValueKind.TEMPORARY
                    else None
                ),
                immediates=immediates or {},
                form=form,
            )
        )
        return result

    def constant(self, value: int, *, bit_width: int | None = None) -> ValueRef:
        bit_width = self.integer_width if bit_width is None else bit_width
        key = (bit_width, value)
        if key not in self.constants:
            modulus = 1 << bit_width
            encoded = value & (modulus - 1)
            if encoded >= modulus // 2:
                encoded -= modulus
            scalar_suffix = f"i{bit_width}"
            literal = self.emit(
                f"constant.{scalar_suffix}",
                {},
                immediates={f"{scalar_suffix}_value": encoded},
                form=DescriptorEmitForm.CONST,
            )
            self.constants[key] = self.splat(scalar_suffix, literal)
        return self.constants[key]

    def splat(self, element: str, value: ValueRef) -> ValueRef:
        if self.lanes == 1:
            return value
        return self.emit(
            f"composite_construct.v{self.lanes}{element}",
            {f"component{lane}": value for lane in range(self.lanes)},
        )

    def binary(self, operation: str, lhs: ValueRef, rhs: ValueRef) -> ValueRef:
        return self.emit(f"{operation}.{self.integer_suffix}", {"lhs": lhs, "rhs": rhs})

    def select(
        self,
        condition: ValueRef,
        true_value: ValueRef,
        false_value: ValueRef,
        *,
        result: ValueRef | None = None,
    ) -> ValueRef:
        return self.emit(
            f"select.{self.integer_suffix}",
            {
                "condition": condition,
                "true_value": true_value,
                "false_value": false_value,
            },
            result=result,
        )

    def _shuffle(
        self,
        element: str,
        input_lanes: int,
        sources: list[ValueRef],
        selectors: tuple[int, ...],
        *,
        result: ValueRef | None = None,
    ) -> ValueRef:
        return self.emit(
            f"vector_shuffle.v{input_lanes}{element}.v{len(selectors)}{element}",
            {"source0": sources[0], "source1": sources[-1]},
            immediates={f"selector{i}": lane for i, lane in enumerate(selectors)},
            result=result,
        )

    def join_lane_bits(
        self,
        element: str,
        low: ValueRef,
        high: ValueRef,
        wide_element: str,
        *,
        result: ValueRef | None = None,
    ) -> ValueRef:
        """Reinterprets corresponding low and high lanes as double-width lanes."""
        # SPIR-V places the first component in the least significant bits.
        if self.lanes == 1:
            pair = self.emit(
                f"composite_construct.v2{element}",
                {"component0": low, "component1": high},
            )
            return self.emit(
                f"bitcast.v2{element}.{wide_element}", {"input": pair}, result=result
            )
        # Interleave at most four narrow lanes at a time. A three-lane tail
        # duplicates its final pair and discards the surplus wide lane.
        pairs = []
        for first in range(0, self.lanes, 2):
            last = min(first + 1, self.lanes - 1)
            packed = self._shuffle(
                element,
                self.lanes,
                [low, high],
                (first, self.lanes + first, last, self.lanes + last),
            )
            pairs.append(
                self.emit(
                    f"bitcast.v4{element}.v2{wide_element}",
                    {"input": packed},
                    result=result if self.lanes == 2 else None,
                )
            )
        if self.lanes == 2:
            return pairs[0]
        return self._shuffle(
            wide_element, 2, pairs, tuple(range(self.lanes)), result=result
        )

    def import_float_bits(
        self,
        value: ValueRef,
        element: str,
        bit_width: int,
        *,
        result: ValueRef | None = None,
    ) -> ValueRef:
        """Reinterprets native float lanes, packing halfwords without Int16."""
        if bit_width != self.integer_width:
            # Float16/BFloat16 do not imply Int16. Consumers mask or shift
            # away the duplicate in each word's high half.
            return self.join_lane_bits(element, value, value, "i32", result=result)
        suffix = element if self.lanes == 1 else f"v{self.lanes}{element}"
        return self.emit(
            f"bitcast.{suffix}.{self.integer_suffix}", {"input": value}, result=result
        )

    def export_float_bits(self, bits: ValueRef, element: str, bit_width: int) -> None:
        """Binds a native float result from same-width lanes or a packed half."""
        result = ValueRef.result("result")
        if bit_width == self.integer_width:
            suffix = element if self.lanes == 1 else f"v{self.lanes}{element}"
            self.emit(
                f"bitcast.{self.integer_suffix}.{suffix}",
                {"input": bits},
                result=result,
            )
        elif self.lanes == 1:
            suffix = f"v{self.integer_width // bit_width}{element}"
            packed = self.emit(
                f"bitcast.{self.integer_suffix}.{suffix}", {"input": bits}
            )
            self.emit(
                f"composite_extract.{suffix}.{element}",
                {"composite": packed},
                immediates={"component_index": 0},
                result=result,
            )
        else:
            # Each pair of words holds two halfwords at components 0 and 2.
            pairs = []
            for first in range(0, self.lanes, 2):
                pair = bits
                if self.lanes != 2:
                    pair = self._shuffle(
                        "i32",
                        self.lanes,
                        [bits],
                        (first, min(first + 1, self.lanes - 1)),
                    )
                pairs.append(self.emit(f"bitcast.v2i32.v4{element}", {"input": pair}))
            self._shuffle(
                element,
                4,
                pairs,
                tuple(2 * i for i in range(self.lanes)),
                result=result,
            )


def recipe_result_type(descriptor: Descriptor) -> ResultTypeBinding:
    # A fixed SPIR-V result has the same semantic type in source lowering and
    # readable assembly. Losing that type on temporaries prevents ordinary CSE
    # from sharing otherwise identical source and recipe computations.
    (form,) = descriptor.asm_forms
    if not form.result_value_types or form.result_value_types[0] is None:
        return DescriptorResultType()
    (value_type,) = form.result_value_types
    element = scalar_type_name(value_type.element_type)
    if value_type.vector_lane_count:
        return Vector(element, lanes=value_type.vector_lane_count)
    return Scalar(element)


def logical_core_descriptor(key: str) -> Descriptor:
    return descriptor_by_key(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET, key)


_WORD_REPARTITIONS = frozenset(
    (case.source.suffix, case.result.suffix)
    for case in ORDINARY_VECTOR_BIT_LAYOUT_DIRECT_CASES
    if case.source.total_bit_width == 32
    and {case.source.lane_count, case.result.lane_count} == {2, 4}
)


def vector_bitcast_emits(
    source_suffix: str, result_suffix: str, source: ValueRef, result: ValueRef
) -> tuple[EmitDescriptorOp, ...]:
    # Packed byte ALU and dot operations consume an i32. Expose the same
    # word when repartitioning it between bytes and halfwords so adjacent
    # inverse bitcasts fold without unpacking and permuting individual lanes.
    recipe = IntegerRecipe(32, 1)
    if (source_suffix, result_suffix) in _WORD_REPARTITIONS:
        source = recipe.emit(f"bitcast.{source_suffix}.i32", {"input": source})
        source_suffix = "i32"
    recipe.emit(
        f"bitcast.{source_suffix}.{result_suffix}", {"input": source}, result=result
    )
    return tuple(recipe.emits)


def descriptor_feature_guards(*descriptors: Descriptor) -> tuple[Guard, ...]:
    guards: list[Guard] = []
    seen_keys: set[str] = set()
    for descriptor in descriptors:
        if not descriptor.feature_mask_words or descriptor.key in seen_keys:
            continue
        seen_keys.add(descriptor.key)
        guards.append(Guard.descriptor_available(descriptor))
    return tuple(guards)


def float_narrowing_descriptors(
    integer_element: str, float_element: str, *, lanes: int = 1
) -> FloatNarrowingDescriptors:
    """Returns the same-width SPIR-V descriptors for exact float narrowing."""
    # Every comparison operand is nonnegative, so signed comparisons avoid
    # introducing integer-view bitcasts while preserving numeric ordering.
    prefix = "" if lanes == 1 else f"v{lanes}"
    integer_suffix = prefix + integer_element
    float_suffix = prefix + float_element
    integer_descriptors = IntegerNarrowingDescriptors(
        integer_bit_width=int(integer_element.removeprefix("i")),
        integer_constant=logical_core_descriptor(
            f"spirv.op_constant.{integer_element}"
        ),
        integer_splat=(
            logical_core_descriptor(f"spirv.op_composite_construct.{integer_suffix}")
            if lanes != 1
            else None
        ),
        integer_add=logical_core_descriptor(f"spirv.op_iadd.{integer_suffix}"),
        integer_subtract=logical_core_descriptor(f"spirv.op_isub.{integer_suffix}"),
        integer_shift_left=logical_core_descriptor(
            f"spirv.op_shift_left_logical.{integer_suffix}"
        ),
        integer_shift_right_logical=logical_core_descriptor(
            f"spirv.op_shift_right_logical.{integer_suffix}"
        ),
        integer_bitwise_and=logical_core_descriptor(
            f"spirv.op_bitwise_and.{integer_suffix}"
        ),
        integer_bitwise_or=logical_core_descriptor(
            f"spirv.op_bitwise_or.{integer_suffix}"
        ),
        integer_less_than_nonnegative=logical_core_descriptor(
            f"spirv.op_s_less_than.{integer_suffix}"
        ),
        integer_greater_than_equal_nonnegative=logical_core_descriptor(
            f"spirv.op_s_greater_than_equal.{integer_suffix}"
        ),
        integer_greater_than_nonnegative=logical_core_descriptor(
            f"spirv.op_s_greater_than.{integer_suffix}"
        ),
        integer_select=logical_core_descriptor(f"spirv.op_select.{integer_suffix}"),
    )
    return FloatNarrowingDescriptors(
        integer=integer_descriptors,
        float_constant=logical_core_descriptor(f"spirv.op_constant.{float_element}"),
        float_add=logical_core_descriptor(f"spirv.op_fadd.{float_suffix}"),
        reinterpret_float_as_integer=logical_core_descriptor(
            f"spirv.op_bitcast.{float_suffix}.{integer_suffix}"
        ),
        reinterpret_integer_as_float=logical_core_descriptor(
            f"spirv.op_bitcast.{integer_suffix}.{float_suffix}"
        ),
    )


def emit_descriptor_op(
    *,
    descriptor: Descriptor,
    operands: dict[str, ValueRef] | None = None,
    results: dict[str, ValueRef] | None = None,
    result_types: dict[str, ResultTypeBinding] | None = None,
    immediates: dict[str, AttrProject | SourceMemoryProject | SourceOpProject | int]
    | None = None,
    source_memory: SourceMemoryConstraint | None = None,
    source_memory_address_materializer: SourceMemoryAddressMaterializer | None = None,
) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands={} if operands is None else operands,
        results={} if results is None else results,
        result_types=result_types,
        immediates={} if immediates is None else immediates,
        form=DescriptorEmitForm.OP,
        source_memory=source_memory,
        source_memory_address_materializer=source_memory_address_materializer,
    )
