# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source, type, and descriptor bindings for target-Low rules."""

from __future__ import annotations

import struct
from collections.abc import Collection, Mapping, Sequence

from loom.dsl import ATTR_TYPE_FLAGS, Op
from loom.target.contracts.emits import (
    DescriptorEmitForm,
    DescriptorResultType,
    EmitDescriptorOp,
)
from loom.target.contracts.guards import Guard, GuardKind
from loom.target.contracts.immediates import (
    SourceMemoryProject,
    SourceMemoryProjectKind,
    SourceOpProject,
    SourceOpProjectKind,
)
from loom.target.contracts.kinds import SourceValueKind
from loom.target.contracts.lower_rule_tables import (
    LowerAttrCopy,
    LowerAttrCopyKind,
    LowerEmitKind,
    LowerTiedResult,
    LowerValueRef,
)
from loom.target.contracts.patterns import TypePattern
from loom.target.contracts.source import ValueRef
from loom.target.low_descriptors import (
    ConstraintKind,
    Descriptor,
    DescriptorOpKind,
    OperandRole,
)


def _f64_bits(value: float) -> int:
    return int.from_bytes(struct.pack("<d", value), byteorder="little", signed=False)


def _static_byte_offset_mask(emit: EmitDescriptorOp) -> int:
    """Collects the low displacement bits required by stepped immediates."""
    if not isinstance(emit.immediates, Mapping):
        return 0
    mask = 0
    for immediate in emit.descriptor.immediates:
        project = emit.immediates.get(immediate.field_name)
        step = immediate.value_step
        if step == 1 or not isinstance(project, SourceMemoryProject):
            continue
        if (
            project.kind
            not in (
                SourceMemoryProjectKind.STATIC_BYTE_OFFSET,
                SourceMemoryProjectKind.STATIC_BYTE_OFFSET_PLUS_LITERAL,
            )
            or not 1 <= step <= 256
            or step & (step - 1)
            or project.literal_i64 % step
        ):
            raise ValueError(
                f"{emit.descriptor.key}: cannot encode the step of "
                f"'{immediate.field_name}' as a byte displacement mask"
            )
        mask |= step - 1
    return mask


def _lower_source_memory_project(
    target_name: str,
    project: SourceMemoryProject,
) -> LowerAttrCopy:
    if project.kind == SourceMemoryProjectKind.STATIC_BYTE_OFFSET:
        kind = LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET
    elif project.kind == SourceMemoryProjectKind.STATIC_BYTE_OFFSET_PLUS_LITERAL:
        kind = LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_PLUS_LITERAL
    elif project.kind == SourceMemoryProjectKind.STATIC_BYTE_OFFSET_QUOTIENT:
        kind = LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_QUOTIENT
    elif project.kind == SourceMemoryProjectKind.STATIC_BYTE_OFFSET_REMAINDER:
        kind = LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_REMAINDER
    elif project.kind == SourceMemoryProjectKind.DYNAMIC_BYTE_STRIDE:
        kind = LowerAttrCopyKind.SOURCE_MEMORY_DYNAMIC_BYTE_STRIDE
    elif project.kind == SourceMemoryProjectKind.MINIMUM_ALIGNMENT_LOG2:
        kind = LowerAttrCopyKind.SOURCE_MEMORY_MINIMUM_ALIGNMENT_LOG2
    else:
        raise ValueError(
            "source-memory immediate projection "
            f"'{project.kind.value}' is not representable by generated "
            "lower rules yet"
        )
    return LowerAttrCopy(
        kind=kind,
        target_name=target_name,
        dynamic_term_index=project.dynamic_term_index,
        literal_i64=(
            project.literal_i64
            if project.kind
            in (
                SourceMemoryProjectKind.STATIC_BYTE_OFFSET_PLUS_LITERAL,
                SourceMemoryProjectKind.MINIMUM_ALIGNMENT_LOG2,
            )
            else project.divisor
        ),
    )


def _lower_source_op_project(
    source_op: Op,
    target_name: str,
    project: SourceOpProject,
) -> LowerAttrCopy:
    if project.kind == SourceOpProjectKind.INSTANCE_FLAGS:
        return LowerAttrCopy(
            kind=LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAGS,
            target_name=target_name,
            literal_i64=project.flag_mask,
        )
    if project.kind == SourceOpProjectKind.INSTANCE_FLAG:
        attr = source_op.attr(project.field or "")
        if attr is None or attr.enum_def is None or project.enum_keyword is None:
            raise ValueError(
                f"{source_op.name}: instance-flag projection needs an enum keyword"
            )
        return LowerAttrCopy(
            kind=LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAG,
            target_name=target_name,
            literal_i64=attr.enum_def.case(project.enum_keyword).value,
        )
    raise ValueError(
        f"{source_op.name}: immediate projection '{project.kind.value}' is "
        "not representable by generated lower rules yet"
    )


def _lower_emit_kind(
    source_op: Op,
    emit: EmitDescriptorOp,
    type_patterns_by_source_node: dict[
        int,
        dict[tuple[str, int], TypePattern],
    ],
    source_node_ordinals: Mapping[str, int],
    source_ops: Mapping[str, Op],
) -> LowerEmitKind:
    if emit.form == DescriptorEmitForm.OP:
        return LowerEmitKind.DESCRIPTOR_OP
    if emit.form == DescriptorEmitForm.CONST:
        return LowerEmitKind.DESCRIPTOR_CONST
    if emit.form in (
        DescriptorEmitForm.RESTORED_CONST,
        DescriptorEmitForm.POST_INCREMENT_ADDRESS,
    ):
        return LowerEmitKind.DESCRIPTOR_LOOP_FEEDBACK
    if emit.form == DescriptorEmitForm.COND_BR:
        return LowerEmitKind.DESCRIPTOR_COND_BR
    if emit.form == DescriptorEmitForm.FIRST_LANE:
        return LowerEmitKind.DESCRIPTOR_OP_FIRST_LANE
    if emit.form == DescriptorEmitForm.PER_LANE:
        return LowerEmitKind.DESCRIPTOR_OP_PER_LANE
    if emit.form == DescriptorEmitForm.PER_LANE_SEQUENCE:
        return LowerEmitKind.DESCRIPTOR_OP_PER_LANE_SEQUENCE
    if emit.form == DescriptorEmitForm.ACCUMULATE_LANES:
        return LowerEmitKind.DESCRIPTOR_OP_ACCUMULATE_LANES

    if emit.descriptor.op_kind is DescriptorOpKind.CONST:
        return LowerEmitKind.DESCRIPTOR_CONST
    if emit.descriptor.op_kind is DescriptorOpKind.COND_BR:
        return LowerEmitKind.DESCRIPTOR_COND_BR

    result_bindings = (
        emit.result_types
        if emit.result_types is not None
        else (emit.results if emit.results is not None else {})
    )
    vector_result_lanes: int | None = None
    for descriptor_operand in emit.descriptor.operands:
        if not _descriptor_operand_is_output(descriptor_operand.role):
            continue
        result_type_binding = result_bindings.get(descriptor_operand.field_name)
        if result_type_binding is None:
            continue
        if isinstance(result_type_binding, TypePattern):
            result_type = result_type_binding
        elif isinstance(result_type_binding, DescriptorResultType):
            return LowerEmitKind.DESCRIPTOR_OP
        else:
            source_node_index = source_node_ordinals[result_type_binding.source_node]
            referenced_op = source_ops[result_type_binding.source_node]
            result_type = _require_type_pattern(
                referenced_op,
                result_type_binding,
                type_patterns_by_source_node[source_node_index],
            )
        if result_type.kind != "vector":
            return LowerEmitKind.DESCRIPTOR_OP
        vector_result_lanes = result_type.lanes
        if vector_result_lanes is None:
            raise ValueError(
                f"{source_op.name}: per-lane descriptor emits require a "
                "static vector lane count"
            )
        if descriptor_operand.unit_count == 1:
            return LowerEmitKind.DESCRIPTOR_OP_PER_LANE
    return LowerEmitKind.DESCRIPTOR_OP


def _require_type_pattern(
    source_op: Op,
    value_ref: ValueRef,
    type_patterns_by_value: dict[tuple[str, int], TypePattern],
) -> TypePattern:
    type_pattern = type_patterns_by_value.get((value_ref.field, value_ref.element))
    if type_pattern is None:
        field_name = (
            f"{value_ref.field}[{value_ref.element}]"
            if value_ref.element
            else value_ref.field
        )
        raise ValueError(
            f"{source_op.name}: descriptor emit field '{field_name}' needs a "
            "value_type guard"
        )
    return type_pattern


def _require_exact_result_type_pattern(
    source_op: Op,
    descriptor_field: str,
    type_pattern: TypePattern,
) -> None:
    if type_pattern.kind in {"buffer", "view"}:
        raise ValueError(
            f"{source_op.name}: descriptor emit result type pattern for "
            f"'{descriptor_field}' cannot synthesize {type_pattern.kind} types"
        )
    if len(type_pattern.elements) != 1:
        raise ValueError(
            f"{source_op.name}: descriptor emit result type pattern for "
            f"'{descriptor_field}' must select exactly one scalar element"
        )
    if type_pattern.kind == "vector" and type_pattern.lanes is None:
        raise ValueError(
            f"{source_op.name}: descriptor emit result type pattern for "
            f"'{descriptor_field}' must have an exact vector lane count"
        )


def _value_ref_for_source_field(
    source_op: Op,
    field: str,
    *,
    element: int = 0,
) -> ValueRef:
    if source_op.operand(field) is not None:
        return ValueRef.operand(field, element=element)
    if source_op.result(field) is not None:
        return ValueRef.result(field, element=element)
    raise ValueError(f"{source_op.name}: source field '{field}' is not a value")


def _lower_value_ref(
    source_op: Op,
    value_ref: ValueRef,
    temporary_ordinals: Mapping[str, int],
    *,
    source_node_index: int = 0,
    materializer_ordinals: Mapping[str, int],
) -> LowerValueRef:
    materializer_index = 0
    if value_ref.materializer is not None:
        materializer_index = materializer_ordinals.get(value_ref.materializer, 0)
        if materializer_index == 0:
            raise ValueError(
                f"{source_op.name}: source value field '{value_ref.field}' "
                f"references unknown materializer '{value_ref.materializer}'"
            )
    return LowerValueRef(
        kind=value_ref.kind,
        index=_source_value_index(source_op, value_ref, temporary_ordinals),
        source_node_index=source_node_index,
        element_index=(
            value_ref.element
            if value_ref.kind
            in (
                SourceValueKind.OPERAND,
                SourceValueKind.RESULT,
                SourceValueKind.EXACT_LANE_ORIGIN_OPERAND,
                SourceValueKind.EXACT_UNIFORM_ELEMENT_ORIGIN_OPERAND,
                SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND,
            )
            else 0
        ),
        materializer_index=materializer_index,
    )


def _source_value_index(
    source_op: Op,
    value_ref: ValueRef,
    temporary_ordinals: Mapping[str, int],
) -> int:
    if value_ref.kind in (
        SourceValueKind.OPERAND,
        SourceValueKind.EXACT_LANE_ORIGIN_OPERAND,
        SourceValueKind.EXACT_UNIFORM_ELEMENT_ORIGIN_OPERAND,
        SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND,
    ):
        operand = source_op.operand(value_ref.field)
        if operand is not None:
            return source_op.operands.index(operand)
    if value_ref.kind == SourceValueKind.RESULT:
        result = source_op.result(value_ref.field)
        if result is not None:
            return source_op.results.index(result)
    if value_ref.kind == SourceValueKind.TEMPORARY:
        ordinal = temporary_ordinals.get(value_ref.field)
        if ordinal is not None:
            return ordinal
    if value_ref.kind in (
        SourceValueKind.SOURCE_MEMORY_DYNAMIC_TERM,
        SourceValueKind.SOURCE_MEMORY_ELEMENT_STRIDE,
    ):
        return value_ref.element
    if value_ref.kind in (
        SourceValueKind.SOURCE_MEMORY_DYNAMIC_BYTE_OFFSET,
        SourceValueKind.SOURCE_MEMORY_BYTE_OFFSET,
        SourceValueKind.SOURCE_MEMORY_ADDRESS,
        SourceValueKind.SOURCE_MEMORY_ROOT,
    ):
        return 0
    raise ValueError(f"source value field '{value_ref.field}' is not declared")


def _source_attr_index(source_op: Op, field: str) -> int:
    attr = source_op.attr(field)
    if attr is None:
        raise ValueError(f"{source_op.name}: source field '{field}' is not an attr")
    if attr.attr_type == ATTR_TYPE_FLAGS:
        raise ValueError(
            f"{source_op.name}: source field '{field}' is stored in instance flags"
        )
    return [
        candidate
        for candidate in source_op.attrs
        if candidate.attr_type != ATTR_TYPE_FLAGS
    ].index(attr)


def _source_operand_index(source_op: Op, field: str) -> int:
    operand = source_op.operand(field)
    if operand is None:
        raise ValueError(f"{source_op.name}: source field '{field}' is not an operand")
    return source_op.operands.index(operand)


def _operand_segment_counts(
    source_op: Op,
    guards: Sequence[Guard],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for guard in guards:
        if guard.kind != GuardKind.OPERAND_SEGMENT_COUNT:
            continue
        if guard.count is None:
            raise ValueError(
                f"{source_op.name}: operand-segment-count guard needs a count"
            )
        previous_count = counts.get(guard.field)
        if previous_count is not None:
            raise ValueError(
                f"{source_op.name}: variadic operand '{guard.field}' has "
                "multiple operand_segment_count guards"
            )
        counts[guard.field] = guard.count
    return counts


def _order_operand_segment_guards(
    source_op: Op,
    guards: Sequence[Guard],
) -> tuple[Guard, ...]:
    """Orders each variadic arity guard before its first dereference."""
    ordered_guards = list(guards)
    for segment_guard in guards:
        if segment_guard.kind != GuardKind.OPERAND_SEGMENT_COUNT:
            continue
        segment_guard_index = next(
            index
            for index, candidate in enumerate(ordered_guards)
            if candidate is segment_guard
        )
        first_reference_index = next(
            (
                index
                for index, candidate in enumerate(ordered_guards)
                if candidate.kind != GuardKind.OPERAND_SEGMENT_COUNT
                and any(
                    field == segment_guard.field
                    for field in (candidate.field, candidate.other_field)
                )
            ),
            None,
        )
        if (
            first_reference_index is not None
            and first_reference_index < segment_guard_index
        ):
            ordered_guards.pop(segment_guard_index)
            ordered_guards.insert(first_reference_index, segment_guard)
    return tuple(ordered_guards)


def _descriptor_operand_is_input(role: OperandRole) -> bool:
    return role in (
        OperandRole.OPERAND,
        OperandRole.OPERAND_RESULT,
        OperandRole.PREDICATE,
        OperandRole.RESOURCE,
    )


def _descriptor_operand_is_output(role: OperandRole) -> bool:
    return role in (OperandRole.RESULT, OperandRole.OPERAND_RESULT)


def _lower_descriptor_ties(
    descriptor: Descriptor,
    operand_ordinals_by_descriptor_field: Mapping[str, int],
    transferred_descriptor_fields: Collection[str],
) -> tuple[tuple[LowerTiedResult, ...], int]:
    result_ordinals_by_descriptor_index: dict[int, int] = {}
    operand_ordinals_by_descriptor_index: dict[int, int] = {}
    result_ordinal = 0
    for descriptor_index, descriptor_operand in enumerate(descriptor.operands):
        if _descriptor_operand_is_output(descriptor_operand.role):
            result_ordinals_by_descriptor_index[descriptor_index] = result_ordinal
            result_ordinal += 1
        if _descriptor_operand_is_input(descriptor_operand.role):
            operand_ordinal = operand_ordinals_by_descriptor_field.get(
                descriptor_operand.field_name
            )
            if operand_ordinal is not None:
                operand_ordinals_by_descriptor_index[descriptor_index] = operand_ordinal

    tied_results: list[LowerTiedResult] = []
    copy_operand_mask = 0
    transferred_operand_ordinals = {
        operand_ordinals_by_descriptor_field[field]
        for field in transferred_descriptor_fields
    }
    for constraint in descriptor.constraints:
        if constraint.kind not in (ConstraintKind.TIED, ConstraintKind.DESTRUCTIVE):
            continue
        if constraint.rhs_operand_index is None:
            raise ValueError(
                f"descriptor '{descriptor.key}' constraint needs a rhs operand"
            )
        try:
            result_index = result_ordinals_by_descriptor_index[
                constraint.lhs_operand_index
            ]
            operand_index = operand_ordinals_by_descriptor_index[
                constraint.rhs_operand_index
            ]
        except KeyError as exc:
            raise ValueError(
                f"descriptor '{descriptor.key}' constraint references an "
                "unbound result or operand"
            ) from exc
        if constraint.kind is ConstraintKind.TIED:
            tied_results.append(
                LowerTiedResult(
                    result_index=result_index,
                    operand_index=operand_index,
                )
            )
        elif operand_index not in transferred_operand_ordinals:
            copy_operand_mask |= 1 << operand_index
    return tuple(tied_results), copy_operand_mask


def _lower_explicit_copy_operand_mask(
    source_op: Op,
    emit: EmitDescriptorOp,
    operand_ordinals_by_descriptor_field: Mapping[str, int],
) -> int:
    copy_operand_mask = 0
    for descriptor_field in emit.copy_operands:
        try:
            operand_index = operand_ordinals_by_descriptor_field[descriptor_field]
        except KeyError as exc:
            raise ValueError(
                f"{source_op.name}: copied descriptor operand "
                f"'{descriptor_field}' is not emitted"
            ) from exc
        copy_operand_mask |= 1 << operand_index
    return copy_operand_mask
