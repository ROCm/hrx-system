# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""C row emitters for generated lower-rule tables."""

from __future__ import annotations

from collections.abc import Mapping

from loom.dsl import EncodingOperandSummaryDef
from loom.gen.support.c import c_i64_literal as _c_i64_literal
from loom.gen.target.contracts import lower_rule_spelling
from loom.target.contracts import (
    LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS,
    LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN,
    LOWER_RULE_FLAG_CONTRACT_ONLY,
    LOWER_RULE_FLAG_NONLOCAL_SOURCE_GRAPH,
    LOWER_RULE_FLAG_ORDINAL_VALUE_ALIAS,
    LOWER_RULE_PRIORITY_SHIFT,
    LOWER_SOURCE_MEMORY_NONE,
    CompiledLowerRuleSet,
    ContractFragment,
    DescriptorOperandMaterialization,
    GuardKind,
    LowerAttrCopy,
    LowerAttrCopyKind,
    LowerDiagnostic,
    LowerDiagnosticParam,
    LowerEmit,
    LowerEmitKind,
    LowerGuard,
    LowerRule,
    LowerRuleSpan,
    LowerSourceMemory,
    LowerSourceNode,
    LowerTiedResult,
    LowerValueRef,
    SourceMemoryAddressMaterializer,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryIntegerConversion,
    SourceMemoryRejectionReason,
    SourceNodeRelation,
    TypePattern,
)
from loom.target.contracts.diagnostics import DiagnosticParamKind
from loom.target.contracts.guards import FLOAT_CLASS_GUARD_PROPERTIES
from loom.target.low_descriptors import Descriptor, descriptor_stable_id

_GUARD_VALUE_REF_KINDS = frozenset(
    (
        GuardKind.VALUE_TYPE,
        GuardKind.VALUE_MATERIALIZABLE,
        GuardKind.LOW_VALUE_REGISTER_CLASS,
        GuardKind.LOW_VALUE_REPRESENTATION,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT,
        GuardKind.VALUE_STATIC_DIM0_MULTIPLE,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ,
        GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ,
        GuardKind.VALUE_SIGNED_BIT_COUNT,
        GuardKind.VALUE_UNSIGNED_BIT_COUNT,
        GuardKind.VALUE_DIVISIBLE_BY,
        GuardKind.VALUE_EXACT_I64,
        GuardKind.VALUE_NOT_EXACT_I64,
        GuardKind.VALUE_EXACT_POWER_OF_TWO_I64,
        GuardKind.VALUE_U32_DIVISOR_MAGIC_KIND,
        GuardKind.VALUE_I32_DIVISOR_MAGIC_KIND,
        GuardKind.VALUE_EXACT_FLOAT,
        GuardKind.VALUE_EXACT_FLOAT_TYPE,
        GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS,
        GuardKind.VALUE_EXACT_POWER_OF_TWO_FLOAT,
        GuardKind.VALUE_NOT_NAN,
        GuardKind.VALUE_NOT_INF,
        GuardKind.VALUE_POSITIVE_NORMAL_FINITE,
        GuardKind.VALUE_NOT_SUBNORMAL_OR_INSTANCE_FLAGS_HAS_ALL,
        GuardKind.VALUE_I64_RANGE,
        GuardKind.VALUE_I64_RANGE_LE,
        GuardKind.VALUE_I64_RANGE_GE,
        GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE,
        GuardKind.VALUE_FLOAT_EQUALS,
        GuardKind.VALUE_STORAGE_ELEMENT_FORMAT,
        GuardKind.VALUE_STORAGE_OPERAND_SCHEMA,
        GuardKind.VALUE_MEMORY_SPACE,
        GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
        GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
        GuardKind.VALUE_NO_USES,
        GuardKind.VALUE_LOOP_CARRIED,
        GuardKind.VALUE_NO_STORAGE_SCHEMA,
        GuardKind.VALUE_NO_USES_AFTER,
        GuardKind.VECTOR_EXTRACT_SHAPE,
    )
)

_GUARD_OTHER_VALUE_REF_KINDS = frozenset(
    (
        GuardKind.VALUE_U32_DIVISOR_MAGIC_KIND,
        GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ,
        GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ,
        GuardKind.VALUE_I64_RANGE_LE,
        GuardKind.VALUE_I64_RANGE_GE,
        GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
        GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
        GuardKind.VECTOR_EXTRACT_SHAPE,
    )
)

_LOWER_RULE_FLAG_WIDE_PRIMARY_EMIT = 1 << 3
_LOWER_RULE_PRIMARY_EMIT_ORDINAL_MAX = 0xFE
LOWER_RULE_REPORT_KEY_ORDINAL_MAX = 0xFE
_EMIT_REF_STORAGE_BIT_COUNT = 24

_GUARD_NO_PAYLOAD_KINDS = frozenset(
    (
        GuardKind.TARGET_WHOLE_SUBGROUP,
        GuardKind.TARGET_CONTIGUOUS_SUBGROUP_CLUSTER,
        GuardKind.VALUE_TYPE,
        GuardKind.ATTR_KIND,
        GuardKind.DESCRIPTOR_AVAILABLE,
        GuardKind.VALUE_MATERIALIZABLE,
        GuardKind.LOW_VALUE_REGISTER_CLASS,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ,
        GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ,
        GuardKind.VALUE_EXACT_I64,
        GuardKind.VALUE_NOT_EXACT_I64,
        GuardKind.VALUE_EXACT_FLOAT,
        GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS,
        *FLOAT_CLASS_GUARD_PROPERTIES,
        GuardKind.VALUE_POSITIVE_NORMAL_FINITE,
        GuardKind.VALUE_I64_RANGE_LE,
        GuardKind.VALUE_I64_RANGE_GE,
        GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE,
        GuardKind.VALUE_STORAGE_OPERAND_SCHEMA,
        GuardKind.VALUE_NO_USES,
        GuardKind.VALUE_LOOP_CARRIED,
        GuardKind.VALUE_NO_STORAGE_SCHEMA,
        GuardKind.VALUE_NO_USES_AFTER,
        GuardKind.VECTOR_EXTRACT_SHAPE,
    )
)

_ATTR_COPY_VALUE_REF_KINDS = frozenset(
    (
        LowerAttrCopyKind.VALUE_EXACT_I64,
        LowerAttrCopyKind.VALUE_EXACT_I64_I32_WORD,
        LowerAttrCopyKind.VALUE_EXACT_I64_NEGATE,
        LowerAttrCopyKind.VALUE_EXACT_I64_LOG2,
        LowerAttrCopyKind.VALUE_EXACT_I64_MINUS_ONE,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_MULTIPLIER,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_SHIFT,
        LowerAttrCopyKind.VALUE_I32_DIVISOR_MAGIC_MULTIPLIER,
        LowerAttrCopyKind.VALUE_I32_DIVISOR_MAGIC_SHIFT,
        LowerAttrCopyKind.VALUE_I32_AS_U32_BITS,
        LowerAttrCopyKind.VALUE_FLOAT_BITS,
        LowerAttrCopyKind.VALUE_FLOAT_AS_F32_I32,
        LowerAttrCopyKind.VALUE_FLOAT_AS_F64_I64,
        LowerAttrCopyKind.VALUE_FLOAT_AS_F64_I32_WORD,
        LowerAttrCopyKind.VALUE_FLOAT_POWER_OF_TWO_EXPONENT,
        LowerAttrCopyKind.VALUE_FLOAT_POWER_OF_TWO_NEGATED_EXPONENT,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_LITERAL_MINUS_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_LOW_BITS_MASK,
    )
)

_ATTR_COPY_SOURCE_ATTR_KINDS = frozenset(
    (
        LowerAttrCopyKind.DIRECT,
        LowerAttrCopyKind.FLOAT_BITS,
        LowerAttrCopyKind.ENUM_ORDINAL,
        LowerAttrCopyKind.ENUM_REMAP,
        LowerAttrCopyKind.I64_LOG2,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
        LowerAttrCopyKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_QUOTIENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_REMAINDER,
        LowerAttrCopyKind.I64_ARRAY_PACK_ELEMENTS,
        LowerAttrCopyKind.ATTRS_PACK_CONSECUTIVE,
        LowerAttrCopyKind.I64_ARRAY_LANE_BYTE,
        LowerAttrCopyKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_ELEMENTS,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_BYTE_WORDS,
        LowerAttrCopyKind.I64_LOW_BIT_MASK,
        LowerAttrCopyKind.I64_SHIFTED_LOW_BIT_MASK,
        LowerAttrCopyKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK,
        LowerAttrCopyKind.I64_LITERAL_MINUS_ATTR,
        LowerAttrCopyKind.I64_LITERAL_MINUS_ATTRS,
        LowerAttrCopyKind.I64_ATTR_MINUS_LITERAL,
    )
)


def guard_uses_value_ref(kind: GuardKind) -> bool:
    return kind in _GUARD_VALUE_REF_KINDS


def guard_uses_other_value_ref(kind: GuardKind) -> bool:
    return kind in _GUARD_OTHER_VALUE_REF_KINDS


def attr_copy_uses_value_ref(kind: LowerAttrCopyKind) -> bool:
    return kind in _ATTR_COPY_VALUE_REF_KINDS


def attr_copy_uses_source_attr(kind: LowerAttrCopyKind) -> bool:
    return kind in _ATTR_COPY_SOURCE_ATTR_KINDS


def attr_copy_uses_other_value_ref(kind: LowerAttrCopyKind) -> bool:
    return kind in (
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_MULTIPLIER,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_SHIFT,
    )


def diagnostic_has_implicit_target_context(row: LowerDiagnostic) -> bool:
    """Returns whether a diagnostic carries authored target context."""

    return row.target_context_param_count != 0


def diagnostic_stored_params(
    row: LowerDiagnostic,
) -> tuple[LowerDiagnosticParam, ...]:
    """Returns parameter rows that must be stored in the generated C table."""

    if not diagnostic_has_implicit_target_context(row):
        return row.params
    return row.params[row.target_context_param_count :]


def emit_optional_array(
    name: str,
    c_type: str,
    rows: list[list[str]],
) -> list[str]:
    if not rows:
        return []
    lines = [f"static const {c_type} {name}[] = {{"]
    for row in rows:
        lines.append("    {")
        lines.extend(f"        {field}," for field in row)
        lines.append("    },")
    lines.extend(["};", ""])
    return lines


def emit_optional_value_array(
    name: str,
    c_type: str,
    values: list[str],
) -> list[str]:
    if not values:
        return []
    lines = [f"static const {c_type} {name}[] = {{"]
    lines.extend(f"    {value}," for value in values)
    lines.extend(["};", ""])
    return lines


def _append_field(
    fields: list[str],
    name: str,
    value: str | int,
    *,
    always: bool = False,
    default: str = "0",
) -> None:
    value_string = str(value)
    if always or value_string != default:
        fields.append(f".{name} = {value_string}")


def value_ref_row(row: LowerValueRef) -> list[str]:
    fields: list[str] = []
    _append_field(
        fields,
        "kind",
        lower_rule_spelling.VALUE_REF_KIND_C_NAMES[row.kind],
        always=True,
    )
    _append_field(fields, "source_node_index", row.source_node_index)
    _append_field(fields, "index", row.index, always=True)
    _append_field(fields, "element_index", row.element_index)
    _append_field(fields, "materializer_index", row.materializer_index)
    return fields


def source_node_row(row: LowerSourceNode) -> list[str]:
    fields: list[str] = []
    relation_names = {
        SourceNodeRelation.ADJACENT_UNIQUE_USER: ("LOOM_LOW_LOWER_SOURCE_NODE_ADJACENT_UNIQUE_USER"),
        SourceNodeRelation.ADJACENT_DEFINITION: ("LOOM_LOW_LOWER_SOURCE_NODE_ADJACENT_DEFINITION"),
        SourceNodeRelation.EXCLUSIVE_USER: ("LOOM_LOW_LOWER_SOURCE_NODE_EXCLUSIVE_USER"),
        SourceNodeRelation.EXCLUSIVE_DEFINITION: ("LOOM_LOW_LOWER_SOURCE_NODE_EXCLUSIVE_DEFINITION"),
    }
    _append_field(fields, "relation", relation_names[row.relation], always=True)
    _append_field(
        fields,
        "source_op_kind",
        lower_rule_spelling.op_c_name(row.source_op),
        always=True,
    )
    _append_field(
        fields,
        "parent_node_index",
        row.parent_node_index,
        always=True,
    )
    _append_field(
        fields,
        "parent_value_ref_index",
        row.parent_value_ref_index,
        always=True,
    )
    _append_field(
        fields,
        "node_value_ref_index",
        row.node_value_ref_index,
        always=True,
    )
    if row.guard_count:
        _append_field(fields, "guard_start", row.guard_start, always=True)
        _append_field(fields, "guard_count", row.guard_count, always=True)
    return fields


def source_memory_row(
    row: LowerSourceMemory,
    *,
    shape_index: int,
    byte_offset_materializer_ordinal: int,
    address_materializer_ordinal: int,
    diagnostics_index: int,
) -> list[str]:
    if (row.byte_offset_materializer is None) != (byte_offset_materializer_ordinal == 0):
        raise ValueError("source-memory byte-offset materializer ordinal disagrees with its row")
    if (row.address_materializer is None) != (address_materializer_ordinal == 0):
        raise ValueError("source-memory address materializer ordinal disagrees with its row")
    constraint = row.constraint
    fields: list[str] = []
    flags: list[str] = []
    if constraint.dynamic_byte_stride is None:
        flags.append("LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_DYNAMIC_BYTE_STRIDE_ANY")
    if constraint.allow_dynamic_stride_values:
        flags.append("LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_DYNAMIC_STRIDE_VALUES")
    if constraint.preserve_source_index:
        flags.append("LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_PRESERVE_SOURCE_INDEX")
    if constraint.require_subgroup_uniform:
        flags.append("LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_SUBGROUP_UNIFORM")
    if constraint.reuse_view_base:
        flags.append("LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_REUSE_VIEW_BASE")
    if flags:
        _append_field(fields, "flags", " | ".join(flags))
    _append_field(
        fields,
        "operation_kind",
        lower_rule_spelling.SOURCE_MEMORY_OPERATION_C_NAMES[constraint.operation],
        always=True,
    )
    _append_field(
        fields,
        "root_kind",
        lower_rule_spelling.SOURCE_MEMORY_ROOT_KIND_C_NAMES[constraint.root_kind],
        default="LOOM_LOW_LOWER_SOURCE_MEMORY_ROOT_ANY",
    )
    _append_field(
        fields,
        "address_layout",
        lower_rule_spelling.SOURCE_MEMORY_ADDRESS_LAYOUT_C_NAMES[constraint.address_layout],
        default="LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_LAYOUT_ANY",
    )
    _append_field(
        fields,
        "memory_space_mask",
        lower_rule_spelling.memory_space_mask(constraint.memory_spaces),
        always=True,
    )
    _append_field(
        fields,
        "element_byte_count",
        constraint.element_byte_count,
        always=True,
    )
    _append_field(
        fields,
        "vector_lane_count",
        constraint.vector_lane_count or 0,
        always=True,
    )
    _append_field(fields, "shape_index", shape_index, always=True)
    _append_field(fields, "minimum_alignment", constraint.minimum_alignment)
    _append_field(fields, "static_byte_offset_mask", row.static_byte_offset_mask)
    _append_field(fields, "element_stride_unsigned_bit_count", constraint.element_stride_unsigned_bit_count)
    _append_field(
        fields,
        "dynamic_term_count",
        ("LOOM_LOW_LOWER_SOURCE_MEMORY_DYNAMIC_TERM_COUNT_ANY" if constraint.dynamic_term_count is None else constraint.dynamic_term_count),
    )
    _append_field(
        fields,
        "dynamic_term_count_minimum",
        constraint.dynamic_term_count_minimum,
    )
    _append_field(
        fields,
        "dynamic_view_base_term_count",
        ("LOOM_LOW_LOWER_SOURCE_MEMORY_DYNAMIC_VIEW_BASE_TERM_COUNT_ANY" if constraint.dynamic_view_base_term_count is None else constraint.dynamic_view_base_term_count),
        always=True,
    )
    _append_field(
        fields,
        "dynamic_index_source",
        lower_rule_spelling.SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_C_NAMES[constraint.dynamic_index_source],
        default="LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_NONE",
    )
    _append_field(
        fields,
        "byte_offset_bit_count",
        constraint.byte_offset_bit_count,
    )
    _append_field(
        fields,
        "shared_displacement_bit_count",
        constraint.shared_displacement_bit_count,
    )
    _append_field(
        fields,
        "dynamic_offset_unsigned_bit_count",
        constraint.dynamic_offset_unsigned_bit_count,
    )
    _append_field(
        fields,
        "byte_offset_materializer_ordinal",
        byte_offset_materializer_ordinal,
    )
    _append_field(
        fields,
        "address_materializer_ordinal",
        address_materializer_ordinal,
    )
    _append_field(fields, "diagnostics_index", diagnostics_index, always=True)
    return fields


def source_memory_shape(row: LowerSourceMemory) -> tuple[int, int, int, int]:
    constraint = row.constraint
    return (
        constraint.vector_lane_byte_stride,
        constraint.static_byte_offset_minimum,
        constraint.static_byte_offset_maximum,
        0 if constraint.dynamic_byte_stride is None else constraint.dynamic_byte_stride,
    )


def source_memory_shape_row(shape: tuple[int, int, int, int]) -> list[str]:
    return [
        f".vector_lane_byte_stride = {_c_i64_literal(shape[0])}",
        f".static_byte_offset_minimum = {_c_i64_literal(shape[1])}",
        f".static_byte_offset_maximum = {_c_i64_literal(shape[2])}",
        f".dynamic_byte_stride = {_c_i64_literal(shape[3])}",
    ]


def source_memory_diagnostic_indices(
    row: LowerSourceMemory,
) -> tuple[int, ...]:
    if len(row.rejection_diagnostic_indices) != len(SourceMemoryRejectionReason):
        raise ValueError("source-memory rejection diagnostic count disagrees with its reasons")
    return row.rejection_diagnostic_indices


def source_memory_diagnostics_row(
    indices: tuple[int, ...],
) -> list[str]:
    if len(indices) != len(SourceMemoryRejectionReason):
        raise ValueError("source-memory rejection diagnostic count disagrees with its reasons")
    return [
        f".rejection_diagnostic_indices[LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_{reason.name}] = " + lower_rule_spelling.diagnostic_index(index)
        for reason, index in zip(
            SourceMemoryRejectionReason,
            indices,
            strict=True,
        )
    ]


def source_memory_integer_conversions(
    descriptor_refs: Mapping[str, int],
    conversions: tuple[SourceMemoryIntegerConversion, ...],
    conversion_immediate_string_refs: Mapping[str, str],
) -> str:
    conversions_by_type = {conversion.source_type: conversion for conversion in conversions}
    conversion_rows = []
    for source_type in ("i1", "i8", "i16", "i32", "i64"):
        conversion = conversions_by_type.get(source_type)
        descriptor = conversion.descriptor if conversion is not None else None
        immediate = conversion.immediate if conversion is not None else None
        features = descriptor.feature_mask_words[0] if descriptor is not None and descriptor.feature_mask_words else 0
        conversion_rows.append(
            "{" + f".required_features = UINT64_C({features}), "
            f".immediate_value = {_c_i64_literal(immediate[1] if immediate is not None else 0)}, "
            f".immediate_string_ref = {conversion_immediate_string_refs.get(source_type, 'LOOM_STRING_REF_NONE')}, "
            f".descriptor_ref = {_descriptor_ref_index(descriptor_refs, descriptor)}, "
            f".input_count = {conversion.input_count if conversion is not None else 0}" + "}"
        )
    return ".integer_conversions = {" + ", ".join(conversion_rows) + "}"


def source_memory_byte_offset_materializer_row(
    descriptor_refs: Mapping[str, int],
    row: SourceMemoryByteOffsetMaterializer,
    *,
    immediate_string_ref: str,
    conversion_immediate_string_refs: Mapping[str, str],
) -> list[str]:
    increment_immediate_ordinal = "LOOM_LOW_ID_NONE"
    if row.increment is not None and row.increment_immediate is not None:
        increment_immediate_ordinal = str(next(index for index, immediate in enumerate(row.increment.immediates) if immediate.field_name == row.increment_immediate))
    return [
        source_memory_integer_conversions(descriptor_refs, row.integer_conversions, conversion_immediate_string_refs),
        f".constant_immediate_string_ref = {immediate_string_ref}",
        f".increment_immediate_ordinal = {increment_immediate_ordinal}",
        f".constant_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.constant)}",
        f".add_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.add)}",
        f".multiply_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.multiply)}",
        f".increment_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.increment)}",
        f".multiply_add_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.multiply_add)}",
        f".static_bias_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.static_bias)}",
        f".shift_left_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.shift_left)}",
    ]


def source_memory_address_materializer_row(
    descriptor_refs: Mapping[str, int],
    row: SourceMemoryAddressMaterializer,
    *,
    immediate_string_ref: str,
    conversion_index: int,
) -> list[str]:
    return [
        f".conversion_index = {conversion_index}",
        f".minimum_byte_offset = {_c_i64_literal(row.minimum_byte_offset)}",
        f".maximum_byte_offset = {_c_i64_literal(row.maximum_byte_offset)}",
        f".coordinate_unit_byte_count = {row.coordinate_unit_byte_count}",
        f".const_coordinate_immediate_string_ref = {immediate_string_ref}",
        f".const_coordinate_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.const_coordinate)}",
        f".add_coordinate_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.add_coordinate)}",
        f".add_coordinate_nuw_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.add_coordinate_nuw)}",
        f".mul_coordinate_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.mul_coordinate)}",
        f".shl_coordinate_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.shl_coordinate)}",
        f".index_to_coordinate_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.index_to_coordinate)}",
        f".address_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.address)}",
        f".advance_address_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.advance_address)}",
        f".address_to_base_descriptor_ref = {_descriptor_ref_index(descriptor_refs, row.address_to_base)}",
        f".base_kind = {lower_rule_spelling.SOURCE_MEMORY_ADDRESS_BASE_C_NAMES[row.base]}",
        f".coordinate_type = {lower_rule_spelling.SOURCE_MEMORY_ADDRESS_COORDINATE_TYPE_C_NAMES[row.coordinate_type]}",
    ]


def descriptor_ref_keys(table: CompiledLowerRuleSet, source_contract: ContractFragment) -> tuple[str, ...]:
    used_keys = {row.descriptor.key for row in table.guards if row.kind == GuardKind.DESCRIPTOR_AVAILABLE and row.descriptor is not None}
    used_keys.update(row.descriptor.key for row in table.emits if row.descriptor is not None)
    for row in table.source_memories:
        if row.byte_offset_materializer is not None:
            materializer = row.byte_offset_materializer
            used_keys.update(
                descriptor.key
                for descriptor in (
                    materializer.constant,
                    materializer.add,
                    materializer.multiply,
                    materializer.shift_left,
                    materializer.increment,
                    materializer.multiply_add,
                    materializer.static_bias,
                    *(conversion.descriptor for conversion in materializer.integer_conversions),
                )
                if descriptor is not None
            )
        if row.address_materializer is not None:
            materializer = row.address_materializer
            used_keys.update(
                descriptor.key
                for descriptor in (
                    materializer.const_coordinate,
                    materializer.add_coordinate,
                    materializer.add_coordinate_nuw,
                    materializer.mul_coordinate,
                    materializer.shl_coordinate,
                    materializer.index_to_coordinate,
                    materializer.address,
                    materializer.advance_address,
                    materializer.address_to_base,
                    *(conversion.descriptor for conversion in materializer.integer_conversions),
                )
                if descriptor is not None
            )
    return tuple(descriptor.key for descriptor in source_contract.descriptor_set.descriptors if descriptor.key in used_keys)


def descriptor_ref_row(key: str) -> list[str]:
    return [f".stable_id = UINT64_C(0x{descriptor_stable_id(key):016x})"]


def _descriptor_ref_index(descriptor_refs: Mapping[str, int], descriptor: Descriptor | None) -> int:
    if descriptor is None:
        return 0xFFFF
    return descriptor_refs[descriptor.key]


def _rule_flags_c_expression(flags: int) -> str:
    names = (
        (LOWER_RULE_FLAG_CONTRACT_ONLY, "LOOM_LOW_LOWER_RULE_FLAG_CONTRACT_ONLY"),
        (LOWER_RULE_FLAG_ORDINAL_VALUE_ALIAS, "LOOM_LOW_LOWER_RULE_FLAG_ORDINAL_VALUE_ALIAS"),
        (LOWER_RULE_FLAG_NONLOCAL_SOURCE_GRAPH, "LOOM_LOW_LOWER_RULE_FLAG_NONLOCAL_SOURCE_GRAPH"),
        (_LOWER_RULE_FLAG_WIDE_PRIMARY_EMIT, "LOOM_LOW_LOWER_RULE_FLAG_WIDE_PRIMARY_EMIT"),
    )
    parts = [name for mask, name in names if flags & mask]
    known_flags = sum(mask for mask, _ in names)
    priority = flags >> LOWER_RULE_PRIORITY_SHIFT
    if priority:
        parts.append(f"LOOM_LOW_LOWER_RULE_PRIORITY({priority})")
        known_flags |= 0xF << LOWER_RULE_PRIORITY_SHIFT
    remaining_flags = flags & ~known_flags
    if remaining_flags:
        parts.append(f"0x{remaining_flags:X}")
    return " | ".join(parts) if parts else "0"


def guard_row(
    descriptor_refs: Mapping[str, int],
    row: LowerGuard,
    *,
    storage_operand_schema_ordinals: Mapping[EncodingOperandSummaryDef, int] | None = None,
    payload_ordinal: int = 0,
) -> list[str]:
    fields: list[str] = []
    _append_field(fields, "kind", lower_rule_spelling.GUARD_KIND_C_NAMES[row.kind], always=True)

    if guard_uses_value_ref(row.kind):
        _append_field(
            fields,
            "selector.value.value_ref_index",
            row.value_ref_index,
            always=True,
        )
    if guard_uses_other_value_ref(row.kind):
        _append_field(
            fields,
            "selector.value.other_value_ref_index",
            row.other_value_ref_index,
            always=True,
        )

    if row.kind in (
        GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
        GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
        GuardKind.VECTOR_EXTRACT_SHAPE,
    ):
        _append_field(
            fields,
            "selector.value.parameter_index",
            row.attr_index,
            always=True,
        )
    elif row.kind in (
        GuardKind.ATTR_KIND,
        GuardKind.ENUM_ATTR_EQUALS,
        GuardKind.ENUM_ATTR_IN,
        GuardKind.I64_RANGE,
        GuardKind.I64_ATTRS_SUM_EQUALS,
        GuardKind.TARGET_WHOLE_SUBGROUP,
        GuardKind.TARGET_CONTIGUOUS_SUBGROUP_CLUSTER,
        GuardKind.OPERAND_SEGMENT_COUNT,
        GuardKind.OPERAND_SEGMENT_EXACT_BITS,
        GuardKind.I64_ARRAY_COUNT,
        GuardKind.I64_ARRAY_ELEMENT_RANGE,
        GuardKind.I64_ARRAY_ELEMENT_MULTIPLE,
        GuardKind.I64_ARRAY_ELEMENTS_RANGE,
    ):
        _append_field(
            fields,
            "selector.attribute.attr_index",
            row.attr_index,
            always=True,
        )

    if row.kind == GuardKind.VALUE_TYPE:
        _append_field(
            fields,
            "selector.value.parameter_index",
            row.type_pattern_index,
            always=True,
        )
    elif row.kind in (GuardKind.I64_ARRAY_ELEMENT_RANGE, GuardKind.I64_ARRAY_ELEMENT_MULTIPLE):
        _append_field(
            fields,
            "selector.attribute.element_index",
            row.u64,
            always=True,
        )
    elif row.kind in (
        GuardKind.I64_ATTRS_SUM_EQUALS,
        GuardKind.TARGET_WHOLE_SUBGROUP,
        GuardKind.TARGET_CONTIGUOUS_SUBGROUP_CLUSTER,
    ):
        _append_field(
            fields,
            "selector.attribute.other_attr_index",
            row.other_attr_index,
            always=True,
        )
    elif row.kind == GuardKind.VALUE_STORAGE_OPERAND_SCHEMA:
        if row.storage_operand_schema is None:
            raise ValueError("storage operand-schema guard is missing its schema")
        if storage_operand_schema_ordinals is None:
            raise ValueError("storage operand-schema guard is missing its table")
        _append_field(
            fields,
            "selector.value.parameter_index",
            storage_operand_schema_ordinals[row.storage_operand_schema],
            always=True,
        )
    if row.diagnostic_index != 0xFFFF:
        _append_field(
            fields,
            "diagnostic_index",
            lower_rule_spelling.diagnostic_index(row.diagnostic_index),
            always=True,
        )
    if row.kind == GuardKind.ATTR_KIND:
        _append_field(fields, "attr_kind", lower_rule_spelling.attr_kind_c_name(row.attr_kind), always=True)
    if row.kind == GuardKind.DESCRIPTOR_AVAILABLE:
        _append_field(
            fields,
            "selector.descriptor.descriptor_ref",
            _descriptor_ref_index(descriptor_refs, row.descriptor),
            always=True,
        )
    if row.kind in FLOAT_CLASS_GUARD_PROPERTIES:
        _append_field(fields, "selector.value.parameter_index", row.u64)
    elif row.kind == GuardKind.LOW_VALUE_REGISTER_CLASS:
        _append_field(
            fields,
            "selector.value.parameter_index",
            row.register_class_id,
            always=True,
        )
    if payload_ordinal:
        _append_field(fields, "payload_ordinal", payload_ordinal, always=True)
    return fields


def guard_payload_row(row: LowerGuard) -> list[str]:
    """Returns the kind-selected immediate payload stored outside a guard."""

    u64_payload: str | None = None
    if row.kind in (
        GuardKind.ENUM_ATTR_EQUALS,
        GuardKind.ENUM_ATTR_IN,
        GuardKind.OPERAND_SEGMENT_COUNT,
        GuardKind.OPERAND_SEGMENT_EXACT_BITS,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT,
        GuardKind.LOW_VALUE_REPRESENTATION,
        GuardKind.VALUE_STATIC_DIM0_MULTIPLE,
        GuardKind.I64_ARRAY_COUNT,
        GuardKind.VALUE_SIGNED_BIT_COUNT,
        GuardKind.VALUE_UNSIGNED_BIT_COUNT,
        GuardKind.VALUE_DIVISIBLE_BY,
        GuardKind.VALUE_U32_DIVISOR_MAGIC_KIND,
        GuardKind.VALUE_I32_DIVISOR_MAGIC_KIND,
        GuardKind.VALUE_FLOAT_EQUALS,
        GuardKind.INSTANCE_FLAGS_HAS_ALL,
        GuardKind.INSTANCE_FLAGS_HAS_NONE,
    ):
        u64_payload = lower_rule_spelling.u64_c_literal(row.u64)
    elif row.kind in (
        GuardKind.VALUE_STORAGE_ELEMENT_FORMAT,
        GuardKind.VALUE_EXACT_FLOAT_TYPE,
    ):
        if row.u64_c_expression is None:
            raise ValueError(f"{row.kind.value} guard is missing expression")
        u64_payload = row.u64_c_expression
    elif row.kind == GuardKind.VALUE_MEMORY_SPACE:
        u64_payload = lower_rule_spelling.memory_space_mask(row.memory_spaces)
    if u64_payload is not None:
        return [f".u64 = {u64_payload}"]
    if row.kind == GuardKind.VALUE_EXACT_POWER_OF_TWO_I64:
        return [f".addend = {_c_i64_literal(row.addend)}"]
    if row.kind in (GuardKind.I64_ATTRS_SUM_EQUALS, GuardKind.I64_ARRAY_ELEMENT_MULTIPLE):
        return [f".i64 = {_c_i64_literal(row.literal_i64)}"]
    if row.kind in (
        GuardKind.I64_RANGE,
        GuardKind.I64_ARRAY_ELEMENT_RANGE,
        GuardKind.I64_ARRAY_ELEMENTS_RANGE,
        GuardKind.VALUE_I64_RANGE,
        GuardKind.VALUE_EXACT_POWER_OF_TWO_FLOAT,
        GuardKind.TARGET_SUBGROUP_SIZE_RANGE,
    ):
        return [f".i64_range = {{.minimum = {_c_i64_literal(row.minimum_i64)}, .maximum = {_c_i64_literal(row.maximum_i64)}}}"]
    if row.kind in (
        GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
        GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
    ):
        return [f".packed_integer = {{.storage_payload_multiple = UINT32_C({row.u64}), .storage_unit_bit_count = UINT32_C({row.minimum_i64}), .maximum_lane_count = UINT32_C({row.maximum_i64})}}"]
    if row.kind in _GUARD_NO_PAYLOAD_KINDS:
        return []
    raise ValueError(f"unclassified lower guard payload kind: {row.kind.value}")


def storage_operand_schema_row(schema: EncodingOperandSummaryDef) -> list[str]:
    """Returns one exact encoded-operand schema initializer."""

    fields: list[str] = []
    for field_name in (
        "element_format",
        "scale_format",
        "secondary_scale_format",
    ):
        value = getattr(schema, field_name)
        _append_field(fields, field_name, lower_rule_spelling.u64_c_literal(value))
    for field_name in (
        "payload_packing",
        "scale_topology",
        "affine_policy",
        "rounding_policy",
        "codebook_policy",
        "sparsity_policy",
    ):
        _append_field(fields, field_name, getattr(schema, field_name))
    if schema.zero_scale_fallback:
        _append_field(
            fields,
            "flags",
            "LOOM_VALUE_FACT_ENCODED_OPERAND_FLAG_ZERO_SCALE_FALLBACK",
        )
    if schema.sparsity_group_nonzero_element_count or schema.sparsity_group_element_count:
        _append_field(
            fields,
            "sparsity_group",
            f"{{.nonzero_element_count = {schema.sparsity_group_nonzero_element_count}, .element_count = {schema.sparsity_group_element_count}}}",
        )
    _append_field(fields, "payload_register_count", schema.payload_register_count)
    _append_field(fields, "payload_element_count", schema.payload_element_count)
    if schema.scale_group_element_count or schema.scale_group_shape:
        shape = ", ".join(str(extent) for extent in schema.scale_group_shape)
        shape_field = f", .shape = {{{shape}}}" if shape else ""
        _append_field(
            fields,
            "scale_group",
            f"{{.element_count = {schema.scale_group_element_count}{shape_field}}}",
        )
    _append_field(fields, "scale_operand_count", schema.scale_operand_count)
    return fields


def attr_copy_row(
    row: LowerAttrCopy,
    *,
    target_name_string_ref: str | None = None,
) -> list[str]:
    if target_name_string_ref is None:
        raise ValueError("attribute-copy row is missing its target-name string reference")
    fields: list[str] = []
    _append_field(fields, "kind", lower_rule_spelling.ATTR_COPY_KIND_C_NAMES[row.kind], always=True)
    _append_field(
        fields,
        "target_name_string_ref",
        target_name_string_ref,
        always=True,
    )
    _append_field(fields, "source_node_index", row.source_node_index)
    if attr_copy_uses_source_attr(row.kind):
        _append_field(fields, "source_attr_index", row.source_attr_index, always=True)
    if row.kind == LowerAttrCopyKind.OPERAND_SEGMENT_EXACT_BITS_READ_ONLY:
        _append_field(
            fields,
            "source_operand_field_index",
            row.source_operand_field_index,
            always=True,
        )
    if row.kind == LowerAttrCopyKind.READ_ONLY_DATA_LITERAL:
        _append_field(
            fields,
            "literal_data_offset",
            row.literal_data_offset,
            always=True,
        )
        _append_field(
            fields,
            "literal_data_length",
            row.literal_data_length,
            always=True,
        )
    if row.kind in (
        LowerAttrCopyKind.I64_SHIFTED_LOW_BIT_MASK,
        LowerAttrCopyKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK,
        LowerAttrCopyKind.I64_LITERAL_MINUS_ATTRS,
        LowerAttrCopyKind.ENUM_REMAP,
    ):
        _append_field(
            fields,
            "other_source_attr_index",
            row.other_source_attr_index,
            always=True,
        )
    if row.kind in (
        LowerAttrCopyKind.I64_ARRAY_ELEMENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
        LowerAttrCopyKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_QUOTIENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_REMAINDER,
        LowerAttrCopyKind.I64_ARRAY_PACK_ELEMENTS,
        LowerAttrCopyKind.I64_ARRAY_LANE_BYTE,
        LowerAttrCopyKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_BYTE_WORDS,
        LowerAttrCopyKind.VALUE_EXACT_I64_I32_WORD,
        LowerAttrCopyKind.VALUE_FLOAT_AS_F64_I32_WORD,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_LITERAL_MINUS_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_LOW_BITS_MASK,
        LowerAttrCopyKind.ENUM_REMAP,
    ):
        _append_field(
            fields,
            "source_element_index",
            row.source_element_index,
            always=True,
        )
    if row.kind in (
        LowerAttrCopyKind.I64_ARRAY_PACK_ELEMENTS,
        LowerAttrCopyKind.ATTRS_PACK_CONSECUTIVE,
        LowerAttrCopyKind.I64_ARRAY_LANE_BYTE,
        LowerAttrCopyKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_LITERAL_MINUS_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_LOW_BITS_MASK,
        LowerAttrCopyKind.ENUM_REMAP,
    ):
        _append_field(
            fields,
            "source_element_count",
            row.source_element_count,
            always=True,
        )
    if row.kind in (
        LowerAttrCopyKind.FLOAT_BITS,
        LowerAttrCopyKind.I64_ARRAY_PACK_ELEMENTS,
        LowerAttrCopyKind.ATTRS_PACK_CONSECUTIVE,
        LowerAttrCopyKind.ENUM_REMAP,
        LowerAttrCopyKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_ELEMENTS,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
        LowerAttrCopyKind.OPERAND_SEGMENT_EXACT_BITS_READ_ONLY,
    ):
        _append_field(
            fields,
            "source_element_bit_width",
            row.source_element_bit_width,
            always=True,
        )
    _append_field(fields, "target_bit_offset", row.target_bit_offset)
    if attr_copy_uses_value_ref(row.kind):
        _append_field(fields, "value_ref_index", row.value_ref_index, always=True)
    if attr_copy_uses_other_value_ref(row.kind):
        _append_field(fields, "other_value_ref_index", row.other_value_ref_index, always=True)
    if row.kind in (
        LowerAttrCopyKind.I64_LITERAL,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
        LowerAttrCopyKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_QUOTIENT,
        LowerAttrCopyKind.I64_ARRAY_ELEMENT_REMAINDER,
        LowerAttrCopyKind.I64_ARRAY_LANE_BYTE,
        LowerAttrCopyKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
        LowerAttrCopyKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
        LowerAttrCopyKind.I64_LITERAL_MINUS_ATTR,
        LowerAttrCopyKind.I64_LITERAL_MINUS_ATTRS,
        LowerAttrCopyKind.I64_ATTR_MINUS_LITERAL,
        LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_PLUS_LITERAL,
        LowerAttrCopyKind.SOURCE_MEMORY_MINIMUM_ALIGNMENT_LOG2,
        LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_QUOTIENT,
        LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_REMAINDER,
        LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAGS,
        LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAG,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_SHIFT,
        LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_MULTIPLIER,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_LITERAL_MINUS_STATIC_DIM_SCALED,
        LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_LOW_BITS_MASK,
        LowerAttrCopyKind.ENUM_REMAP,
    ):
        _append_field(
            fields,
            "literal_i64",
            _c_i64_literal(row.literal_i64),
            always=True,
        )
    if row.kind == LowerAttrCopyKind.SOURCE_MEMORY_DYNAMIC_BYTE_STRIDE:
        _append_field(
            fields,
            "dynamic_term_index",
            row.dynamic_term_index,
            always=True,
        )
    return fields


def tied_result_row(row: LowerTiedResult) -> list[str]:
    fields: list[str] = []
    _append_field(fields, "result_index", row.result_index, always=True)
    _append_field(fields, "operand_index", row.operand_index, always=True)
    if row.has_type_change:
        _append_field(fields, "has_type_change", lower_rule_spelling.c_bool(row.has_type_change))
    return fields


def emit_ref_descriptor_bit_count(descriptor_refs: Mapping[str, int], rows: tuple[LowerEmit, ...]) -> int:
    encoded_descriptor_refs = (0 if row.descriptor is None else _descriptor_ref_index(descriptor_refs, row.descriptor) + 1 for row in rows)
    return max(1, max(encoded_descriptor_refs, default=0).bit_length())


def emit_ref_row(
    descriptor_refs: Mapping[str, int],
    row: LowerEmit,
    emit_index: int,
    *,
    descriptor_bit_count: int,
) -> list[str]:
    descriptor_ref = _descriptor_ref_index(descriptor_refs, row.descriptor)
    encoded_descriptor_ref = 0 if descriptor_ref == 0xFFFF else descriptor_ref + 1
    if encoded_descriptor_ref >= 1 << descriptor_bit_count:
        raise ValueError("emit descriptor reference exceeds its packed field")
    if emit_index >= 1 << (_EMIT_REF_STORAGE_BIT_COUNT - descriptor_bit_count):
        raise ValueError("emit behavior reference exceeds its packed field")
    packed_ref = encoded_descriptor_ref | (emit_index << descriptor_bit_count)
    return [f".bytes = {{0x{packed_ref & 0xFF:02x}, 0x{(packed_ref >> 8) & 0xFF:02x}, 0x{(packed_ref >> 16) & 0xFF:02x}}}"]


def emit_row(row: LowerEmit) -> list[str]:
    fields: list[str] = []
    flags = lower_rule_spelling.emit_flags(row.flags, row.kind)
    _append_field(fields, "kind", lower_rule_spelling.EMIT_KIND_C_NAMES[row.kind], always=True)
    _append_field(fields, "flags", flags)
    if row.operand_materialization is not DescriptorOperandMaterialization.DIRECT:
        _append_field(
            fields,
            "operand_materialization",
            lower_rule_spelling.OPERAND_MATERIALIZATION_C_NAMES[row.operand_materialization],
            always=True,
        )
    if row.operand_ref_count:
        _append_field(fields, "operand_ref_start", row.operand_ref_start, always=True)
        _append_field(fields, "operand_ref_count", row.operand_ref_count, always=True)
    _append_field(fields, "copy_operand_mask", row.copy_operand_mask)
    if row.kind == LowerEmitKind.DESCRIPTOR_OP_ACCUMULATE_LANES:
        _append_field(
            fields,
            "accumulator_operand_index",
            row.accumulator_operand_index,
            always=True,
        )
    if row.result_ref_count:
        if row.kind == LowerEmitKind.REGISTER_SLICE_CLASS:
            _append_field(
                fields,
                "result_type.register_class_id",
                row.result_register_class_id,
                always=True,
            )
        elif row.flags & LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN:
            _append_field(
                fields,
                "result_type.type_pattern_start",
                row.result_type_pattern_start,
                always=True,
            )
        else:
            _append_field(
                fields,
                "result_type.value_ref_start",
                row.result_ref_start,
                always=True,
            )
        _append_field(fields, "result_ref_count", row.result_ref_count, always=True)
    if row.flags & LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS:
        _append_field(
            fields,
            "result_bind_ref_start",
            row.result_bind_ref_start,
            always=True,
        )
    if row.attr_copy_count:
        if row.kind not in (LowerEmitKind.REGISTER_SLICE, LowerEmitKind.REGISTER_SLICE_CLASS):
            _append_field(
                fields,
                "payload.descriptor.attr_copy_start",
                row.attr_copy_start,
                always=True,
            )
        _append_field(fields, "attr_copy_count", row.attr_copy_count, always=True)
    _append_field(fields, "has_read_only_data_attributes", int(row.has_read_only_data_attributes))
    if row.tied_result_count:
        _append_field(
            fields,
            "payload.descriptor.tied_result_start",
            row.tied_result_start,
            always=True,
        )
        _append_field(fields, "tied_result_count", row.tied_result_count, always=True)
    if row.source_memory_ordinal != LOWER_SOURCE_MEMORY_NONE:
        _append_field(
            fields,
            "source_memory_ordinal",
            row.source_memory_ordinal,
            always=True,
        )
    if row.kind in (
        LowerEmitKind.REGISTER_SLICE,
        LowerEmitKind.REGISTER_SLICE_CLASS,
    ):
        _append_field(
            fields,
            "payload.structural.offset",
            row.structural_offset,
            always=True,
        )
    if row.structural_unit_count:
        _append_field(
            fields,
            "payload.structural.unit_count",
            row.structural_unit_count,
            always=True,
        )
    return fields


def rule_row(
    row: LowerRule,
    report_key_ordinals: Mapping[str, int],
    primary_descriptor_feature_class: int = 0,
) -> list[str]:
    fields: list[str] = []
    flags = row.flags
    primary_emit = row.primary_emit_ordinal
    if primary_emit != 0xFFFF and primary_emit <= _LOWER_RULE_PRIMARY_EMIT_ORDINAL_MAX:
        primary_emit = f"LOOM_LOW_LOWER_RULE_PRIMARY_EMIT({primary_emit}, {primary_descriptor_feature_class})"
    elif primary_emit != 0xFFFF:
        flags |= _LOWER_RULE_FLAG_WIDE_PRIMARY_EMIT
    if flags:
        _append_field(fields, "flags", _rule_flags_c_expression(flags), always=True)
    if row.report_key:
        report_key_ordinal = report_key_ordinals[row.report_key]
        _append_field(
            fields,
            "report_key_ordinal",
            (report_key_ordinal if report_key_ordinal <= LOWER_RULE_REPORT_KEY_ORDINAL_MAX else "LOOM_LOW_LOWER_RULE_REPORT_KEY_WIDE"),
            always=True,
        )
    _append_field(fields, "temporary_count", row.temporary_count)
    if row.source_node_count:
        _append_field(
            fields,
            "source_node_span",
            (f"LOOM_LOW_LOWER_SOURCE_NODE_SPAN({row.source_node_start}, {row.source_node_count})"),
            always=True,
        )
    if row.guard_count:
        _append_field(fields, "guard_start", row.guard_start, always=True)
        _append_field(fields, "guard_count", row.guard_count, always=True)
    if row.emit_count:
        _append_field(fields, "action.emit_start", row.emit_start, always=True)
        _append_field(fields, "emit_count", row.emit_count, always=True)
        _append_field(
            fields,
            "metadata.emit.primary_emit",
            primary_emit,
            always=True,
        )
    if row.alias_ref_count:
        _append_field(
            fields,
            "action.alias_ref_start",
            row.alias_ref_start,
            always=True,
        )
        _append_field(
            fields,
            "metadata.value.alias_ref_count",
            row.alias_ref_count,
            always=True,
        )
    if row.elide_ref_count:
        _append_field(
            fields,
            "action.elide_ref_start",
            row.elide_ref_start,
            always=True,
        )
        _append_field(
            fields,
            "metadata.value.elide_ref_count",
            row.elide_ref_count,
            always=True,
        )
    return fields


def wide_report_key_row(rule_index: int, report_key_ordinal: int) -> list[str]:
    """Emits one sparse wide report-key ordinal selected by rule index."""

    return [
        f".rule_index = {rule_index}",
        f".report_key_ordinal = {report_key_ordinal}",
    ]


def span_row(row: LowerRuleSpan) -> list[str]:
    fields: list[str] = []
    _append_field(fields, "source_op_kind", lower_rule_spelling.op_c_name(row.source_op), always=True)
    _append_field(fields, "rule_start", row.rule_start, always=True)
    _append_field(fields, "rule_count", row.rule_count, always=True)
    return fields


def rule_set_row(
    *,
    table: CompiledLowerRuleSet,
    source_contract: ContractFragment,
    string_pool_initializer: str | None,
    spans_name: str,
    rules_name: str,
    rule_root_producer_closure_bits: tuple[int, ...],
    rule_root_producer_closure_bits_name: str,
    primary_descriptor_feature_masks: tuple[int, ...],
    primary_descriptor_feature_masks_name: str,
    has_dynamic_primary_descriptor_features: bool,
    report_keys: tuple[str, ...],
    report_keys_name: str,
    wide_report_keys: tuple[tuple[int, int], ...],
    wide_report_keys_name: str,
    type_patterns_name: str,
    type_pattern_ranges: tuple[object, ...],
    type_pattern_ranges_name: str,
    value_refs_name: str,
    source_nodes_name: str,
    materializers_name: str,
    source_memories_name: str,
    source_memory_shapes: tuple[object, ...],
    source_memory_shapes_name: str,
    source_memory_diagnostics: tuple[object, ...],
    source_memory_diagnostics_name: str,
    source_memory_byte_offset_materializers: tuple[object, ...],
    source_memory_byte_offset_materializers_name: str,
    source_memory_address_materializers: tuple[object, ...],
    source_memory_address_materializers_name: str,
    source_memory_address_conversions_name: str,
    descriptor_ref_keys: tuple[str, ...],
    descriptor_refs_name: str,
    diagnostic_param_rows: tuple[tuple[LowerDiagnosticParam, int], ...],
    diagnostic_param_kinds_name: str,
    diagnostic_param_values_name: str,
    diagnostic_param_refs: tuple[int, ...],
    diagnostic_param_refs_name: str,
    guard_payloads: tuple[tuple[str, ...], ...],
    guard_payloads_name: str,
    guard_rows: tuple[LowerGuard, ...],
    guards_name: str,
    storage_operand_schemas: tuple[EncodingOperandSummaryDef, ...],
    storage_operand_schemas_name: str,
    guard_refs: tuple[int, ...],
    guard_refs_name: str,
    guard_ref_offset_shift: int,
    literal_data_name: str,
    attr_copies_name: str,
    tied_results_name: str,
    emit_rows: tuple[LowerEmit, ...],
    emits_name: str,
    emit_refs: tuple[int, ...],
    emit_refs_name: str,
    emit_ref_descriptor_bit_count: int,
    diagnostics_name: str,
) -> list[str]:
    fields: list[str] = []
    flags: list[str] = []
    if source_contract.target_contract_query:
        flags.append("LOOM_LOW_LOWER_RULE_SET_FLAG_TARGET_CONTRACT_QUERY")
    if any(
        source_node.relation
        in (
            SourceNodeRelation.EXCLUSIVE_USER,
            SourceNodeRelation.EXCLUSIVE_DEFINITION,
        )
        for source_node in table.source_nodes
    ):
        flags.append("LOOM_LOW_LOWER_RULE_SET_FLAG_NONLOCAL_SOURCE_GRAPHS")
    if has_dynamic_primary_descriptor_features:
        flags.append("LOOM_LOW_LOWER_RULE_SET_FLAG_DYNAMIC_PRIMARY_DESCRIPTOR_FEATURES")
    if flags:
        fields.append(f".flags = {' | '.join(flags)}")
    _append_table_fields(fields, "spans", table.spans, spans_name)
    _append_table_fields(fields, "rules", table.rules, rules_name)
    if rule_root_producer_closure_bits:
        fields.append(f".rule_root_producer_closure_bits = {rule_root_producer_closure_bits_name}")
    _append_table_fields(
        fields,
        "primary_descriptor_feature_masks",
        primary_descriptor_feature_masks,
        primary_descriptor_feature_masks_name,
    )
    _append_table_fields(
        fields,
        "report_key_string_refs",
        report_keys,
        report_keys_name,
    )
    _append_table_fields(
        fields,
        "wide_report_keys",
        wide_report_keys,
        wide_report_keys_name,
    )
    _append_table_fields(
        fields,
        "type_patterns",
        table.type_patterns,
        type_patterns_name,
    )
    _append_table_fields(
        fields,
        "type_pattern_ranges",
        type_pattern_ranges,
        type_pattern_ranges_name,
    )
    _append_table_fields(fields, "value_refs", table.value_refs, value_refs_name)
    _append_table_fields(
        fields,
        "source_nodes",
        table.source_nodes,
        source_nodes_name,
    )
    _append_table_fields(
        fields,
        "materializers",
        source_contract.materializers,
        materializers_name,
    )
    _append_table_fields(
        fields,
        "source_memories",
        table.source_memories,
        source_memories_name,
    )
    _append_table_fields(
        fields,
        "source_memory_shapes",
        source_memory_shapes,
        source_memory_shapes_name,
    )
    _append_table_fields(
        fields,
        "source_memory_diagnostics",
        source_memory_diagnostics,
        source_memory_diagnostics_name,
    )
    _append_table_fields(
        fields,
        "source_memory_byte_offset_materializers",
        source_memory_byte_offset_materializers,
        source_memory_byte_offset_materializers_name,
    )
    if any(row.constraint.shared_displacement_bit_count for row in table.source_memories):
        _append_field(fields, "uses_shared_displacements", "true")
    _append_table_fields(
        fields,
        "source_memory_address_materializers",
        source_memory_address_materializers,
        source_memory_address_materializers_name,
    )
    if source_memory_address_materializers:
        _append_field(fields, "source_memory_address_conversions", source_memory_address_conversions_name)
    _append_table_fields(
        fields,
        "descriptor_refs",
        descriptor_ref_keys,
        descriptor_refs_name,
    )
    if diagnostic_param_rows:
        fields.append(f".diagnostic_params = {{.kinds = {diagnostic_param_kinds_name}, .values = {diagnostic_param_values_name}, .count = IREE_ARRAYSIZE({diagnostic_param_kinds_name})}}")
    _append_table_fields(
        fields,
        "diagnostic_param_refs",
        diagnostic_param_refs,
        diagnostic_param_refs_name,
    )
    _append_table_fields(
        fields,
        "guard_payloads",
        guard_payloads,
        guard_payloads_name,
    )
    _append_table_fields(fields, "guards", guard_rows, guards_name)
    _append_table_fields(
        fields,
        "storage_operand_schemas",
        storage_operand_schemas,
        storage_operand_schemas_name,
    )
    if guard_refs:
        fields.append(f".guard_refs = {guard_refs_name}")
        fields.append(f".guard_ref_count = IREE_ARRAYSIZE({guard_refs_name})")
        if guard_ref_offset_shift:
            fields.append(f".guard_ref_offset_shift = {guard_ref_offset_shift}")
    _append_table_fields(fields, "attr_copies", table.attr_copies, attr_copies_name)
    _append_table_fields(fields, "tied_results", table.tied_results, tied_results_name)
    _append_table_fields(fields, "emit_refs", emit_refs, emit_refs_name)
    if emit_refs:
        fields.append(f".emit_ref_descriptor_bit_count = {emit_ref_descriptor_bit_count}")
    _append_table_fields(fields, "emits", emit_rows, emits_name)
    _append_table_fields(fields, "diagnostics", table.diagnostics, diagnostics_name)
    if table.literal_data:
        fields.append(f".literal_data = {literal_data_name}")
    if string_pool_initializer is not None:
        fields.append(f".string_pool = {string_pool_initializer}")
    return fields


def _append_table_fields(
    fields: list[str],
    field_name: str,
    rows: tuple[object, ...],
    table_name: str,
) -> None:
    if not rows:
        return
    fields.append(f".{field_name} = {table_name}")
    fields.append(f".{_table_count_field_name(field_name)} = IREE_ARRAYSIZE({table_name})")


def _table_count_field_name(field_name: str) -> str:
    if field_name == "attr_copies":
        return "attr_copy_count"
    if field_name == "source_memories":
        return "source_memory_count"
    if field_name == "source_memory_diagnostics":
        return "source_memory_diagnostic_count"
    if field_name == "diagnostic_param_refs":
        return "diagnostic_param_ref_count"
    if field_name == "guard_refs":
        return "guard_ref_count"
    if field_name == "report_key_string_refs":
        return "report_key_count"
    return f"{field_name[:-1]}_count"


def diagnostic_value_row(
    row: LowerDiagnosticParam,
    *,
    string_value_ref: str | None = None,
) -> list[str]:
    if row.kind == DiagnosticParamKind.STRING_LITERAL:
        if string_value_ref is None:
            raise ValueError("diagnostic string literal is missing its string reference")
        return [f".string_value_ref = {string_value_ref}"]
    if row.kind == DiagnosticParamKind.VALUE_TYPE:
        return [f".value_ref_index = {row.value_ref_index}"]
    if row.kind == DiagnosticParamKind.I64_LITERAL:
        return [f".i64_value = {_c_i64_literal(row.i64_value)}"]
    if row.kind == DiagnosticParamKind.U32_LITERAL:
        return [f".u32_value = {row.u32_value}"]
    if row.kind == DiagnosticParamKind.U64_LITERAL:
        if isinstance(row.u64_value, str):
            return [f".u64_value = {lower_rule_spelling.c_expression(row.u64_value)}"]
        return [f".u64_value = {lower_rule_spelling.u64_c_literal(row.u64_value)}"]
    if row.kind == DiagnosticParamKind.BOOL_LITERAL:
        return [f".bool_value = {str(row.bool_value).lower()}"]
    if row.kind in (
        DiagnosticParamKind.TARGET_KEY,
        DiagnosticParamKind.EXPORT_NAME,
        DiagnosticParamKind.CONFIG_KEY,
        DiagnosticParamKind.FUNCTION_NAME,
        DiagnosticParamKind.SOURCE_OP_NAME,
        DiagnosticParamKind.SOURCE_MEMORY_MINIMUM_ALIGNMENT,
    ):
        return []
    raise ValueError(f"unsupported diagnostic parameter kind: {row.kind}")


def type_pattern_range_row(
    shape_range: tuple[int | str, int | str],
) -> list[str]:
    return [
        f".minimum = {lower_rule_spelling.c_expression(shape_range[0])}",
        f".maximum = {lower_rule_spelling.c_expression(shape_range[1])}",
    ]


def type_pattern_row(
    type_pattern: TypePattern,
    *,
    range_ref: int = 0,
) -> list[str]:
    flags = ["LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_KIND"]
    if type_pattern.elements:
        flags.append("LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_ELEMENT")
    row = [
        ".flags = " + " | ".join(flags),
        f".type_kind = {lower_rule_spelling.type_kind_c_name(type_pattern)}",
    ]
    if type_pattern.elements:
        row.append(f".element_type_mask = {lower_rule_spelling.scalar_type_mask_c_expr(type_pattern.elements)}")
    if type_pattern.dims:
        row[0] += " | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_RANK"
        row.extend(
            [
                f".rank = {len(type_pattern.dims)}",
                f".shape.exact.dim0 = {lower_rule_spelling.c_expression(type_pattern.dims[0])}",
            ]
        )
        row[0] += " | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_STATIC_DIM0"
        if len(type_pattern.dims) >= 2:
            row[0] += " | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_STATIC_DIM1"
            row.append(f".shape.exact.dim1 = {lower_rule_spelling.c_expression(type_pattern.dims[1])}")
    elif type_pattern.kind == "vector":
        if type_pattern.lanes is not None:
            row.append(".rank = 1")
            row[0] += " | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_RANK | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_STATIC_DIM0"
            row.append(f".shape.exact.dim0 = {lower_rule_spelling.c_expression(type_pattern.lanes)}")
        elif type_pattern.minimum_lanes is not None and type_pattern.maximum_lanes is not None:
            if range_ref == 0:
                raise ValueError("generated vector lane range is missing its table ref")
            row.append(".rank = 1")
            row[0] += " | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_RANK | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_STATIC_DIM0_RANGE"
            row.append(f".shape.range_ref = {range_ref}")
        elif type_pattern.minimum_static_elements is not None and type_pattern.maximum_static_elements is not None:
            if range_ref == 0:
                raise ValueError("generated vector static element range is missing its table ref")
            row[0] += " | LOOM_LOW_LOWER_TYPE_PATTERN_FLAG_STATIC_ELEMENT_COUNT_RANGE"
            row.append(f".shape.range_ref = {range_ref}")
        else:
            raise ValueError("generated vector type patterns require static shape")
    return row
