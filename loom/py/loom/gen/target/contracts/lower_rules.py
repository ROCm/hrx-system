# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generator: Python target contracts -> target-low lower-rule C tables."""

from __future__ import annotations

import heapq
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from loom.dsl import Op
from loom.gen.support.c import c_identifier as _c_identifier
from loom.gen.support.files import write_text_file
from loom.gen.support.generated_file import line_comment_header
from loom.gen.support.string_pool import CStringBank, CStringPool, emit_c_string_pool, layout_c_string_pool
from loom.gen.target.contracts import lower_rule_rows, lower_rule_spelling
from loom.target.contracts import (
    LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS,
    LOWER_EMIT_FLAG_RESULT_DESCRIPTOR_TYPE,
    LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN,
    LOWER_RULE_PRIMARY_EMIT_NONE,
    LOWER_SOURCE_MEMORY_NONE,
    MAX_SOURCE_NODES,
    SOURCE_NODE_COUNT_BITS,
    CompiledLowerRuleSet,
    ContractFragment,
    DescriptorOperandMaterialization,
    GuardKind,
    LowerAttrCopyKind,
    LowerDiagnosticParam,
    LowerEmitKind,
    SourceMemoryAddressMaterializer,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryIntegerConversion,
    SourceMemoryRejectionReason,
    SourceNodeRelation,
    SourceValueKind,
    TypePattern,
    compile_lower_rule_set,
)
from loom.target.contracts.diagnostics import (
    MAX_TARGET_DIAGNOSTIC_PARAMS,
    DiagnosticParamKind,
)

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1
_U8_MAX = 0xFF
_U16_MAX = 0xFFFF
_U32_MAX = 0xFFFF_FFFF
_U64_MAX = 0xFFFF_FFFF_FFFF_FFFF
_STRUCTURAL_EMIT_KINDS = (
    LowerEmitKind.REGISTER_SLICE,
    LowerEmitKind.REGISTER_SLICE_CLASS,
    LowerEmitKind.REGISTER_CONCAT,
    LowerEmitKind.REGISTER_CONCAT_PER_LANE_SEQUENCE,
    LowerEmitKind.REGISTER_COPY,
    LowerEmitKind.REGISTER_MOVE,
)


def _rule_root_producer_closure_bits(
    table: CompiledLowerRuleSet,
) -> tuple[int, ...]:
    """Packs rules requiring projected producer closure into a bitset."""

    bit_words = [0] * ((len(table.rules) + 63) // 64)
    for rule_index, rule in enumerate(table.rules):
        for guard in table.guards[rule.guard_start : rule.guard_start + rule.guard_count]:
            if guard.kind is not GuardKind.VALUE_TYPE:
                continue
            value_ref = table.value_refs[guard.value_ref_index]
            if value_ref.source_node_index == 0 and value_ref.kind is SourceValueKind.EXACT_LANE_ORIGIN_OPERAND:
                bit_words[rule_index // 64] |= 1 << (rule_index % 64)
                break
    return tuple(bit_words) if any(bit_words) else ()


@dataclass(frozen=True, slots=True)
class GeneratedLowerRuleSet:
    """Generated C/H contents for one lower-rule set."""

    header: str
    source: str


@dataclass(frozen=True, slots=True)
class _GuardRefStorage[RowT]:
    """Generated guard rows and compact references with aligned program starts."""

    rows: tuple[RowT, ...]
    values: tuple[int, ...]
    starts: tuple[int, ...]
    offset_shift: int


def _intern_rows[RowT: Hashable](
    rows: Sequence[RowT],
) -> tuple[tuple[RowT, ...], tuple[int, ...]]:
    unique_rows: list[RowT] = []
    row_refs: list[int] = []
    row_ordinals: dict[RowT, int] = {}
    for row in rows:
        ordinal = row_ordinals.get(row)
        if ordinal is None:
            ordinal = len(unique_rows)
            row_ordinals[row] = ordinal
            unique_rows.append(row)
        row_refs.append(ordinal)
    return tuple(unique_rows), tuple(row_refs)


def _encode_guard_ref_storage[RowT](
    rows: tuple[RowT, ...],
    refs: tuple[int, ...],
    program_starts: Sequence[int],
) -> _GuardRefStorage[RowT]:
    """Encodes disjoint whole programs with compact refs and scaled u16 starts."""

    frequencies = [0] * len(rows)
    for ref in refs:
        frequencies[ref] += 1
    hot_ordinals = frozenset(
        heapq.nlargest(
            255,
            range(len(rows)),
            key=lambda ordinal: (frequencies[ordinal], -ordinal),
        )
    )
    ordered_ordinals = (
        *(ordinal for ordinal in range(len(rows)) if ordinal in hot_ordinals),
        *(ordinal for ordinal in range(len(rows)) if ordinal not in hot_ordinals),
    )
    remapped_ordinals = [0] * len(rows)
    for new_ordinal, old_ordinal in enumerate(ordered_ordinals):
        remapped_ordinals[old_ordinal] = new_ordinal
    encoded_refs = tuple((remapped_ordinals[ref],) if remapped_ordinals[ref] < 255 else (0xFF, remapped_ordinals[ref] & 0xFF, remapped_ordinals[ref] >> 8) for ref in refs)
    boundaries = frozenset(program_starts)
    # Each logical reference occupies at most three bytes. Word-aligned starts
    # therefore cover every program in the validated u16 logical row domain.
    for shift in range(3):
        values: list[int] = []
        starts: list[int] = []
        alignment_mask = (1 << shift) - 1
        for ordinal, encoded in enumerate(encoded_refs):
            if ordinal in boundaries:
                values.extend((0,) * (-len(values) & alignment_mask))
            starts.append(len(values) >> shift)
            values.extend(encoded)
        starts.append(len(values) >> shift)
        if all(starts[ordinal] <= _U16_MAX for ordinal in boundaries):
            return _GuardRefStorage(
                rows=tuple(rows[ordinal] for ordinal in ordered_ordinals),
                values=tuple(values),
                starts=tuple(starts),
                offset_shift=shift,
            )
    raise ValueError("guard programs exceed the validated u16 logical row domain")


def _primary_descriptor_feature_classes(
    table: CompiledLowerRuleSet,
) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
    """Interns primary descriptor feature masks and returns rule classes."""

    masks: list[int] = []
    mask_classes: dict[int, int] = {}
    rule_classes: list[int] = []
    has_dynamic_class = False
    for rule in table.rules:
        if rule.primary_emit_ordinal == LOWER_RULE_PRIMARY_EMIT_NONE:
            rule_classes.append(_U8_MAX)
            continue
        emit = table.emits[rule.emit_start + rule.primary_emit_ordinal]
        descriptor = emit.descriptor
        feature_mask_words = descriptor.feature_mask_words if descriptor is not None else ()
        if rule.primary_emit_ordinal >= _U8_MAX:
            rule_classes.append(_U8_MAX)
            if any(feature_mask_words):
                has_dynamic_class = True
            continue
        if any(feature_mask_words[1:]):
            rule_classes.append(_U8_MAX)
            has_dynamic_class = True
            continue
        mask = feature_mask_words[0] if feature_mask_words else 0
        if mask == 0:
            rule_classes.append(0)
            continue
        feature_class = mask_classes.get(mask)
        if feature_class is None:
            if len(masks) == _U8_MAX - 1:
                rule_classes.append(_U8_MAX)
                has_dynamic_class = True
                continue
            masks.append(mask)
            feature_class = len(masks)
            mask_classes[mask] = feature_class
        rule_classes.append(feature_class)
    return tuple(masks), tuple(rule_classes), has_dynamic_class


def required_primary_descriptor_feature_class(
    table: CompiledLowerRuleSet,
) -> int:
    """Returns one feature class required by every rule, or zero if mixed."""

    _, rule_classes, _ = _primary_descriptor_feature_classes(table)
    if not rule_classes:
        return 0
    required_class = rule_classes[0]
    if required_class in (0, _U8_MAX):
        return 0
    return required_class if all(rule_class == required_class for rule_class in rule_classes) else 0


def _intern_optional_rows[RowT: Hashable](
    rows: Sequence[RowT | None],
) -> tuple[tuple[RowT, ...], tuple[int, ...]]:
    """Interns optional rows and returns one-based refs with zero for none."""

    unique_rows: list[RowT] = []
    row_refs: list[int] = []
    row_ordinals: dict[RowT, int] = {}
    for row in rows:
        if row is None:
            row_refs.append(0)
            continue
        ordinal = row_ordinals.get(row)
        if ordinal is None:
            ordinal = len(unique_rows) + 1
            row_ordinals[row] = ordinal
            unique_rows.append(row)
        row_refs.append(ordinal)
    return tuple(unique_rows), tuple(row_refs)


def _diagnostic_param_storage_key(row: LowerDiagnosticParam) -> tuple[object, ...]:
    return (
        row.kind,
        row.string_value,
        row.value_ref_index,
        row.i64_value,
        row.u32_value,
        row.u64_value,
        row.bool_value,
    )


def _intern_diagnostic_params(
    rows: Sequence[LowerDiagnosticParam],
) -> tuple[tuple[tuple[LowerDiagnosticParam, int], ...], tuple[int, ...]]:
    unique_rows: list[tuple[LowerDiagnosticParam, int]] = []
    row_refs: list[int] = []
    row_ordinals: dict[tuple[object, ...], int] = {}
    for source_index, row in enumerate(rows):
        key = _diagnostic_param_storage_key(row)
        ordinal = row_ordinals.get(key)
        if ordinal is None:
            ordinal = len(unique_rows)
            row_ordinals[key] = ordinal
            unique_rows.append((row, source_index))
        row_refs.append(ordinal)
    return tuple(unique_rows), tuple(row_refs)


def diagnostic_descriptor_names(table: CompiledLowerRuleSet) -> frozenset[str]:
    """Returns spellings owned by generated descriptor-availability diagnostics."""
    return frozenset(row.descriptor.key for row in table.guards if row.kind == GuardKind.DESCRIPTOR_AVAILABLE and row.descriptor is not None)


def generate_lower_rule_set(
    table: ContractFragment,
    *,
    dialect_ops: Mapping[str, Sequence[Op]],
) -> GeneratedLowerRuleSet:
    """Generates C/H text for a generated target-low lower-rule set."""

    compiled = compile_lower_rule_set(table, dialect_ops=dialect_ops)
    return generate_lower_rule_set_from_compiled(table, compiled=compiled)


def generate_lower_rule_set_from_compiled(
    table: ContractFragment,
    *,
    compiled: CompiledLowerRuleSet,
    shared_strings: CStringBank | None = None,
) -> GeneratedLowerRuleSet:
    """Generates C/H text from compiled target-low lower-rule rows."""

    public_header = lower_rule_spelling.generated_public_header(table)
    symbol_name = lower_rule_spelling.generated_symbol_name(table)
    c_table_prefix = _c_identifier(lower_rule_spelling.generated_table_prefix(table))
    header_guard = lower_rule_spelling.header_guard_from_public_header(public_header)
    return GeneratedLowerRuleSet(
        header=_generate_header(
            header_guard=header_guard,
            symbol_name=symbol_name,
        ),
        source=_generate_source(
            table=compiled,
            source_contract=table,
            public_header=public_header,
            symbol_name=symbol_name,
            c_table_prefix=c_table_prefix,
            shared_strings=shared_strings,
        ),
    )


def write_lower_rule_set_to_paths(
    table: ContractFragment,
    *,
    dialect_ops: Mapping[str, Sequence[Op]],
    header_path: Path,
    source_path: Path,
) -> None:
    """Writes generated C/H contents for one generated lower-rule set."""

    generated = generate_lower_rule_set(table, dialect_ops=dialect_ops)
    write_text_file(header_path, generated.header)
    write_text_file(source_path, generated.source)


def _generate_header(*, header_guard: str, symbol_name: str) -> str:
    lines: list[str] = []
    lines.extend(
        line_comment_header(
            "//",
            generator="loom/py/loom/gen/target/contracts/lower_rules.py",
        )
    )
    lines.extend(
        [
            "",
            f"#ifndef {header_guard}",
            f"#define {header_guard}",
            "",
            '#include "loom/codegen/low/lower/rules.h"',
            "",
            "#ifdef __cplusplus",
            'extern "C" {',
            "#endif",
            "",
            f"extern const loom_low_lower_rule_set_t {symbol_name};",
            "",
            "#ifdef __cplusplus",
            '}  // extern "C"',
            "#endif",
            "",
            f"#endif  // {header_guard}",
            "",
        ]
    )
    return "\n".join(lines)


def _generate_source(
    *,
    table: CompiledLowerRuleSet,
    source_contract: ContractFragment,
    public_header: str,
    symbol_name: str,
    c_table_prefix: str,
    shared_strings: CStringBank | None,
) -> str:
    lines: list[str] = []
    lines.extend(
        line_comment_header(
            "//",
            generator="loom/py/loom/gen/target/contracts/lower_rules.py",
        )
    )
    lines.extend(
        [
            "",
            f'#include "{public_header}"',
            "",
            "#include <stddef.h>",
            "",
        ]
    )
    lines.extend(f'#include "{include}"' for include in source_contract.c_source_includes)
    lines.extend(f'#include "{include}"' for include in _materializer_includes(source_contract))
    lines.extend(f'#include "{include}"' for include in _op_header_includes(table))
    lines.extend(
        [
            "",
            f"#if LOOM_LOW_LOWER_MAX_DIAGNOSTIC_PARAMS != {MAX_TARGET_DIAGNOSTIC_PARAMS}",
            '#error "target diagnostic parameter capacity mismatch"',
            "#endif",
            f'static_assert(LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT == {len(SourceMemoryRejectionReason)}, "source-memory rejection reason count mismatch");',
        ]
    )
    lines.append("")

    descriptor_ref_keys = lower_rule_rows.descriptor_ref_keys(table, source_contract)
    report_keys = _collect_report_keys(table)
    (
        source_memory_byte_offset_materializers,
        byte_offset_materializer_ordinals,
    ) = _intern_optional_rows(tuple(row.byte_offset_materializer for row in table.source_memories))
    (
        source_memory_address_materializers,
        address_materializer_ordinals,
    ) = _intern_optional_rows(tuple(row.address_materializer for row in table.source_memories))
    address_conversions, address_conversion_indices = _intern_rows(tuple(row.integer_conversions for row in source_memory_address_materializers))
    source_memory_diagnostics, source_memory_diagnostic_indices = _intern_rows(tuple(lower_rule_rows.source_memory_diagnostic_indices(row) for row in table.source_memories))
    _validate_c_table_shape(table, source_contract, descriptor_ref_keys)
    (
        primary_descriptor_feature_masks,
        primary_descriptor_feature_classes,
        has_dynamic_primary_descriptor_features,
    ) = _primary_descriptor_feature_classes(table)
    descriptor_refs = {key: index for index, key in enumerate(descriptor_ref_keys)}
    report_key_ordinals = {key: index + 1 for index, key in enumerate(report_keys)}
    unique_guards, logical_guard_refs = _intern_rows(table.guards)
    guard_ref_storage = _encode_guard_ref_storage(
        unique_guards,
        logical_guard_refs,
        tuple(row.guard_start for row in (*table.rules, *table.source_nodes)),
    )
    unique_guards = guard_ref_storage.rows
    wide_report_keys = tuple(
        (rule_index, report_key_ordinals[rule.report_key])
        for rule_index, rule in enumerate(table.rules)
        if rule.report_key and report_key_ordinals[rule.report_key] > lower_rule_rows.LOWER_RULE_REPORT_KEY_ORDINAL_MAX
    )
    string_pool = _build_string_pool(
        table,
        report_keys=report_keys,
        source_memory_byte_offset_materializers=source_memory_byte_offset_materializers,
        source_memory_address_materializers=source_memory_address_materializers,
        address_conversions=address_conversions,
        c_enum_prefix=f"{_c_identifier(table.name).upper()}_LOWER",
    )
    string_data_name = f"k{c_table_prefix}StringData"
    string_layout = layout_c_string_pool(string_pool, shared_strings)
    if string_layout.shared is not None:
        lines.extend([f'#include "{string_layout.shared.header}"', ""])
    lines.extend(emit_c_string_pool(string_pool, string_data_name, layout=string_layout))

    literal_data_name = f"k{c_table_prefix}LiteralData"
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            literal_data_name,
            "uint8_t",
            [f"UINT8_C(0x{byte:02X})" for byte in table.literal_data],
        )
    )

    type_pattern_ranges, type_pattern_range_refs = _intern_optional_rows(tuple(row.type_pattern.count_range for row in table.type_patterns))
    type_pattern_ranges_name = f"k{c_table_prefix}TypePatternRanges"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            type_pattern_ranges_name,
            "loom_low_lower_type_pattern_range_t",
            [lower_rule_rows.type_pattern_range_row(shape_range) for shape_range in type_pattern_ranges],
        )
    )

    type_patterns_name = f"k{c_table_prefix}TypePatterns"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            type_patterns_name,
            "loom_low_lower_type_pattern_t",
            [
                lower_rule_rows.type_pattern_row(
                    row.type_pattern,
                    range_ref=type_pattern_range_refs[index],
                )
                for index, row in enumerate(table.type_patterns)
            ],
        )
    )

    value_refs_name = f"k{c_table_prefix}ValueRefs"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            value_refs_name,
            "loom_low_lower_value_ref_t",
            [lower_rule_rows.value_ref_row(row) for row in table.value_refs],
        )
    )

    source_nodes_name = f"k{c_table_prefix}SourceNodes"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_nodes_name,
            "loom_low_lower_source_node_t",
            [
                lower_rule_rows.source_node_row(
                    replace(
                        row,
                        guard_start=guard_ref_storage.starts[row.guard_start],
                    )
                )
                for row in table.source_nodes
            ],
        )
    )

    materializers_name = f"k{c_table_prefix}Materializers"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            materializers_name,
            "loom_low_lower_value_materializer_t",
            [
                [
                    f".can_materialize = {materializer.can_materialize}",
                    f".result_type = {materializer.result_type}",
                    *([f".prepare = {materializer.prepare}"] if materializer.prepare else []),
                    f".emit.{'planned' if materializer.prepare else 'direct'} = {materializer.materialize}",
                ]
                for materializer in source_contract.materializers
            ],
        )
    )

    descriptor_refs_name = f"k{c_table_prefix}DescriptorRefs"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            descriptor_refs_name,
            "loom_low_lower_rule_descriptor_ref_t",
            [lower_rule_rows.descriptor_ref_row(key) for key in descriptor_ref_keys],
        )
    )

    source_memory_byte_offset_materializers_name = f"k{c_table_prefix}SourceMemoryByteOffsetMaterializers"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_memory_byte_offset_materializers_name,
            "loom_low_lower_source_memory_byte_offset_materializer_t",
            [
                lower_rule_rows.source_memory_byte_offset_materializer_row(
                    descriptor_refs,
                    row,
                    immediate_string_ref=string_pool.ref(_source_memory_byte_offset_string_label(index)),
                    conversion_immediate_string_refs={
                        conversion.source_type: string_pool.ref(_source_memory_conversion_string_label(index, conversion.source_type))
                        for conversion in row.integer_conversions
                        if conversion.immediate is not None
                    },
                )
                for index, row in enumerate(source_memory_byte_offset_materializers)
            ],
        )
    )

    source_memory_address_materializers_name = f"k{c_table_prefix}SourceMemoryAddressMaterializers"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_memory_address_materializers_name,
            "loom_low_lower_source_memory_address_materializer_t",
            [
                lower_rule_rows.source_memory_address_materializer_row(
                    descriptor_refs,
                    row,
                    immediate_string_ref=string_pool.ref(_source_memory_address_string_label(index)),
                    conversion_index=address_conversion_indices[index],
                )
                for index, row in enumerate(source_memory_address_materializers)
            ],
        )
    )

    source_memory_address_conversions_name = f"k{c_table_prefix}SourceMemoryAddressConversions"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_memory_address_conversions_name,
            "loom_low_lower_source_memory_address_conversions_t",
            [
                [
                    lower_rule_rows.source_memory_integer_conversions(
                        descriptor_refs,
                        conversions,
                        {
                            conversion.source_type: string_pool.ref(_source_memory_address_string_label(index) + "_" + conversion.source_type)
                            for conversion in conversions
                            if conversion.immediate is not None
                        },
                    )
                ]
                for index, conversions in enumerate(address_conversions)
            ],
        )
    )

    source_memory_diagnostics_name = f"k{c_table_prefix}SourceMemoryDiagnostics"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_memory_diagnostics_name,
            "loom_low_lower_source_memory_diagnostics_t",
            [lower_rule_rows.source_memory_diagnostics_row(row) for row in source_memory_diagnostics],
        )
    )

    source_memory_shapes, source_memory_shape_indices = _intern_rows(tuple(lower_rule_rows.source_memory_shape(row) for row in table.source_memories))
    source_memory_shapes_name = f"k{c_table_prefix}SourceMemoryShapes"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_memory_shapes_name,
            "loom_low_lower_source_memory_shape_t",
            [lower_rule_rows.source_memory_shape_row(shape) for shape in source_memory_shapes],
        )
    )

    source_memories_name = f"k{c_table_prefix}SourceMemories"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            source_memories_name,
            "loom_low_lower_source_memory_t",
            [
                lower_rule_rows.source_memory_row(
                    row,
                    shape_index=shape_index,
                    byte_offset_materializer_ordinal=byte_offset_ordinal,
                    address_materializer_ordinal=address_ordinal,
                    diagnostics_index=diagnostics_index,
                )
                for row, shape_index, byte_offset_ordinal, address_ordinal, diagnostics_index in zip(
                    table.source_memories,
                    source_memory_shape_indices,
                    byte_offset_materializer_ordinals,
                    address_materializer_ordinals,
                    source_memory_diagnostic_indices,
                    strict=True,
                )
            ],
        )
    )

    diagnostic_param_rows: list[LowerDiagnosticParam] = []
    diagnostic_rows: list[list[str]] = []
    for row in table.diagnostics:
        param_start = len(diagnostic_param_rows)
        diagnostic_param_rows.extend(lower_rule_rows.diagnostic_stored_params(row))
        fields = [
            f".error_ref = {lower_rule_spelling.error_ref_c_expr(row.error)}",
            f".param_start = {param_start}",
            f".param_count = {len(row.params)}",
        ]
        if lower_rule_rows.diagnostic_has_implicit_target_context(row):
            fields.append(".flags = LOOM_LOW_LOWER_DIAGNOSTIC_FLAG_IMPLICIT_TARGET_CONTEXT")
        diagnostic_rows.append(fields)

    unique_diagnostic_params, diagnostic_param_refs = _intern_diagnostic_params(diagnostic_param_rows)
    diagnostic_param_kinds_name = f"k{c_table_prefix}DiagnosticParamKinds"
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            diagnostic_param_kinds_name,
            "loom_low_lower_diagnostic_param_kind_t",
            [lower_rule_spelling.DIAGNOSTIC_PARAM_KIND_C_NAMES[row.kind] for row, _ in unique_diagnostic_params],
        )
    )
    diagnostic_param_values_name = f"k{c_table_prefix}DiagnosticParamValues"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            diagnostic_param_values_name,
            "loom_low_lower_diagnostic_value_t",
            [
                lower_rule_rows.diagnostic_value_row(
                    row,
                    string_value_ref=(string_pool.ref(_diagnostic_param_string_label(source_index)) if row.kind == DiagnosticParamKind.STRING_LITERAL else None),
                )
                for row, source_index in unique_diagnostic_params
            ],
        )
    )

    diagnostic_param_refs_name = f"k{c_table_prefix}DiagnosticParamRefs"
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            diagnostic_param_refs_name,
            "loom_low_lower_diagnostic_param_ref_t",
            [str(ref) for ref in diagnostic_param_refs],
        )
    )

    diagnostics_name = f"k{c_table_prefix}Diagnostics"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            diagnostics_name,
            "loom_low_lower_diagnostic_t",
            diagnostic_rows,
        )
    )

    storage_operand_schemas, _ = _intern_rows(tuple(row.storage_operand_schema for row in unique_guards if row.storage_operand_schema is not None))
    storage_operand_schema_ordinals = {schema: ordinal for ordinal, schema in enumerate(storage_operand_schemas)}
    storage_operand_schemas_name = f"k{c_table_prefix}StorageOperandSchemas"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            storage_operand_schemas_name,
            "loom_encoding_operand_summary_t",
            [lower_rule_rows.storage_operand_schema_row(schema) for schema in storage_operand_schemas],
        )
    )

    guard_payload_candidates: list[tuple[str, ...] | None] = []
    for row in unique_guards:
        payload_fields = lower_rule_rows.guard_payload_row(row)
        guard_payload_candidates.append(tuple(payload_fields) if payload_fields else None)
    # Each guard contributes at most one payload, so the validated uint16 guard
    # count also bounds these one-based payload ordinals.
    guard_payloads, guard_payload_ordinals = _intern_optional_rows(guard_payload_candidates)
    guard_payloads_name = f"k{c_table_prefix}GuardPayloads"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            guard_payloads_name,
            "loom_low_lower_guard_payload_t",
            [list(payload_fields) for payload_fields in guard_payloads],
        )
    )
    guards_name = f"k{c_table_prefix}Guards"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            guards_name,
            "loom_low_lower_guard_t",
            [
                lower_rule_rows.guard_row(
                    descriptor_refs,
                    row,
                    storage_operand_schema_ordinals=storage_operand_schema_ordinals,
                    payload_ordinal=guard_payload_ordinals[index],
                )
                for index, row in enumerate(unique_guards)
            ],
        )
    )

    guard_refs_name = f"k{c_table_prefix}GuardRefs"
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            guard_refs_name,
            "loom_low_lower_guard_ref_t",
            [f"UINT8_C(0x{ref:02X})" for ref in guard_ref_storage.values],
        )
    )

    attr_copies_name = f"k{c_table_prefix}AttrCopies"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            attr_copies_name,
            "loom_low_lower_attr_copy_t",
            [
                lower_rule_rows.attr_copy_row(
                    row,
                    target_name_string_ref=string_pool.ref(_attr_copy_string_label(index)),
                )
                for index, row in enumerate(table.attr_copies)
            ],
        )
    )

    tied_results_name = f"k{c_table_prefix}TiedResults"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            tied_results_name,
            "loom_tied_result_t",
            [lower_rule_rows.tied_result_row(row) for row in table.tied_results],
        )
    )

    # Descriptor identity belongs to the program position, so instructions with
    # identical bindings share one behavior row across types and opcode families.
    unique_emits, emit_refs = _intern_rows(tuple(replace(row, descriptor=None) for row in table.emits))
    emit_ref_descriptor_bit_count = lower_rule_rows.emit_ref_descriptor_bit_count(descriptor_refs, table.emits)
    emits_name = f"k{c_table_prefix}Emits"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            emits_name,
            "loom_low_lower_emit_t",
            [lower_rule_rows.emit_row(row) for row in unique_emits],
        )
    )

    emit_refs_name = f"k{c_table_prefix}EmitRefs"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            emit_refs_name,
            "loom_low_lower_emit_ref_storage_t",
            [
                lower_rule_rows.emit_ref_row(
                    descriptor_refs,
                    row,
                    ref,
                    descriptor_bit_count=emit_ref_descriptor_bit_count,
                )
                for row, ref in zip(table.emits, emit_refs, strict=True)
            ],
        )
    )

    report_keys_name = f"k{c_table_prefix}ReportKeys"
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            report_keys_name,
            "loom_string_ref_t",
            [string_pool.ref(_report_key_string_label(index)) for index, _ in enumerate(report_keys)],
        )
    )

    wide_report_keys_name = f"k{c_table_prefix}WideReportKeys"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            wide_report_keys_name,
            "loom_low_lower_wide_report_key_t",
            [lower_rule_rows.wide_report_key_row(rule_index, report_key_ordinal) for rule_index, report_key_ordinal in wide_report_keys],
        )
    )

    rules_name = f"k{c_table_prefix}Rules"
    rule_root_producer_closure_bits = _rule_root_producer_closure_bits(table)
    rule_root_producer_closure_bits_name = f"k{c_table_prefix}RuleRootProducerClosureBits"
    primary_descriptor_feature_masks_name = f"k{c_table_prefix}PrimaryDescriptorFeatureMasks"
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            primary_descriptor_feature_masks_name,
            "uint64_t",
            [f"UINT64_C(0x{mask:x})" for mask in primary_descriptor_feature_masks],
        )
    )
    lines.extend(
        lower_rule_rows.emit_optional_array(
            rules_name,
            "loom_low_lower_rule_t",
            [
                lower_rule_rows.rule_row(
                    replace(
                        row,
                        guard_start=guard_ref_storage.starts[row.guard_start],
                    ),
                    report_key_ordinals,
                    primary_descriptor_feature_class=feature_class,
                )
                for row, feature_class in zip(
                    table.rules,
                    primary_descriptor_feature_classes,
                    strict=True,
                )
            ],
        )
    )
    lines.extend(
        lower_rule_rows.emit_optional_value_array(
            rule_root_producer_closure_bits_name,
            "uint64_t",
            [f"UINT64_C(0x{bits:x})" for bits in rule_root_producer_closure_bits],
        )
    )

    spans_name = f"k{c_table_prefix}Spans"
    lines.extend(
        lower_rule_rows.emit_optional_array(
            spans_name,
            "loom_low_lower_rule_span_t",
            [lower_rule_rows.span_row(row) for row in table.spans],
        )
    )

    lines.append(f"const loom_low_lower_rule_set_t {symbol_name} = {{")
    lines.extend(
        f"    {field},"
        for field in lower_rule_rows.rule_set_row(
            table=table,
            source_contract=source_contract,
            string_pool_initializer=string_layout.initializer(string_data_name) if string_pool.entries else None,
            spans_name=spans_name,
            rules_name=rules_name,
            rule_root_producer_closure_bits=(rule_root_producer_closure_bits),
            rule_root_producer_closure_bits_name=(rule_root_producer_closure_bits_name),
            primary_descriptor_feature_masks=primary_descriptor_feature_masks,
            primary_descriptor_feature_masks_name=(primary_descriptor_feature_masks_name),
            has_dynamic_primary_descriptor_features=(has_dynamic_primary_descriptor_features),
            report_keys=report_keys,
            report_keys_name=report_keys_name,
            wide_report_keys=wide_report_keys,
            wide_report_keys_name=wide_report_keys_name,
            type_patterns_name=type_patterns_name,
            type_pattern_ranges=type_pattern_ranges,
            type_pattern_ranges_name=type_pattern_ranges_name,
            value_refs_name=value_refs_name,
            source_nodes_name=source_nodes_name,
            materializers_name=materializers_name,
            source_memories_name=source_memories_name,
            source_memory_shapes=source_memory_shapes,
            source_memory_shapes_name=source_memory_shapes_name,
            source_memory_diagnostics=source_memory_diagnostics,
            source_memory_diagnostics_name=source_memory_diagnostics_name,
            source_memory_byte_offset_materializers=(source_memory_byte_offset_materializers),
            source_memory_byte_offset_materializers_name=(source_memory_byte_offset_materializers_name),
            source_memory_address_materializers=(source_memory_address_materializers),
            source_memory_address_materializers_name=source_memory_address_materializers_name,
            source_memory_address_conversions_name=source_memory_address_conversions_name,
            descriptor_ref_keys=descriptor_ref_keys,
            descriptor_refs_name=descriptor_refs_name,
            diagnostic_param_rows=unique_diagnostic_params,
            diagnostic_param_kinds_name=diagnostic_param_kinds_name,
            diagnostic_param_values_name=diagnostic_param_values_name,
            diagnostic_param_refs=diagnostic_param_refs,
            diagnostic_param_refs_name=diagnostic_param_refs_name,
            guard_payloads=guard_payloads,
            guard_payloads_name=guard_payloads_name,
            guard_rows=unique_guards,
            guards_name=guards_name,
            storage_operand_schemas=storage_operand_schemas,
            storage_operand_schemas_name=storage_operand_schemas_name,
            guard_refs=guard_ref_storage.values,
            guard_refs_name=guard_refs_name,
            guard_ref_offset_shift=guard_ref_storage.offset_shift,
            literal_data_name=literal_data_name,
            attr_copies_name=attr_copies_name,
            tied_results_name=tied_results_name,
            emit_rows=unique_emits,
            emits_name=emits_name,
            emit_refs=emit_refs,
            emit_refs_name=emit_refs_name,
            emit_ref_descriptor_bit_count=emit_ref_descriptor_bit_count,
            diagnostics_name=diagnostics_name,
        )
    )
    lines.extend(["};", ""])
    return "\n".join(lines)


def _source_memory_conversion_string_label(index: int, source_type: str) -> str:
    return f"source_memory_byte_offset_{index}_{source_type}_immediate"


def _source_memory_byte_offset_string_label(index: int) -> str:
    return f"source_memory_byte_offset_materializer_{index}_immediate"


def _source_memory_address_string_label(index: int) -> str:
    return f"source_memory_address_materializer_{index}_immediate"


def _diagnostic_param_string_label(index: int) -> str:
    return f"diagnostic_param_{index}_literal"


def _attr_copy_string_label(index: int) -> str:
    return f"attr_copy_{index}_target_name"


def _report_key_string_label(index: int) -> str:
    return f"report_key_{index}"


def _build_string_pool(
    table: CompiledLowerRuleSet,
    *,
    report_keys: tuple[str, ...],
    source_memory_byte_offset_materializers: tuple[SourceMemoryByteOffsetMaterializer, ...],
    source_memory_address_materializers: tuple[SourceMemoryAddressMaterializer, ...],
    address_conversions: tuple[tuple[SourceMemoryIntegerConversion, ...], ...],
    c_enum_prefix: str,
) -> CStringPool:
    pool = CStringPool(c_enum_prefix)
    for index, row in enumerate(source_memory_byte_offset_materializers):
        pool.intern(
            _source_memory_byte_offset_string_label(index),
            row.constant_immediate,
        )
        for conversion in row.integer_conversions:
            if conversion.immediate is not None:
                pool.intern(
                    _source_memory_conversion_string_label(index, conversion.source_type),
                    conversion.immediate[0],
                )
    for index, row in enumerate(source_memory_address_materializers):
        pool.intern(
            _source_memory_address_string_label(index),
            row.const_coordinate_immediate,
        )
    for index, conversions in enumerate(address_conversions):
        for conversion in conversions:
            if conversion.immediate is not None:
                pool.intern(
                    _source_memory_address_string_label(index) + "_" + conversion.source_type,
                    conversion.immediate[0],
                )
    diagnostic_param_index = 0
    for diagnostic in table.diagnostics:
        for param in lower_rule_rows.diagnostic_stored_params(diagnostic):
            if param.kind == DiagnosticParamKind.STRING_LITERAL:
                pool.intern(
                    _diagnostic_param_string_label(diagnostic_param_index),
                    param.string_value,
                )
            diagnostic_param_index += 1
    for index, row in enumerate(table.attr_copies):
        pool.intern(_attr_copy_string_label(index), row.target_name)
    for index, key in enumerate(report_keys):
        pool.intern(_report_key_string_label(index), key)
    return pool


def _validate_c_table_shape(
    table: CompiledLowerRuleSet,
    source_contract: ContractFragment,
    descriptor_ref_keys: tuple[str, ...],
) -> None:
    """Validates that compiled rows fit the compact C table ABI."""

    subject = f"lower-rule set '{table.name}'"
    _require_u16(len(table.spans), f"{subject} span count")
    _require_u16(len(table.rules), f"{subject} rule count")
    _require_u16(len(_collect_report_keys(table)), f"{subject} report-key count")
    _require_u16(len(table.type_patterns), f"{subject} type-pattern count")
    _require_u16(len(table.value_refs), f"{subject} value-ref count")
    if len(table.source_nodes) > 1 << (16 - SOURCE_NODE_COUNT_BITS):
        raise ValueError(f"{subject} source-node count exceeds packed capacity")
    _require_u16(
        len(source_contract.materializers),
        f"{subject} materializer count",
    )
    _require_u16(len(table.source_memories), f"{subject} source-memory count")
    source_memory_diagnostics, _ = _intern_rows(tuple(lower_rule_rows.source_memory_diagnostic_indices(row) for row in table.source_memories))
    _require_u16(
        len(source_memory_diagnostics),
        f"{subject} source-memory diagnostic count",
    )
    source_memory_byte_offset_materializers, _ = _intern_optional_rows(tuple(row.byte_offset_materializer for row in table.source_memories))
    source_memory_address_materializers, _ = _intern_optional_rows(tuple(row.address_materializer for row in table.source_memories))
    _require_u8(
        len(source_memory_byte_offset_materializers),
        f"{subject} source-memory byte-offset materializer count",
    )
    _require_u8(
        len(source_memory_address_materializers),
        f"{subject} source-memory address materializer count",
    )
    _require_u16(len(descriptor_ref_keys), f"{subject} descriptor-ref count")
    _require_u16(len(table.guards), f"{subject} guard count")
    _require_u16(len(table.attr_copies), f"{subject} attr-copy count")
    _require_u16(len(table.literal_data), f"{subject} literal-data byte count")
    _require_u16(len(table.tied_results), f"{subject} tied-result count")
    _require_u16(len(table.emits), f"{subject} emit count")
    _require_u16(len(table.diagnostics), f"{subject} diagnostic count")

    diagnostic_param_count = 0
    for index, row in enumerate(table.diagnostics):
        diagnostic_subject = f"{subject} diagnostic {index}"
        _require_u16(
            diagnostic_param_count,
            f"{diagnostic_subject} param start",
        )
        param_count = len(row.params)
        _require_target_diagnostic_param_count(
            param_count,
            f"{diagnostic_subject} param count",
        )
        for param_index, param in enumerate(row.params):
            param_subject = f"{diagnostic_subject} param {param_index}"
            _require_u16(param.value_ref_index, f"{param_subject} value-ref index")
            if param.kind == DiagnosticParamKind.VALUE_TYPE:
                _require_table_index(
                    param.value_ref_index,
                    len(table.value_refs),
                    f"{param_subject} value-ref index",
                    "value-ref",
                )
                if table.value_refs[param.value_ref_index].source_node_index:
                    raise ValueError(f"{param_subject} must reference its local diagnostic source op")
            _require_i64(param.i64_value, f"{param_subject} i64 value")
            _require_u32(param.u32_value, f"{param_subject} u32 value")
            if isinstance(param.u64_value, int):
                _require_u64(param.u64_value, f"{param_subject} u64 value")
        diagnostic_param_count += len(lower_rule_rows.diagnostic_stored_params(row))
    _require_u16(diagnostic_param_count, f"{subject} diagnostic-param count")

    for index, row in enumerate(table.type_patterns):
        _validate_type_pattern_c_shape(
            f"{subject} type-pattern {index}",
            row.type_pattern,
        )

    for index, row in enumerate(table.value_refs):
        row_subject = f"{subject} value-ref {index}"
        _require_u8(row.source_node_index, f"{row_subject} source-node index")
        _require_u16(row.index, f"{row_subject} index")
        _require_u16(row.element_index, f"{row_subject} element index")
        _require_u16(row.materializer_index, f"{row_subject} materializer index")
        if row.materializer_index:
            _require_one_based_table_index(
                row.materializer_index,
                len(source_contract.materializers),
                f"{row_subject} materializer index",
                "materializer",
            )

    for index, row in enumerate(table.source_nodes):
        row_subject = f"{subject} source-node {index}"
        _require_u8(row.parent_node_index, f"{row_subject} parent-node index")
        _require_u16(
            row.parent_value_ref_index,
            f"{row_subject} parent value-ref index",
        )
        _require_table_index(
            row.parent_value_ref_index,
            len(table.value_refs),
            f"{row_subject} parent value-ref index",
            "value-ref",
        )
        _require_u16(
            row.node_value_ref_index,
            f"{row_subject} node value-ref index",
        )
        _require_table_index(
            row.node_value_ref_index,
            len(table.value_refs),
            f"{row_subject} node value-ref index",
            "value-ref",
        )
        _require_u16(row.guard_start, f"{row_subject} guard start")
        _require_u16(row.guard_count, f"{row_subject} guard count")
        _require_table_range(
            row.guard_start,
            row.guard_count,
            len(table.guards),
            f"{row_subject} guard range",
            "guard",
        )

    for index, row in enumerate(table.source_memories):
        row_subject = f"{subject} source-memory {index}"
        constraint = row.constraint
        _require_u8(
            constraint.element_byte_count,
            f"{row_subject} element byte count",
        )
        _require_u16(
            constraint.vector_lane_count or 0,
            f"{row_subject} vector lane count",
        )
        _require_i64(
            constraint.vector_lane_byte_stride,
            f"{row_subject} vector lane byte stride",
        )
        _require_i64(
            constraint.static_byte_offset_minimum,
            f"{row_subject} static byte offset minimum",
        )
        _require_i64(
            constraint.static_byte_offset_maximum,
            f"{row_subject} static byte offset maximum",
        )
        _require_u16(
            constraint.minimum_alignment,
            f"{row_subject} minimum alignment",
        )
        dynamic_term_count = constraint.dynamic_term_count
        if dynamic_term_count is not None:
            _require_u8_not_reserved_any(
                dynamic_term_count,
                f"{row_subject} dynamic term count",
            )
        _require_u8_not_reserved_any(
            constraint.dynamic_term_count_minimum,
            f"{row_subject} minimum dynamic term count",
        )
        if constraint.dynamic_view_base_term_count is not None:
            _require_u8_not_reserved_any(
                constraint.dynamic_view_base_term_count,
                f"{row_subject} dynamic view-base term count",
            )
        if constraint.dynamic_byte_stride is not None:
            _require_i64(
                constraint.dynamic_byte_stride,
                f"{row_subject} dynamic byte stride",
            )
        _require_u8(
            constraint.byte_offset_bit_count,
            f"{row_subject} byte offset bit count",
        )
        _require_u8(
            constraint.dynamic_offset_unsigned_bit_count,
            f"{row_subject} dynamic byte offset unsigned bit count",
        )
        if len(row.rejection_diagnostic_indices) != len(SourceMemoryRejectionReason):
            raise ValueError(f"{row_subject} rejection diagnostic count disagrees with source-memory rejection reasons")
        for reason, diagnostic_index in zip(
            SourceMemoryRejectionReason,
            row.rejection_diagnostic_indices,
            strict=True,
        ):
            _require_u16(
                diagnostic_index,
                f"{row_subject} {reason.value} diagnostic index",
            )
            _require_optional_table_index(
                diagnostic_index,
                len(table.diagnostics),
                f"{row_subject} {reason.value} diagnostic index",
                "diagnostic",
            )
    for index, row in enumerate(table.guards):
        row_subject = f"{subject} guard {index}"
        _require_u16(row.value_ref_index, f"{row_subject} value-ref index")
        _require_u16(
            row.other_value_ref_index,
            f"{row_subject} other value-ref index",
        )
        if lower_rule_rows.guard_uses_value_ref(row.kind):
            _require_table_index(
                row.value_ref_index,
                len(table.value_refs),
                f"{row_subject} value-ref index",
                "value-ref",
            )
            if table.value_refs[row.value_ref_index].source_node_index:
                raise ValueError(f"{row_subject} must reference its local guarded source op")
        if lower_rule_rows.guard_uses_other_value_ref(row.kind):
            _require_table_index(
                row.other_value_ref_index,
                len(table.value_refs),
                f"{row_subject} other value-ref index",
                "value-ref",
            )
            if table.value_refs[row.other_value_ref_index].source_node_index:
                raise ValueError(f"{row_subject} must reference its local guarded source op")
        _require_u16(row.attr_index, f"{row_subject} attr index")
        _require_u16(row.type_pattern_index, f"{row_subject} type-pattern index")
        if row.kind == GuardKind.VALUE_TYPE:
            _require_table_index(
                row.type_pattern_index,
                len(table.type_patterns),
                f"{row_subject} type-pattern index",
                "type-pattern",
            )
        _require_u16(row.diagnostic_index, f"{row_subject} diagnostic index")
        _require_optional_table_index(
            row.diagnostic_index,
            len(table.diagnostics),
            f"{row_subject} diagnostic index",
            "diagnostic",
        )
        _require_u64(row.u64, f"{row_subject} u64 payload")
        if row.kind in (GuardKind.I64_ARRAY_ELEMENT_RANGE, GuardKind.I64_ARRAY_ELEMENT_MULTIPLE):
            _require_u16(row.u64, f"{row_subject} array element index")
        if row.kind in (
            GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
            GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
        ):
            _require_u32(row.u64, f"{row_subject} storage payload multiple")
            _require_u32(
                row.minimum_i64,
                f"{row_subject} storage unit bit count",
            )
            _require_u32(
                row.maximum_i64,
                f"{row_subject} maximum lane count",
            )
        _require_u16(row.register_class_id, f"{row_subject} register class id")
        _require_i64(row.minimum_i64, f"{row_subject} minimum i64")
        _require_i64(row.maximum_i64, f"{row_subject} maximum i64")
        _require_i64(row.addend, f"{row_subject} power-of-two addend")

    for index, row in enumerate(table.attr_copies):
        row_subject = f"{subject} attr-copy {index}"
        _require_u8(row.source_node_index, f"{row_subject} source-node index")
        if row.source_node_index and not lower_rule_rows.attr_copy_uses_source_attr(row.kind):
            raise ValueError(f"{row_subject} kind cannot select a related source node")
        _require_u8(row.source_attr_index, f"{row_subject} source attr index")
        _require_u8(
            row.source_operand_field_index,
            f"{row_subject} source operand field index",
        )
        _require_u16(
            row.other_source_attr_index,
            f"{row_subject} other source attr index",
        )
        _require_u16(
            row.source_element_index,
            f"{row_subject} source element index",
        )
        _require_u8(
            row.source_element_count,
            f"{row_subject} source element count",
        )
        _require_u8(
            row.source_element_bit_width,
            f"{row_subject} source element bit width",
        )
        _require_u8(row.target_bit_offset, f"{row_subject} target bit offset")
        _require_u16(row.value_ref_index, f"{row_subject} value-ref index")
        if lower_rule_rows.attr_copy_uses_value_ref(row.kind):
            _require_table_index(
                row.value_ref_index,
                len(table.value_refs),
                f"{row_subject} value-ref index",
                "value-ref",
            )
        _require_u16(row.other_value_ref_index, f"{row_subject} other value-ref index")
        if lower_rule_rows.attr_copy_uses_other_value_ref(row.kind):
            _require_table_index(
                row.other_value_ref_index,
                len(table.value_refs),
                f"{row_subject} other value-ref index",
                "value-ref",
            )
        _require_u8(row.dynamic_term_index, f"{row_subject} dynamic term index")
        _require_i64(row.literal_i64, f"{row_subject} literal i64")
        _require_u16(row.literal_data_offset, f"{row_subject} literal-data offset")
        _require_u8(row.literal_data_length, f"{row_subject} literal-data length")
        if row.kind == LowerAttrCopyKind.READ_ONLY_DATA_LITERAL:
            if row.literal_data_length == 0:
                raise ValueError(f"{row_subject} literal-data length must be positive")
            if row.literal_data_offset + row.literal_data_length > len(table.literal_data):
                raise ValueError(f"{row_subject} literal-data range exceeds the generated pool")

    for index, row in enumerate(table.tied_results):
        row_subject = f"{subject} tied-result {index}"
        _require_u16(row.result_index, f"{row_subject} result index")
        _require_u16(row.operand_index, f"{row_subject} operand index")

    for index, row in enumerate(table.emits):
        row_subject = f"{subject} emit {index}"
        is_structural_emit = row.kind in _STRUCTURAL_EMIT_KINDS
        _require_u16(row.structural_offset, f"{row_subject} structural offset")
        _require_u16(
            row.structural_unit_count,
            f"{row_subject} structural unit count",
        )
        if is_structural_emit:
            projected_slice = row.kind in (LowerEmitKind.REGISTER_SLICE, LowerEmitKind.REGISTER_SLICE_CLASS) and row.attr_copy_count == 1 and row.structural_offset == row.attr_copy_start
            if row.tied_result_start != 0 or row.tied_result_count != 0 or ((row.attr_copy_start != 0 or row.attr_copy_count != 0) and not projected_slice):
                raise ValueError(f"{row_subject} structural emit cannot carry descriptor table ranges")
            if row.kind not in (LowerEmitKind.REGISTER_SLICE, LowerEmitKind.REGISTER_SLICE_CLASS) and row.structural_offset != 0:
                raise ValueError(f"{row_subject} only register-slice emits can carry a structural offset")
            if (
                row.kind not in (LowerEmitKind.REGISTER_SLICE, LowerEmitKind.REGISTER_SLICE_CLASS, LowerEmitKind.REGISTER_CONCAT, LowerEmitKind.REGISTER_CONCAT_PER_LANE_SEQUENCE)
                and row.structural_unit_count != 0
            ):
                raise ValueError(f"{row_subject} only register-slice and register-concat emits can carry a structural unit count")
        elif row.structural_offset != 0 or row.structural_unit_count != 0:
            raise ValueError(f"{row_subject} descriptor emit cannot carry a structural payload")
        _require_u8(row.flags, f"{row_subject} flags")
        if not isinstance(row.operand_materialization, DescriptorOperandMaterialization):
            raise ValueError(f"{row_subject} has invalid operand materialization: {row.operand_materialization!r}")
        if is_structural_emit and row.operand_materialization is not DescriptorOperandMaterialization.DIRECT:
            raise ValueError(f"{row_subject} structural emit cannot materialize descriptor operands")
        _require_u16(row.operand_ref_start, f"{row_subject} operand-ref start")
        _require_unsigned_bits(
            row.operand_ref_count,
            4,
            f"{row_subject} operand-ref count",
        )
        _require_table_range(
            row.operand_ref_start,
            row.operand_ref_count,
            len(table.value_refs),
            f"{row_subject} operand-ref range",
            "value-ref",
        )
        _require_u16(row.copy_operand_mask, f"{row_subject} copy operand mask")
        if row.operand_ref_count < 16:
            allowed_operand_mask = (1 << row.operand_ref_count) - 1
            if row.copy_operand_mask & ~allowed_operand_mask:
                raise ValueError(f"{row_subject} copy operand mask references an operand outside operand-ref range: {row.copy_operand_mask}")
        _require_unsigned_bits(
            row.accumulator_operand_index,
            2,
            f"{row_subject} accumulator operand index",
        )
        if row.kind == LowerEmitKind.DESCRIPTOR_OP_ACCUMULATE_LANES and row.accumulator_operand_index >= row.operand_ref_count:
            raise ValueError(f"{row_subject} accumulator operand index is outside operand-ref range: {row.accumulator_operand_index}")
        _require_u16(row.result_ref_start, f"{row_subject} result-ref start")
        _require_u16(
            row.result_register_class_id,
            f"{row_subject} result register class id",
        )
        _require_u16(
            row.result_type_pattern_start,
            f"{row_subject} result type-pattern start",
        )
        _require_unsigned_bits(
            row.result_ref_count,
            3,
            f"{row_subject} result-ref count",
        )
        if row.flags & LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN and row.flags & LOWER_EMIT_FLAG_RESULT_DESCRIPTOR_TYPE:
            raise ValueError(f"{row_subject} cannot use both result type-pattern and descriptor result-type flags")
        if row.flags & LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN and row.result_ref_count != 0 and not row.flags & LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS:
            raise ValueError(f"{row_subject} result type-pattern requires an explicit result bind range")
        if row.kind == LowerEmitKind.REGISTER_SLICE_CLASS:
            if source_contract.descriptor_set.reg_class_by_id(row.result_register_class_id) is None:
                raise ValueError(f"{row_subject} result register class ID {row.result_register_class_id} is unavailable in '{source_contract.descriptor_set.key}'")
        elif row.flags & LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN:
            _require_table_range(
                row.result_type_pattern_start,
                row.result_ref_count,
                len(table.type_patterns),
                f"{row_subject} result type-pattern range",
                "type-pattern",
            )
        else:
            _require_table_range(
                row.result_ref_start,
                row.result_ref_count,
                len(table.value_refs),
                f"{row_subject} result-ref range",
                "value-ref",
            )
        _require_u16(
            row.result_bind_ref_start,
            f"{row_subject} result bind-ref start",
        )
        if row.flags & LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS:
            _require_table_range(
                row.result_bind_ref_start,
                row.result_ref_count,
                len(table.value_refs),
                f"{row_subject} result bind-ref range",
                "value-ref",
            )
        _require_u16(row.attr_copy_start, f"{row_subject} attr-copy start")
        _require_unsigned_bits(
            row.attr_copy_count,
            5,
            f"{row_subject} attr-copy count",
        )
        _require_table_range(
            row.attr_copy_start,
            row.attr_copy_count,
            len(table.attr_copies),
            f"{row_subject} attr-copy range",
            "attr-copy",
        )
        has_read_only_data_attributes = any(attr_copy.kind.is_read_only_data for attr_copy in table.attr_copies[row.attr_copy_start : row.attr_copy_start + row.attr_copy_count])
        if row.has_read_only_data_attributes != has_read_only_data_attributes:
            raise ValueError(f"{row_subject} read-only data flag does not match its attribute projections")
        _require_u16(row.tied_result_start, f"{row_subject} tied-result start")
        _require_unsigned_bits(
            row.tied_result_count,
            3,
            f"{row_subject} tied-result count",
        )
        _require_table_range(
            row.tied_result_start,
            row.tied_result_count,
            len(table.tied_results),
            f"{row_subject} tied-result range",
            "tied-result",
        )
        _require_u16(
            row.source_memory_ordinal,
            f"{row_subject} source-memory ordinal",
        )
        if row.source_memory_ordinal != LOWER_SOURCE_MEMORY_NONE:
            _require_one_based_table_index(
                row.source_memory_ordinal,
                len(table.source_memories),
                f"{row_subject} source-memory ordinal",
                "source-memory",
            )

    for index, row in enumerate(table.rules):
        row_subject = f"{subject} rule {index}"
        _require_u8(row.flags, f"{row_subject} flags")
        action_range_count = int(row.emit_count != 0) + int(row.alias_ref_count != 0) + int(row.elide_ref_count != 0)
        if action_range_count > 1:
            raise ValueError(f"{row_subject} cannot carry more than one action range")
        if row.emit_count == 0 and row.emit_start != 0:
            raise ValueError(f"{row_subject} inactive emit range has a nonzero start")
        if row.alias_ref_count == 0 and row.alias_ref_start != 0:
            raise ValueError(f"{row_subject} inactive alias-ref range has a nonzero start")
        if row.elide_ref_count == 0 and row.elide_ref_start != 0:
            raise ValueError(f"{row_subject} inactive elide-ref range has a nonzero start")
        if row.report_key:
            _require_report_key(row.report_key, f"{row_subject} report key")
        _require_u8(row.temporary_count, f"{row_subject} temporary count")
        if row.source_node_start >= 1 << (16 - SOURCE_NODE_COUNT_BITS):
            raise ValueError(f"{row_subject} source-node start exceeds packed capacity")
        _require_u8(row.source_node_count, f"{row_subject} source-node count")
        if row.source_node_count + 1 > MAX_SOURCE_NODES:
            raise ValueError(f"{row_subject} source-node count exceeds capacity")
        if row.source_node_count == 0 and row.source_node_start != 0:
            raise ValueError(f"{row_subject} inactive source-node range has a nonzero start")
        _require_table_range(
            row.source_node_start,
            row.source_node_count,
            len(table.source_nodes),
            f"{row_subject} source-node range",
            "source-node",
        )
        source_node_guard_count = 0
        for source_node_index in range(1, row.source_node_count + 1):
            source_node = table.source_nodes[row.source_node_start + source_node_index - 1]
            node_subject = f"{row_subject} source-node {source_node_index}"
            if source_node.parent_node_index >= source_node_index:
                raise ValueError(f"{node_subject} parent must precede the related node")
            parent_ref = table.value_refs[source_node.parent_value_ref_index]
            node_ref = table.value_refs[source_node.node_value_ref_index]
            if parent_ref.source_node_index != source_node.parent_node_index:
                raise ValueError(f"{node_subject} parent value-ref selects source node {parent_ref.source_node_index}, expected {source_node.parent_node_index}")
            if node_ref.source_node_index != source_node_index:
                raise ValueError(f"{node_subject} local value-ref selects source node {node_ref.source_node_index}, expected {source_node_index}")
            if source_node.relation in (
                SourceNodeRelation.ADJACENT_UNIQUE_USER,
                SourceNodeRelation.EXCLUSIVE_USER,
            ):
                parent_kind = SourceValueKind.RESULT
                node_kind = SourceValueKind.OPERAND
            elif source_node.relation in (
                SourceNodeRelation.ADJACENT_DEFINITION,
                SourceNodeRelation.EXCLUSIVE_DEFINITION,
            ):
                parent_kind = SourceValueKind.OPERAND
                node_kind = SourceValueKind.RESULT
            else:
                raise ValueError(f"{node_subject} has an unknown relation")
            if parent_ref.kind is not parent_kind or node_ref.kind is not node_kind:
                raise ValueError(f"{node_subject} connection value-ref kinds do not match relation {source_node.relation.value!r}")
            if parent_ref.materializer_index or node_ref.materializer_index:
                raise ValueError(f"{node_subject} connection value-refs cannot use materializers")
            source_node_guard_count += source_node.guard_count
        _require_u16(
            row.guard_count + source_node_guard_count,
            f"{row_subject} aggregate guard count",
        )
        _require_u16(row.guard_start, f"{row_subject} guard start")
        _require_u8(row.guard_count, f"{row_subject} guard count")
        _require_table_range(
            row.guard_start,
            row.guard_count,
            len(table.guards),
            f"{row_subject} guard range",
            "guard",
        )
        _require_u16(row.emit_start, f"{row_subject} emit start")
        _require_u16(row.emit_count, f"{row_subject} emit count")
        _require_table_range(
            row.emit_start,
            row.emit_count,
            len(table.emits),
            f"{row_subject} emit range",
            "emit",
        )
        if row.emit_count:
            has_descriptor_emit = any(table.emits[row.emit_start + emit_ordinal].descriptor is not None for emit_ordinal in range(row.emit_count))
            if not has_descriptor_emit:
                if row.primary_emit_ordinal != LOWER_RULE_PRIMARY_EMIT_NONE:
                    raise ValueError(f"{row_subject} structural emit program has a primary emit ordinal")
            else:
                if row.primary_emit_ordinal == LOWER_RULE_PRIMARY_EMIT_NONE:
                    raise ValueError(f"{row_subject} has no primary descriptor emit")
                if row.primary_emit_ordinal >= row.emit_count:
                    raise ValueError(f"{row_subject} primary emit ordinal exceeds its emit range")
                primary_emit = table.emits[row.emit_start + row.primary_emit_ordinal]
                if primary_emit.descriptor is None:
                    raise ValueError(f"{row_subject} primary emit does not carry a descriptor")
        elif row.primary_emit_ordinal != LOWER_RULE_PRIMARY_EMIT_NONE:
            raise ValueError(f"{row_subject} inactive emit range has a primary emit ordinal")
        _require_u16(row.alias_ref_start, f"{row_subject} alias-ref start")
        _require_u8(row.alias_ref_count, f"{row_subject} alias-ref count")
        _require_table_range(
            row.alias_ref_start,
            row.alias_ref_count * 2,
            len(table.value_refs),
            f"{row_subject} alias-ref range",
            "value-ref",
        )
        _require_u16(row.elide_ref_start, f"{row_subject} elide-ref start")
        _require_u8(row.elide_ref_count, f"{row_subject} elide-ref count")
        _require_table_range(
            row.elide_ref_start,
            row.elide_ref_count,
            len(table.value_refs),
            f"{row_subject} elide-ref range",
            "value-ref",
        )
        visible_value_ref_indices: list[int] = []
        visible_value_ref_indices.extend(range(row.alias_ref_start, row.alias_ref_start + row.alias_ref_count * 2))
        visible_value_ref_indices.extend(range(row.elide_ref_start, row.elide_ref_start + row.elide_ref_count))
        for emit_index in range(row.emit_start, row.emit_start + row.emit_count):
            emit = table.emits[emit_index]
            visible_value_ref_indices.extend(
                range(
                    emit.operand_ref_start,
                    emit.operand_ref_start + emit.operand_ref_count,
                )
            )
            if emit.kind != LowerEmitKind.REGISTER_SLICE_CLASS and not emit.flags & LOWER_EMIT_FLAG_RESULT_TYPE_PATTERN:
                visible_value_ref_indices.extend(
                    range(
                        emit.result_ref_start,
                        emit.result_ref_start + emit.result_ref_count,
                    )
                )
            if emit.flags & LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS:
                visible_value_ref_indices.extend(
                    range(
                        emit.result_bind_ref_start,
                        emit.result_bind_ref_start + emit.result_ref_count,
                    )
                )
            for attr_copy_index in range(
                emit.attr_copy_start,
                emit.attr_copy_start + emit.attr_copy_count,
            ):
                attr_copy = table.attr_copies[attr_copy_index]
                if attr_copy.source_node_index > row.source_node_count:
                    raise ValueError(f"{row_subject} attr-copy {attr_copy_index} selects source node {attr_copy.source_node_index} outside its source graph")
                if lower_rule_rows.attr_copy_uses_value_ref(attr_copy.kind):
                    visible_value_ref_indices.append(attr_copy.value_ref_index)
                if lower_rule_rows.attr_copy_uses_other_value_ref(attr_copy.kind):
                    visible_value_ref_indices.append(attr_copy.other_value_ref_index)
        for value_ref_index in visible_value_ref_indices:
            source_node_index = table.value_refs[value_ref_index].source_node_index
            if source_node_index > row.source_node_count:
                raise ValueError(f"{row_subject} value-ref {value_ref_index} selects source node {source_node_index} outside its source graph")

    for index, row in enumerate(table.spans):
        row_subject = f"{subject} span {index}"
        _require_u16(row.rule_start, f"{row_subject} rule start")
        _require_u16(row.rule_count, f"{row_subject} rule count")
        _require_table_range(
            row.rule_start,
            row.rule_count,
            len(table.rules),
            f"{row_subject} rule range",
            "rule",
        )
        for rule_index in range(row.rule_start, row.rule_start + row.rule_count):
            rule = table.rules[rule_index]
            if rule.source_op is not row.source_op:
                raise ValueError(f"{row_subject} rule range contains rule {rule_index} for source op '{rule.source_op.name}', expected '{row.source_op.name}'")


def _validate_type_pattern_c_shape(subject: str, type_pattern: TypePattern) -> None:
    if type_pattern.kind not in {"vector", "view"}:
        return
    _require_u8(len(type_pattern.dims), f"{subject} rank")
    for index, dim in enumerate(type_pattern.dims):
        _require_u16(dim, f"{subject} static dim {index}")
    if type_pattern.kind == "view":
        return
    if type_pattern.lanes is not None:
        _require_u16(type_pattern.lanes, f"{subject} static lanes")
    if isinstance(type_pattern.minimum_lanes, int):
        _require_u64(type_pattern.minimum_lanes, f"{subject} minimum lanes")
    if isinstance(type_pattern.maximum_lanes, int):
        _require_u64(type_pattern.maximum_lanes, f"{subject} maximum lanes")
    if isinstance(type_pattern.minimum_static_elements, int):
        _require_u64(
            type_pattern.minimum_static_elements,
            f"{subject} minimum static elements",
        )
    if isinstance(type_pattern.maximum_static_elements, int):
        _require_u64(
            type_pattern.maximum_static_elements,
            f"{subject} maximum static elements",
        )


def _require_u8(value: int, subject: str) -> None:
    if not 0 <= value <= _U8_MAX:
        raise ValueError(f"{subject} exceeds uint8_t: {value}")


def _require_unsigned_bits(value: int, bit_count: int, subject: str) -> None:
    if not 0 <= value < 1 << bit_count:
        raise ValueError(f"{subject} exceeds {bit_count}-bit unsigned storage: {value}")


def _require_u8_not_reserved_any(value: int, subject: str) -> None:
    if not 0 <= value < _U8_MAX:
        raise ValueError(f"{subject} exceeds uint8_t reserved-any range: {value}")


def _require_target_diagnostic_param_count(value: int, subject: str) -> None:
    if value > MAX_TARGET_DIAGNOSTIC_PARAMS:
        raise ValueError(f"{subject} exceeds target diagnostic param capacity: {value}")
    _require_u8(value, subject)


def _require_u16(value: int, subject: str) -> None:
    if not 0 <= value <= _U16_MAX:
        raise ValueError(f"{subject} exceeds uint16_t: {value}")


def _require_u32(value: int, subject: str) -> None:
    if not 0 <= value <= _U32_MAX:
        raise ValueError(f"{subject} exceeds uint32_t: {value}")


def _require_u64(value: int, subject: str) -> None:
    if not 0 <= value <= _U64_MAX:
        raise ValueError(f"{subject} exceeds uint64_t: {value}")


def _require_i64(value: int, subject: str) -> None:
    if not _I64_MIN <= value <= _I64_MAX:
        raise ValueError(f"{subject} exceeds int64_t: {value}")


def _require_report_key(value: str, subject: str) -> None:
    if any(char.isspace() for char in value):
        raise ValueError(f"{subject} must not contain whitespace: {value!r}")
    if value != value.strip(".") or ".." in value:
        raise ValueError(f"{subject} must not have empty segments: {value!r}")


def _require_table_index(
    index: int,
    row_count: int,
    subject: str,
    table_name: str,
) -> None:
    if 0 <= index < row_count:
        return
    raise ValueError(f"{subject} references missing {table_name} row: index={index} rows={row_count}")


def _require_one_based_table_index(
    ordinal: int,
    row_count: int,
    subject: str,
    table_name: str,
) -> None:
    if 1 <= ordinal <= row_count:
        return
    raise ValueError(f"{subject} references missing {table_name} row: ordinal={ordinal} rows={row_count}")


def _require_optional_table_index(
    index: int,
    row_count: int,
    subject: str,
    table_name: str,
) -> None:
    if index == 0xFFFF:
        return
    _require_table_index(index, row_count, subject, table_name)


def _require_table_range(
    start: int,
    count: int,
    row_count: int,
    subject: str,
    table_name: str,
) -> None:
    if start < 0 or count < 0:
        raise ValueError(f"{subject} has negative {table_name} range: start={start} count={count}")
    if start > row_count or start + count > row_count:
        raise ValueError(f"{subject} exceeds {table_name} table: start={start} count={count} rows={row_count}")


def _op_header_includes(table: CompiledLowerRuleSet) -> tuple[str, ...]:
    source_ops = (
        *(rule.source_op for rule in table.rules),
        *(source_node.source_op for source_node in table.source_nodes),
    )
    dialect_names = {source_op.group.name for source_op in source_ops if source_op.group is not None}
    return tuple(f"loom/ops/{name}/ops.h" for name in sorted(dialect_names))


def _materializer_includes(table: ContractFragment) -> tuple[str, ...]:
    return tuple(sorted({materializer.header for materializer in table.materializers}))


def _collect_report_keys(table: CompiledLowerRuleSet) -> tuple[str, ...]:
    report_key_counts: dict[str, int] = {}
    for rule in table.rules:
        if not rule.report_key:
            continue
        report_key_counts[rule.report_key] = report_key_counts.get(rule.report_key, 0) + 1
    report_keys = tuple(report_key_counts)
    if len(report_keys) <= lower_rule_rows.LOWER_RULE_REPORT_KEY_ORDINAL_MAX:
        return report_keys
    first_ordinals = {key: index for index, key in enumerate(report_keys)}
    return tuple(
        sorted(
            report_keys,
            key=lambda key: (-report_key_counts[key], first_ordinals[key]),
        )
    )
