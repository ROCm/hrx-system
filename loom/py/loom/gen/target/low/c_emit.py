# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""C emission for compiled low descriptor sets."""

from __future__ import annotations

from collections.abc import Sequence

from loom.gen.support import c_arrays
from loom.gen.support.generated_file import line_comment_header
from loom.gen.support.string_pool import CStringBank, CStringLayout, emit_c_string_pool, layout_c_string_pool
from loom.gen.target.low import attr_indices, c_spelling, validation
from loom.gen.target.low.compiled import (
    CompiledAsmForm,
    CompiledAsmLayout,
    CompiledAsmOperandType,
    CompiledAsmResultType,
    CompiledDescriptorSet,
    CompiledOperandForm,
    CompiledScheduleClassTable,
    CompiledScheduleModel,
    DescriptorIdentityDomain,
    DescriptorSetView,
    append_interned_sequence,
)
from loom.gen.target.low.native_assembly import NativeAsmValuePool, native_asm_value_row_lines
from loom.gen.target.low.views import descriptor_set_view_metadata_string_label
from loom.target.low_descriptors import (
    LOW_DESCRIPTOR_SET_ORDINAL_NONE,
    Descriptor,
    DescriptorFlag,
    DescriptorSet,
    Hazard,
    HazardReferenceKind,
    InstructionClass,
    Operand,
    OperandRole,
    OwnershipEffect,
    RegClass,
    RegClassFlag,
    descriptor_stable_id,
    operand_source_binding,
    schedule_model_stable_id,
)


def _emit_ownership_tables(lines: list[str], view: DescriptorSetView) -> list[str]:
    """Indexes instruction effects in SSA order without widening numeric rows."""
    offsets: list[int] = []
    effects: list[OwnershipEffect] = []
    spans: dict[tuple[OwnershipEffect, ...], int] = {}
    for descriptor in view.descriptors:
        span = tuple(operand.ownership for operand in descriptor.operands if operand.role is OperandRole.RESULT or validation.operand_role_is_packet_input(operand.role))
        if any(effect is not OwnershipEffect.NONE for effect in span):
            start, _ = append_interned_sequence(span, effects, spans)
            validation.validate_u16(start + 1, "ownership span offset")
            offsets.append(start + 1)
        else:
            offsets.append(0)
    if not effects:
        return []
    prefix = f"k{view.spec.c_table_prefix}Ownership"
    c_arrays.append_value_array(lines, "uint16_t", prefix + "Offsets", [str(offset) for offset in offsets])
    c_arrays.append_value_array(lines, "loom_low_ownership_effect_t", prefix + "Effects", [effect.c_name for effect in effects])
    return [
        f"    .ownership_offsets = {prefix}Offsets,",
        f"    .ownership_effects = {prefix}Effects,",
    ]


def _has_positive_effect_separations(
    view: DescriptorSetView,
    model: CompiledScheduleModel,
) -> bool:
    producer_events = {effect.producer_event for descriptor in view.descriptors for effect in descriptor.effects if effect.producer_event is not None}
    consumer_events = {effect.consumer_event for descriptor in view.descriptors for effect in descriptor.effects if effect.consumer_event is not None}
    return any(
        separation.minimum_issue_separation_cycles > 0 and separation.producer_event in producer_events and separation.consumer_event in consumer_events for separation in model.event_separations
    )


def _operand_flag_expr(operand: Operand, rematerializable: bool) -> str:
    flag_expr = c_spelling.flag_expr(operand.flags)
    if not rematerializable:
        return flag_expr
    rematerializable_flag = "LOOM_LOW_OPERAND_FLAG_REMATERIALIZABLE"
    if flag_expr == "0":
        return rematerializable_flag
    return f"{flag_expr} | {rematerializable_flag}"


def _hazard_reference_kind(hazard: Hazard) -> HazardReferenceKind:
    if hazard.resource is not None:
        return HazardReferenceKind.RESOURCE
    if hazard.counter_id is not None:
        return HazardReferenceKind.COUNTER
    if hazard.target_id is not None:
        return HazardReferenceKind.TARGET
    raise ValueError("hazard has no reference")


def _hazard_reference_id(hazard: Hazard, resource_ids: dict[str, int]) -> int:
    if hazard.resource is not None:
        return resource_ids[hazard.resource]
    if hazard.counter_id is not None:
        return hazard.counter_id
    if hazard.target_id is not None:
        return hazard.target_id
    raise ValueError("hazard has no reference")


def emit_header_for_spec(
    compiled: CompiledDescriptorSet,
    header_spec: DescriptorSet,
    descriptor_ordinals: Sequence[int] | None = None,
) -> str:
    if descriptor_ordinals is None:
        descriptor_ordinals = range(len(header_spec.descriptors))
    if len(descriptor_ordinals) != len(header_spec.descriptors):
        raise ValueError(f"descriptor set header '{header_spec.key}' has mismatched descriptor ordinals")
    lines = [
        "// Copyright 2026 The IREE Authors",
        "//",
        "// Licensed under the Apache License v2.0 with LLVM Exceptions.",
        "// See https://llvm.org/LICENSE.txt for license information.",
        "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "",
        *line_comment_header("//", generator="loom.gen.target.low.low_descriptors"),
        "",
        f"#ifndef {header_spec.header_guard}",
        f"#define {header_spec.header_guard}",
        "",
        '#include "loom/codegen/low/descriptors.h"',
        '#include "loom/codegen/low/immediate_fields.h"',
        "",
    ]
    lines.extend(
        c_spelling.descriptor_ref_define(
            header_spec,
            descriptor.key,
            descriptor_ordinal,
        )
        for descriptor, descriptor_ordinal in zip(
            header_spec.descriptors,
            descriptor_ordinals,
            strict=True,
        )
    )
    lines.append(f"#define {header_spec.c_enum_prefix}_DESCRIPTOR_SET_ID UINT64_C(0x{descriptor_stable_id(header_spec.key):016x})")
    lines.append(
        f"#define {header_spec.c_enum_prefix}_DESCRIPTOR_SET_ORDINAL {c_spelling.u16_literal(header_spec.descriptor_set_ordinal if header_spec.descriptor_set_ordinal is not None else LOW_DESCRIPTOR_SET_ORDINAL_NONE)}"
    )
    if header_spec.target_key is not None:
        lines.append(f"#define {header_spec.c_enum_prefix}_TARGET_ID UINT64_C(0x{descriptor_stable_id(header_spec.target_key):016x})")
    lines.append("")
    lines.extend(attr_indices.emit_attr_accessors(header_spec.c_enum_prefix, ((descriptor.key, descriptor.immediates) for descriptor in header_spec.descriptors), target_key=header_spec.target_key))
    if formats := header_spec.encoding_formats:
        prefix = f"{header_spec.c_enum_prefix}_FORMAT"
        lines.extend(c_spelling.emit_id_enum(prefix.lower(), [(f"{prefix}_{encoding.name}", encoding.value) for encoding in formats]))
        lines.append("")
        # Only fields with the same canonical position and optionality in
        # every instruction of the format can be read by its encoder.
        fields = ((formats(descriptor.encoding_format_id).name, descriptor.immediates) for descriptor in header_spec.descriptors)
        lines.extend(attr_indices.emit_attr_accessors(prefix, fields, target_key=None))
    missing_reg_classes = [reg_class.name for reg_class in header_spec.reg_classes if reg_class.name not in compiled.reg_class_ids]
    if missing_reg_classes:
        raise ValueError(f"descriptor set header '{header_spec.key}' references reg classes missing from storage set '{compiled.spec.key}': {', '.join(missing_reg_classes)}")
    header_reg_class_ids = [(reg_class, compiled.reg_class_ids[reg_class.name]) for reg_class in header_spec.reg_classes]
    if header_reg_class_ids:
        lines.append("")
        lines.extend(
            c_spelling.emit_id_enum(
                f"{header_spec.c_enum_prefix.lower()}_reg_class_id",
                [
                    (
                        c_spelling.reg_class_id_constant_name(header_spec, reg_class.name),
                        reg_class_id,
                    )
                    for reg_class, reg_class_id in header_reg_class_ids
                ],
            )
        )
    header_register_part_ids = [(part, compiled.register_part_ids[part.name]) for part in header_spec.register_parts if part.name in compiled.register_part_ids]
    if header_register_part_ids:
        lines.append("")
        lines.extend(
            c_spelling.emit_id_enum(
                f"{header_spec.c_enum_prefix.lower()}_register_part_id",
                [
                    (
                        c_spelling.register_part_id_constant_name(header_spec, part.name),
                        part_id,
                    )
                    for part, part_id in header_register_part_ids
                ],
            )
        )
    lines.append("")
    lines.extend(
        [
            "#ifdef __cplusplus",
            'extern "C" {',
            "#endif",
            "",
            f"const loom_low_descriptor_set_t* {header_spec.function_name}(void);",
            "",
            "#ifdef __cplusplus",
            '}  // extern "C"',
            "#endif",
            "",
            f"#endif  // {header_spec.header_guard}",
        ]
    )
    return "\n".join(lines) + "\n"


def emit_header(compiled: CompiledDescriptorSet) -> str:
    return emit_header_for_spec(compiled, compiled.spec)


def _emit_string_pool(compiled: CompiledDescriptorSet, lines: list[str], layout: CStringLayout) -> None:
    spec = compiled.spec
    pool = compiled.string_pool
    lines.extend(
        emit_c_string_pool(
            pool,
            f"k{spec.c_table_prefix}StringData",
            layout=layout,
        )
    )


def _emit_array(
    lines: list[str],
    c_type: str,
    table_prefix: str,
    name: str,
    row_lines: Sequence[list[str]],
) -> None:
    c_arrays.append_struct_array(lines, c_type, f"k{table_prefix}{name}", row_lines)


def _descriptor_identity_row_lines(
    compiled: CompiledDescriptorSet,
    identity_domain: DescriptorIdentityDomain,
    descriptors_by_key: dict[str, Descriptor],
) -> list[list[str]]:
    pool = compiled.string_pool
    rows = []
    for key in identity_domain.keys:
        descriptor = descriptors_by_key.get(key)
        if descriptor is None:
            raise ValueError(f"local descriptor identity domain contains unused key '{key}'")
        rows.append(
            [
                f".key_string_ref = {pool.ref(f'descriptor_{key}')},",
                f".semantic_tag_string_ref = {c_spelling.optional_string_expr(pool, f'semantic_{key}' if descriptor.semantic_tag is not None else None)},",
            ]
        )
    return rows


def _descriptor_row_lines(
    compiled: CompiledDescriptorSet,
    descriptors: Sequence[Descriptor],
    descriptor_rows: Sequence[dict[str, int]],
    identity_ordinals: dict[str, int],
    layout_rows: list[tuple[str, ...]],
    layout_starts: dict[tuple[tuple[str, ...], ...], int],
) -> list[list[str]]:
    pool = compiled.string_pool
    rows = []
    for descriptor, descriptor_row in zip(descriptors, descriptor_rows, strict=True):
        layout = []
        flags = []
        if descriptor_row["value_state_operand_count"]:
            flags.append("LOOM_LOW_DESCRIPTOR_LAYOUT_FLAG_VALUE_STATE")
        if descriptor.schedule_alternatives:
            flags.append("LOOM_LOW_DESCRIPTOR_LAYOUT_FLAG_SCHEDULE_ALTERNATIVES")
        if descriptor.typed_bitcast:
            flags.append("LOOM_LOW_DESCRIPTOR_LAYOUT_FLAG_TYPED_BITCAST")
        for span in ("feature_mask_word", "encoding_field_value", "immediate", "effect", "constraint", "storage_lease", "operand_form"):
            count = descriptor_row[f"{span}_count"]
            start = descriptor_row[f"{span}_start"] if count else 0
            layout.extend((f".{span}_start = {start},", f".{span}_count = {count},"))
        layout.extend(
            (
                f".encoding_format_id = {descriptor.encoding_format_id},",
                f".minimum_packet_operand_count = {descriptor_row['minimum_packet_operand_count']},",
                f".op_kind = {descriptor.op_kind.c_name},",
                f".flags = {' | '.join(flags) or '0'},",
            )
        )
        layout_index, _ = append_interned_sequence((tuple(layout),), layout_rows, layout_starts)
        rows.append(
            [
                f".mnemonic_string_ref = {c_spelling.optional_string_expr(pool, f'mnemonic_{descriptor.key}' if descriptor.mnemonic is not None else None)},",
                f".identity_ordinal = {identity_ordinals[descriptor.key]},",
                f".encoding_id = {c_spelling.encoding_id_expr(descriptor.encoding_id)},",
                f".operand_start = {descriptor_row['operand_start']},",
                f".operand_count = {descriptor_row['operand_count']},",
                f".result_count = {descriptor_row['result_count']},",
                f".layout_index = {layout_index},",
                f".flags = {c_spelling.flag_expr(descriptor.flags)},",
            ]
        )
    return rows


def _descriptor_view_row_lines(
    compiled: CompiledDescriptorSet,
    descriptors: Sequence[Descriptor],
    instruction_classes: Sequence[tuple[InstructionClass, ...]],
    canonical_asm_form_ordinals: Sequence[int | None],
) -> list[list[str]]:
    return [
        [
            f".instruction_class_flags = {c_spelling.flag_expr(instruction_classes[i])},",
            f".schedule_class_id = {compiled.schedule_class_ids[descriptor.schedule_class]},",
            f".canonical_asm_form_ordinal = {c_spelling.canonical_asm_form_ordinal_expr(canonical_asm_form_ordinals[i])},",
        ]
        for i, descriptor in enumerate(descriptors)
    ]


def _storage_lease_row_lines(compiled: CompiledDescriptorSet) -> list[list[str]]:
    pool = compiled.string_pool
    return [
        [
            f".kind = {lease.kind.c_name},",
            f".attachment = {lease.attachment.c_name},",
            f".attachment_index = {lease.attachment_index},",
            f".unit_offset = {lease.unit_offset},",
            f".unit_count = {lease.unit_count},",
            f".release_scope = {lease.release_scope.c_name},",
            f".release_class_id = {lease.release_class_id},",
            f".release_class_name_string_ref = {pool.ref(f'storage_lease_{descriptor_key}_{lease_index}_class')},",
            f".release_action_id = {lease.release_action_id},",
            f".release_action_name_string_ref = {pool.ref(f'storage_lease_{descriptor_key}_{lease_index}_action')},",
            f".release_reason_id = {lease.release_reason_id},",
            f".release_reason_name_string_ref = {pool.ref(f'storage_lease_{descriptor_key}_{lease_index}_reason')},",
            f".flags = {c_spelling.flag_expr(lease.flags)},",
        ]
        for (descriptor_key, lease_index), lease in zip(compiled.storage_lease_labels, compiled.storage_leases, strict=True)
    ]


def _operand_form_row_lines(
    operand_forms: Sequence[CompiledOperandForm],
) -> list[list[str]]:
    return [
        [
            f".replacement_descriptor_ordinal = {operand_form.replacement_descriptor_ordinal},",
            f".operand_map_start = {operand_form.operand_map_start},",
            f".match_start = {operand_form.match_start},",
            f".source_immediate_index = {operand_form.source_immediate_index},",
            f".replacement_immediate_index = {operand_form.replacement_immediate_index},",
            f".immediate_match_index = {operand_form.immediate_match_index},",
            f".operand_map_count = {operand_form.operand_map_count},",
            f".immediate_action = {operand_form.immediate_action.c_name},",
            f".match_count = {operand_form.match_count},",
        ]
        for operand_form in operand_forms
    ]


def _asm_form_row_lines(
    compiled: CompiledDescriptorSet,
    asm_forms: Sequence[CompiledAsmForm],
) -> list[list[str]]:
    pool = compiled.string_pool
    return [
        [
            f".mnemonic_string_ref = {pool.ref(asm_form.mnemonic_label)},",
            f".descriptor_ordinal = {asm_form.descriptor_ordinal},",
            f".layout_index = {asm_form.layout_index},",
        ]
        for asm_form in asm_forms
    ]


def _asm_layout_flags_expr(layout: CompiledAsmLayout) -> str:
    flags = []
    if layout.has_named_immediates:
        flags.append("LOOM_LOW_ASM_LAYOUT_FLAG_NAMED_IMMEDIATES")
    if layout.requires_named_immediates:
        flags.append("LOOM_LOW_ASM_LAYOUT_FLAG_REQUIRED_NAMED_IMMEDIATES")
    if layout.native_owns_immediate_syntax:
        flags.append("LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_IMMEDIATE_SYNTAX")
    if layout.native_uses_descriptor_mnemonic:
        flags.append("LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR")
    if layout.native_uses_form_mnemonic_prefix:
        flags.append("LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX")
    return " | ".join(flags) if flags else "0"


def _asm_layout_row_lines(layouts: Sequence[CompiledAsmLayout]) -> list[list[str]]:
    return [
        [
            f".result_type_start = {layout.result_type_start if layout.result_type_start is not None else 'LOOM_LOW_ASM_RESULT_TYPE_START_NONE'},",
            f".tied_result_start = {layout.tied_result_start},",
            f".operand_segment_start = {layout.operand_segment_start},",
            f".immediate_start = {layout.immediate_start},",
            f".native_assembly_value_start = {layout.native_assembly_value_start},",
            f".tied_result_count = {layout.tied_result_count},",
            f".operand_segment_count = {layout.operand_segment_count},",
            f".explicit_immediate_count = {layout.explicit_immediate_count},",
            f".native_assembly_value_count = {layout.native_assembly_value_count},",
            f".native_mnemonic_data = {layout.native_mnemonic_data},",
            f".flags = {_asm_layout_flags_expr(layout)},",
        ]
        for layout in layouts
    ]


def _asm_result_type_row_lines(
    value_types: Sequence[CompiledAsmResultType],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for value_type in value_types:
        if value_type is None:
            rows.append([".kind = LOOM_LOW_ASM_RESULT_TYPE_KIND_NONE,"])
            continue
        if isinstance(value_type, CompiledAsmOperandType):
            kind = "TIED_OPERAND" if value_type.tied else "OPERAND"
            rows.append([f".kind = LOOM_LOW_ASM_RESULT_TYPE_KIND_{kind},", f".operand_index = {value_type.operand_index},"])
            continue
        kind = "LOOM_LOW_ASM_RESULT_TYPE_KIND_VECTOR" if value_type.vector_lane_count else "LOOM_LOW_ASM_RESULT_TYPE_KIND_SCALAR"
        row = [
            f".kind = {kind},",
            f".element_type = LOOM_SCALAR_TYPE_{value_type.element_type.name},",
        ]
        if value_type.vector_lane_count:
            row.append(f".vector_lane_count = {value_type.vector_lane_count},")
        rows.append(row)
    return rows


def _register_class_row_lines(
    compiled: CompiledDescriptorSet,
    reg_classes: Sequence[RegClass | None],
) -> list[list[str]]:
    pool = compiled.string_pool
    physical_register_widths = {register.name: len(register.atomic_units) for register in compiled.physical_registers}

    def storage_lines(reg_class: RegClass) -> list[str]:
        reg_class_id = compiled.reg_class_ids[reg_class.name]
        if RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in reg_class.flags:
            pressure_set_id = compiled.reg_class_pressure_set_ids[reg_class_id]
            return [
                ".storage = {",
                "  .explicit_registers = {",
                f"    .pressure_set_id = {pressure_set_id},",
                f"    .atomic_unit_count = {physical_register_widths[reg_class.physical_registers[0]]},",
                "  },",
                "},",
            ]
        return [
            ".storage = {",
            "  .fixed_locations = {",
            f"    .fixed_location_base = {reg_class.fixed_location_base},",
            f"    .fixed_location_count = {reg_class.fixed_location_count},",
            "  },",
            "},",
        ]

    return [
        [
            f".name_string_ref = {pool.ref(f'reg_{reg_class.name}')},",
            f".target_bank_id = {reg_class.target_bank_id},",
            f".flags = {c_spelling.flag_expr(reg_class.flags)},",
            f".alloc_unit_bits = {reg_class.alloc_unit_bits},",
            f".allocatable_count = {len(reg_class.physical_registers) if reg_class.physical_registers else reg_class.allocatable_count},",
            *storage_lines(reg_class),
            f".physical_register_candidate_start = {compiled.physical_register_candidate_starts[compiled.reg_class_ids[reg_class.name]] if reg_class.physical_registers else 0},",
            ".candidate_lookup = {",
            f"  .ordinal_start = {compiled.physical_register_candidate_lookups[compiled.reg_class_ids[reg_class.name]].ordinal_start},",
            f"  .register_base = {compiled.physical_register_candidate_lookups[compiled.reg_class_ids[reg_class.name]].register_base},",
            f"  .register_count = {compiled.physical_register_candidate_lookups[compiled.reg_class_ids[reg_class.name]].register_count},",
            "},",
            f".alias_set_id = {reg_class.alias_set_id},",
            f".spill_unit_bits = {reg_class.spill_unit_bits},",
            f".full_register_part_mask = {c_spelling.hex_u32_literal(reg_class.full_register_part_mask)},",
            f".spill_slot_space = {reg_class.spill_slot_space.c_name},",
            f".spill_alignment_log2 = {(reg_class.spill_min_alignment.bit_length() - 1) | ((reg_class.spill_max_alignment.bit_length() - 1) << 4)},",
            f".exchange_condition_class = {compiled.reg_class_ids[reg_class.exchange_condition] if reg_class.exchange_condition else 'LOOM_LOW_REG_CLASS_NONE'},",
        ]
        if reg_class is not None
        else [
            ".name_string_ref = LOOM_STRING_REF_NONE,",
        ]
        for reg_class in reg_classes
    ]


def _timing_event_row_lines(
    compiled: CompiledDescriptorSet,
    model: CompiledScheduleModel,
) -> list[list[str]]:
    separation_ranges = {}
    for index, separation in enumerate(model.event_separations):
        start, _, maximum = separation_ranges.get(separation.producer_event, (index, 0, 0))
        separation_ranges[separation.producer_event] = (
            start,
            index - start + 1,
            max(maximum, separation.minimum_issue_separation_cycles),
        )
    return [
        [
            f".name_string_ref = {compiled.string_pool.ref(f'timing_event_{timing_event.name}')},",
            f".separation_start = {separation_ranges.get(timing_event.name, (0, 0, 0))[0]},",
            f".separation_count = {separation_ranges.get(timing_event.name, (0, 0, 0))[1]},",
            f".maximum_issue_separation_cycles = {separation_ranges.get(timing_event.name, (0, 0, 0))[2]},",
        ]
        for timing_event in model.timing_events
    ]


def _event_separation_row_lines(
    model: CompiledScheduleModel,
) -> list[list[str]]:
    return [
        [
            f".minimum_issue_separation_cycles = {separation.minimum_issue_separation_cycles},",
            f".consumer_event_id = {model.timing_event_ids[separation.consumer_event]},",
            f".model_quality = {separation.model_quality.c_name},",
        ]
        for separation in model.event_separations
    ]


def _resource_row_lines(
    compiled: CompiledDescriptorSet,
    model: CompiledScheduleModel,
) -> list[list[str]]:
    return [
        [
            f".name_string_ref = {compiled.string_pool.ref(f'resource_{resource.name}')},",
            f".capacity_per_cycle = {resource.capacity_per_cycle},",
            f".flags = {c_spelling.flag_expr(resource.flags)},",
            f".kind = {resource.kind.c_name},",
            f".contention_group_id = {resource.contention_group_id},",
            ".calendar = {",
            f"    .slot_start = {calendar.slot_start},",
            f"    .slot_mask = {calendar.slot_mask},",
            f"    .minimum_issue_units = {calendar.minimum_issue_units},",
            f"    .group_ordinal = {calendar.group_ordinal},",
            "},",
        ]
        for resource, calendar in zip(
            model.resources,
            model.resource_calendars,
            strict=True,
        )
    ]


def _issue_use_row_lines(model: CompiledScheduleModel) -> list[list[str]]:
    return [
        [
            f".resource_id = {model.resource_ids[issue_use.resource]},",
            f".cycles = {issue_use.cycles},",
            f".units = {issue_use.units},",
            f".stage = {issue_use.stage},",
            f".kind = {issue_use.kind.c_name},",
        ]
        for issue_use in model.issue_uses
    ]


def _hazard_row_lines(model: CompiledScheduleModel) -> list[list[str]]:
    return [
        [
            f".kind = {hazard.kind.c_name},",
            f".reference_kind = {_hazard_reference_kind(hazard).c_name},",
            f".reference_id = {_hazard_reference_id(hazard, model.resource_ids)},",
            f".producer_stage = {hazard.producer_stage},",
            f".consumer_stage = {hazard.consumer_stage},",
            f".distance = {hazard.distance},",
            f".flags = {c_spelling.flag_expr(hazard.flags)},",
        ]
        for hazard in model.hazards
    ]


def _pressure_delta_row_lines(
    compiled: CompiledDescriptorSet,
    model: CompiledScheduleModel,
) -> list[list[str]]:
    return [
        [
            f".reg_class_id = {compiled.reg_class_ids[pressure.reg_class]},",
            f".delta = {pressure.delta},",
        ]
        for pressure in model.pressure_deltas
    ]


def _schedule_class_row_lines(
    compiled: CompiledDescriptorSet,
    table: CompiledScheduleClassTable,
) -> list[list[str]]:
    return [
        [
            f".latency_cycles = {schedule_class.latency_cycles},",
            f".schedule_distance_cycles = {schedule_class.schedule_distance_cycles},",
            f".minimum_issue_separation_cycles = {schedule_class.minimum_issue_separation_cycles},",
            f".flags = {c_spelling.flag_expr(schedule_class.flags)},",
            f".minimum_issue_cycles = {table.schedule_rows[i]['minimum_issue_cycles']},",
            f".issue_use_start = {table.schedule_rows[i]['issue_use_start']},",
            f".hazard_start = {table.schedule_rows[i]['hazard_start']},",
            f".pressure_delta_start = {table.schedule_rows[i]['pressure_delta_start']},",
            f".latency_kind = {schedule_class.latency_kind.c_name},",
            f".model_quality = {schedule_class.model_quality.c_name},",
            f".issue_use_count = {table.schedule_rows[i]['issue_use_count']},",
            f".hazard_count = {table.schedule_rows[i]['hazard_count']},",
            f".pressure_delta_count = {table.schedule_rows[i]['pressure_delta_count']},",
        ]
        for i, schedule_class in enumerate(table.schedule_classes)
    ]


def emit_source_for_views(
    compiled: CompiledDescriptorSet,
    *,
    views: Sequence[DescriptorSetView],
    primary_strings: CStringBank | None = None,
    shared_strings: CStringBank | None = None,
    native_asm_values: NativeAsmValuePool | None = None,
    identity_domain: DescriptorIdentityDomain,
) -> str:
    spec = compiled.spec
    pool = compiled.string_pool
    asm_table_storage = compiled.asm_table_storage
    lines = [
        "// Copyright 2026 The IREE Authors",
        "//",
        "// Licensed under the Apache License v2.0 with LLVM Exceptions.",
        "// See https://llvm.org/LICENSE.txt for license information.",
        "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "",
        *line_comment_header("//", generator="loom.gen.target.low.low_descriptors"),
        "",
        f'#include "{spec.public_header}"',
        "",
        "#include <stdint.h>",
        "",
    ]
    if identity_domain.public_header is not None:
        lines.extend(
            [
                f'#include "{identity_domain.public_header}"',
                "",
            ]
        )
    if native_asm_values is not None:
        if primary_strings is None:
            raise ValueError("shared native assembly values require shared primary strings")
        lines.extend([f'#include "{native_asm_values.header}"', ""])
    for view in views:
        if view.spec is spec:
            continue
        lines.append(f"const loom_low_descriptor_set_t* {view.spec.function_name}(void);")
    if len(views) > 1:
        lines.append("")
    string_layout = layout_c_string_pool(
        pool,
        shared_strings,
        primary=primary_strings,
    )
    external_headers = tuple(dict.fromkeys(bank.header for bank in (string_layout.primary, string_layout.shared) if bank is not None))
    if external_headers:
        lines.extend(
            [
                *(f'#include "{header}"' for header in external_headers),
                "",
            ]
        )
    _emit_string_pool(compiled, lines, string_layout)

    view_array_emitter = c_arrays.StaticArrayEmitter(lines)
    descriptors_by_key: dict[str, Descriptor] = {}
    for descriptor in tuple(compiled.descriptors) + tuple(descriptor for view in views for descriptor in view.descriptors):
        previous = descriptors_by_key.get(descriptor.key)
        if previous is not None and previous.semantic_tag != descriptor.semantic_tag:
            raise ValueError(f"descriptor identity '{descriptor.key}' has inconsistent semantic tags")
        descriptors_by_key[descriptor.key] = descriptor
    identity_ordinals = {key: identity_ordinal for identity_ordinal, key in enumerate(identity_domain.keys)}
    missing_identity_keys = descriptors_by_key.keys() - identity_ordinals.keys()
    if missing_identity_keys:
        raise ValueError("descriptor identity domain is missing keys: " + ", ".join(sorted(missing_identity_keys)))
    if identity_domain.table_symbol is None:
        identity_table_symbol = view_array_emitter.append_struct_array(
            "loom_low_descriptor_identity_t",
            f"k{spec.c_table_prefix}DescriptorIdentities",
            _descriptor_identity_row_lines(
                compiled,
                identity_domain,
                descriptors_by_key,
            ),
        )
    else:
        identity_table_symbol = identity_domain.table_symbol
    if any(view.reg_classes == tuple(compiled.reg_classes) for view in views):
        view_array_emitter.append_struct_array(
            "loom_low_reg_class_t",
            f"k{spec.c_table_prefix}RegClasses",
            _register_class_row_lines(compiled, compiled.reg_classes),
        )
    register_class_table_symbols = {
        view.spec.key: view_array_emitter.append_struct_array(
            "loom_low_reg_class_t",
            f"k{view.spec.c_table_prefix}RegClasses",
            _register_class_row_lines(compiled, view.reg_classes),
        )
        for view in views
    }
    _emit_array(
        lines,
        "loom_low_physical_register_t",
        spec.c_table_prefix,
        "PhysicalRegisters",
        [
            [
                ".name_string_ref = " + pool.ref(f"physical_register_{physical_register.name}") + ",",
                ".atomic_unit_start = " + str(compiled.physical_register_atomic_unit_starts[i]) + ",",
                f".atomic_unit_count = {len(physical_register.atomic_units)},",
                ".reserved = 0,",
                ".view_lookup = {",
                f"  .ordinal_start = {compiled.physical_register_view_lookups[i].ordinal_start},",
                f"  .class_base = {compiled.physical_register_view_lookups[i].class_base},",
                f"  .class_count = {compiled.physical_register_view_lookups[i].class_count},",
                "},",
            ]
            for i, physical_register in enumerate(compiled.physical_registers)
        ],
    )
    _emit_array(
        lines,
        "loom_low_register_packing_resource_t",
        spec.c_table_prefix,
        "RegisterPackingResources",
        [
            [
                ".name_string_ref = " + pool.ref(f"register_packing_resource_{resource.source.name}") + ",",
                f".capacity = {resource.capacity},",
                f".flags = {c_spelling.flag_expr(resource.flags)},",
                f".member_start = {resource.member_start},",
                f".member_count = {resource.member_count},",
                f".capacity_member_index = {resource.capacity_member_index},",
            ]
            for resource in compiled.register_packing_resources
        ],
    )
    _emit_array(
        lines,
        "loom_low_register_packing_resource_member_t",
        spec.c_table_prefix,
        "RegisterPackingResourceMembers",
        [
            [
                f".reg_class_id = {member.reg_class_id},",
                f".register_unit_count = {member.register_unit_count},",
                f".resource_unit_count = {member.resource_unit_count},",
            ]
            for member in compiled.register_packing_resource_members
        ],
    )
    c_arrays.append_value_array(
        lines,
        "uint16_t",
        f"k{spec.c_table_prefix}PhysicalRegisterCandidates",
        [str(value) for value in compiled.physical_register_candidate_ids],
    )
    c_arrays.append_value_array(
        lines,
        "uint16_t",
        f"k{spec.c_table_prefix}PhysicalRegisterCandidateOrdinals",
        [str(value) for value in compiled.physical_register_candidate_ordinals],
    )
    c_arrays.append_value_array(
        lines,
        "uint16_t",
        f"k{spec.c_table_prefix}PhysicalRegisterAllocationOrdinals",
        [str(value) for value in compiled.physical_register_allocation_ordinals],
    )
    c_arrays.append_value_array(
        lines,
        "uint16_t",
        f"k{spec.c_table_prefix}PhysicalRegisterAtomicUnits",
        [str(value) for value in compiled.physical_register_atomic_units],
    )
    c_arrays.append_value_array(
        lines,
        "uint32_t",
        f"k{spec.c_table_prefix}PhysicalRegisterViewOrdinals",
        ["UINT32_MAX" if value == 0xFFFFFFFF else str(value) for value in compiled.physical_register_view_ordinals],
    )
    _emit_array(
        lines,
        "loom_low_physical_register_view_t",
        spec.c_table_prefix,
        "PhysicalRegisterViews",
        [
            [
                f".physical_register_id = {view.physical_register_id},",
                f".reg_class_id = {view.reg_class_id},",
                ".unit_candidate_ordinal_start = " + str(view.unit_candidate_ordinal_start) + ",",
                f".unit_count = {view.unit_count},",
                f".packing_rank = {view.packing_rank},",
            ]
            for view in compiled.physical_register_views
        ],
    )
    c_arrays.append_value_array(
        lines,
        "uint16_t",
        f"k{spec.c_table_prefix}PhysicalRegisterViewUnitCandidateOrdinals",
        [str(value) for value in compiled.physical_register_view_unit_candidate_ordinals],
    )
    _emit_array(
        lines,
        "loom_low_register_part_t",
        spec.c_table_prefix,
        "RegisterParts",
        [
            [
                f".name_string_ref = {pool.ref(f'register_part_{part.name}')},",
                f".reg_class_id = {compiled.reg_class_ids[part.reg_class]},",
                ".reserved = 0,",
                f".mask = {c_spelling.hex_u32_literal(part.mask)},",
            ]
            for part in compiled.register_parts
        ],
    )
    _emit_array(
        lines,
        "loom_low_reg_class_alt_t",
        spec.c_table_prefix,
        "RegClassAlts",
        [
            [
                ".reg_class_id = " + ("LOOM_LOW_REG_CLASS_NONE" if reg_class_id is None else str(reg_class_id)) + ",",
                ".register_part_id = " + ("LOOM_LOW_REGISTER_PART_NONE" if register_part_id is None else str(register_part_id)) + ",",
                f".flags = {c_spelling.flag_expr(flags)},",
                f".unit_alignment_log2 = {unit_alignment_log2},",
                f".late_read_subgroup_size = {late_read_subgroup_size},",
            ]
            for reg_class_id, register_part_id, flags, unit_alignment_log2, late_read_subgroup_size in compiled.reg_class_alts
        ],
    )
    c_arrays.append_value_array(
        lines,
        "uint16_t",
        f"k{spec.c_table_prefix}OperandIndices",
        [str(index) for index in compiled.operand_indices],
    )
    _emit_array(
        lines,
        "loom_low_operand_t",
        spec.c_table_prefix,
        "Operands",
        [
            [
                f".field_name_string_ref = {pool.ref(f'field_{operand.field_name}')},",
                ".source_value_index = " + ("LOOM_LOW_ID_NONE" if compiled.operand_source_value_indices[i] is None else str(compiled.operand_source_value_indices[i])) + ",",
                f".role = {operand.role.c_name},",
                f".source_binding = {operand_source_binding(operand.field_name, operand.role).c_name},",
                f".encoding_adapter_id = {operand.encoding_adapter_id},",
                f".flags = {_operand_flag_expr(operand, compiled.operand_rematerializable[i])},",
                f".reg_class_alt_start = {compiled.operand_alt_starts[i]},",
                f".reg_class_alt_count = {len(operand.reg_alts)},",
                f".unit_count = {operand.unit_count},",
                f".address_map_kind = {operand.address_map_kind.c_name},",
                f".addressable_unit_count = {operand.addressable_unit_count},",
                f".address_state_slot = {operand.address_state_slot},",
                f".encoding_field_id = {operand.encoding_field_id},",
                f".data_format_id = {operand.data_format_id},",
                f".read_stage = {operand.read_stage},",
                f".ready_stage = {operand.ready_stage},",
                ".read_event_id = " + ("LOOM_LOW_TIMING_EVENT_NONE" if operand.read_event is None else str(compiled.timing_event_ids[operand.read_event])) + ",",
                ".write_event_id = " + ("LOOM_LOW_TIMING_EVENT_NONE" if operand.write_event is None else str(compiled.timing_event_ids[operand.write_event])) + ",",
                ".rematerialization_source_operand_plus_one = "
                + ("0" if compiled.operand_rematerialization_source_operand_indices[i] is None else str(compiled.operand_rematerialization_source_operand_indices[i] + 1))
                + ",",
            ]
            for i, operand in enumerate(compiled.operands)
        ],
    )
    _emit_array(
        lines,
        "loom_low_immediate_t",
        spec.c_table_prefix,
        "Immediates",
        [
            [
                f".field_name_string_ref = {pool.ref(f'immediate_{immediate.field_name}')},",
                f".encoding_slice_start = {compiled.immediate_encoding_slice_starts[i]},",
                f".kind = {immediate.kind.c_name},",
                f".flags = {c_spelling.flag_expr(immediate.flags)},",
                f".bit_width = {immediate.bit_width},",
                *([f".encoding_subfield_offset = {immediate.encoding_field_bit_offset + 1},"] if immediate.encoding_field_bit_offset is not None else []),
                f".value_step = {c_spelling.u64_literal(immediate.value_step)},",
                f".encoding_field_id = {immediate.encoding_field_id},",
                f".encoding_slice_count = {len(immediate.encoding_slices)},",
                ".enum_domain_id = " + ("LOOM_LOW_ENUM_DOMAIN_NONE" if compiled.immediate_enum_domain_ids[i] is None else str(compiled.immediate_enum_domain_ids[i])) + ",",
                f".encoding_id = {immediate.encoding_id},",
                f".attribute_mask = {compiled.immediate_attribute_masks[i]}u,",
                f".signed_min = {c_spelling.i64_literal(immediate.signed_min)},",
                f".unsigned_max = {c_spelling.u64_literal(immediate.unsigned_max)},",
                f".default_value = {c_spelling.i64_literal(immediate.default_value)},",
            ]
            for i, immediate in enumerate(compiled.immediates)
        ],
    )
    _emit_array(
        lines,
        "loom_low_immediate_encoding_slice_t",
        spec.c_table_prefix,
        "ImmediateEncodingSlices",
        [
            [
                f".encoding_field_id = {encoding_slice.encoding_field_id},",
                f".source_bit_offset = {encoding_slice.source_bit_offset},",
                f".bit_count = {encoding_slice.bit_count},",
            ]
            for encoding_slice in compiled.immediate_encoding_slices
        ],
    )
    _emit_array(
        lines,
        "loom_low_enum_domain_t",
        spec.c_table_prefix,
        "EnumDomains",
        [
            [
                f".name_string_ref = {pool.ref(f'enum_domain_{domain.name}')},",
                f".value_start = {compiled.enum_domain_rows[i]['value_start']},",
                f".value_count = {compiled.enum_domain_rows[i]['value_count']},",
            ]
            for i, domain in enumerate(compiled.enum_domains)
        ],
    )
    _emit_array(
        lines,
        "loom_low_enum_value_t",
        spec.c_table_prefix,
        "EnumValues",
        [
            [
                f".token_string_ref = {pool.ref(f'enum_value_{domain.name}_{value.token}')},",
                f".value = {c_spelling.i64_literal(value.value)},",
            ]
            for domain in compiled.enum_domains
            for value in validation.validate_enum_domain(domain)
        ],
    )
    _emit_array(
        lines,
        "loom_low_effect_t",
        spec.c_table_prefix,
        "Effects",
        [
            [
                f".kind = {effect.kind.c_name},",
                f".memory_space = {effect.memory_space.c_name},",
                f".scope_id = {effect.scope_id},",
                f".flags = {c_spelling.flag_expr(effect.flags)},",
                f".counter_id = {effect.counter_id},",
                f".width_bits = {effect.width_bits},",
                ".producer_event_id = " + ("LOOM_LOW_TIMING_EVENT_NONE" if effect.producer_event is None else str(compiled.timing_event_ids[effect.producer_event])) + ",",
                ".consumer_event_id = " + ("LOOM_LOW_TIMING_EVENT_NONE" if effect.consumer_event is None else str(compiled.timing_event_ids[effect.consumer_event])) + ",",
            ]
            for effect in compiled.effects
        ],
    )
    _emit_array(
        lines,
        "loom_low_constraint_t",
        spec.c_table_prefix,
        "Constraints",
        [
            [
                f".kind = {constraint.kind.c_name},",
                f".lhs_operand_index = {constraint.lhs_operand_index},",
                ".rhs_operand_index = " + ("LOOM_LOW_ID_NONE" if constraint.rhs_operand_index is None else str(constraint.rhs_operand_index)) + ",",
                f".flags = {c_spelling.flag_expr(constraint.flags)},",
            ]
            for constraint in compiled.constraints
        ],
    )
    _emit_array(
        lines,
        "loom_low_descriptor_storage_lease_t",
        spec.c_table_prefix,
        "StorageLeases",
        _storage_lease_row_lines(compiled),
    )
    schedule_class_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_schedule_class_t",
        f"k{spec.c_table_prefix}ScheduleClasses",
        _schedule_class_row_lines(compiled, compiled.schedule_class_table),
    )
    schedule_class_name_table_symbol = view_array_emitter.append_value_array(
        "loom_string_ref_t",
        f"k{spec.c_table_prefix}ScheduleClassNames",
        [compiled.string_pool.ref(f"schedule_{schedule_class.name}") for schedule_class in compiled.schedule_classes],
    )
    schedule_variants = []
    for view in views:
        schedule_variants.append(
            (
                (view.spec.key, None),
                view,
                view.spec.c_table_prefix,
                view.schedule_model,
                view.schedule_class_row_ids,
            )
        )
        schedule_variants.extend(
            (
                (view.spec.key, entry.key),
                view,
                f"{view.spec.c_table_prefix}NamedScheduleModel{index}",
                entry.schedule_model,
                entry.schedule_class_row_ids,
            )
            for index, entry in enumerate(view.schedule_models)
        )

    schedule_class_row_id_symbols = {
        model_key: view_array_emitter.append_value_array(
            "uint16_t",
            f"k{table_prefix}ScheduleClassRowIds",
            [str(schedule_class_id) for schedule_class_id in row_ids],
        )
        for model_key, _, table_prefix, _, row_ids in schedule_variants
        if row_ids
    }
    schedule_table_symbols: dict[tuple[str, str | None], dict[str, str]] = {}
    for model_key, _, table_prefix, model, _ in schedule_variants:
        schedule_table_symbols[model_key] = {
            "timing_events": view_array_emitter.append_struct_array(
                "loom_low_timing_event_t",
                f"k{table_prefix}TimingEvents",
                _timing_event_row_lines(compiled, model),
            ),
            "event_separations": view_array_emitter.append_struct_array(
                "loom_low_event_separation_t",
                f"k{table_prefix}EventSeparations",
                _event_separation_row_lines(model),
            ),
            "resources": view_array_emitter.append_struct_array(
                "loom_low_resource_t",
                f"k{table_prefix}Resources",
                _resource_row_lines(compiled, model),
            ),
            "issue_uses": view_array_emitter.append_struct_array(
                "loom_low_issue_use_t",
                f"k{table_prefix}IssueUses",
                _issue_use_row_lines(model),
            ),
            "hazards": view_array_emitter.append_struct_array(
                "loom_low_hazard_t",
                f"k{table_prefix}Hazards",
                _hazard_row_lines(model),
            ),
            "pressure_deltas": view_array_emitter.append_struct_array(
                "loom_low_pressure_delta_t",
                f"k{table_prefix}PressureDeltas",
                _pressure_delta_row_lines(compiled, model),
            ),
        }
    schedule_table_count_fields = {
        "timing_events": "timing_event_count",
        "event_separations": "event_separation_count",
        "issue_uses": "issue_use_count",
        "resources": "resource_count",
        "hazards": "hazard_count",
        "pressure_deltas": "pressure_delta_count",
    }
    schedule_model_symbols: dict[tuple[str, str | None], str] = {}
    for model_key, view, table_prefix, model, row_ids in schedule_variants:
        table_symbols = schedule_table_symbols[model_key]
        schedule_tables = (
            ("timing_events", model.timing_events),
            ("event_separations", model.event_separations),
            ("issue_uses", model.issue_uses),
            ("resources", model.resources),
            ("hazards", model.hazards),
            ("pressure_deltas", model.pressure_deltas),
        )
        model_flags = []
        if _has_positive_effect_separations(view, model):
            model_flags.append("LOOM_LOW_SCHEDULE_MODEL_FLAG_POSITIVE_EFFECT_SEPARATIONS")
        model_lines = [
            f".schedule_classes = {schedule_class_table_symbol},",
        ]
        if row_ids:
            model_lines.append(f".schedule_class_row_ids = {schedule_class_row_id_symbols[model_key]},")
        for field_name, rows in schedule_tables:
            if rows:
                model_lines.append(f".{field_name} = {table_symbols[field_name]},")
        for field_name, rows in schedule_tables[:4]:
            if rows:
                model_lines.append(f".{schedule_table_count_fields[field_name]} = IREE_ARRAYSIZE({table_symbols[field_name]}),")
        model_lines.extend(
            [
                f".resource_calendar_slot_count = {model.resource_calendar_slot_count},",
                f".resource_calendar_lookback_cycles = {model.resource_calendar_lookback_cycles},",
            ]
        )
        for field_name, rows in schedule_tables[4:]:
            if rows:
                model_lines.append(f".{schedule_table_count_fields[field_name]} = IREE_ARRAYSIZE({table_symbols[field_name]}),")
        model_lines.extend(
            [
                f".schedule_class_row_count = IREE_ARRAYSIZE({schedule_class_table_symbol}),",
                f".flags = {' | '.join(model_flags) or '0'},",
            ]
        )
        schedule_model_symbols[model_key] = view_array_emitter.append_struct_array(
            "loom_low_schedule_model_t",
            f"k{table_prefix}ScheduleModel",
            [model_lines],
        )
    schedule_model_catalog_symbols = {
        view.spec.key: view_array_emitter.append_struct_array(
            "loom_low_schedule_model_entry_t",
            f"k{view.spec.c_table_prefix}ScheduleModels",
            [
                [
                    f".stable_id = {c_spelling.hex_u64_literal(schedule_model_stable_id(model_key))},",
                    f".model = {schedule_model_symbols[(view.spec.key, variant_key)]},",
                ]
                for model_key, variant_key in sorted(
                    (
                        (view.spec.inline_schedule_model_key, None),
                        *((entry.key, entry.key) for entry in view.schedule_models),
                    ),
                    key=lambda entry: schedule_model_stable_id(entry[0]),
                )
            ],
        )
        for view in views
    }
    if compiled.feature_mask_words:
        c_arrays.append_value_array(
            lines,
            "uint64_t",
            f"k{spec.c_table_prefix}FeatureMaskWords",
            [c_spelling.hex_u64_literal(word) for word in compiled.feature_mask_words],
        )
    _emit_array(
        lines,
        "loom_low_encoding_field_value_t",
        spec.c_table_prefix,
        "EncodingFieldValues",
        [
            [
                f".encoding_field_id = {field_value.encoding_field_id},",
                ".reserved = 0,",
                f".value = {c_spelling.u64_literal(field_value.value)},",
            ]
            for field_value in compiled.encoding_field_values
        ],
    )
    storage_operand_form_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_operand_form_t",
        f"k{spec.c_table_prefix}OperandForms",
        _operand_form_row_lines(compiled.operand_forms),
    )
    _emit_array(
        lines,
        "loom_low_operand_form_match_t",
        spec.c_table_prefix,
        "OperandFormMatches",
        [
            [
                f".source_operand_index = {match.source_operand_index},",
                f".source_packet_operand_index = {match.source_packet_operand_index},",
                f".match_kind = {match.match_kind.c_name},",
                f".match_i64 = {c_spelling.i64_literal(match.match_i64)},",
            ]
            for match in compiled.operand_form_matches
        ],
    )
    if compiled.operand_form_operand_indices:
        c_arrays.append_value_array(
            lines,
            "uint16_t",
            f"k{spec.c_table_prefix}OperandFormOperandIndices",
            [str(operand_index) for operand_index in compiled.operand_form_operand_indices],
        )
    descriptor_layout_rows: list[tuple[str, ...]] = []
    descriptor_layout_starts: dict[tuple[tuple[str, ...], ...], int] = {}
    storage_descriptor_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_descriptor_t",
        f"k{spec.c_table_prefix}Descriptors",
        _descriptor_row_lines(
            compiled,
            compiled.descriptors,
            compiled.descriptor_rows,
            identity_ordinals,
            descriptor_layout_rows,
            descriptor_layout_starts,
        ),
    )
    storage_descriptor_stable_id_table_symbol = view_array_emitter.append_value_array(
        "uint64_t",
        f"k{spec.c_table_prefix}DescriptorStableIds",
        [c_spelling.hex_u64_literal(descriptor_stable_id(descriptor.key)) for descriptor in compiled.descriptors],
    )
    storage_descriptor_view_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_descriptor_view_t",
        f"k{spec.c_table_prefix}DescriptorViews",
        _descriptor_view_row_lines(
            compiled,
            compiled.descriptors,
            compiled.instruction_classes,
            compiled.canonical_asm_form_ordinals,
        ),
    )
    storage_schedule_alternative_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_schedule_alternative_t",
        f"k{spec.c_table_prefix}ScheduleAlternatives",
        [
            [
                f".source_descriptor_ordinal = {source_ordinal},",
                f".alternative_descriptor_ordinal = {alternative_ordinal},",
            ]
            for source_ordinal, alternative_ordinal in compiled.schedule_alternative_rows
        ],
    )
    descriptor_table_symbols: dict[str, str] = {}
    descriptor_stable_id_table_symbols: dict[str, str] = {}
    descriptor_view_table_symbols: dict[str, str] = {}
    operand_form_table_symbols: dict[str, str] = {}
    schedule_alternative_table_symbols: dict[str, str] = {}
    for view in views:
        view_key = view.spec.key
        if view.uses_storage_descriptor_tables:
            descriptor_table_symbols[view_key] = storage_descriptor_table_symbol
            descriptor_stable_id_table_symbols[view_key] = storage_descriptor_stable_id_table_symbol
        else:
            descriptor_table_symbols[view_key] = view_array_emitter.append_struct_array(
                "loom_low_descriptor_t",
                f"k{view.spec.c_table_prefix}Descriptors",
                _descriptor_row_lines(
                    compiled,
                    view.descriptors,
                    view.descriptor_rows,
                    identity_ordinals,
                    descriptor_layout_rows,
                    descriptor_layout_starts,
                ),
            )
            descriptor_stable_id_table_symbols[view_key] = view_array_emitter.append_value_array(
                "uint64_t",
                f"k{view.spec.c_table_prefix}DescriptorStableIds",
                [c_spelling.hex_u64_literal(descriptor_stable_id(descriptor.key)) for descriptor in view.descriptors],
            )
        if view.uses_storage_descriptor_view_tables:
            descriptor_view_table_symbols[view_key] = storage_descriptor_view_table_symbol
        else:
            descriptor_view_table_symbols[view_key] = view_array_emitter.append_struct_array(
                "loom_low_descriptor_view_t",
                f"k{view.spec.c_table_prefix}DescriptorViews",
                _descriptor_view_row_lines(
                    compiled,
                    view.descriptors,
                    view.instruction_classes,
                    view.canonical_asm_form_ordinals,
                ),
            )
        if view.uses_storage_operand_form_tables:
            operand_form_table_symbols[view_key] = storage_operand_form_table_symbol
        else:
            operand_form_table_symbols[view_key] = view_array_emitter.append_struct_array(
                "loom_low_operand_form_t",
                f"k{view.spec.c_table_prefix}OperandForms",
                _operand_form_row_lines(view.operand_forms),
            )
        if view.uses_storage_schedule_alternative_tables:
            schedule_alternative_table_symbols[view_key] = storage_schedule_alternative_table_symbol
        else:
            schedule_alternative_table_symbols[view_key] = view_array_emitter.append_struct_array(
                "loom_low_schedule_alternative_t",
                f"k{view.spec.c_table_prefix}ScheduleAlternatives",
                [
                    [
                        f".source_descriptor_ordinal = {source_ordinal},",
                        f".alternative_descriptor_ordinal = {alternative_ordinal},",
                    ]
                    for source_ordinal, alternative_ordinal in view.schedule_alternative_rows
                ],
            )
    validation.validate_u16_table_count(len(descriptor_layout_rows), "descriptor layout")
    descriptor_layout_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_descriptor_layout_t",
        f"k{spec.c_table_prefix}DescriptorLayouts",
        descriptor_layout_rows,
    )
    storage_descriptor_ref_table_symbol = view_array_emitter.append_value_array(
        "uint16_t",
        f"k{spec.c_table_prefix}DescriptorRefs",
        [str(ordinal) for ordinal in compiled.descriptor_refs],
    )
    descriptor_ref_table_symbols: dict[str, str] = {}
    for view in views:
        if view.uses_storage_descriptor_ref_tables:
            descriptor_ref_table_symbols[view.spec.key] = storage_descriptor_ref_table_symbol
        else:
            descriptor_ref_table_symbols[view.spec.key] = view_array_emitter.append_value_array(
                "uint16_t",
                f"k{view.spec.c_table_prefix}DescriptorRefs",
                [str(ordinal) for ordinal in view.descriptor_refs],
            )
    _emit_array(
        lines,
        "loom_tied_result_t",
        spec.c_table_prefix,
        "AsmTiedResults",
        [[f".result_index = {tie.result_index},", f".operand_index = {tie.operand_index},", ".has_type_change = false,"] for tie in asm_table_storage.tied_results],
    )
    _emit_array(
        lines,
        "loom_low_asm_operand_segment_t",
        spec.c_table_prefix,
        "AsmOperandSegments",
        [
            [
                f".delimiter = {segment.delimiter.c_name},",
                f".operand_count = {segment.operand_count},",
                f".flags = {'LOOM_LOW_ASM_OPERAND_SEGMENT_FLAG_VARIADIC' if segment.has_variadic_operand else '0'},",
            ]
            for segment in asm_table_storage.operand_segments
        ],
    )
    _emit_array(
        lines,
        "loom_low_asm_result_type_t",
        spec.c_table_prefix,
        "AsmResultTypes",
        _asm_result_type_row_lines(asm_table_storage.result_types),
    )
    _emit_array(
        lines,
        "loom_low_asm_immediate_t",
        spec.c_table_prefix,
        "AsmImmediates",
        [
            [
                f".immediate_index = {immediate.immediate_index},",
                f".name_string_ref = {c_spelling.optional_string_expr(pool, immediate.name_label)},",
            ]
            for immediate in asm_table_storage.immediates
        ],
    )
    storage_asm_form_table_symbol = view_array_emitter.append_struct_array(
        "loom_low_asm_form_t",
        f"k{spec.c_table_prefix}AsmForms",
        _asm_form_row_lines(compiled, compiled.asm_forms),
    )
    asm_native_mnemonic_table_symbol = None
    if asm_table_storage.native_mnemonic_labels:
        asm_native_mnemonic_table_symbol = view_array_emitter.append_value_array(
            "loom_string_ref_t",
            f"k{spec.c_table_prefix}AsmNativeMnemonicStringRefs",
            [pool.ref(label) for label in asm_table_storage.native_mnemonic_labels],
        )
    _emit_array(
        lines,
        "loom_low_asm_layout_t",
        spec.c_table_prefix,
        "AsmLayouts",
        _asm_layout_row_lines(native_asm_values.layouts_for(asm_table_storage) if native_asm_values is not None else asm_table_storage.layouts),
    )
    if native_asm_values is None:
        _emit_array(
            lines,
            "loom_low_native_asm_value_t",
            spec.c_table_prefix,
            "NativeAsmValues",
            native_asm_value_row_lines(pool, asm_table_storage.native_values),
        )
    asm_form_table_symbols: dict[str, str] = {}
    for view in views:
        if view.uses_storage_asm_form_tables:
            asm_form_table_symbols[view.spec.key] = storage_asm_form_table_symbol
        else:
            asm_form_table_symbols[view.spec.key] = view_array_emitter.append_struct_array(
                "loom_low_asm_form_t",
                f"k{view.spec.c_table_prefix}AsmForms",
                _asm_form_row_lines(compiled, view.asm_forms),
            )
    descriptor_membership_table_symbols = {
        view.spec.key: view_array_emitter.append_value_array(
            "uint64_t",
            f"k{view.spec.c_table_prefix}DescriptorMembershipWords",
            [c_spelling.hex_u64_literal(word) for word in view.descriptor_membership_words],
        )
        for view in views
        if view.descriptor_membership_words
    }
    for view in views:
        if not view.spec.supported_target_contract_keys:
            continue
        c_arrays.append_value_array(
            lines,
            "uint64_t",
            f"k{view.spec.c_table_prefix}SupportedTargetContractStableIds",
            [c_spelling.hex_u64_literal(descriptor_stable_id(key)) for key in view.spec.supported_target_contract_keys],
        )

    table_count_fields = {
        "operand_indices": "operand_index_count",
        "operands": "operand_count",
        "immediates": "immediate_count",
        "immediate_encoding_slices": "immediate_encoding_slice_count",
        "enum_domains": "enum_domain_count",
        "enum_values": "enum_value_count",
        "effects": "effect_count",
        "constraints": "constraint_count",
        "storage_leases": "storage_lease_count",
        "reg_classes": "reg_class_count",
        "physical_registers": "physical_register_count",
        "physical_register_candidate_ids": "physical_register_candidate_count",
        "physical_register_candidate_ordinals": "physical_register_candidate_ordinal_count",
        "physical_register_atomic_units": "physical_register_atomic_unit_count",
        "physical_register_views": "physical_register_view_count",
        "physical_register_view_ordinals": "physical_register_view_ordinal_count",
        "physical_register_view_unit_candidate_ordinals": "physical_register_view_unit_candidate_ordinal_count",
        "register_packing_resources": "register_packing_resource_count",
        "register_packing_resource_members": "register_packing_resource_member_count",
        "register_parts": "register_part_count",
        "reg_class_alts": "reg_class_alt_count",
        "timing_events": "timing_event_count",
        "event_separations": "event_separation_count",
        "issue_uses": "issue_use_count",
        "resources": "resource_count",
        "hazards": "hazard_count",
        "pressure_deltas": "pressure_delta_count",
        "asm_forms": "asm_form_count",
        "asm_layouts": "asm_layout_count",
        "asm_tied_results": "asm_tied_result_count",
        "asm_operand_segments": "asm_operand_segment_count",
        "asm_result_types": "asm_result_type_count",
        "asm_immediates": "asm_immediate_count",
        "native_asm_values": "native_asm_value_count",
        "encoding_field_values": "encoding_field_value_count",
        "operand_forms": "operand_form_count",
        "operand_form_matches": "operand_form_match_count",
        "operand_form_operand_indices": "operand_form_operand_index_count",
    }

    def append_optional_table(
        field_name: str,
        table_name: str,
        rows: Sequence[object],
        view_lines: list[str],
    ) -> None:
        if rows:
            view_lines.append(f"    .{field_name} = k{spec.c_table_prefix}{table_name},")
            view_lines.append(f"    .{table_count_fields[field_name]} = IREE_ARRAYSIZE(k{spec.c_table_prefix}{table_name}),")

    for view in views:
        view_spec = view.spec
        view_flags = []
        if view_spec.supports_native_scheduling:
            view_flags.append("LOOM_LOW_DESCRIPTOR_SET_FLAG_NATIVE_SCHEDULING")
        if view_spec.requires_structured_control_flow:
            view_flags.append("LOOM_LOW_DESCRIPTOR_SET_FLAG_REQUIRES_STRUCTURED_CONTROL_FLOW")
        if any(DescriptorFlag.IDEMPOTENT_STATE_UPDATE in descriptor.flags for descriptor in view.descriptors):
            view_flags.append("LOOM_LOW_DESCRIPTOR_SET_FLAG_IDEMPOTENT_STATE_UPDATES")
        if view_spec.requires_function_data_layout and any(DescriptorFlag.READ_ONLY_DATA_IMMEDIATES in descriptor.flags for descriptor in view.descriptors):
            view_flags.append("LOOM_LOW_DESCRIPTOR_SET_FLAG_FUNCTION_DATA_LAYOUT")
        descriptor_table_symbol = descriptor_table_symbols[view_spec.key]
        descriptor_stable_id_table_symbol = descriptor_stable_id_table_symbols[view_spec.key]
        descriptor_view_table_symbol = descriptor_view_table_symbols[view_spec.key]
        descriptor_ref_table_symbol = descriptor_ref_table_symbols[view_spec.key]
        asm_form_table_symbol = asm_form_table_symbols[view_spec.key]
        operand_form_table_symbol = operand_form_table_symbols[view_spec.key]
        schedule_alternative_table_symbol = schedule_alternative_table_symbols[view_spec.key]
        ownership_fields = _emit_ownership_tables(lines, view)
        view_lines = [
            f"static const loom_low_descriptor_set_t k{view_spec.c_table_prefix}Set = {{",
            "    .abi_version = LOOM_LOW_DESCRIPTOR_SET_ABI_VERSION,",
            f"    .generator_version = {view_spec.generator_version},",
            f"    .flags = {' | '.join(view_flags) or '0'},",
            f"    .stable_id = UINT64_C(0x{descriptor_stable_id(view_spec.key):016x}),",
            f"    .target_stable_id = {c_spelling.hex_u64_literal(descriptor_stable_id(view_spec.target_key)) if view_spec.target_key is not None else 'LOOM_LOW_STABLE_ID_NONE'},",
            *(
                [
                    f"    .supported_target_contract_stable_ids = k{view_spec.c_table_prefix}SupportedTargetContractStableIds,",
                    f"    .supported_target_contract_count = IREE_ARRAYSIZE(k{view_spec.c_table_prefix}SupportedTargetContractStableIds),",
                ]
                if view_spec.supported_target_contract_keys
                else []
            ),
            f"    .descriptor_set_ordinal = {c_spelling.u16_literal(view_spec.descriptor_set_ordinal if view_spec.descriptor_set_ordinal is not None else LOW_DESCRIPTOR_SET_ORDINAL_NONE)},",
            f"    .key_string_ref = {pool.ref(descriptor_set_view_metadata_string_label(spec, view_spec, 'set_key'))},",
            f"    .target_key_string_ref = {c_spelling.optional_string_expr(pool, descriptor_set_view_metadata_string_label(spec, view_spec, 'target_key') if view_spec.target_key is not None else None)},",
            f"    .feature_key_string_ref = {c_spelling.optional_string_expr(pool, descriptor_set_view_metadata_string_label(spec, view_spec, 'feature_key') if view_spec.feature_key is not None else None)},",
            f"    .descriptor_identities = {identity_table_symbol},",
            f"    .descriptor_stable_ids = {descriptor_stable_id_table_symbol},",
            f"    .descriptors = {descriptor_table_symbol},",
            *ownership_fields,
            f"    .descriptor_layouts = {descriptor_layout_table_symbol},",
            f"    .descriptor_identity_count = {len(identity_domain.keys)},",
            f"    .descriptor_layout_count = {len(descriptor_layout_rows)},",
            f"    .descriptor_views = {descriptor_view_table_symbol},",
            *(
                [
                    f"    .descriptor_membership_words = {descriptor_membership_table_symbols[view_spec.key]},",
                ]
                if view.descriptor_membership_words
                else []
            ),
            f"    .descriptor_count = {view.descriptor_count},",
            f"    .descriptor_ordinal_count = {view.descriptor_ordinal_count},",
            f"    .physical_register_unit_count = {max(compiled.physical_register_atomic_units, default=-1) + 1},",
            f"    .maximum_descriptor_operand_count = {max((len(descriptor.operands) for descriptor in compiled.descriptors), default=0)},",
            f"    .descriptor_refs = {descriptor_ref_table_symbol},",
            f"    .descriptor_ref_count = IREE_ARRAYSIZE({descriptor_ref_table_symbol}),",
        ]

        if view.schedule_alternative_rows:
            view_lines.append(f"    .schedule_alternatives = {schedule_alternative_table_symbol},")
            view_lines.append(f"    .schedule_alternative_count = {len(view.schedule_alternative_rows)},")

        append_optional_table("operand_indices", "OperandIndices", compiled.operand_indices, view_lines)
        append_optional_table("operands", "Operands", compiled.operands, view_lines)
        append_optional_table("immediates", "Immediates", compiled.immediates, view_lines)
        append_optional_table(
            "immediate_encoding_slices",
            "ImmediateEncodingSlices",
            compiled.immediate_encoding_slices,
            view_lines,
        )
        append_optional_table("enum_domains", "EnumDomains", compiled.enum_domains, view_lines)
        append_optional_table("enum_values", "EnumValues", compiled.enum_values, view_lines)
        append_optional_table("effects", "Effects", compiled.effects, view_lines)
        append_optional_table("constraints", "Constraints", compiled.constraints, view_lines)
        append_optional_table("storage_leases", "StorageLeases", compiled.storage_leases, view_lines)
        if view.reg_classes:
            register_class_table_symbol = register_class_table_symbols[view_spec.key]
            view_lines.append(f"    .reg_classes = {register_class_table_symbol},")
            view_lines.append(f"    .reg_class_count = IREE_ARRAYSIZE({register_class_table_symbol}),")
        append_optional_table("physical_registers", "PhysicalRegisters", compiled.physical_registers, view_lines)
        append_optional_table(
            "physical_register_candidate_ids",
            "PhysicalRegisterCandidates",
            compiled.physical_register_candidate_ids,
            view_lines,
        )
        if compiled.physical_register_allocation_ordinals:
            view_lines.append(f"    .physical_register_allocation_ordinals = k{spec.c_table_prefix}PhysicalRegisterAllocationOrdinals,")
        append_optional_table(
            "physical_register_candidate_ordinals",
            "PhysicalRegisterCandidateOrdinals",
            compiled.physical_register_candidate_ordinals,
            view_lines,
        )
        append_optional_table(
            "physical_register_atomic_units",
            "PhysicalRegisterAtomicUnits",
            compiled.physical_register_atomic_units,
            view_lines,
        )
        append_optional_table(
            "physical_register_view_ordinals",
            "PhysicalRegisterViewOrdinals",
            compiled.physical_register_view_ordinals,
            view_lines,
        )
        append_optional_table(
            "physical_register_views",
            "PhysicalRegisterViews",
            compiled.physical_register_views,
            view_lines,
        )
        append_optional_table(
            "physical_register_view_unit_candidate_ordinals",
            "PhysicalRegisterViewUnitCandidateOrdinals",
            compiled.physical_register_view_unit_candidate_ordinals,
            view_lines,
        )
        append_optional_table(
            "register_packing_resources",
            "RegisterPackingResources",
            compiled.register_packing_resources,
            view_lines,
        )
        append_optional_table(
            "register_packing_resource_members",
            "RegisterPackingResourceMembers",
            compiled.register_packing_resource_members,
            view_lines,
        )
        append_optional_table("register_parts", "RegisterParts", compiled.register_parts, view_lines)
        append_optional_table("reg_class_alts", "RegClassAlts", compiled.reg_class_alts, view_lines)
        if compiled.schedule_classes:
            view_lines.append(f"    .schedule_class_name_string_refs = {schedule_class_name_table_symbol},")
        view_lines.append(f"    .schedule_models = {schedule_model_catalog_symbols[view_spec.key]},")
        view_lines.append(f"    .schedule_model_count = IREE_ARRAYSIZE({schedule_model_catalog_symbols[view_spec.key]}),")
        view_lines.append(f"    .schedule_class_count = {compiled.schedule_class_table.canonical_count},")
        if view.asm_forms:
            view_lines.append(f"    .asm_forms = {asm_form_table_symbol},")
            view_lines.append(f"    .asm_form_count = IREE_ARRAYSIZE({asm_form_table_symbol}),")
            if asm_native_mnemonic_table_symbol is not None:
                view_lines.append(f"    .asm_native_mnemonic_string_refs = {asm_native_mnemonic_table_symbol},")
                view_lines.append(f"    .asm_native_mnemonic_count = IREE_ARRAYSIZE({asm_native_mnemonic_table_symbol}),")
            append_optional_table(
                "asm_layouts",
                "AsmLayouts",
                asm_table_storage.layouts,
                view_lines,
            )
            append_optional_table(
                "asm_tied_results",
                "AsmTiedResults",
                asm_table_storage.tied_results,
                view_lines,
            )
            append_optional_table(
                "asm_operand_segments",
                "AsmOperandSegments",
                asm_table_storage.operand_segments,
                view_lines,
            )
            append_optional_table(
                "asm_result_types",
                "AsmResultTypes",
                asm_table_storage.result_types,
                view_lines,
            )
            append_optional_table(
                "asm_immediates",
                "AsmImmediates",
                asm_table_storage.immediates,
                view_lines,
            )
            if native_asm_values is not None and asm_table_storage.native_values:
                view_lines.append(f"    .native_asm_values = {native_asm_values.symbol},")
                view_lines.append(f"    .native_asm_value_count = {len(native_asm_values.values)},")
            else:
                append_optional_table(
                    "native_asm_values",
                    "NativeAsmValues",
                    asm_table_storage.native_values,
                    view_lines,
                )
        append_optional_table(
            "encoding_field_values",
            "EncodingFieldValues",
            compiled.encoding_field_values,
            view_lines,
        )
        if view.operand_forms:
            view_lines.append(f"    .operand_forms = {operand_form_table_symbol},")
            view_lines.append(f"    .operand_form_count = IREE_ARRAYSIZE({operand_form_table_symbol}),")
        append_optional_table(
            "operand_form_matches",
            "OperandFormMatches",
            compiled.operand_form_matches,
            view_lines,
        )
        append_optional_table(
            "operand_form_operand_indices",
            "OperandFormOperandIndices",
            compiled.operand_form_operand_indices,
            view_lines,
        )
        if compiled.feature_mask_words:
            view_lines.append(f"    .feature_mask_words = k{spec.c_table_prefix}FeatureMaskWords,")
            view_lines.append(f"    .feature_mask_word_count = IREE_ARRAYSIZE(k{spec.c_table_prefix}FeatureMaskWords),")
        view_lines.append(f"    .string_pool = {string_layout.initializer(f'k{spec.c_table_prefix}StringData')},")
        view_lines.append("};")
        view_lines.append("")
        view_lines.append(f"const loom_low_descriptor_set_t* {view_spec.function_name}(void) {{")
        view_lines.append(f"  return &k{view_spec.c_table_prefix}Set;")
        view_lines.append("}")
        lines.extend(view_lines)
        lines.append("")
    return "\n".join(lines) + "\n"


def emit_source(
    compiled: CompiledDescriptorSet,
    shared_strings: CStringBank | None = None,
    *,
    primary_strings: CStringBank | None = None,
    identity_domain: DescriptorIdentityDomain,
) -> str:
    return emit_source_for_views(
        compiled,
        primary_strings=primary_strings,
        shared_strings=shared_strings,
        identity_domain=identity_domain,
        views=[
            DescriptorSetView(
                spec=compiled.spec,
                reg_classes=tuple(compiled.reg_classes),
                descriptors=tuple(compiled.descriptors),
                instruction_classes=tuple(compiled.instruction_classes),
                schedule_model=compiled.schedule_model,
                schedule_class_row_ids=(),
                schedule_models=(),
                storage_descriptor_ordinals=tuple(range(len(compiled.descriptors))),
                descriptor_ordinal_count=len(compiled.descriptors),
                descriptor_membership_words=(),
                descriptor_refs=compiled.descriptor_refs,
                schedule_alternative_rows=compiled.schedule_alternative_rows,
                descriptor_rows=compiled.descriptor_rows,
                canonical_asm_form_ordinals=compiled.canonical_asm_form_ordinals,
                asm_forms=compiled.asm_forms,
                operand_forms=compiled.operand_forms,
                uses_storage_descriptor_tables=True,
                uses_storage_descriptor_view_tables=True,
                uses_storage_descriptor_ref_tables=True,
                uses_storage_asm_form_tables=True,
                uses_storage_operand_form_tables=True,
                uses_storage_schedule_alternative_tables=True,
            )
        ],
    )
