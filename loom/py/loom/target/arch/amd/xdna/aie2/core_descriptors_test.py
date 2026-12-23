# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from loom.target.arch.amd.xdna.aie.encoding import (
    InstructionInstance,
    encode_instruction,
    scatter_bits,
)
from loom.target.arch.amd.xdna.aie.machine import encode_immediate
from loom.target.arch.amd.xdna.aie2.core_descriptors import (
    AIE2_CORE_DESCRIPTOR_SET,
)
from loom.target.arch.amd.xdna.aie2.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie2.core_machine_data import (
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
)
from loom.target.low_descriptors import (
    ConstraintKind,
    DescriptorFlag,
    DescriptorOpKind,
    ImmediateKind,
    OperandFlag,
    OperandRole,
)

_SORTED_INSTRUCTIONS = tuple(
    sorted(CORE_ENCODING_TABLE.instructions, key=lambda row: row.name)
)
_MACHINE_REGISTERS = {
    row.name: index for index, row in enumerate(CORE_MACHINE_TABLE.physical_registers)
}
_MACHINE_IMMEDIATES = {row.name: row for row in CORE_MACHINE_TABLE.immediates}
_CLASSES = {row.name: row for row in AIE2_CORE_DESCRIPTOR_SET.reg_classes}
_FORMS_BY_INSTRUCTION = {form.name: form for form in CORE_MACHINE_TABLE.forms}


def _encoded_value(operand, register_name: str, field) -> int:
    register_id = _MACHINE_REGISTERS[register_name]
    value = CORE_REGISTER_ENCODINGS.values[operand.encoding_adapter_id + register_id]
    return value & field.value_mask


def _semantic_immediate_value(immediate) -> int:
    if immediate.kind in (
        ImmediateKind.ORDINAL,
        ImmediateKind.SYMBOL,
        ImmediateKind.ENUM,
    ):
        return 0
    if immediate.kind is ImmediateKind.SIGNED:
        return immediate.signed_min
    return 0


def test_aie2_core_descriptor_set_is_closed() -> None:
    spec = AIE2_CORE_DESCRIPTOR_SET
    assert len(spec.descriptors) == 796
    # Every concrete AIE2 machine form is covered, with extra descriptors only
    # for register-bank-specialized schedules.
    form_names = {row.name for row in CORE_MACHINE_TABLE.forms}
    covered = {descriptor.semantic_tag for descriptor in spec.descriptors}
    assert covered == {name.lower() for name in form_names}
    assert len(spec.reg_classes) == 149
    assert len(spec.register_parts) == 45
    assert all(
        RegClass_physical_registers(register_class)
        for register_class in spec.reg_classes
    )
    assert len(spec.timing_events) == 45
    assert len(spec.resources) == 42


def RegClass_physical_registers(register_class) -> bool:
    return bool(register_class.physical_registers)


def test_aie2_core_descriptors_exclude_aie2p_only_features() -> None:
    keys = {descriptor.key for descriptor in AIE2_CORE_DESCRIPTOR_SET.descriptors}
    assert all("aie2p" not in key for key in keys)
    for forbidden in (
        "bfp",
        "fp8",
        "fifo",
        "load.fifo",
        "store.fifo",
        "acc2048",
        "preempt",
    ):
        assert not any(forbidden in key for key in keys)


def test_aie2_core_descriptors_validate_and_encode_every_form() -> None:
    spec = AIE2_CORE_DESCRIPTOR_SET
    instructions = _SORTED_INSTRUCTIONS
    for descriptor in spec.descriptors:
        instruction = instructions[descriptor.encoding_id - 1]
        fields = {field.name: field for field in instruction.fields}
        fields_by_id = {
            (
                field.ranges[0].placement if len(field.ranges) > 1 else field.placement
            ): field
            for field in instruction.fields
        }
        expected_field_values: dict[str, int] = {}
        for operand_index, operand in enumerate(descriptor.operands):
            if operand.encoding_field_id == 0:
                continue
            field = fields.get(operand.field_name) or fields_by_id.get(
                operand.encoding_field_id
            )
            assert field is not None
            assert operand.encoding_field_id == (
                field.ranges[0].placement if len(field.ranges) > 1 else field.placement
            )
            register_class = _CLASSES[operand.reg_alts[0].reg_class]
            candidate = register_class.physical_registers[
                operand_index % len(register_class.physical_registers)
            ]
            expected_field_values[field.name] = _encoded_value(
                operand, candidate, field
            )
        for immediate in descriptor.immediates:
            machine_form = _FORMS_BY_INSTRUCTION[instruction.name]
            input_operand = next(
                row for row in machine_form.inputs if row.name == immediate.field_name
            )
            machine_immediate = _MACHINE_IMMEDIATES[input_operand.type_name]
            semantic_value = _semantic_immediate_value(immediate)
            expected_field_values[immediate.field_name] = encode_immediate(
                machine_immediate, semantic_value
            )
        _, expected_value = encode_instruction(
            CORE_ENCODING_TABLE,
            InstructionInstance(instruction.name, tuple(expected_field_values.items())),
        )
        encoded = instruction.fixed_value
        for operand_index, operand in enumerate(descriptor.operands):
            if operand.encoding_field_id == 0:
                continue
            field = fields.get(operand.field_name) or fields_by_id.get(
                operand.encoding_field_id
            )
            assert field is not None
            register_class = _CLASSES[operand.reg_alts[0].reg_class]
            candidate = register_class.physical_registers[
                operand_index % len(register_class.physical_registers)
            ]
            value = _encoded_value(operand, candidate, field)
            encoded = scatter_bits(encoded, field.mappings, value)
        for immediate in descriptor.immediates:
            field = fields[immediate.field_name]
            machine_form = _FORMS_BY_INSTRUCTION[instruction.name]
            input_operand = next(
                row for row in machine_form.inputs if row.name == immediate.field_name
            )
            machine_immediate = _MACHINE_IMMEDIATES[input_operand.type_name]
            semantic_value = _semantic_immediate_value(immediate)
            raw = encode_immediate(machine_immediate, semantic_value)
            encoded = scatter_bits(encoded, field.mappings, raw)
        assert encoded == expected_value, descriptor.key


def test_aie2_representative_descriptor_contracts() -> None:
    descriptors = {row.key: row for row in AIE2_CORE_DESCRIPTOR_SET.descriptors}
    add = descriptors["amd.xdna.aie2.add"]
    assert DescriptorFlag.SIDE_EFFECTING in add.flags
    assert any(
        OperandFlag.STATE_WRITE in operand.flags
        for operand in add.operands
        if operand.role is OperandRole.IMPLICIT
    )
    load = descriptors["amd.xdna.aie2.lda.2d.s16.dmhb.lda"]
    assert any(operand.role is OperandRole.RESULT for operand in load.operands)
    assert all(
        ConstraintKind.TIED in (constraint.kind for constraint in load.constraints)
        for operand in load.operands
        if operand.role is OperandRole.RESULT and operand.encoding_field_id == 0
    )
    mov_cg = descriptors["amd.xdna.aie2.movx.alu.cg"]
    assert mov_cg.op_kind is DescriptorOpKind.CONST
    assert DescriptorFlag.DEAD_REMOVABLE in mov_cg.flags
    assert any(
        constraint.kind is ConstraintKind.REMATERIALIZABLE
        for constraint in mov_cg.constraints
    )
    vmov_w = descriptors["amd.xdna.aie2.vmov.mv.w.bank.dst.mqqm.src.ewl"]
    assert vmov_w.operands[0].reg_alts[0].reg_class == "amd.xdna.aie2.mqqm"
    assert vmov_w.operands[1].reg_alts[0].reg_class == "amd.xdna.aie2.ewl"
    split = descriptors["amd.xdna.aie2.vbcstshfl.8"]
    split_field = next(
        field
        for field in _SORTED_INSTRUCTIONS[split.encoding_id - 1].fields
        if field.name == "dst"
    )
    assert len(split_field.ranges) == 2
    assert split.operands[0].encoding_field_id == split_field.ranges[0].placement


def test_aie2_register_part_projections_cover_candidates() -> None:
    from loom.target.arch.amd.xdna.aie2.core_descriptors import REGISTER_PART_PATHS

    used_parts = {
        alternative.register_part
        for descriptor in AIE2_CORE_DESCRIPTOR_SET.descriptors
        for operand in descriptor.operands
        for alternative in operand.reg_alts
        if alternative.register_part is not None
    }
    assert used_parts == {
        "amd.xdna.aie2.ed.state",
        "amd.xdna.aie2.ed.counts",
        "amd.xdna.aie2.eds.state",
        "amd.xdna.aie2.eds.counts",
    }
    for part in AIE2_CORE_DESCRIPTOR_SET.register_parts:
        if part.name in used_parts:
            assert part.reg_class in REGISTER_PART_PATHS


def test_aie2_allocation_moves_are_direct_register_copies() -> None:
    moves = [
        descriptor
        for descriptor in AIE2_CORE_DESCRIPTOR_SET.descriptors
        if DescriptorFlag.ALLOCATION_MOVE in descriptor.flags
    ]
    assert len(moves) == 27
    for descriptor in moves:
        assert descriptor.op_kind is DescriptorOpKind.OP
        assert len(descriptor.operands) == 2
        assert descriptor.operands[0].role is OperandRole.RESULT
        assert descriptor.operands[1].role is OperandRole.OPERAND
        destination = _CLASSES[descriptor.operands[0].reg_alts[0].reg_class]
        source = _CLASSES[descriptor.operands[1].reg_alts[0].reg_class]
        assert destination.alloc_unit_bits == source.alloc_unit_bits
