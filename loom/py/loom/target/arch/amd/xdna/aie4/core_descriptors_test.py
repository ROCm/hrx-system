# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from dataclasses import replace

import pytest

from loom.target import low_descriptors as d
from loom.target.arch.amd.xdna.aie4.core_descriptors import (
    AIE4_CORE_DESCRIPTOR_SET,
    AIE4_CORE_INSTRUCTIONS,
    _validate_jump_timing,
)


def test_jump_cannot_cross_a_write_through_a_restricted_bank() -> None:
    spec = AIE4_CORE_DESCRIPTOR_SET
    ops = {op.mnemonic: op for op in spec.descriptors}
    write = ops["add.f"].operands[0].write_event
    read = ops["jz"].operands[0].read_event
    changed = tuple(
        replace(row, minimum_issue_separation_cycles=0)
        if (row.producer_event, row.consumer_event) == (write, read)
        else row
        for row in spec.event_separations
    )
    with pytest.raises(ValueError, match="predicate must follow"):
        _validate_jump_timing(
            replace(spec, event_separations=changed), AIE4_CORE_INSTRUCTIONS
        )


def test_first_delay_slot_cannot_take_the_odd_jump_port_early() -> None:
    spec = AIE4_CORE_DESCRIPTOR_SET
    row = next(
        row for row in spec.schedule_classes if row.name == "ii_popcount_ere_ero"
    )
    uses = tuple(
        replace(use, stage=0) if use.resource == "ro_rx_port" else use
        for use in row.issue_uses
    )
    changed = tuple(
        replace(r, issue_uses=uses) if r is row else r for r in spec.schedule_classes
    )
    with pytest.raises(ValueError, match="stage-zero use of a jump port"):
        _validate_jump_timing(
            replace(spec, schedule_classes=changed), AIE4_CORE_INSTRUCTIONS
        )


def test_fixed_state_uses_disjoint_physical_registers() -> None:
    spec = AIE4_CORE_DESCRIPTOR_SET
    state_classes = {
        alternative.reg_class
        for op in spec.descriptors
        for operand in op.operands
        if d.OperandFlag.STATE_READ in operand.flags
        or d.OperandFlag.STATE_WRITE in operand.flags
        for alternative in operand.reg_alts
    }
    registers = {reg.name: reg.atomic_units for reg in spec.physical_registers}
    occupied: set[int] = set()
    for storage in spec.reg_classes:
        if storage.name not in state_classes:
            continue
        (register,) = storage.physical_registers
        (unit,) = registers[register]
        assert unit not in occupied
        occupied.add(unit)
    assert len(occupied) == len(state_classes)


def test_word_subtraction_clobbers_the_wide_carry_chain() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    separation = {
        (row.producer_event, row.consumer_event): row.minimum_issue_separation_cycles
        for row in AIE4_CORE_DESCRIPTOR_SET.event_separations
    }
    clobber = descriptors["sub.r"].operands[-1]
    assert clobber.role is d.OperandRole.IMPLICIT
    assert d.OperandFlag.STATE_WRITE in clobber.flags
    assert clobber.write_event == descriptors["sub.borrow"].operands[1].write_event
    for name in ("add.carry", "sub.borrow", "adc", "sbc"):
        result = descriptors[name].operands[1]
        assert result.reg_alts == clobber.reg_alts
        assert d.OperandFlag.STATE_WRITE in result.flags
        for reader in ("adc", "sbc", "mov.carry"):
            flag = descriptors[reader].operands[-1]
            assert flag.reg_alts == result.reg_alts
            assert d.OperandFlag.STATE_READ in flag.flags
            assert separation[result.write_event, flag.read_event] > 0


def test_byte_mask_forwarding_distinguishes_predicates_from_payloads() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    separation = {
        (row.producer_event, row.consumer_event): row.minimum_issue_separation_cycles
        for row in AIE4_CORE_DESCRIPTOR_SET.event_separations
    }
    predicate = descriptors["vsel.8.y"].operands[-1].read_event
    payload = descriptors["vbxor.x"].operands[1].read_event
    for name in ("veqz.8.y", "vlt.s8.y", "vlt.u8.y", "vge.s8.y", "vge.u8.y"):
        comparison = descriptors[name].operands[0].write_event
        assert separation[comparison, predicate] == 1
        # A later comparison cannot issue ahead of an older select.
        assert separation[predicate, comparison] == 0
        assert separation[comparison, payload] == 2
    assert separation[descriptors["vbxor.x"].operands[0].write_event, predicate] == 2


def test_extrema_reserve_the_entire_comparison_destination() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    classes = {cls.name: cls for cls in AIE4_CORE_DESCRIPTOR_SET.reg_classes}
    # The destination depends on the physical lane count. A short logical
    # vector still writes the mask for the whole instruction.
    for bank, bits in (("x", 512), ("y", 1024)):
        for width in (8, 16, 32):
            registers = {
                16: ("r16",),
                32: ("r16",),
                64: ("r16", "r17"),
                128: ("x0",),
            }[bits // width]
            for name in ("vmin.s", "vmin.u", "vmax.s", "vmax.u"):
                op = descriptors[f"{name}{width}.{bank}"]
                mask = op.operands[1]
                assert mask.role is d.OperandRole.RESULT
                assert mask.unit_count == len(registers)
                storage = classes[mask.reg_alts[0].reg_class]
                assert storage.physical_registers == registers


def test_cursor_updates_preserve_memory_direction_and_tie_the_pointer() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    for width in (8, 16, 32, 64):
        for operation, direction in (
            ("load", d.EffectKind.READ),
            ("store", d.EffectKind.WRITE),
        ):
            op = descriptors[f"{operation}.r.{width}.post"]
            payload = op.operands[0 if operation == "load" else 1]
            assert payload.unit_count == (2 if width == 64 else 1)
            (effect,) = op.effects
            assert (effect.kind, effect.width_bits) == (direction, width)
            tie, update = op.constraints
            assert tie.kind is d.ConstraintKind.TIED
            assert update == d.Constraint(
                d.ConstraintKind.DESTRUCTIVE,
                tie.lhs_operand_index,
                tie.rhs_operand_index,
            )
            assert op.operands[tie.lhs_operand_index].field_name == "ptr_out"
            assert op.operands[tie.rhs_operand_index].field_name == "ptr"


def test_unpack_loads_charge_the_packed_read_in_each_address_mode() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    for ratio, bank in ((2, "x"), (2, "y"), (4, "y"), (8, "y")):
        for sign in ("unsigned", "signed"):
            for suffix in ("", ".dj", ".post"):
                op = descriptors[f"load.unpack.{ratio}x.{sign}.{bank}{suffix}"]
                (effect,) = op.effects
                assert effect.kind is d.EffectKind.READ
                assert effect.width_bits * ratio == 512 * op.operands[0].unit_count
                if suffix == ".post":
                    assert (
                        d.Constraint(d.ConstraintKind.DESTRUCTIVE, 1, 2)
                        in op.constraints
                    )


def test_widening_loads_charge_the_source_width_in_each_address_mode() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    for bank, result_bits in (("x", 512), ("y", 1024), ("dm", 2048)):
        modes = [
            (f"ups.{ratio}x.{sign}", ratio)
            for ratio in ((2,) if bank == "x" else (2, 4))
            for sign in ("signed", "unsigned")
        ]
        if bank != "x":
            modes.extend((f"extf.{element}", 2) for element in ("bf16", "f16"))
        for name, ratio in modes:
            for suffix in ("", ".dj", ".post"):
                op = descriptors[f"load.{name}.{bank}{suffix}"]
                (effect,) = op.effects
                assert effect.kind is d.EffectKind.READ
                assert effect.width_bits * ratio == result_bits
                if suffix == ".post":
                    assert (
                        d.Constraint(d.ConstraintKind.DESTRUCTIVE, 1, 2)
                        in op.constraints
                    )


def test_pressure_repair_can_recreate_literals_and_whole_register_transfers() -> None:
    descriptors = {op.mnemonic: op for op in AIE4_CORE_DESCRIPTOR_SET.descriptors}
    repeatable = d.ConstraintKind.REMATERIALIZABLE
    for op in descriptors.values():
        if op.effects or any(
            d.OperandFlag.STATE_WRITE in operand.flags for operand in op.operands
        ):
            assert all(c.kind is not repeatable for c in op.constraints)
        elif op.op_kind is d.DescriptorOpKind.CONST:
            assert d.Constraint(repeatable, 0) in op.constraints
    broadcasts = (
        f"vbroadcast.{width}.{bank}" for width in (8, 16, 32, 64) for bank in ("x", "y")
    )
    copies = (name for name in descriptors if name.startswith("copy."))
    for name in ("mov.r.p", "mov.dj.r", "mov.s2.r", "vmov.y", *broadcasts, *copies):
        op = descriptors[name]
        assert d.Constraint(repeatable, 0, 1) in op.constraints
        assert d.InstructionClass.REGISTER_MOVE in op.instruction_classes
        assert d.DescriptorFlag.DEAD_REMOVABLE in op.flags
