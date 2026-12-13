# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.target import low_descriptors as d
from loom.target.arch.amd.xdna.aie4.core_descriptors import AIE4_CORE_DESCRIPTOR_SET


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
    for width in (8, 16, 32):
        for operation, direction in (
            ("load", d.EffectKind.READ),
            ("store", d.EffectKind.WRITE),
        ):
            op = descriptors[f"{operation}.r.{width}.post"]
            (effect,) = op.effects
            assert (effect.kind, effect.width_bits) == (direction, width)
            (tie,) = op.constraints
            assert tie.kind is d.ConstraintKind.TIED
            assert op.operands[tie.lhs_operand_index].field_name == "ptr_out"
            assert op.operands[tie.rhs_operand_index].field_name == "ptr"
