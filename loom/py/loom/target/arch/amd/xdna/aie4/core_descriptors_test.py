# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.target import low_descriptors as d
from loom.target.arch.amd.xdna.aie4.core_descriptors import AIE4_CORE_DESCRIPTOR_SET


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
