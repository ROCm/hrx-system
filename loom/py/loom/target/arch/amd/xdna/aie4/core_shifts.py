# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 integer vector shifts through the widening and narrowing ports."""

from functools import partial

from loom.target.arch.amd.xdna.aie import vector_shifts
from loom.target.arch.amd.xdna.aie4.core_lanes import LaneProgram, packed_halves
from loom.target.contracts import ValueRef

_RESULT = ValueRef.result("result")


class _ShiftProgram(LaneProgram):
    """AIE4 uses explicit mode operands and up to two X units per vector."""

    def __init__(self, descriptor, width, last, port):
        super().__init__(descriptor)
        self.bits = min(width, 32)
        self.wide = last * width > 512
        # One word stream holds at most 16 lanes after deinterleaving
        # doublewords. Bytes use the 4x port, with at most 64 per transfer.
        self.split_result = self.wide and width in (8, 64)
        self.bank = "y" if self.wide and not self.split_result else "x"
        self.factor = 4 if width == 8 else 2
        self.port = port
        self.distances = {}
        self.shuffles = {}
        self.inputs = {}
        self.ups = None

    def controls(self):
        if self.ups is not None:
            return
        mode = int(self.bits == 32)
        self.ups = self.literal("ups", "mov.ups", mode)
        self.srs = self.literal("srs", "mov.srs", mode)
        self.floor = self.literal("floor", "mov.rnd", 0)
        self.wrap = self.literal("wrap", "mov.sat", 0)

    def distance(self, amount):
        if amount not in self.distances:
            self.distances[amount] = self.literal(f"distance_{amount}", "mov.s", amount)
        return self.distances[amount]

    def shuffle(self, name, left, right, mode):
        if mode not in self.shuffles:
            self.shuffles[mode] = self.literal(f"shuffle_{mode}", "mov.rv8", mode)
        return self.op(name, "vshuffle.x", left, right, self.shuffles[mode])

    def identity(self):
        value = ValueRef.operand("lhs")
        self.op(_RESULT, "vbor.y" if self.wide else "vbor.x", value, value)

    def packets(self, field):
        if field not in self.inputs:
            self.inputs[field] = packed_halves(field, self.split_result, self.emits)
        return self.inputs[field]

    def words(self):
        # T32_16x2_lo/hi deinterleave even and odd words from two X units.
        source = self.packets("lhs")
        return tuple(self.shuffle(f"words_{mode}", *source, mode) for mode in (24, 25))

    def count_words(self):
        return self.shuffle("counts", *self.packets("rhs"), 24)

    def join_words(self, low, high, outputs):
        # T32_2x16_lo/hi restore the low and high halves of the result.
        for i, name in enumerate(outputs):
            self.shuffle(name or _RESULT, low, high, 66 + i)

    def widen(self, name, value, distance, signedness):
        return self.op(
            name,
            f"vups.{self.factor}x.{signedness}{self.port}",
            value,
            distance,
            self.ups,
            self.wrap,
        )

    def narrow(self, name, value, distance, signedness):
        # With saturation disabled both signednesses retain the low bits.
        return self.op(
            name or _RESULT,
            f"vsrs.{self.factor}x{self.port}",
            value,
            distance,
            self.floor,
            self.srs,
            self.wrap,
        )

    def shift(self, name, value, up, down, signedness):
        wide = self.widen((name or "result") + "_wide", value, up, signedness)
        return self.narrow(name, wide, down, signedness)

    def join_bits(self, name, left, right):
        return self.op(name, "vbor.x", left, right)

    def zero(self):
        value = self.packets("lhs")[0] if self.wide else ValueRef.operand("lhs")
        return self.op("zero", "vbxor.x", value, value)

    def first_bit(self, name):
        return self.splat(name, 1, self.bits, self.bank)

    def inactive(self, name, counts, mask):
        bit = self.op(name + "_bit", f"vband.{self.bank}", counts, mask)
        return self.op(name + "_inactive", f"veqz.{self.bits}.{self.bank}", bit)

    def select(self, name, old, new, inactive):
        return self.op(
            name or _RESULT, f"vsel.{self.bits}.{self.bank}", new, old, inactive
        )

    def double(self, name, mask):
        return self.op(name, f"vadd.{self.bits}.{self.bank}", mask, mask)


def shift_rules(descriptor):
    registers = vector_shifts.ShiftRegisters(
        move=descriptor("mov.r"),
        move_shift=descriptor("mov.s"),
        add_shift=descriptor("add.s.imm"),
        bit_and=descriptor("and.r"),
        select=descriptor("sel.nez"),
    )
    # Select the smallest accumulator that holds every live lane.
    # The default port is Y. X holds half as much and DM twice as much.
    for width, capacities in (
        (8, ((32, ""), (64, ".dm"), (128, ".dm"))),
        (16, ((16, ".x"), (32, ""), (64, ".dm"))),
        (32, ((8, ".x"), (16, ""), (32, ".dm"))),
        (64, ((8, ".x"), (16, ""))),
    ):
        first = 1
        for last, port in capacities:
            yield from vector_shifts.rules(
                partial(_ShiftProgram, descriptor, width, last, port),
                registers,
                width,
                first,
                last,
            )
            first = last + 1
