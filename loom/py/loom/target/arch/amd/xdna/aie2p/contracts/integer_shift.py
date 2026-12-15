# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed integer shift contracts for AMD XDNA AIE2P."""

from functools import partial

from loom.target.arch.amd.xdna.aie import vector_shifts
from loom.target.arch.amd.xdna.aie2p.contracts.packet_program import (
    PacketProgram,
    PairPacketProgram,
    configure_integer_shift,
    narrow_integer_packet,
    shift_integer_packet,
    widen_integer_packet,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptors import AIE2P_CORE_DESCRIPTOR_SET
from loom.target.contracts import ValueRef, descriptor_by_key


def _descriptor(key):
    return descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, f"amd.xdna.aie2p.{key}")


_REGISTERS = vector_shifts.ShiftRegisters(
    move=_descriptor("constant.i32.short"),
    move_shift=_descriptor("constant.i32.shift"),
    add_shift=_descriptor("add.i32.immediate.shift"),
    bit_and=_descriptor("and.i32"),
    select=_descriptor("select.nonzero.i32"),
)


class _ShiftProgram:
    """AIE2P uses one X per packet, with controls on the state chain."""

    split_result = False

    def __init__(self, bits):
        self.packet = PairPacketProgram() if bits == 64 else PacketProgram(bits)
        self.emits = self.packet.emits

    def controls(self):
        configure_integer_shift(self.packet)

    def distance(self, amount):
        return self.packet.shift(amount)

    def identity(self):
        value = ValueRef.operand("lhs")
        self.packet.binary(None, "or.bits512", value, value)

    def packets(self, field):
        return (ValueRef.operand(field),)

    def words(self):
        return self.packet.split_i64_words(ValueRef.operand("lhs"), "lhs")

    def count_words(self):
        return self.packet.select_i64_word(ValueRef.operand("rhs"), "rhs_low_words", 0)

    def join_words(self, low, high, outputs):
        self.packet.join_i64_words(low, high, outputs[0])

    def widen(self, name, source, distance, signedness):
        return widen_integer_packet(
            self.packet, name, source, distance, signedness=signedness
        )

    def narrow(self, name, source, distance, signedness):
        return narrow_integer_packet(
            self.packet, name, source, distance, signedness=signedness
        )

    def shift(self, name, source, up, down, signedness):
        return shift_integer_packet(
            self.packet, name, source, up, down, signedness=signedness
        )

    def join_bits(self, name, left, right):
        return self.packet.binary(name, "or.bits512", left, right)

    def zero(self):
        value = ValueRef.operand("lhs")
        return self.packet.binary("zero", "sub.i32x16", value, value)

    def first_bit(self, name):
        return self.packet.splat(name, 1)

    def inactive(self, name, counts, mask):
        bit = self.packet.binary(name + "_bit", "and.bits512", counts, mask)
        return self.packet.compare_zero(name + "_inactive", bit)

    def select(self, name, old, new, inactive):
        return self.packet.select(name, old, new, inactive)

    def double(self, name, mask):
        width = self.packet.element_bits
        return self.packet.binary(name, f"add.i{width}x{512 // width}", mask, mask)


AIE2P_INTEGER_SHIFT_RULES = tuple(
    rule
    for bits in (8, 16, 32, 64)
    for rule in vector_shifts.rules(
        partial(_ShiftProgram, bits), _REGISTERS, bits, 1, 512 // bits
    )
)
