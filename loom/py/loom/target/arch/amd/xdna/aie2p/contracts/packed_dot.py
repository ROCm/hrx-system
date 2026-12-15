# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AMD XDNA AIE2P packed integer dot-product selection rules."""

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie2p.contracts.data_path import vector_data_path_control
from loom.target.arch.amd.xdna.aie2p.contracts.packet_conversion import (
    integer_unpack_state_emits,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptors import AIE2P_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    DescriptorRule,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.emit.integer_dot import dot_accumulator_rules
from loom.target.low_descriptors import Descriptor

# T8_8x4 and T8_8x8 transpose eight groups into parallel coefficient streams.
_DOT4_TRANSPOSE_CONTROL = 46
_DOT8_TRANSPOSE_CONTROL = 35


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, f"amd.xdna.aie2p.{key}")


def _integer_dot_rule(
    *, bits: int, lhs_signed: bool, rhs_signed: bool, chunk_count: int
) -> DescriptorRule:
    # Each 256-bit input chunk holds eight groups of four bytes or eight
    # nibbles. The channel multiply sees eight columns per channel either
    # way. Byte groups zero the high four coefficients. Nibble groups
    # expand into all eight columns with one VUNPACK per input.
    nibbles = bits == 4
    dot = _descriptor("dot4i.i8x64.configured")
    move = _descriptor("constant.i32.mova")
    shuffle = _descriptor("shuffle.x.configured")
    emits = []

    def literal(name, value):
        dest = ValueRef.temporary(name)
        emits.append(constant(move, dest, value))
        return dest

    def op(name, instruction, *args):
        dest = ValueRef.temporary(name)
        emits.append(register_op(instruction, dest, *args))
        return dest

    def part(name, source, offset=0, units=1):
        dest = ValueRef.temporary(name)
        emits.append(
            EmitRegisterSlice(source, dest, unit_offset=offset, unit_count=units)
        )
        return dest

    def join(name, low, high, output_type):
        dest = ValueRef.temporary(name)
        emits.append(
            EmitRegisterConcat(
                sources=(low, high), result=dest, result_type=output_type
            )
        )
        return dest

    signs = {"lhs": lhs_signed, "rhs": rhs_signed}
    factors = {field: ValueRef.operand(field) for field in signs}
    if nibbles:
        emits.extend(integer_unpack_state_emits())
        lanes = 64 * chunk_count
        for field, signed in signs.items():
            tag = "s" if signed else "u"
            unpack = _descriptor(f"unpack.{tag}4x{lanes}.to.{tag}8x{lanes}.configured")
            source = factors[field]
            if chunk_count == 1:
                source = part(f"{field}_packed", source)
            factors[field] = op(f"{field}_bytes", unpack, source)
        transpose = literal("transpose", _DOT8_TRANSPOSE_CONTROL)
    else:
        zero = op("zero_vector", _descriptor("splat.i8x64"), literal("zero", 0))
        padding = part("padding", zero)
        transpose = literal("transpose", _DOT4_TRANSPOSE_CONTROL)

    # The sign_x bit controls the data port (RHS) and sign_y controls
    # the coefficient port (LHS). Unpacked u4 also fits in a signed byte.
    control = literal(
        "multiply",
        vector_data_path_control(
            sign_x=nibbles or rhs_signed,
            sign_y=nibbles or lhs_signed,
            accumulator_mode=0,
            multiplication_mode=1,
            compute_mode=2,
        ),
    )
    products = []
    for i in range(chunk_count):
        rows = []
        for field, source in factors.items():
            prefix = f"{field}_{i}"
            if nibbles:
                carrier = part(prefix, source, 2 * i, 2) if chunk_count == 2 else source
                other = carrier
            else:
                chunk = part(prefix, source, i)
                carrier = join(
                    f"{prefix}_carrier", chunk, padding, Vector("i8", lanes=64)
                )
                other = zero
            rows.append(op(f"{prefix}_rows", shuffle, carrier, other, transpose))
        coefficients, data = rows
        # The first eight channels only read the low half of the data
        # port. Placing the coefficients next to the data fills the native
        # Y operand without replicating the same data in another register.
        wide = join(f"wide_{i}", data, coefficients, Vector("i8", lanes=128))
        product = op(f"product_{i}", dot, wide, coefficients, control)
        accumulator = part(f"accumulator_{i}", product)
        lanes = op(
            f"lanes_{i}", _descriptor("move.accumulator512.to.vector512"), accumulator
        )
        # Discard the higher windows of the channel convolution.
        products.append(lanes if chunk_count == 1 else part(f"results_{i}", lanes))

    result = products[0]
    if chunk_count == 2:
        result = join("product", *products, Vector("i32", lanes=16))
    emits.append(
        register_op(
            _descriptor("add.i32x16"),
            ValueRef.result("result"),
            result,
            ValueRef.operand("acc"),
        )
    )

    # Verification ties both inputs and the accumulator to the result
    # group count, including a short final packet.
    minimum = 1 if chunk_count == 1 else 9
    maximum = 8 * chunk_count
    result_type = Vector(
        "i32", minimum_static_elements=minimum, maximum_static_elements=maximum
    )
    source_op = vector.vector_dot8i4 if nibbles else vector.vector_dot4i
    kind = f"{'s' if lhs_signed else 'u'}{bits}{'s' if rhs_signed else 'u'}{bits}"
    return DescriptorRule(
        source_op=source_op,
        descriptor=dot,
        guards=(
            Guard.enum_attr_equals("kind", kind),
            Guard.value_type("result", result_type),
        ),
        emit=tuple(emits),
        report_key=f"{'dot8i4' if nibbles else 'dot4i'}_{kind}_{chunk_count}x256",
    )


AIE2P_PACKED_DOT_RULES = tuple(
    rule
    for bits in (8, 4)
    for lhs in (False, True)
    for rhs in (False, True)
    for count in (1, 2)
    for rule in dot_accumulator_rules(
        _integer_dot_rule(bits=bits, lhs_signed=lhs, rhs_signed=rhs, chunk_count=count)
    )
)
