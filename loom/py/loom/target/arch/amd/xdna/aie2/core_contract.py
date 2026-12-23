# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 core operation contracts and lowering rules."""

from __future__ import annotations

from loom.dialect.buffer import ALL_BUFFER_OPS
from loom.dialect.buffer import defs as buffer
from loom.dialect.globals import ALL_GLOBAL_OPS
from loom.dialect.index import ALL_INDEX_OPS
from loom.dialect.index import defs as index
from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import bitwise as scalar_bitwise
from loom.dialect.scalar import comparison as scalar_comparison
from loom.dialect.scalar import conversion as scalar_conversion
from loom.dialect.scf import ALL_SCF_OPS
from loom.dialect.scf import defs as scf
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.dialect.view import ALL_VIEW_OPS
from loom.dialect.view import defs as view
from loom.target.arch.amd.xdna.aie import arithmetic
from loom.target.arch.amd.xdna.aie.memory import (
    access_guards,
    indexed_access,
    indexed_memory,
    static_displacement,
    view_carrier_zero_rule,
)
from loom.target.arch.amd.xdna.aie.word_casts import WordCasts
from loom.target.arch.amd.xdna.aie2.core_descriptors import AIE2_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    AttrProject,
    ContractFragment,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    SourceMemoryOperation,
    UnsupportedRule,
    ValueAliasRule,
    ValueRef,
    Vector,
    View,
    descriptor_by_key,
)

AIE2_CORE_CONTRACT_DIALECT_OPS = {
    "buffer": ALL_BUFFER_OPS,
    "global": ALL_GLOBAL_OPS,
    "index": ALL_INDEX_OPS,
    "scalar": ALL_SCALAR_OPS,
    "scf": ALL_SCF_OPS,
    "vector": ALL_VECTOR_OPS,
    "view": ALL_VIEW_OPS,
}

_I1 = Scalar("i1")
_I8 = Scalar("i8")
_I16 = Scalar("i16")
_I32 = Scalar("i32")
_INDEX = Scalar("index")
_OFFSET = Scalar("offset")
_VIEW = View(("i1", "i8", "i16", "i32", "index", "offset"))


def _descriptor(name: str):
    return descriptor_by_key(AIE2_CORE_DESCRIPTOR_SET, f"amd.xdna.aie2.{name}")


_MOVXM = _descriptor("movxm.lng.cg.bank.mmvscldstcg.er")
_SHORT_MOV = _descriptor("mov.mv.cg.bank.dst.er")


def _constant_emit(descriptor, result: ValueRef, bits) -> EmitDescriptorOp:
    output = descriptor.operands[0].field_name
    (immediate,) = descriptor.immediates
    return EmitDescriptorOp(
        descriptor=descriptor,
        results={output: result},
        result_types={output: DescriptorResultType()},
        immediates={immediate.field_name: bits},
        form=DescriptorEmitForm.CONST,
    )


def _constant_rules():
    for element, source_op in (
        (_I8, scalar_conversion.scalar_constant),
        (_I16, scalar_conversion.scalar_constant),
        (_I32, scalar_conversion.scalar_constant),
        (_INDEX, index.index_constant),
        (_OFFSET, index.index_constant),
    ):
        yield DescriptorRule(
            source_op=source_op,
            descriptor=_MOVXM,
            guards=(
                Guard.attr_kind("value", "i64"),
                Guard.value_type("result", element),
                Guard.i64_range("value", -(1 << 31), (1 << 31) - 1),
            ),
            emit=(
                _constant_emit(
                    _MOVXM, ValueRef.result("result"), AttrProject.direct("value")
                ),
            ),
        )


def _arithmetic_rules():
    add = _descriptor("add")
    sub = _descriptor("sub")
    mul = _descriptor("mul.mul.r.rr")
    bit_and = _descriptor("and")
    bit_or = _descriptor("or")
    bit_xor = _descriptor("xor")
    payload = Scalar(("i8", "i16", "i32"))
    for op, descriptor in (
        (scalar_arithmetic.scalar_addi, add),
        (scalar_arithmetic.scalar_subi, sub),
        (scalar_arithmetic.scalar_muli, mul),
        (scalar_bitwise.scalar_andi, bit_and),
        (scalar_bitwise.scalar_ori, bit_or),
        (scalar_bitwise.scalar_xori, bit_xor),
    ):
        yield arithmetic.binary(op, payload, descriptor)
    # Predicate arithmetic must leave a canonical zero/one word.
    yield arithmetic.binary(scalar_arithmetic.scalar_addi, _I1, bit_xor)
    yield arithmetic.binary(scalar_arithmetic.scalar_subi, _I1, bit_xor)
    yield arithmetic.binary(scalar_arithmetic.scalar_muli, _I1, bit_and)
    yield arithmetic.binary(scalar_bitwise.scalar_andi, _I1, bit_and)
    yield arithmetic.binary(scalar_bitwise.scalar_ori, _I1, bit_or)
    yield arithmetic.binary(scalar_bitwise.scalar_xori, _I1, bit_xor)
    for op, descriptor in (
        (index.index_add, add),
        (index.index_sub, sub),
        (index.index_mul, mul),
        (index.index_andi, bit_and),
        (index.index_ori, bit_or),
        (index.index_xori, bit_xor),
    ):
        yield arithmetic.binary(op, _INDEX, descriptor)


def _shift_rules():
    logical = _descriptor("lshl")
    signed = _descriptor("ashl")
    yield arithmetic.binary(scalar_bitwise.scalar_shli, _I32, logical)
    yield from arithmetic.right_shift_rules(
        scalar_bitwise.scalar_shrsi,
        _I32,
        signed,
        move=_SHORT_MOV,
        subtract=_descriptor("sub"),
    )
    yield from arithmetic.right_shift_rules(
        scalar_bitwise.scalar_shrui,
        _I32,
        logical,
        move=_SHORT_MOV,
        subtract=_descriptor("sub"),
    )


def _comparison_rules():
    descriptors = {
        "eq": _descriptor("eq"),
        "ne": _descriptor("ne"),
        "eqz": _descriptor("eqz"),
        "nez": _descriptor("nez"),
        "slt": _descriptor("lt"),
        "ult": _descriptor("ltu"),
        "sge": _descriptor("ge"),
        "uge": _descriptor("geu"),
    }
    yield from arithmetic.word_comparisons(
        scalar_comparison.scalar_cmpi,
        (_I32, _INDEX, _OFFSET),
        descriptors.__getitem__,
    )


_WORD_CASTS = WordCasts(
    move=_SHORT_MOV,
    bit_and=_descriptor("and"),
    signed_byte=_descriptor("extends8"),
    signed_halfword=_descriptor("extends16"),
    unsigned_byte=_descriptor("extendu8"),
    unsigned_halfword=_descriptor("extendu16"),
    arithmetic_shift=_descriptor("ashl"),
)


def _cast_rules():
    yield from _WORD_CASTS.scalar_rules()
    yield from _WORD_CASTS.narrow_shifts(
        logical=_descriptor("lshl"), subtract=_descriptor("sub")
    )


def _memory_rules():
    load = _descriptor("lda.dms.lda.idx.imm.bank.mldascl.er")
    store = _descriptor("memory.store.i32.imm")
    for source_op in (buffer.buffer_view, view.view_subview):
        yield view_carrier_zero_rule(source_op, (Guard.value_type("result", _VIEW),))
    for operation, source_op, descriptor in (
        (SourceMemoryOperation.LOAD, view.view_load, load),
        (SourceMemoryOperation.STORE, view.view_store, store),
    ):
        memory = indexed_memory(
            operation,
            descriptor,
            element_byte_count=4,
            vector_lane_count=1,
        )
        value = (
            ValueRef.result("result")
            if operation is SourceMemoryOperation.LOAD
            else ValueRef.operand("value")
        )
        yield DescriptorRule(
            source_op=source_op,
            descriptor=descriptor,
            guards=access_guards(memory, _I32),
            emit=(indexed_access(descriptor, memory, value, static_displacement(0)),),
        )


def _select_rules():
    add = _descriptor("sub")
    bit_and = _descriptor("and")
    bit_or = _descriptor("or")
    one = ValueRef.temporary("one")
    inverse = ValueRef.temporary("inverse")
    true_mask = ValueRef.temporary("true_mask")
    false_mask = ValueRef.temporary("false_mask")
    for element in (_I32, _INDEX, _OFFSET):
        yield DescriptorRule(
            source_op=scf.scf_select,
            descriptor=bit_or,
            guards=(
                *(
                    Guard.value_type(field, element)
                    for field in ("true_value", "false_value", "result")
                ),
                Guard.value_type("condition", _I1),
            ),
            emit=(
                _constant_emit(_SHORT_MOV, one, 1),
                arithmetic.register_op(
                    add, inverse, one, ValueRef.operand("condition")
                ),
                arithmetic.register_op(
                    bit_and,
                    true_mask,
                    ValueRef.operand("true_value"),
                    ValueRef.operand("condition"),
                ),
                arithmetic.register_op(
                    bit_and, false_mask, ValueRef.operand("false_value"), inverse
                ),
                arithmetic.register_op(
                    bit_or, ValueRef.result("result"), true_mask, false_mask
                ),
            ),
        )


def _vector_rules():
    vector_types = (
        (Vector("i8", lanes=64), "i8"),
        (Vector("i16", lanes=32), "i16"),
        (Vector("i32", lanes=16), "i32"),
    )
    descriptors = {
        (vector.vector_addi, "i8"): _descriptor("vector.add.i8"),
        (vector.vector_addi, "i16"): _descriptor("vector.add.i16"),
        (vector.vector_addi, "i32"): _descriptor("vector.add.i32"),
        (vector.vector_subi, "i8"): _descriptor("vector.sub.i8"),
        (vector.vector_subi, "i16"): _descriptor("vector.sub.i16"),
        (vector.vector_subi, "i32"): _descriptor("vector.sub.i32"),
        (vector.vector_andi, "i8"): _descriptor("vector.and"),
        (vector.vector_andi, "i16"): _descriptor("vector.and"),
        (vector.vector_andi, "i32"): _descriptor("vector.and"),
        (vector.vector_ori, "i8"): _descriptor("vector.or"),
        (vector.vector_ori, "i16"): _descriptor("vector.or"),
        (vector.vector_ori, "i32"): _descriptor("vector.or"),
    }
    for (source_op, element), descriptor in descriptors.items():
        vector_type = next(ty for ty, name in vector_types if name == element)
        yield DescriptorRule(
            source_op=source_op,
            descriptor=descriptor,
            guards=tuple(
                Guard.value_type(field, vector_type)
                for field in ("lhs", "rhs", "result")
            ),
            emit=(
                arithmetic.register_op(
                    descriptor,
                    ValueRef.result("result"),
                    ValueRef.operand("lhs"),
                    ValueRef.operand("rhs"),
                ),
            ),
        )
    for element, lanes, descriptor_name in (
        ("i8", 64, "vector.splat.i8"),
        ("i16", 32, "vector.splat.i16"),
        ("i32", 16, "vector.splat.i32"),
    ):
        descriptor = _descriptor(descriptor_name)
        scalar = ValueRef.temporary("scalar_splat")
        yield DescriptorRule(
            source_op=vector.vector_splati,
            descriptor=descriptor,
            guards=(
                Guard.attr_kind("value", "i64"),
                Guard.value_type("result", Vector(element, lanes=lanes)),
                Guard.i64_range("value", -(1 << 31), (1 << 31) - 1),
            ),
            emit=(
                _constant_emit(_MOVXM, scalar, AttrProject.direct("value")),
                EmitDescriptorOp(
                    descriptor=descriptor,
                    operands={"s0": scalar},
                    results={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.OP,
                ),
            ),
        )
    yield UnsupportedRule(source_op=vector.vector_shuffle)
    yield UnsupportedRule(source_op=vector.vector_reduce)
    yield UnsupportedRule(source_op=vector.vector_reduce_axes)
    yield UnsupportedRule(source_op=vector.vector_select)
    yield UnsupportedRule(source_op=vector.vector_cmpi)
    yield UnsupportedRule(source_op=vector.vector_load)
    yield UnsupportedRule(source_op=vector.vector_store)


def _cases():
    yield UnsupportedRule(source_op=scalar_arithmetic.scalar_remf)
    yield ValueAliasRule(
        source_op=view.view_refine,
        source=ValueRef.operand("source"),
        result=ValueRef.result("result"),
    )
    yield from _constant_rules()
    yield from _arithmetic_rules()
    yield from _comparison_rules()
    yield from _shift_rules()
    yield from _cast_rules()
    yield from _memory_rules()
    yield from _select_rules()
    yield from _vector_rules()


AIE2_CORE_CONTRACT_FRAGMENT = ContractFragment(
    name="amd.xdna.aie2.core",
    descriptor_set=AIE2_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/amd/xdna/aie2/core_contract.h",
    cases=tuple(_cases()),
)
