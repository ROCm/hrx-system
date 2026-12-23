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
from loom.dialect.scalar import math as scalar_math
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
from loom.target.arch.amd.xdna.aie2.memory_contract import scalar_memory_rules
from loom.target.arch.amd.xdna.aie2.scalar_contract import scalar_completeness_rules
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
    ValueProject,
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
    yield from arithmetic.word_comparisons(
        index.index_cmp,
        (_INDEX, _OFFSET),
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
    yield from _WORD_CASTS.address_rules()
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


_F32 = Scalar("f32")
_F32X16 = Vector("f32", lanes=16)
_BF16X16 = Vector("bf16", lanes=16)
_BF16X32 = Vector("bf16", lanes=32)
_ACC_CLASS = "amd.xdna.aie2.mbma"
_VEC_CLASS = "amd.xdna.aie2.vec512"
_F32_ACC_CONTROL = 28


def _descriptor_op(descriptor, result: ValueRef, operands=None, immediates=None):
    output = descriptor.operands[0].field_name
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands={} if operands is None else operands,
        results={output: result},
        result_types={output: DescriptorResultType()},
        immediates={} if immediates is None else immediates,
        form=DescriptorEmitForm.OP,
    )


def _to_accumulator(value: ValueRef, name: str, emits: list) -> ValueRef:
    converted = ValueRef.temporary(name)
    emits.append(
        _descriptor_op(
            _descriptor("f32.vec512.to.acc512"),
            converted,
            operands={"src": value},
        )
    )
    return converted


def _from_accumulator(value: ValueRef, result: ValueRef) -> EmitDescriptorOp:
    return _descriptor_op(
        _descriptor("f32.acc512.to.vec512"),
        result,
        operands={"src": value},
    )


def _vector_mask(bits: int, name: str, emits: list) -> ValueRef:
    scalar = ValueRef.temporary(f"{name}_scalar")
    vector = ValueRef.temporary(name)
    emits.append(_constant_emit(_MOVXM, scalar, bits))
    emits.append(
        _descriptor_op(
            _descriptor("vector.splat.i32"),
            vector,
            operands={"s0": scalar},
        )
    )
    return vector


def _scalar_float_sign_rules():
    bit_and = _descriptor("and")
    bit_or = _descriptor("or")
    bit_xor = _descriptor("xor")
    absolute_bits = 0x7FFFFFFF
    sign_bits = -(1 << 31)
    fields = ("input", "result")
    yield DescriptorRule(
        source_op=scalar_arithmetic.scalar_negf,
        descriptor=bit_xor,
        guards=tuple(Guard.value_type(field, _F32) for field in fields),
        emit=(
            _constant_emit(_MOVXM, ValueRef.temporary("sign_mask"), sign_bits),
            arithmetic.register_op(
                bit_xor,
                ValueRef.result("result"),
                ValueRef.operand("input"),
                ValueRef.temporary("sign_mask"),
            ),
        ),
        report_key="exact_f32_neg",
    )
    yield DescriptorRule(
        source_op=scalar_arithmetic.scalar_absf,
        descriptor=bit_and,
        guards=tuple(Guard.value_type(field, _F32) for field in fields),
        emit=(
            _constant_emit(_MOVXM, ValueRef.temporary("absolute_mask"), absolute_bits),
            arithmetic.register_op(
                bit_and,
                ValueRef.result("result"),
                ValueRef.operand("input"),
                ValueRef.temporary("absolute_mask"),
            ),
        ),
        report_key="exact_f32_abs",
    )
    magnitude = ValueRef.temporary("magnitude")
    sign = ValueRef.temporary("sign")
    yield DescriptorRule(
        source_op=scalar_arithmetic.scalar_copysignf,
        descriptor=bit_or,
        guards=tuple(
            Guard.value_type(field, _F32) for field in ("lhs", "rhs", "result")
        ),
        emit=(
            _constant_emit(_MOVXM, ValueRef.temporary("absolute_mask"), absolute_bits),
            _constant_emit(_MOVXM, ValueRef.temporary("sign_mask"), sign_bits),
            arithmetic.register_op(
                bit_and,
                magnitude,
                ValueRef.operand("lhs"),
                ValueRef.temporary("absolute_mask"),
            ),
            arithmetic.register_op(
                bit_and,
                sign,
                ValueRef.operand("rhs"),
                ValueRef.temporary("sign_mask"),
            ),
            arithmetic.register_op(bit_or, ValueRef.result("result"), magnitude, sign),
        ),
        report_key="exact_f32_copysign",
    )


def _f32_accumulator_binary_rule(source_op, descriptor_name: str):
    fastmath = Guard.instance_flags_has_all("fastmath", "afn")
    for lhs_in_accumulator in (False, True):
        for rhs_in_accumulator in (False, True):
            for result_in_accumulator in (False, True):
                emits = []
                lhs = ValueRef.operand("lhs")
                rhs = ValueRef.operand("rhs")
                if not lhs_in_accumulator:
                    lhs = _to_accumulator(lhs, "lhs_acc", emits)
                if not rhs_in_accumulator:
                    rhs = _to_accumulator(rhs, "rhs_acc", emits)
                control = ValueRef.temporary("control")
                emits.append(_constant_emit(_MOVXM, control, _F32_ACC_CONTROL))
                descriptor = _descriptor(descriptor_name)
                if result_in_accumulator:
                    emits.append(
                        _descriptor_op(
                            descriptor,
                            ValueRef.result("result"),
                            operands={"acc1": lhs, "acc2": rhs, "c": control},
                        )
                    )
                else:
                    accumulator_result = ValueRef.temporary("result_acc")
                    emits.append(
                        _descriptor_op(
                            descriptor,
                            accumulator_result,
                            operands={"acc1": lhs, "acc2": rhs, "c": control},
                        )
                    )
                    emits.append(
                        _from_accumulator(accumulator_result, ValueRef.result("result"))
                    )
                suffix = (
                    f"l{int(lhs_in_accumulator)}"
                    f"r{int(rhs_in_accumulator)}"
                    f"o{int(result_in_accumulator)}"
                )
                yield DescriptorRule(
                    source_op=source_op,
                    descriptor=descriptor,
                    guards=(
                        Guard.value_type("lhs", _F32X16),
                        Guard.value_type("rhs", _F32X16),
                        Guard.value_type("result", _F32X16),
                        fastmath,
                        Guard.low_value_register_class(
                            "lhs",
                            _ACC_CLASS if lhs_in_accumulator else _VEC_CLASS,
                        ),
                        Guard.low_value_register_class(
                            "rhs",
                            _ACC_CLASS if rhs_in_accumulator else _VEC_CLASS,
                        ),
                        Guard.low_value_register_class(
                            "result",
                            _ACC_CLASS if result_in_accumulator else _VEC_CLASS,
                        ),
                    ),
                    emit=tuple(emits),
                    report_key=f"f32_accumulator_{suffix}",
                )


def _vector_float_rules():
    yield from _scalar_float_sign_rules()
    yield from _f32_accumulator_binary_rule(vector.vector_addf, "vadd.f")
    yield from _f32_accumulator_binary_rule(vector.vector_subf, "vsub.f")
    bit_and = _descriptor("vector.and")
    bit_or = _descriptor("vector.or")
    sub_i32 = _descriptor("vector.sub.i32")
    # Exact sign-bit operations stay in the 512-bit vector carrier.
    for source_op, operation in (
        (vector.vector_negf, "neg"),
        (vector.vector_absf, "abs"),
    ):
        emits = []
        mask_bits = -(1 << 31) if operation == "neg" else 0x7FFFFFFF
        mask = _vector_mask(mask_bits, "mask", emits)
        if operation == "neg":
            union = ValueRef.temporary("union")
            intersection = ValueRef.temporary("intersection")
            emits.append(
                arithmetic.register_op(bit_or, union, ValueRef.operand("input"), mask)
            )
            emits.append(
                arithmetic.register_op(
                    bit_and, intersection, ValueRef.operand("input"), mask
                )
            )
            emits.append(
                arithmetic.register_op(
                    sub_i32, ValueRef.result("result"), union, intersection
                )
            )
            descriptor = sub_i32
        else:
            emits.append(
                arithmetic.register_op(
                    bit_and, ValueRef.result("result"), ValueRef.operand("input"), mask
                )
            )
            descriptor = bit_and
        yield DescriptorRule(
            source_op=source_op,
            descriptor=descriptor,
            guards=(
                Guard.value_type("input", _F32X16),
                Guard.value_type("result", _F32X16),
                Guard.low_value_register_class("input", _VEC_CLASS),
                Guard.low_value_register_class("result", _VEC_CLASS),
            ),
            emit=tuple(emits),
            report_key=f"exact_f32x16_{operation}",
        )
    # vector.copysignf combines the lhs magnitude and rhs sign masks.
    emits = []
    absolute_mask = _vector_mask(0x7FFFFFFF, "absolute_mask", emits)
    sign_mask = _vector_mask(-(1 << 31), "sign_mask", emits)
    magnitude = ValueRef.temporary("magnitude")
    sign = ValueRef.temporary("sign")
    emits.append(
        arithmetic.register_op(
            bit_and, magnitude, ValueRef.operand("lhs"), absolute_mask
        )
    )
    emits.append(
        arithmetic.register_op(bit_and, sign, ValueRef.operand("rhs"), sign_mask)
    )
    emits.append(
        arithmetic.register_op(bit_or, ValueRef.result("result"), magnitude, sign)
    )
    yield DescriptorRule(
        source_op=vector.vector_copysignf,
        descriptor=bit_or,
        guards=(
            Guard.value_type("lhs", _F32X16),
            Guard.value_type("rhs", _F32X16),
            Guard.value_type("result", _F32X16),
            Guard.low_value_register_class("lhs", _VEC_CLASS),
            Guard.low_value_register_class("rhs", _VEC_CLASS),
            Guard.low_value_register_class("result", _VEC_CLASS),
        ),
        emit=tuple(emits),
        report_key="exact_f32x16_copysign",
    )
    # Exact f32 packet splats through a scalar MOVXM and VBCST.
    splat_i32 = _descriptor("vector.splat.i32")
    for result_in_accumulator in (False, True):
        scalar = ValueRef.temporary("splat_scalar")
        if result_in_accumulator:
            splat_vector = ValueRef.temporary("splat_vector")
            target = splat_vector
        else:
            target = ValueRef.result("result")
        emits = [
            _constant_emit(_MOVXM, scalar, ValueProject.float_as_f32_i32("result")),
            _descriptor_op(splat_i32, target, operands={"s0": scalar}),
        ]
        if result_in_accumulator:
            emits.append(
                _descriptor_op(
                    _descriptor("f32.vec512.to.acc512"),
                    ValueRef.result("result"),
                    operands={"src": splat_vector},
                )
            )
        yield DescriptorRule(
            source_op=vector.vector_splatf,
            descriptor=splat_i32,
            guards=(
                Guard.attr_kind("value", "f64"),
                Guard.value_type("result", _F32X16),
                Guard.value_exact_float("result"),
                Guard.low_value_register_class(
                    "result",
                    _ACC_CLASS if result_in_accumulator else _VEC_CLASS,
                ),
            ),
            emit=tuple(emits),
            report_key=f"f32x16_splat_{int(result_in_accumulator)}",
        )
    # Exact BF16 -> F32 widening.
    convert = _descriptor("f32.convert.bf16x16.to.fp32x16")
    for result_in_accumulator in (False, True):
        emits = []
        if result_in_accumulator:
            emits.append(
                _descriptor_op(
                    convert,
                    ValueRef.result("result"),
                    operands={"src": ValueRef.operand("input")},
                )
            )
        else:
            accumulator = ValueRef.temporary("widened_acc")
            emits.append(
                _descriptor_op(
                    convert,
                    accumulator,
                    operands={"src": ValueRef.operand("input")},
                )
            )
            emits.append(_from_accumulator(accumulator, ValueRef.result("result")))
        yield DescriptorRule(
            source_op=vector.vector_extf,
            descriptor=convert,
            guards=(
                Guard.value_type("input", _BF16X16),
                Guard.value_type("result", _F32X16),
                Guard.low_value_register_class(
                    "result",
                    _ACC_CLASS if result_in_accumulator else _VEC_CLASS,
                ),
            ),
            emit=tuple(emits),
            report_key=f"bf16x16_to_f32x16_{int(result_in_accumulator)}",
        )
    # AIE2 dense BF16 matrix tile 4x8x4 into a 512-bit F32 accumulator.
    matrix_mac = _descriptor("matrix.bf16.mac")
    for init_in_accumulator in (False, True):
        for result_in_accumulator in (False, True):
            emits = []
            init = ValueRef.operand("init")
            if not init_in_accumulator:
                init = _to_accumulator(init, "init_acc", emits)
            control = ValueRef.temporary("matrix_control")
            emits.append(_constant_emit(_MOVXM, control, _F32_ACC_CONTROL))
            operands = {
                "acc1": init,
                "s1": ValueRef.operand("lhs"),
                "s2": ValueRef.operand("rhs"),
                "c": control,
            }
            if result_in_accumulator:
                emits.append(
                    _descriptor_op(
                        matrix_mac,
                        ValueRef.result("result"),
                        operands=operands,
                    )
                )
            else:
                accumulator = ValueRef.temporary("matrix_acc")
                emits.append(_descriptor_op(matrix_mac, accumulator, operands=operands))
                emits.append(_from_accumulator(accumulator, ValueRef.result("result")))
            yield DescriptorRule(
                source_op=vector.vector_mma,
                descriptor=matrix_mac,
                guards=(
                    Guard.value_type("lhs", _BF16X32),
                    Guard.value_type("rhs", _BF16X32),
                    Guard.value_type("init", _F32X16),
                    Guard.value_type("result", _F32X16),
                    Guard.low_value_register_class("lhs", _VEC_CLASS),
                    Guard.low_value_register_class("rhs", _VEC_CLASS),
                    Guard.low_value_register_class(
                        "init",
                        _ACC_CLASS if init_in_accumulator else _VEC_CLASS,
                    ),
                    Guard.low_value_register_class(
                        "result",
                        _ACC_CLASS if result_in_accumulator else _VEC_CLASS,
                    ),
                    Guard.value_no_storage_schema("lhs"),
                    Guard.value_no_storage_schema("rhs"),
                    Guard.value_no_storage_schema("init"),
                ),
                emit=tuple(emits),
                report_key=(
                    f"bf16x32_mac4x8x4_i{int(init_in_accumulator)}"
                    f"o{int(result_in_accumulator)}"
                ),
            )
    # Dense fragment wrappers relabel physical payloads consumed by matrix ops.
    yield ValueAliasRule(
        source_op=vector.vector_fragment,
        source=ValueRef.operand("data"),
        result=ValueRef.result("result"),
        guards=(
            Guard.value_type("data", _BF16X32),
            Guard.value_type("result", _BF16X32),
        ),
    )
    yield ValueAliasRule(
        source_op=vector.vector_fragment,
        source=ValueRef.operand("data"),
        result=ValueRef.result("result"),
        guards=(
            Guard.value_type("data", _F32X16),
            Guard.value_type("result", _F32X16),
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
    yield UnsupportedRule(source_op=vector.vector_cmpf)
    yield UnsupportedRule(source_op=vector.vector_load)
    yield UnsupportedRule(source_op=vector.vector_store)
    for source_op in (
        vector.vector_addf,
        vector.vector_subf,
        vector.vector_mulf,
        vector.vector_divf,
        vector.vector_remf,
        vector.vector_negf,
        vector.vector_absf,
        vector.vector_minimumf,
        vector.vector_maximumf,
        vector.vector_minnumf,
        vector.vector_maxnumf,
        vector.vector_clampf,
        vector.vector_copysignf,
        vector.vector_fmaf,
        vector.vector_splatf,
        vector.vector_constantf,
        vector.vector_extf,
        vector.vector_fptrunc,
        vector.vector_mma,
    ):
        yield UnsupportedRule(source_op=source_op)


def _cases():
    for source_op in (
        scalar_arithmetic.scalar_addf,
        scalar_arithmetic.scalar_subf,
        scalar_arithmetic.scalar_mulf,
        scalar_arithmetic.scalar_divf,
        scalar_arithmetic.scalar_remf,
        scalar_arithmetic.scalar_negf,
        scalar_arithmetic.scalar_absf,
        scalar_arithmetic.scalar_minimumf,
        scalar_arithmetic.scalar_maximumf,
        scalar_arithmetic.scalar_minnumf,
        scalar_arithmetic.scalar_maxnumf,
        scalar_arithmetic.scalar_clampf,
        scalar_arithmetic.scalar_copysignf,
        scalar_math.scalar_fmaf,
    ):
        yield UnsupportedRule(source_op=source_op)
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
    yield from scalar_memory_rules()
    yield from _select_rules()
    yield from scalar_completeness_rules()
    yield from _vector_float_rules()
    yield from _vector_rules()


AIE2_CORE_CONTRACT_FRAGMENT = ContractFragment(
    name="amd.xdna.aie2.core",
    descriptor_set=AIE2_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/amd/xdna/aie2/core_contract.h",
    cases=tuple(_cases()),
)
