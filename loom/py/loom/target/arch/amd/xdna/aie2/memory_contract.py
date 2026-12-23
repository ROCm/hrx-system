# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 scalar narrow, widened, and dynamic memory lowering rules."""

from __future__ import annotations

from dataclasses import replace

from loom.dialect.buffer import defs as buffer
from loom.dialect.view import defs as view
from loom.target.arch.amd.xdna.aie.memory import (
    SCALAR_PAYLOADS,
    indexed_access,
    indexed_memory,
    local_memory_spaces,
    static_displacement,
    view_carrier_constraint,
    view_carrier_zero_rule,
)
from loom.target.arch.amd.xdna.aie2.core_descriptors import AIE2_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterSlice,
    Guard,
    Scalar,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryConstraint,
    SourceMemoryIntegerConversion,
    SourceMemoryOperation,
    SourceMemoryProject,
    ValueRef,
    View,
    descriptor_by_key,
)

_VIEW_ELEMENTS = tuple(
    ty for group in SCALAR_PAYLOADS.values() for ty in group if ty not in ("i1",)
)
_VIEW = View(_VIEW_ELEMENTS)
_I32 = Scalar("i32")
_OFFSET = Scalar("offset")


def _d(name: str):
    return descriptor_by_key(AIE2_CORE_DESCRIPTOR_SET, f"amd.xdna.aie2.{name}")


_MOVXM = _d("movxm.lng.cg.bank.mmvscldstcg.er")
_ADD = _d("add")
_MUL = _d("mul.mul.r.rr")
_LSHL = _d("lshl")
_MATERIALIZE_STATIC = _d("materialize.static-byte-offset.i32")
_POINTER_ADD_IMM = _d("address.pointer.add.immediate")
_POINTER_ADD_REG = _d("address.pointer.add.register")
_MOVE_TO_EM = _d("move.er.to.em")
_MOVE_TO_INDEX = _d("move.to.address-index")
_INDEX_ADD_IMM = _d("address.index.add.immediate")


def _byte_offset_materializer() -> SourceMemoryByteOffsetMaterializer:
    return SourceMemoryByteOffsetMaterializer(
        constant=_MOVXM,
        add=_ADD,
        multiply=_MUL,
        shift_left=_LSHL,
        static_bias=_MATERIALIZE_STATIC,
        constant_immediate="i",
        integer_conversions=(
            SourceMemoryIntegerConversion("i8", _d("extends8")),
            SourceMemoryIntegerConversion("i16", _d("extends16")),
        ),
    )


_MATERIALIZER = _byte_offset_materializer()


def _const_op(descriptor, result: ValueRef, immediate, **extra) -> EmitDescriptorOp:
    output = descriptor.operands[0].field_name
    field = descriptor.immediates[0].field_name
    return EmitDescriptorOp(
        descriptor=descriptor,
        results={output: result},
        result_types={output: DescriptorResultType()},
        immediates={field: immediate},
        form=DescriptorEmitForm.CONST,
        **extra,
    )


def _view_carrier_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    for source_op in (buffer.buffer_view, view.view_subview):
        rules.append(
            view_carrier_zero_rule(source_op, (Guard.value_type("result", _VIEW),))
        )
        # Native 4-byte-scaled immediate pointer increment.
        (pointer_imm,) = _POINTER_ADD_IMM.immediates
        immediate_memory = view_carrier_constraint(
            static_byte_offset_minimum=pointer_imm.signed_min,
            static_byte_offset_maximum=pointer_imm.unsigned_max,
            dynamic=False,
            minimum_alignment=pointer_imm.value_step,
        )
        root = ValueRef.temporary("root")
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=_POINTER_ADD_IMM,
                guards=(Guard.value_type("result", _VIEW),),
                emit=(
                    EmitRegisterCopy(
                        source=ValueRef.source_memory_root(),
                        result=root,
                        result_type=ValueRef.result("result"),
                        source_memory=immediate_memory,
                    ),
                    EmitDescriptorOp(
                        descriptor=_POINTER_ADD_IMM,
                        operands={"ptr": root},
                        results={"ptr_out": ValueRef.result("result")},
                        immediates={"imm": static_displacement(0)},
                        source_memory=immediate_memory,
                        form=DescriptorEmitForm.OP,
                    ),
                ),
            )
        )
        # Arbitrary static displacement through a scalar modifier register.
        static_memory = view_carrier_constraint(
            static_byte_offset_minimum=-(1 << 31),
            static_byte_offset_maximum=(1 << 31) - 1,
            dynamic=False,
        )
        root, offset, modifier = (
            ValueRef.temporary("root"),
            ValueRef.temporary("static_offset"),
            ValueRef.temporary("modifier"),
        )
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=_POINTER_ADD_REG,
                guards=(Guard.value_type("result", _VIEW),),
                emit=(
                    EmitRegisterCopy(
                        source=ValueRef.source_memory_root(),
                        result=root,
                        result_type=ValueRef.result("result"),
                        source_memory=static_memory,
                    ),
                    _const_op(
                        _MOVXM,
                        offset,
                        SourceMemoryProject.static_byte_offset(),
                        source_memory=static_memory,
                    ),
                    EmitDescriptorOp(
                        descriptor=_MOVE_TO_EM,
                        operands={"src": offset},
                        results={"dst": modifier},
                        result_types={"dst": DescriptorResultType()},
                        form=DescriptorEmitForm.OP,
                    ),
                    EmitDescriptorOp(
                        descriptor=_POINTER_ADD_REG,
                        operands={"ptr": root, "mod": modifier},
                        results={"ptr_out": ValueRef.result("result")},
                        source_memory=static_memory,
                        form=DescriptorEmitForm.OP,
                    ),
                ),
            )
        )
        # Dynamic byte offset materialized in scalar registers then moved to
        # the address generator modifier.
        dynamic_memory = view_carrier_constraint(
            static_byte_offset_minimum=-(1 << 31),
            static_byte_offset_maximum=(1 << 31) - 1,
            dynamic=True,
        )
        root, modifier = ValueRef.temporary("root"), ValueRef.temporary("modifier")
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=_POINTER_ADD_REG,
                guards=(Guard.value_type("result", _VIEW),),
                emit=(
                    EmitRegisterCopy(
                        source=ValueRef.source_memory_root(),
                        result=root,
                        result_type=ValueRef.result("result"),
                        source_memory=dynamic_memory,
                    ),
                    EmitDescriptorOp(
                        descriptor=_MOVE_TO_EM,
                        operands={"src": ValueRef.source_memory_byte_offset()},
                        results={"dst": modifier},
                        result_types={"dst": DescriptorResultType()},
                        source_memory=dynamic_memory,
                        source_memory_byte_offset_materializer=_MATERIALIZER,
                        form=DescriptorEmitForm.OP,
                    ),
                    EmitDescriptorOp(
                        descriptor=_POINTER_ADD_REG,
                        operands={"ptr": root, "mod": modifier},
                        results={"ptr_out": ValueRef.result("result")},
                        source_memory=dynamic_memory,
                        form=DescriptorEmitForm.OP,
                    ),
                ),
            )
        )
    return tuple(rules)


def _dynamic_constraint(
    operation: SourceMemoryOperation, element_bytes: int, last_byte_offset: int = 0
) -> SourceMemoryConstraint:
    return SourceMemoryConstraint(
        operation=operation,
        memory_spaces=local_memory_spaces(operation),
        element_byte_count=element_bytes,
        vector_lane_count=1,
        vector_lane_byte_stride=element_bytes,
        static_byte_offset_minimum=-(1 << 30),
        static_byte_offset_maximum=(1 << 30) - last_byte_offset,
        dynamic_term_count=None,
        dynamic_term_count_minimum=1,
        allow_dynamic_stride_values=True,
        reuse_view_base=True,
        byte_offset_bit_count=32,
    )


def _dynamic_address_emits(
    constraint: SourceMemoryConstraint, *, suffix: str = ""
) -> tuple[EmitDescriptorOp, ...]:
    index = ValueRef.temporary(f"address_index{suffix}")
    return (
        EmitDescriptorOp(
            descriptor=_MOVE_TO_INDEX,
            operands={"src": ValueRef.source_memory_byte_offset()},
            results={"dst": index},
            result_types={"dst": DescriptorResultType()},
            source_memory=constraint,
            source_memory_byte_offset_materializer=_MATERIALIZER,
            form=DescriptorEmitForm.OP,
        ),
    ), index


def _scalar_memory_rule(
    operation: SourceMemoryOperation,
    element_bytes: int,
    elements: tuple[str, ...],
    load_imm: str,
    load_idx: str,
    store_imm: str,
    store_idx: str,
) -> tuple[DescriptorRule, ...]:
    source_op = (
        view.view_load if operation is SourceMemoryOperation.LOAD else view.view_store
    )
    is_load = operation is SourceMemoryOperation.LOAD
    value_type = Scalar(elements)
    rules = []
    # Immediate displacement form.
    imm_desc = _d(load_imm if is_load else store_imm)
    memory = indexed_memory(
        operation, imm_desc, element_byte_count=element_bytes, vector_lane_count=1
    )
    value = ValueRef.result("result") if is_load else ValueRef.operand("value")
    rules.append(
        DescriptorRule(
            source_op=source_op,
            descriptor=imm_desc,
            guards=(Guard.value_type("result" if is_load else "value", value_type),),
            emit=(indexed_access(imm_desc, memory, value, static_displacement(0)),),
        )
    )
    # Static displacement outside the immediate through an address index.
    idx_desc = _d(load_idx if is_load else store_idx)
    static_index_memory = replace(
        _dynamic_constraint(operation, element_bytes),
        dynamic_term_count=0,
        dynamic_term_count_minimum=0,
        allow_dynamic_stride_values=False,
        reuse_view_base=False,
    )
    emits, index = _dynamic_address_emits(static_index_memory)
    rules.append(
        DescriptorRule(
            source_op=source_op,
            descriptor=idx_desc,
            guards=(Guard.value_type("result" if is_load else "value", value_type),),
            emit=(
                *emits,
                indexed_access(idx_desc, static_index_memory, value, index),
            ),
        )
    )
    # Dynamic pointer+index form.
    dynamic = _dynamic_constraint(operation, element_bytes)
    emits, index = _dynamic_address_emits(dynamic)
    rules.append(
        DescriptorRule(
            source_op=source_op,
            descriptor=idx_desc,
            guards=(Guard.value_type("result" if is_load else "value", value_type),),
            emit=(
                *emits,
                indexed_access(idx_desc, dynamic, value, index),
            ),
        )
    )
    return tuple(rules)


def _pair_memory_rules() -> tuple[DescriptorRule, ...]:
    """Widens i64/f64 loads and stores into two aligned word transfers."""
    rules = []
    for operation, source_op, elements in (
        (SourceMemoryOperation.LOAD, view.view_load, ("i64", "f64")),
        (SourceMemoryOperation.STORE, view.view_store, ("i64", "f64")),
    ):
        is_load = operation is SourceMemoryOperation.LOAD
        value_type = Scalar(elements)
        load_imm = _d("lda.dms.lda.idx.imm.bank.mldascl.er")
        store_imm = _d("memory.store.i32.imm")
        imm_desc = load_imm if is_load else store_imm
        memory = replace(
            indexed_memory(
                operation,
                imm_desc,
                element_byte_count=4,
                vector_lane_count=1,
                last_byte_offset=4,
            ),
            element_byte_count=8,
            vector_lane_byte_stride=8,
        )
        low = ValueRef.temporary("low")
        high = ValueRef.temporary("high")
        result = ValueRef.result("result")
        value = ValueRef.operand("value")
        parts = (low, high)
        emits = []
        if not is_load:
            emits.extend(
                (
                    EmitRegisterSlice(source=value, result=low, unit_count=1),
                    EmitRegisterSlice(
                        source=value, result=high, unit_offset=1, unit_count=1
                    ),
                )
            )
        else:
            emits = []
        for index, part in enumerate(parts):
            emits.append(
                indexed_access(
                    load_imm if is_load else store_imm,
                    memory,
                    part,
                    static_displacement(index * 4),
                    result_type=DescriptorResultType() if is_load else None,
                )
            )
        if is_load:
            emits.append(EmitRegisterConcat(sources=parts, result=result))
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=imm_desc,
                guards=(
                    Guard.value_type("result" if is_load else "value", value_type),
                ),
                emit=tuple(emits),
            )
        )
        # Dynamic indexed pair.
        dynamic = _dynamic_constraint(operation, 8, last_byte_offset=4)
        index = ValueRef.temporary("address_index")
        index_high = ValueRef.temporary("address_index_high")
        idx_load = _d("lda.dms.lda.idx.bank.mldascl.er")
        idx_store = _d("memory.store.i32.idx")
        idx_desc = idx_load if is_load else idx_store
        emits = [
            EmitDescriptorOp(
                descriptor=_MOVE_TO_INDEX,
                operands={"src": ValueRef.source_memory_byte_offset()},
                results={"dst": index},
                result_types={"dst": DescriptorResultType()},
                source_memory=dynamic,
                source_memory_byte_offset_materializer=_MATERIALIZER,
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                descriptor=_INDEX_ADD_IMM,
                operands={"s0": index},
                results={"dst": index_high},
                result_types={"dst": DescriptorResultType()},
                immediates={"c7s": 4},
                form=DescriptorEmitForm.OP,
            ),
        ]
        if not is_load:
            emits.extend(
                (
                    EmitRegisterSlice(source=value, result=low, unit_count=1),
                    EmitRegisterSlice(
                        source=value, result=high, unit_offset=1, unit_count=1
                    ),
                )
            )
        for part, ptr_index in ((low, index), (high, index_high)):
            emits.append(
                indexed_access(
                    idx_desc,
                    dynamic,
                    part,
                    ptr_index,
                    result_type=DescriptorResultType() if is_load else None,
                )
            )
        if is_load:
            emits.append(EmitRegisterConcat(sources=(low, high), result=result))
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=idx_desc,
                guards=(
                    Guard.value_type("result" if is_load else "value", value_type),
                ),
                emit=tuple(emits),
            )
        )
    return tuple(rules)


def scalar_memory_rules() -> tuple[DescriptorRule, ...]:
    rules = list(_view_carrier_rules())
    rules.extend(
        _scalar_memory_rule(
            SourceMemoryOperation.LOAD,
            1,
            ("i8", "f8E4M3", "f8E5M2"),
            "lda.u8.ag.idx.imm",
            "lda.u8.ag.idx",
            "st.s8.ag.idx.imm",
            "st.s8.ag.idx",
        )
    )
    rules.extend(
        _scalar_memory_rule(
            SourceMemoryOperation.STORE,
            1,
            ("i8", "f8E4M3", "f8E5M2"),
            "lda.u8.ag.idx.imm",
            "lda.u8.ag.idx",
            "st.s8.ag.idx.imm",
            "st.s8.ag.idx",
        )
    )
    rules.extend(
        _scalar_memory_rule(
            SourceMemoryOperation.LOAD,
            2,
            ("i16", "f16", "bf16"),
            "lda.u16.ag.idx.imm",
            "lda.u16.ag.idx",
            "st.s16.ag.idx.imm",
            "st.s16.ag.idx",
        )
    )
    rules.extend(
        _scalar_memory_rule(
            SourceMemoryOperation.STORE,
            2,
            ("i16", "f16", "bf16"),
            "lda.u16.ag.idx.imm",
            "lda.u16.ag.idx",
            "st.s16.ag.idx.imm",
            "st.s16.ag.idx",
        )
    )
    rules.extend(
        _scalar_memory_rule(
            SourceMemoryOperation.LOAD,
            4,
            ("i32", "f32", "index", "offset"),
            "lda.dms.lda.idx.imm.bank.mldascl.er",
            "lda.dms.lda.idx.bank.mldascl.er",
            "memory.store.i32.imm",
            "memory.store.i32.idx",
        )
    )
    rules.extend(
        _scalar_memory_rule(
            SourceMemoryOperation.STORE,
            4,
            ("i32", "f32", "index", "offset"),
            "lda.dms.lda.idx.imm.bank.mldascl.er",
            "lda.dms.lda.idx.bank.mldascl.er",
            "memory.store.i32.imm",
            "memory.store.i32.idx",
        )
    )
    rules.extend(_pair_memory_rules())
    return tuple(rules)
