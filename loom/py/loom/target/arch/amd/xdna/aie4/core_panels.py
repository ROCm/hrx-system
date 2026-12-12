# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Transfer prepared integer weight panels directly from SRAM to the matrix unit."""

from dataclasses import replace

from loom.dialect.encoding import defs as encoding
from loom.dialect.vector import defs as vector
from loom.dsl import EncodingOperandSummaryDef
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie.memory import access_guards, indexed_memory
from loom.target.arch.amd.xdna.aie4.core_descriptors import AIE4_ADDRESS_INDEX_BITS
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    SourceMemoryOperation,
    SourceNode,
    ValueAliasRule,
    ValueRef,
    Vector,
)

_COLUMNS = 64
_COLUMN_BYTES = 64
_PANEL_BYTES = _COLUMNS * _COLUMN_BYTES
_PART_BYTES = 128


def _schema(element, k):
    return EncodingOperandSummaryDef(
        element_format=encoding.enum_fact(encoding.NumericFormat, element),
        payload_packing=encoding.enum_fact(encoding.PayloadPacking, "target_fragment"),
        payload_register_count=_PANEL_BYTES // 4,
        payload_element_count=k * _COLUMNS,
    )


def _panel_load(descriptor, arithmetic, mode, element, k):
    stage = descriptor("load.za")
    memory = replace(
        indexed_memory(
            SourceMemoryOperation.LOAD,
            stage,
            element_byte_count=1,
            vector_lane_count=_PANEL_BYTES,
        ),
        static_byte_offset_minimum=-(1 << 31),
        static_byte_offset_maximum=(1 << 31) - _PANEL_BYTES,
        dynamic_term_count=None,
        allow_dynamic_stride_values=True,
        reuse_view_base=True,
        byte_offset_bit_count=AIE4_ADDRESS_INDEX_BITS,
    )
    root = ValueRef.temporary("root")
    pointer = ValueRef.temporary("pointer")
    index = ValueRef.temporary("index")
    control = ValueRef.temporary("mode")
    emits = [
        replace(
            register_op(descriptor("mov.r.p"), root, ValueRef.source_memory_root()),
            source_memory=memory,
        ),
        replace(
            register_op(
                descriptor("add.p"), pointer, root, ValueRef.source_memory_byte_offset()
            ),
            source_memory=memory,
            source_memory_byte_offset_materializer=arithmetic,
        ),
        constant(descriptor("mov.i"), index, 0),
        constant(descriptor("mov.intmode"), control, mode),
    ]
    # Each load increments both the SRAM pointer and the staging index.
    # Their def-use chains order the partial writes up to activation.
    for part in range(_PANEL_BYTES // _PART_BYTES):
        updated = {
            field: ValueRef.temporary(f"{field}_{part}")
            for field in ("dst_out", "ptr_out", "za")
        }
        emits.append(
            EmitDescriptorOp(
                descriptor=stage,
                operands={"dst": index, "ptr": pointer, "crIntMMode": control},
                results=updated,
                result_types={field: DescriptorResultType() for field in updated},
                immediates={"imm": _PART_BYTES},
                source_memory=memory,
                form=DescriptorEmitForm.OP,
            )
        )
        pointer, index = updated["ptr_out"], updated["dst_out"]
    activate = descriptor("activate.zb" if k == _COLUMN_BYTES else "activate.zb.i4")
    emits.append(
        EmitDescriptorOp(
            descriptor=activate,
            results={"zb": ValueRef.result("result", source_node="fragment")},
            operands={"za": updated["za"]},
            result_types={"zb": DescriptorResultType()},
            form=DescriptorEmitForm.OP,
        )
    )
    # Consume the interpretation at the read, even when a later store
    # overwrites the SRAM payload before the first use of the fragment.
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=stage,
        source_nodes=(
            SourceNode.exclusive_user(
                "fragment",
                source_op=vector.vector_fragment,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("data"),
                guards=(
                    Guard.enum_attr_equals("role", "rhs"),
                    Guard.value_i64_range("rows", k, k),
                    Guard.value_i64_range("columns", _COLUMNS, _COLUMNS),
                    Guard.value_storage_operand_schema("result", _schema(element, k)),
                ),
            ),
        ),
        guards=access_guards(memory, Vector("i8", lanes=_PANEL_BYTES)),
        emit=emits,
    )


def panel_rules(descriptor, arithmetic):
    # crIntMMode controls the sign extension stored in the four-bit planes.
    for mode, element in enumerate(("u4", "i4", "u8", "i8")):
        k = 2 * _COLUMN_BYTES if mode < 2 else _COLUMN_BYTES
        yield _panel_load(descriptor, arithmetic, mode, element, k)

    # Byte signedness changes only the multiply control. Four-bit sign
    # planes belong to the loaded state, so changing them requires a new load.
    for source, result in (("u8", "i8"), ("i8", "u8")):
        yield ValueAliasRule(
            source_op=vector.vector_fragment,
            source=ValueRef.operand("data"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_storage_operand_schema(
                    "data", _schema(source, _COLUMN_BYTES)
                ),
                Guard.value_storage_operand_schema(
                    "result", _schema(result, _COLUMN_BYTES)
                ),
            ),
        )
