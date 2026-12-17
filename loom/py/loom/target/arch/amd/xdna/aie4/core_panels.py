# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Bind SRAM and register-fed panels to the active AIE4 matrix bank."""

from dataclasses import replace

from loom.dialect.encoding import defs as encoding
from loom.dialect.vector import defs as vector
from loom.dsl import EncodingOperandSummaryDef
from loom.target.arch.amd.xdna.aie.arithmetic import constant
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


def _panel_load(descriptor, address_pointer, mode, element, k, payload, element_bytes):
    stage = descriptor("load.za")
    lanes = _PANEL_BYTES // element_bytes
    memory = replace(
        indexed_memory(
            SourceMemoryOperation.LOAD,
            stage,
            element_byte_count=element_bytes,
            vector_lane_count=lanes,
        ),
        static_byte_offset_minimum=-(1 << 31),
        static_byte_offset_maximum=(1 << 31) - _PANEL_BYTES,
        dynamic_term_count=None,
        allow_dynamic_stride_values=True,
        reuse_view_base=True,
        byte_offset_bit_count=AIE4_ADDRESS_INDEX_BITS,
    )
    pointer = ValueRef.temporary("pointer")
    index = ValueRef.temporary("index")
    control = ValueRef.temporary("mode")
    emits = [
        *address_pointer(memory, ValueRef.source_memory_byte_offset(), pointer),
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
    activate = descriptor("activate.zb.i4" if k == 2 * _COLUMN_BYTES else "activate.zb")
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
        guards=access_guards(memory, payload),
        emit=emits,
    )


def panel_rules(descriptor, address_pointer):
    # Four-bit sign planes depend on crIntMMode. Staging BF16 in
    # unsigned byte mode preserves both halves of each coefficient.
    for mode, element, k in (
        (0, "u4", 2 * _COLUMN_BYTES),
        (1, "i4", 2 * _COLUMN_BYTES),
        (2, "u8", _COLUMN_BYTES),
        (3, "i8", _COLUMN_BYTES),
        (2, "bf16", _COLUMN_BYTES // 2),
    ):
        carrier, element_bytes = ("bf16", 2) if element == "bf16" else ("i8", 1)
        payload = Vector(carrier, lanes=_PANEL_BYTES // element_bytes)
        yield _panel_load(
            descriptor, address_pointer, mode, element, k, payload, element_bytes
        )
        # A Low producer can return an already activated bank. Attach
        # its first interpretation without moving it through SRAM. The
        # producer must stage and activate in the mode of this schema.
        yield ValueAliasRule(
            source_op=vector.vector_fragment,
            source=ValueRef.operand("data"),
            result=ValueRef.result("result"),
            guards=(
                Guard.enum_attr_equals("role", "rhs"),
                Guard.value_i64_range("rows", k, k),
                Guard.value_i64_range("columns", _COLUMNS, _COLUMNS),
                Guard.value_type("data", payload),
                Guard.value_storage_operand_schema("result", _schema(element, k)),
                Guard.value_no_storage_schema("data"),
            ),
        )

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
