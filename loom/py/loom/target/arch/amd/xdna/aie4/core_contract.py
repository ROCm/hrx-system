# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 packed matrix source contract and native SRAM transfers."""

from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie4.core_descriptors import AIE4_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    ContractFragment,
    DescriptorEmitForm,
    DescriptorMatrixRule,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    SourceMemoryAddressLayout,
    SourceMemoryConstraint,
    SourceMemoryOperation,
    SourceMemoryProject,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    Vector,
    descriptor_by_key,
)


def _descriptor(name: str):
    return descriptor_by_key(AIE4_CORE_DESCRIPTOR_SET, f"amd.xdna.aie4.core.{name}")


def _panel_load() -> DescriptorRule:
    load = _descriptor("load.x")
    offset = load.immediates[0]
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=load,
        guards=(Guard.value_type("result", Vector("i8", lanes=64)),),
        emit=(
            EmitDescriptorOp(
                descriptor=load,
                operands={"ptr": ValueRef.source_memory_root()},
                results={"dst": ValueRef.result("result")},
                immediates={"imm": SourceMemoryProject.static_byte_offset()},
                source_memory=SourceMemoryConstraint(
                    operation=SourceMemoryOperation.LOAD,
                    memory_spaces=(
                        "unknown",
                        "generic",
                        "private",
                        "workgroup",
                        "constant",
                    ),
                    element_byte_count=1,
                    vector_lane_count=64,
                    vector_lane_byte_stride=1,
                    minimum_alignment=offset.value_step,
                    static_byte_offset_minimum=offset.signed_min,
                    static_byte_offset_maximum=offset.unsigned_max,
                ),
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


def _result_store() -> DescriptorRule:
    # Each instruction reads one half of the same physical DM register.
    # Retain that register through both stores and record both footprints.
    low, high = (_descriptor(f"store.dm.{half}") for half in ("low", "high"))
    offset = low.immediates[0]
    half_bytes = low.effects[0].width_bits // 8
    memory = SourceMemoryConstraint(
        operation=SourceMemoryOperation.STORE,
        address_layout=SourceMemoryAddressLayout.COMPACT_ROW_MAJOR,
        memory_spaces=("unknown", "generic", "private", "workgroup"),
        element_byte_count=4,
        vector_lane_count=1,
        vector_lane_byte_stride=4,
        minimum_alignment=offset.value_step,
        static_byte_offset_minimum=offset.signed_min,
        static_byte_offset_maximum=offset.unsigned_max - half_bytes,
    )
    return DescriptorRule(
        source_op=vector.vector_fragment_store,
        descriptor=low,
        guards=(
            Guard.enum_attr_equals("role", "result"),
            Guard.value_type("value", Vector("i32", lanes=64)),
            Guard.value_type("view", TypePattern.view("i32")),
            Guard.value_i64_range("rows", 8, 8),
            Guard.value_i64_range("columns", 8, 8),
        ),
        emit=tuple(
            EmitDescriptorOp(
                descriptor=store,
                operands={
                    "src": ValueRef.operand("value"),
                    "ptr": ValueRef.source_memory_root(),
                },
                results={},
                immediates={"imm": displacement},
                source_memory=memory,
                form=DescriptorEmitForm.OP,
            )
            for store, displacement in (
                (low, SourceMemoryProject.static_byte_offset()),
                (high, SourceMemoryProject.static_byte_offset_plus(half_bytes)),
            )
        ),
    )


AIE4_CORE_CONTRACT_DIALECT_OPS = {"vector": ALL_VECTOR_OPS}

AIE4_CORE_CONTRACT_FRAGMENT = ContractFragment(
    name="amd.xdna.aie4.core",
    descriptor_set=AIE4_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/amd/xdna/aie4/core_contract.h",
    cases=(
        ValueAliasRule(
            source_op=vector.vector_fragment,
            source=ValueRef.operand("data"),
            result=ValueRef.result("result"),
        ),
        DescriptorMatrixRule(source_op=vector.vector_mma, source="vector_mma"),
        _panel_load(),
        _result_store(),
    ),
)
