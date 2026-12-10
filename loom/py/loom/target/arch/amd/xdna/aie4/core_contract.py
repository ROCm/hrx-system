# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 packed matrix source contract and native SRAM transfers."""

from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.memory import (
    access_guards,
    indexed_access,
    indexed_memory,
    static_displacement,
    transfer_bytes,
)
from loom.target.arch.amd.xdna.aie4.core_descriptors import AIE4_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    ContractFragment,
    DescriptorMatrixRule,
    DescriptorRule,
    Guard,
    SourceMemoryAddressLayout,
    SourceMemoryOperation,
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
    memory = indexed_memory(
        SourceMemoryOperation.LOAD, load, element_byte_count=1, vector_lane_count=64
    )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=load,
        guards=access_guards(memory, Vector("i8", lanes=64)),
        emit=(
            indexed_access(
                load, memory, ValueRef.result("result"), static_displacement(0)
            ),
        ),
    )


def _result_store() -> DescriptorRule:
    # Each instruction reads one half of the same physical DM register.
    # Retain that register through both stores and record both footprints.
    low, high = (_descriptor(f"store.dm.{half}") for half in ("low", "high"))
    half_bytes = transfer_bytes(low)
    memory = indexed_memory(
        SourceMemoryOperation.STORE,
        low,
        address_layout=SourceMemoryAddressLayout.COMPACT_ROW_MAJOR,
        element_byte_count=4,
        vector_lane_count=1,
        last_byte_offset=half_bytes,
    )
    return DescriptorRule(
        source_op=vector.vector_fragment_store,
        descriptor=low,
        guards=(
            Guard.enum_attr_equals("role", "result"),
            *access_guards(memory, Vector("i32", lanes=64)),
            Guard.value_type("view", TypePattern.view("i32")),
            Guard.value_i64_range("rows", 8, 8),
            Guard.value_i64_range("columns", 8, 8),
        ),
        emit=tuple(
            indexed_access(
                store,
                memory,
                ValueRef.operand("value"),
                static_displacement(displacement),
            )
            for store, displacement in ((low, 0), (high, half_bytes))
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
