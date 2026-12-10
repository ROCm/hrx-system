# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 packed matrix source contract and native SRAM transfers."""

from dataclasses import replace

from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.memory import (
    access_guards,
    indexed_memory,
    indexed_transfer,
    matrix_fragment_guards,
    static_index,
    transfer_bytes,
)
from loom.target.arch.amd.xdna.aie4.core_descriptors import (
    AIE4_ADDRESS_INDEX_BITS,
    AIE4_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    ContractFragment,
    DescriptorMatrixRule,
    DescriptorRule,
    SourceMemoryAddressLayout,
    SourceMemoryOperation,
    ValueAliasRule,
    ValueRef,
    Vector,
    descriptor_by_key,
)


def _descriptor(name: str):
    return descriptor_by_key(AIE4_CORE_DESCRIPTOR_SET, f"amd.xdna.aie4.core.{name}")


def _transfer(
    operation: SourceMemoryOperation,
    element: str,
    *,
    fragment: bool,
    register_offset: bool,
) -> DescriptorRule:
    load = operation is SourceMemoryOperation.LOAD
    bank, element_bytes = ("x", 1) if element == "i8" else ("cm", 4)
    split_store = not load and bank == "cm"
    name = "store.dm.low" if split_store else f"{operation.name.lower()}.{bank}"
    immediate = _descriptor(name)
    part_bytes = transfer_bytes(immediate)
    parts = 64 * element_bytes // part_bytes
    last_offset = (parts - 1) * part_bytes
    memory = indexed_memory(
        operation,
        immediate,
        address_layout=SourceMemoryAddressLayout.COMPACT_ROW_MAJOR
        if fragment
        else SourceMemoryAddressLayout.ANY,
        element_byte_count=element_bytes,
        vector_lane_count=1 if fragment else 64,
        last_byte_offset=last_offset,
    )
    suffix = ".dj" if register_offset else ""
    descriptor = _descriptor(name + suffix) if register_offset else immediate
    modifiers = ()
    if register_offset:
        # Each part needs an exact signed displacement from the same root.
        limit = 1 << (AIE4_ADDRESS_INDEX_BITS - 1)
        memory = replace(
            memory,
            static_byte_offset_minimum=-limit,
            static_byte_offset_maximum=limit - 1 - last_offset,
        )
        move = _descriptor("mov.dj")
        modifiers = tuple(
            static_index(move, memory, i * part_bytes, ValueRef.temporary(f"index_{i}"))
            for i in range(parts)
        )
    guards = access_guards(memory, Vector(element, lanes=64))
    source_op = vector.vector_load if load else vector.vector_store
    if fragment:
        source_op = (
            vector.vector_fragment_load if load else vector.vector_fragment_store
        )
        guards += matrix_fragment_guards(element)
    store_views = (
        (descriptor, _descriptor("store.dm.high" + suffix)) if split_store else ()
    )
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=guards,
        emit=indexed_transfer(
            descriptor, memory, parts, store_views=store_views, modifiers=modifiers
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
        *(
            _transfer(
                operation, element, fragment=fragment, register_offset=register_offset
            )
            # Prefer immediates whenever all parts of a transfer fit.
            for register_offset in (False, True)
            for operation in (SourceMemoryOperation.LOAD, SourceMemoryOperation.STORE)
            for element in ("i8", "i32")
            for fragment in (False, True)
        ),
    ),
)
