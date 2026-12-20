# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.target.arch.spirv.contracts.cooperative_matrix import (
    COOPERATIVE_MATRIX_MEMORY_RULES,
)
from loom.target.arch.spirv.contracts.logical_core import (
    SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT,
)
from loom.target.contracts import (
    DescriptorRule,
    GuardKind,
    SourceMemoryAddressBase,
    SourceMemoryAddressCoordinateType,
    SourceMemoryOperation,
    Vector,
)


def test_every_direct_transfer_has_bounded_and_wide_addressing() -> None:
    seen = {}
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule) or len(rule.emit) != 1:
            continue
        step = rule.emit[0]
        memory = step.source_memory
        if (
            memory is None
            or "global" not in memory.memory_spaces
            or rule.source_op.name
            not in ("view.load", "view.store", "vector.load", "vector.store")
        ):
            continue
        address = step.source_memory_address_materializer
        assert address is not None
        packet = step.descriptor.key.rsplit(".", 1)[1]
        key = (memory.operation.value, packet)
        seen.setdefault(key, []).append(
            (address.coordinate_type, memory.dynamic_term_count_minimum)
        )
        width = memory.element_byte_count * memory.vector_lane_count
        if (
            width > 1
            and address.coordinate_type is SourceMemoryAddressCoordinateType.INDEX
        ):
            assert address.advance_address is not None
            assert address.advance_address.key == (
                f"spirv.op_ptr_access_chain.storage_buffer.{packet}.element_index"
            )
            assert (
                address.address_to_base.key
                == f"spirv.op_bitcast.storage_buffer.{packet}.address"
            )
        else:
            assert address.advance_address is None
            assert address.address_to_base is None
        assert (address.add_coordinate_nuw is not None) == (
            address.base is SourceMemoryAddressBase.BUFFER
        )
        if address.base is SourceMemoryAddressBase.BUFFER:
            assert width == address.coordinate_unit_byte_count == 1
            assert address.coordinate_minimum == 0
            assert address.coordinate_maximum == 2**31 - 1
            assert address.address.key == (
                "spirv.op_in_bounds_access_chain.storage_buffer.i8.address_index"
            )
        elif address.coordinate_type is SourceMemoryAddressCoordinateType.INDEX:
            assert address.coordinate_unit_byte_count == width
            assert -(2**31) <= width * address.coordinate_minimum < -(2**31) + width
            assert 2**31 - width <= width * address.coordinate_maximum < 2**31
        else:
            assert address.coordinate_unit_byte_count == 1
            assert address.coordinate_minimum == -(2**63)
            assert address.coordinate_maximum == 2**63 - 1
    index = SourceMemoryAddressCoordinateType.INDEX
    offset = SourceMemoryAddressCoordinateType.OFFSET
    assert seen == {
        (op, shape + component): ([(index, 1)] if shape + component == "i8" else [])
        + [(index, 0), (offset, 0)]
        for op in ("load", "store")
        for shape in ("", "v2", "v3", "v4")
        for component in ("i8", "i16", "i32", "i64", "f16", "bf16", "f32", "f64")
        + (("u8", "u16") if shape else ())
    }


def test_constant_storage_is_readable_across_storage_memory_contracts() -> None:
    operations = set()
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule):
            continue
        for step in rule.emit:
            memory = step.source_memory
            if memory is None or "global" not in memory.memory_spaces:
                continue
            operations.add(memory.operation)
            assert ("constant" in memory.memory_spaces) == (
                memory.operation
                in (
                    SourceMemoryOperation.LOAD,
                    SourceMemoryOperation.VIEW_CARRIER,
                )
            ), (rule.source_op.name, step.descriptor.key)
    assert operations == {
        SourceMemoryOperation.LOAD,
        SourceMemoryOperation.STORE,
        SourceMemoryOperation.ATOMIC_REDUCE,
        SourceMemoryOperation.ATOMIC_RMW,
        SourceMemoryOperation.ATOMIC_CMPXCHG,
        SourceMemoryOperation.VIEW_CARRIER,
    }


def _memory_roles(rule: DescriptorRule) -> tuple[str, ...]:
    guard = next(guard for guard in rule.guards if guard.field == "role")
    if guard.kind == GuardKind.ENUM_ATTR_EQUALS:
        return (guard.enum_keyword,)
    assert guard.kind == GuardKind.ENUM_ATTR_IN
    return guard.enum_keywords


def test_cooperative_memory_uses_logical_shapes_without_carrier_widths() -> None:
    signatures = set()
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule) or rule.source_op.name not in (
            "vector.fragment.load",
            "vector.fragment.store",
        ):
            continue
        operation = rule.source_op.name.removeprefix("vector.fragment.")
        payload = "result" if operation == "load" else "value"
        payload_type = next(
            guard.type_pattern
            for guard in rule.guards
            if guard.kind == GuardKind.VALUE_TYPE and guard.field == payload
        )
        assert payload_type is not None
        assert payload_type == Vector(
            payload_type.elements,
            minimum_lanes=1,
            maximum_lanes="LOOM_DIM_MAX_STATIC_SIZE",
        )
        rows, columns = (
            next(
                guard.minimum
                for guard in rule.guards
                if guard.kind == GuardKind.VALUE_I64_RANGE
                and guard.field == dimension
                and guard.minimum == guard.maximum
            )
            for dimension in ("rows", "columns")
        )
        memory = rule.emit[-1].source_memory
        assert memory is not None
        assert memory.operation.value == operation
        signatures.update(
            (
                rule.descriptor.key.split(".")[3],
                operation,
                role,
                payload_type.element,
                rows,
                columns,
                "workgroup" in memory.memory_spaces,
                rule.emit[-1].immediates["memory_layout"],
            )
            for role in _memory_roles(rule)
        )
    expected = {
        (scalar, operation, role, element, rows, columns, workgroup, layout)
        for scalar, element, rows, columns, roles in (
            ("f16", "f16", 16, 16, ("lhs", "rhs", "init", "result")),
            ("bf16", "bf16", 16, 16, ("lhs", "rhs")),
            ("i8", "i8", 16, 16, ("lhs", "rhs")),
            ("u8", "i8", 16, 16, ("lhs", "rhs")),
            ("i8", "i8", 16, 32, ("lhs",)),
            ("i8", "i8", 32, 16, ("rhs",)),
            ("u8", "i8", 16, 32, ("lhs",)),
            ("u8", "i8", 32, 16, ("rhs",)),
            ("f32", "f32", 16, 16, ("init", "result")),
            ("i32", "i32", 16, 16, ("init", "result")),
            ("u32", "i32", 16, 16, ("init", "result")),
        )
        for operation in ("load", "store")
        for role in roles
        for workgroup in (False, True)
        for layout in (0, 1)
    }
    assert signatures == expected


def test_cooperative_memory_uses_the_retained_allocation_carrier() -> None:
    signatures = set()
    for rule in COOPERATIVE_MATRIX_MEMORY_RULES:
        memory = rule.emit[-1].source_memory
        if "workgroup" not in memory.memory_spaces:
            continue
        roles = _memory_roles(rule)
        carrier_guard = next(
            guard
            for guard in rule.guards
            if guard.kind == GuardKind.LOW_VALUE_REGISTER_CLASS
        )
        carrier = carrier_guard.register_class.removeprefix(
            "spirv.ptr.workgroup.array."
        )
        layout = rule.emit[-1].immediates["memory_layout"]
        signature = (
            rule.descriptor.key.split(".")[3],
            rule.descriptor.key.split(".")[4],
            memory.operation.value,
            roles,
            carrier,
            layout,
        )
        assert signature not in signatures
        signatures.add(signature)
        for step in rule.emit:
            assert step.source_memory is memory
            assert step.source_memory_address_materializer.address.key == (
                f"spirv.op_access_chain.workgroup.{carrier}.byte_offset"
            )
        assert (
            memory.element_byte_count
            == {
                "f16": 2,
                "bf16": 2,
                "i16": 2,
                "f32": 4,
                "i8": 1,
                "u8": 1,
                "i32": 4,
                "u32": 4,
            }[carrier]
        )
    expected = {
        (scalar, shape, operation, roles, carrier, layout)
        for scalar, role_groups, carriers in (
            ("f16", (("lhs",), ("rhs",), ("init", "result")), ("f16", "i16")),
            ("bf16", (("lhs",), ("rhs",)), ("bf16", "i16")),
            ("i8", (("lhs",), ("rhs",)), ("i8",)),
            ("u8", (("lhs",), ("rhs",)), ("u8", "i8")),
            ("f32", (("init", "result"),), ("f32", "i32")),
            ("i32", (("init", "result"),), ("i32",)),
            ("u32", (("init", "result"),), ("u32", "i32")),
        )
        for roles in role_groups
        for operation in ("load", "store")
        for shape in (
            ("16x16", "16x32" if roles == ("lhs",) else "32x16")
            if scalar in ("i8", "u8")
            else ("16x16",)
        )
        for carrier in carriers
        for layout in (0, 1)
    }
    assert signatures == expected
