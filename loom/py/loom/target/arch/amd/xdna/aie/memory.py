# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Local, indexed memory operations shared by the AIE core contracts."""

from loom.target.contracts import (
    ContractEmit,
    DescriptorEmitForm,
    DescriptorResultType,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    ResultTypeBinding,
    SourceMemoryAddressLayout,
    SourceMemoryConstraint,
    SourceMemoryOperation,
    SourceMemoryProject,
    TypePattern,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor

_SOURCE_ROOT = ValueRef.source_memory_root()


def local_memory_spaces(operation: SourceMemoryOperation) -> tuple[str, ...]:
    # The address can come from an argument, an allocation or a call result.
    mutable = ("unknown", "generic", "private", "workgroup")
    return (
        (*mutable, "constant") if operation is SourceMemoryOperation.LOAD else mutable
    )


def access_guards(
    memory: SourceMemoryConstraint,
    value_type: TypePattern,
    *,
    volatile: bool = False,
) -> tuple[Guard, ...]:
    """Matches the transferred value and optionally requires volatile ordering."""
    field = "result" if memory.operation is SourceMemoryOperation.LOAD else "value"
    value = Guard.value_type(field, value_type)
    if volatile:
        return (Guard.instance_flags_has_all("memory_flags", "volatile"), value)
    return (value,)


def matrix_fragment_guards(element: str) -> tuple[Guard, ...]:
    """Requires a whole 8x8 payload without an element conversion."""
    # All four roles use row-major register order for unscaled AIE panels.
    # COMPACT_ROW_MAJOR also checks both physical strides and a single block.
    return (
        Guard.value_type("view", TypePattern.view(element)),
        Guard.value_i64_range("rows", 8, 8),
        Guard.value_i64_range("columns", 8, 8),
    )


def transfer_bytes(descriptor: Descriptor) -> int:
    """Returns the memory footprint even when the register data is wider."""
    return descriptor.effects[0].width_bits // 8


def indexed_memory(
    operation: SourceMemoryOperation,
    descriptor: Descriptor,
    *,
    element_byte_count: int,
    vector_lane_count: int,
    last_byte_offset: int = 0,
    address_layout: SourceMemoryAddressLayout = SourceMemoryAddressLayout.ANY,
) -> SourceMemoryConstraint:
    """Constrains the origin so every part fits its stepped displacement."""
    (immediate,) = descriptor.immediates
    return SourceMemoryConstraint(
        operation=operation,
        address_layout=address_layout,
        memory_spaces=local_memory_spaces(operation),
        element_byte_count=element_byte_count,
        vector_lane_count=vector_lane_count,
        vector_lane_byte_stride=element_byte_count,
        minimum_alignment=immediate.value_step,
        static_byte_offset_minimum=immediate.signed_min,
        static_byte_offset_maximum=immediate.unsigned_max - last_byte_offset,
    )


def static_displacement(byte_offset: int) -> SourceMemoryProject:
    """Includes the logical origin when the base is the original storage."""
    return (
        SourceMemoryProject.static_byte_offset_plus(byte_offset)
        if byte_offset
        else SourceMemoryProject.static_byte_offset()
    )


def static_index(
    descriptor: Descriptor,
    memory: SourceMemoryConstraint,
    byte_offset: int,
    index: ValueRef,
) -> tuple[tuple[EmitDescriptorOp, ...], ValueRef]:
    """Materializes a chunk's displacement in an address index register."""
    move = EmitDescriptorOp(
        descriptor=descriptor,
        results={"dst": index},
        result_types={"dst": DescriptorResultType()},
        immediates={"i": static_displacement(byte_offset)},
        source_memory=memory,
    )
    return (move,), index


def indexed_access(
    descriptor: Descriptor,
    memory: SourceMemoryConstraint,
    value: ValueRef,
    displacement: SourceMemoryProject | int | ValueRef,
    *,
    pointer: ValueRef = _SOURCE_ROOT,
    result_type: ResultTypeBinding | None = None,
) -> EmitDescriptorOp:
    """Binds one native transfer to a relative, rebased or indexed address."""
    is_load = memory.operation is SourceMemoryOperation.LOAD
    field = descriptor.operands[0].field_name
    operands = {} if is_load else {field: value}
    operands["ptr"] = pointer
    if isinstance(displacement, ValueRef):
        operands["dj"] = displacement
        immediates = {}
    else:
        immediates = {"imm": displacement}
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands=operands,
        results={field: value} if is_load else {},
        result_types={field: result_type} if result_type is not None else None,
        immediates=immediates,
        source_memory=memory,
        form=DescriptorEmitForm.OP,
    )


def indexed_transfer(
    descriptor: Descriptor,
    memory: SourceMemoryConstraint,
    part_count: int,
    *,
    rebased_pointer: ValueRef | None = None,
    store_views: tuple[Descriptor, ...] = (),
    modifiers: tuple[tuple[tuple[EmitDescriptorOp, ...], ValueRef], ...] = (),
) -> tuple[ContractEmit, ...]:
    """Transfers one logical value in native register order.

    Parts normally address the source root. A rebased pointer already
    includes the logical origin. A modifier supplies the full displacement
    in a register along with the instructions that produce it. Store
    views select their own part directly from the complete operand.
    """
    load = memory.operation is SourceMemoryOperation.LOAD
    value = ValueRef.result("result") if load else ValueRef.operand("value")
    split = part_count > 1 and not store_views
    parts = (
        tuple(ValueRef.temporary(f"chunk_{i}") for i in range(part_count))
        if split
        else (value,) * part_count
    )
    units = descriptor.operands[0].unit_count
    emits: list[ContractEmit] = []
    for index, part in enumerate(parts):
        if split and not load:
            emits.append(
                EmitRegisterSlice(
                    source=value,
                    result=part,
                    unit_offset=index * units,
                    unit_count=units,
                )
            )
        offset = index * transfer_bytes(descriptor)
        if modifiers:
            address_emits, displacement = modifiers[index]
            emits.extend(address_emits)
        else:
            displacement = offset if rebased_pointer else static_displacement(offset)
        emits.append(
            indexed_access(
                store_views[index] if store_views else descriptor,
                memory,
                part,
                displacement,
                pointer=rebased_pointer or _SOURCE_ROOT,
                result_type=DescriptorResultType() if split and load else None,
            )
        )
    if split and load:
        emits.append(EmitRegisterConcat(sources=parts, result=value))
    return tuple(emits)
