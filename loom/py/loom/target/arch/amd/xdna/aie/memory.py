# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Local, indexed memory operations shared by the AIE core contracts."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from loom.dsl import Op
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    ContractEmit,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterSlice,
    Guard,
    ResultTypeBinding,
    SourceMemoryAddressLayout,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryConstraint,
    SourceMemoryOperation,
    SourceMemoryProject,
    SourceMemoryProjectKind,
    SourceMemoryRootKind,
    TypePattern,
    ValueRef,
)
from loom.target.contracts.memory_spaces import MEMORY_SPACE_NAMES
from loom.target.low_descriptors import Descriptor

_SOURCE_ROOT = ValueRef.source_memory_root()

# AIE scalar transfers preserve payload bits, including the 32-bit coordinates.
SCALAR_PAYLOADS = {
    1: ("i8", "f8E4M3", "f8E5M2"),
    2: ("i16", "f16", "bf16"),
    4: ("i32", "f32", "index", "offset"),
    8: ("i64", "f64"),
}


def view_carrier_constraint(
    *,
    static_byte_offset_minimum: int,
    static_byte_offset_maximum: int,
    dynamic: bool,
    minimum_alignment: int = 0,
) -> SourceMemoryConstraint:
    return SourceMemoryConstraint(
        operation=SourceMemoryOperation.VIEW_CARRIER,
        root_kind=SourceMemoryRootKind.ANY,
        memory_spaces=tuple(sorted(MEMORY_SPACE_NAMES)),
        element_byte_count=1,
        vector_lane_count=1,
        vector_lane_byte_stride=1,
        static_byte_offset_minimum=static_byte_offset_minimum,
        static_byte_offset_maximum=static_byte_offset_maximum,
        minimum_alignment=minimum_alignment,
        dynamic_term_count=None if dynamic else 0,
        dynamic_term_count_minimum=1 if dynamic else 0,
        allow_dynamic_stride_values=dynamic,
        reuse_view_base=dynamic,
        byte_offset_bit_count=32,
    )


def view_carrier_zero_rule(
    source_op: Op, guards: tuple[Guard, ...] = ()
) -> DescriptorRule:
    source_memory = view_carrier_constraint(
        static_byte_offset_minimum=0,
        static_byte_offset_maximum=0,
        dynamic=False,
    )
    return DescriptorRule(
        source_op=source_op,
        descriptor=None,
        guards=guards,
        emit=(
            EmitRegisterCopy(
                source=ValueRef.source_memory_root(),
                result=ValueRef.result("result"),
                source_memory=source_memory,
            ),
        ),
    )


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


@dataclass(frozen=True, slots=True)
class PointerArithmetic:
    """Builds an independent local pointer in the scalar ALU."""

    # Width admitted by the target's indexed address recipes.
    address_bits: int
    # Transfer of a local pointer into a scalar register.
    move: Descriptor
    # Sum of two scalar registers written directly to a pointer.
    add: Descriptor
    # Arithmetic for the source access's projected byte offset.
    offset: SourceMemoryByteOffsetMaterializer

    def emit(
        self, memory: SourceMemoryConstraint, displacement: ValueRef, pointer: ValueRef
    ) -> tuple[EmitDescriptorOp, ...]:
        root = ValueRef.temporary("root")
        return (
            replace(register_op(self.move, root, _SOURCE_ROOT), source_memory=memory),
            replace(
                register_op(self.add, pointer, root, displacement),
                source_memory=memory,
                source_memory_byte_offset_materializer=self.offset,
            ),
        )

    def part_addresses(self, direct: SourceMemoryConstraint):
        """Use immediates for every part or rebase once at the field origin."""
        yield direct, (), None
        width = direct.element_byte_count * direct.vector_lane_count
        rebased = replace(
            direct,
            static_byte_offset_minimum=-(1 << 31),
            static_byte_offset_maximum=(1 << 31) - width,
            dynamic_term_count=None,
            allow_dynamic_stride_values=True,
            reuse_view_base=True,
            byte_offset_bit_count=self.address_bits,
        )
        pointer = ValueRef.temporary("pointer")
        setup = self.emit(rebased, ValueRef.source_memory_byte_offset(), pointer)
        yield rebased, setup, pointer

    def indexed_rules(
        self, rules: Iterable[DescriptorRule]
    ) -> Iterator[DescriptorRule]:
        """Pair each direct transfer with a shared dynamic address recipe.

        All parts must use the same origin and project a static displacement.
        This preserves the transfer's layout, conversions, ordering, and the
        tighter displacement bound of its last part. A mixed record with an
        indexed scalar trailer or a post-increment cursor has no such form.
        """
        for rule in rules:
            yield rule
            accesses = [
                emit
                for emit in rule.emit
                if isinstance(emit, (EmitDescriptorOp, EmitRegisterCopy))
                and emit.source_memory is not None
            ]
            if not accesses:
                continue
            direct = accesses[0].source_memory
            if direct.dynamic_term_count != 0 or not all(
                isinstance(emit, EmitDescriptorOp)
                and emit.source_memory == direct
                and emit.operands.get("ptr") == _SOURCE_ROOT
                and isinstance(emit.immediates, Mapping)
                and isinstance(
                    displacement := emit.immediates.get("imm"), SourceMemoryProject
                )
                and displacement.kind
                in (
                    SourceMemoryProjectKind.STATIC_BYTE_OFFSET,
                    SourceMemoryProjectKind.STATIC_BYTE_OFFSET_PLUS_LITERAL,
                )
                for emit in accesses
            ):
                continue
            memory = replace(
                direct,
                dynamic_term_count=None,
                dynamic_term_count_minimum=1,
                allow_dynamic_stride_values=True,
                reuse_view_base=True,
                shared_displacement_bit_count=(
                    -direct.static_byte_offset_minimum
                ).bit_length(),
                byte_offset_bit_count=self.address_bits,
            )
            pointer = ValueRef.temporary("pointer")
            yield replace(
                rule,
                emit=(
                    *self.emit(
                        memory, ValueRef.source_memory_dynamic_byte_offset(), pointer
                    ),
                    *(
                        replace(
                            emit,
                            source_memory=memory,
                            operands={**emit.operands, "ptr": pointer},
                        )
                        if isinstance(emit, EmitDescriptorOp)
                        and emit.source_memory is not None
                        else emit
                        for emit in rule.emit
                    ),
                ),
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


@dataclass(frozen=True, slots=True)
class SubwordTransfer:
    """Assembles little-endian scalar fields in one or two 32-bit registers."""

    # Materializes a signed shift distance.
    move: Descriptor
    # Positive distances shift left and negative distances shift right.
    shift: Descriptor
    # Merges disjoint bits of zero-extended loads.
    bit_or: Descriptor

    def emit(
        self,
        descriptor: Descriptor,
        memory: SourceMemoryConstraint,
        pointer: ValueRef | None,
        modifiers: tuple[tuple[tuple[EmitDescriptorOp, ...], ValueRef], ...] = (),
    ) -> Iterator[ContractEmit]:
        load = memory.operation is SourceMemoryOperation.LOAD
        value = ValueRef.result("result") if load else ValueRef.operand("value")
        part_bytes = transfer_bytes(descriptor)
        width = memory.element_byte_count
        words = (
            (value,)
            if width <= 4
            else (ValueRef.temporary("low"), ValueRef.temporary("high"))
        )
        count = min(width, 4) // part_bytes

        def access(index: int, piece: ValueRef) -> Iterator[EmitDescriptorOp]:
            if modifiers:
                setup, displacement = modifiers[index]
                yield from setup
            else:
                offset = index * part_bytes
                displacement = offset if pointer else static_displacement(offset)
            yield indexed_access(
                descriptor,
                memory,
                piece,
                displacement,
                pointer=pointer or _SOURCE_ROOT,
                result_type=DescriptorResultType() if load else None,
            )

        if not load:
            distance = ValueRef.temporary("right")
            yield constant(self.move, distance, -8 * part_bytes)
            for w, word in enumerate(words):
                if len(words) > 1:
                    yield EmitRegisterSlice(value, word, unit_offset=w, unit_count=1)
                piece = word
                yield from access(w * count, piece)
                for i in range(1, count):
                    shifted = ValueRef.temporary(f"part_{w}_{i}")
                    yield register_op(self.shift, shifted, piece, distance)
                    yield from access(w * count + i, shifted)
                    piece = shifted
            return

        for w, word in enumerate(words):
            pieces = [ValueRef.temporary(f"part_{w}_{i}") for i in range(count)]
            for i, piece in enumerate(pieces):
                yield from access(w * count + i, piece)
            for i in range(1, count):
                distance = ValueRef.temporary(f"left_{i}")
                if not w:
                    yield constant(self.move, distance, 8 * i * part_bytes)
                shifted = ValueRef.temporary(f"shifted_{w}_{i}")
                yield register_op(self.shift, shifted, pieces[i], distance)
                pieces[i] = shifted
            if count == 4:
                # The two halves of a word can merge independently.
                halves = [ValueRef.temporary(f"half_{w}_{i}") for i in (0, 1)]
                yield register_op(self.bit_or, halves[0], *pieces[:2])
                yield register_op(self.bit_or, halves[1], *pieces[2:])
                pieces = halves
            yield register_op(self.bit_or, word, *pieces)
        if len(words) > 1:
            yield EmitRegisterConcat(sources=words, result=value)
