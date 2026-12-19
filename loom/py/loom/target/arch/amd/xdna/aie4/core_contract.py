# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 core operations and exact-width indexed SRAM transfers."""

from collections.abc import Iterator
from dataclasses import replace
from enum import Enum, auto

from loom.dialect.buffer import ALL_BUFFER_OPS
from loom.dialect.buffer import defs as buffer
from loom.dialect.globals import ALL_GLOBAL_OPS
from loom.dialect.globals.defs import global_load
from loom.dialect.index import ALL_INDEX_OPS
from loom.dialect.index import defs as index
from loom.dialect.scalar import ALL_SCALAR_OPS, bitwise, comparison
from loom.dialect.scalar import arithmetic as scalar
from loom.dialect.scalar import math as scalar_math
from loom.dialect.scf import ALL_SCF_OPS
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.dialect.view import ALL_VIEW_OPS
from loom.dialect.view import defs as view
from loom.target.arch.amd.xdna.aie import arithmetic, word_pairs
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie.floating_dot import dot_terms
from loom.target.arch.amd.xdna.aie.memory import (
    SCALAR_PAYLOADS,
    PointerArithmetic,
    SubwordTransfer,
    access_guards,
    indexed_access,
    indexed_memory,
    indexed_transfer,
    matrix_fragment_guards,
    static_displacement,
    static_index,
    transfer_bytes,
    view_carrier_constraint,
    view_carrier_zero_rule,
)
from loom.target.arch.amd.xdna.aie.vector_views import (
    address_word_aliases,
    static_slice_guards,
)
from loom.target.arch.amd.xdna.aie.word_casts import WordCasts, WordToFloat
from loom.target.arch.amd.xdna.aie.word_division import WordDivider, WordPairDivider
from loom.target.arch.amd.xdna.aie4.core_descriptors import (
    AIE4_ADDRESS_INDEX_BITS,
    AIE4_CORE_DESCRIPTOR_SET,
    AIE4_UNPACK_PORTS,
    AIE4_VECTOR_TRANSFER_BYTES,
    AIE4_X_BYTES,
    vector_transfer_view,
)
from loom.target.arch.amd.xdna.aie4.core_lanes import (
    HALFWORD_UNZIP,
    LaneProgram,
    integer_product_input,
    lane_rules,
    packed_halves,
    unpack_destination,
)
from loom.target.arch.amd.xdna.aie4.core_logic import logic_rules
from loom.target.arch.amd.xdna.aie4.core_panels import panel_rules
from loom.target.arch.amd.xdna.aie4.core_shifts import shift_rules
from loom.target.contracts import (
    ContractFragment,
    DescriptorEmitForm,
    DescriptorMatrixRule,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterSlice,
    Guard,
    RecipeRule,
    Scalar,
    SourceMemoryAddressLayout,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryDynamicIndexSource,
    SourceMemoryOperation,
    SourceNode,
    UnsupportedRule,
    ValueAliasRule,
    ValueRef,
    Vector,
    descriptor_by_key,
)


def _descriptor(name: str):
    return descriptor_by_key(AIE4_CORE_DESCRIPTOR_SET, f"amd.xdna.aie4.core.{name}")


_INDEX, _OFFSET = Scalar("index"), Scalar("offset")


def _word_rules():
    yield from arithmetic.address_constants(
        _descriptor("mov.r"), _descriptor("mov.r.long")
    )
    yield from arithmetic.word_arithmetic(
        move=_descriptor("mov.r"),
        add=_descriptor("add.r"),
        subtract=_descriptor("sub.r"),
        multiply=_descriptor("mul.r"),
        accumulate=_descriptor("mac.r"),
        bit_and=_descriptor("and.r"),
        bit_or=_descriptor("or.r"),
        bit_xor=_descriptor("xor.r"),
    )
    yield from arithmetic.word_comparisons(
        index.index_cmp, (_INDEX, _OFFSET), lambda mode: _descriptor(f"cmp.{mode}")
    )
    divider = WordDivider(
        arithmetic_shift=_descriptor("ashl.r"),
        bit_xor=_descriptor("xor.r"),
        subtract=_descriptor("sub.r"),
        initialize=_descriptor("mov.dividend"),
        step=_descriptor("divs"),
        quotient=_descriptor("mov.quotient"),
        constant=_descriptor("mov.r"),
    )
    yield divider.rule(index.index_div, _INDEX, quotient="result")
    yield divider.rule(index.index_rem, _INDEX, remainder="result")
    yield from divider.scalar_rules()
    yield from WordPairDivider(
        word=divider,
        shift=_descriptor("lshl.r"),
        add=_descriptor("add.r"),
        bit_and=_descriptor("and.r"),
        bit_or=_descriptor("or.r"),
        less_than=_descriptor("cmp.ult"),
        at_least=_descriptor("cmp.uge"),
        select=_descriptor("sel.nez"),
    ).rules()
    for element, left, signed_right, unsigned_right, clz, ctz, popcount in (
        (
            _INDEX,
            index.index_shli,
            index.index_shrsi,
            index.index_shrui,
            index.index_ctlzi,
            index.index_cttzi,
            index.index_ctpopi,
        ),
        (
            Scalar("i32"),
            bitwise.scalar_shli,
            bitwise.scalar_shrsi,
            bitwise.scalar_shrui,
            bitwise.scalar_ctlzi,
            bitwise.scalar_cttzi,
            bitwise.scalar_ctpopi,
        ),
    ):
        yield arithmetic.binary(left, element, _descriptor("lshl.r"))
        for op, form in ((signed_right, "ashl.r"), (unsigned_right, "lshl.r")):
            yield from arithmetic.right_shift_rules(
                op,
                element,
                _descriptor(form),
                move=_descriptor("mov.r"),
                subtract=_descriptor("sub.r"),
            )
        yield arithmetic.trailing_zeros(
            ctz,
            element,
            _descriptor("mov.r"),
            _descriptor("add.r.imm"),
            _descriptor("xor.r"),
            _descriptor("and.r"),
            _descriptor("popcount.r"),
        )
        for op, form in ((clz, "clz.r"), (popcount, "popcount.r")):
            descriptor = _descriptor(form)
            yield DescriptorRule(
                source_op=op,
                descriptor=descriptor,
                guards=(
                    Guard.value_type("input", element),
                    Guard.value_type("result", element),
                ),
                emit=(
                    register_op(
                        descriptor, ValueRef.result("result"), ValueRef.operand("input")
                    ),
                ),
            )
    for op, element, form in (
        (index.index_min, _INDEX, "min.r"),
        (index.index_max, _INDEX, "max.r"),
        (scalar.scalar_minsi, Scalar("i32"), "min.r"),
        (scalar.scalar_maxsi, Scalar("i32"), "max.r"),
        (scalar.scalar_minui, Scalar("i32"), "minu.r"),
        (scalar.scalar_maxui, Scalar("i32"), "maxu.r"),
    ):
        yield arithmetic.binary(op, element, _descriptor(form))
    yield from _WORD_CASTS.address_rules()
    yield from _WORD_CASTS.narrow_shifts(
        logical=_descriptor("lshl.r"), subtract=_descriptor("sub.r")
    )


_WORD_CASTS = WordCasts(
    move=_descriptor("mov.r"),
    bit_and=_descriptor("and.r"),
    signed_byte=_descriptor("extend.s8"),
    signed_halfword=_descriptor("extend.s16"),
    unsigned_byte=_descriptor("extend.u8"),
    unsigned_halfword=_descriptor("extend.u16"),
    arithmetic_shift=_descriptor("ashl.r"),
)

# Low retains the affine byte offset and carries constant increments
# around loops. Only its final projection needs an address register.
_OFFSET_ARITHMETIC = SourceMemoryByteOffsetMaterializer(
    constant=_descriptor("mov.r.long"),
    add=_descriptor("add.r"),
    multiply=_descriptor("mul.r"),
    shift_left=_descriptor("lshl.r"),
    increment=_descriptor("add.r.imm"),
    multiply_add=_descriptor("mac.r"),
    constant_immediate="i",
    increment_immediate="imm",
)


class _Address(Enum):
    IMMEDIATE = auto()
    STATIC = auto()
    DYNAMIC = auto()


def _dynamic_index(memory, byte_offset, result):
    displacement = ValueRef.source_memory_byte_offset()
    if byte_offset:
        # A split accumulator uses the same displacement for both halves.
        part = ValueRef.temporary("part_offset")
        setup = (constant(_descriptor("mov.r"), part, byte_offset),)
        descriptor = _descriptor("add.dj")
        operands = {"s0": displacement, "s1": part}
    else:
        setup = ()
        descriptor = _descriptor("mov.dj.r")
        operands = {"src": displacement}
    move = EmitDescriptorOp(
        descriptor=descriptor,
        operands=operands,
        results={"dst": result},
        result_types={"dst": DescriptorResultType()},
        source_memory=memory,
        source_memory_byte_offset_materializer=_OFFSET_ARITHMETIC,
        form=DescriptorEmitForm.OP,
    )
    return (*setup, move), result


_POINTER = PointerArithmetic(
    address_bits=AIE4_ADDRESS_INDEX_BITS,
    move=_descriptor("mov.r.p"),
    add=_descriptor("add.p"),
    offset=_OFFSET_ARITHMETIC,
)


def _view_carriers() -> Iterator[DescriptorRule]:
    # An escaping view carries its first byte in P. The same projected offset
    # contains the static displacement and every dynamic index/stride term.
    memory = replace(
        view_carrier_constraint(
            static_byte_offset_minimum=-(1 << 31),
            static_byte_offset_maximum=(1 << 31) - 1,
            dynamic=True,
        ),
        dynamic_term_count_minimum=0,
    )
    emit = _POINTER.emit(
        memory, ValueRef.source_memory_byte_offset(), ValueRef.result("result")
    )
    for source_op in (buffer.buffer_view, view.view_subview):
        yield view_carrier_zero_rule(source_op)
        yield DescriptorRule(
            source_op=source_op, descriptor=_descriptor("add.p"), emit=emit
        )


def _row_store(descriptor, memory, payload):
    # A full Y takes four 32-byte or eight 16-byte transfers. Reusing each
    # load index in a later store can occupy the whole DJ bank across the
    # computation. Use one destination pointer with native displacements.
    # For one affine term the static bias is outside the dynamic projection.
    memory = replace(
        memory,
        static_byte_offset_minimum=memory.minimum_alignment,
        dynamic_term_count=1,
        dynamic_index_source=SourceMemoryDynamicIndexSource.VALUE,
        dynamic_byte_stride=None,
        allow_dynamic_stride_values=True,
        byte_offset_bit_count=AIE4_ADDRESS_INDEX_BITS,
    )
    pointer = ValueRef.temporary("pointer")
    setup = _POINTER.emit(memory, ValueRef.source_memory_dynamic_byte_offset(), pointer)
    return DescriptorRule(
        source_op=vector.vector_store,
        descriptor=descriptor,
        guards=access_guards(memory, payload),
        emit=(
            *setup,
            indexed_access(
                descriptor,
                memory,
                ValueRef.operand("value"),
                static_displacement(0),
                pointer=pointer,
            ),
        ),
    )


def _unpack_loads(width, suffix, memory, guards, modifiers):
    # The memory operation remains at the original read, even when a loop
    # pipeline moves it ahead of the only consumer of the packed bits.
    setup, displacement = modifiers[0] if modifiers else ((), static_displacement(0))
    for ratio, bits, bank, _ in AIE4_UNPACK_PORTS:
        if bits != 8 * width:
            continue
        for sign, unpack in (
            ("unsigned", vector.vector_bitunpacku),
            ("signed", vector.vector_bitunpacks),
        ):
            encoding, result, finish = unpack_destination(
                _descriptor,
                ratio,
                sign,
                ValueRef.result("result", source_node="unpack"),
            )
            descriptor = _descriptor(f"load.unpack.{ratio}x.{encoding}.{bank}{suffix}")
            access = indexed_access(
                descriptor,
                memory,
                result,
                displacement,
                result_type=DescriptorResultType() if finish else None,
            )
            mode = ValueRef.temporary("mode")
            if ratio < 8:
                access = replace(
                    access, operands={**access.operands, "crUnpackSize": mode}
                )
            for output in (8, 16) if ratio == 2 else (8,):
                field = output // ratio
                state = (
                    (constant(_descriptor("mov.unpack"), mode, int(output == 16)),)
                    if ratio < 8
                    else ()
                )
                yield DescriptorRule(
                    source_op=vector.vector_load,
                    descriptor=descriptor,
                    source_nodes=(
                        SourceNode.exclusive_user(
                            "unpack",
                            source_op=unpack,
                            parent_result=ValueRef.result("result"),
                            node_operand=ValueRef.operand("source"),
                            guards=(
                                Guard.i64_range("width", field, field),
                                Guard.value_type(
                                    "result", Vector(f"i{output}", lanes=bits // field)
                                ),
                            ),
                        ),
                    ),
                    guards=guards,
                    emit=(*setup, *state, access, *finish),
                    priority=1,
                )


def _widening_float_loads(lanes, suffix, memory, modifiers):
    # VLDA.CONV reads exactly one X or Y and preserves subnormal inputs.
    # Emit at the load even when an intervening store precedes the cast.
    setup, displacement = modifiers[0] if modifiers else ((), static_displacement(0))
    bank = "y" if lanes == 32 else "dm"
    for element in ("bf16", "f16"):
        descriptor = _descriptor(f"load.extf.{element}.{bank}{suffix}")
        wide = ValueRef.result("result", source_node="expand")
        yield DescriptorRule(
            source_op=vector.vector_load,
            descriptor=descriptor,
            source_nodes=(
                SourceNode.exclusive_user(
                    "expand",
                    source_op=vector.vector_extf,
                    parent_result=ValueRef.result("result"),
                    node_operand=ValueRef.operand("input"),
                    guards=(Guard.value_type("result", Vector("f32", lanes=lanes)),),
                ),
            ),
            guards=access_guards(memory, Vector(element, lanes=lanes)),
            emit=(*setup, indexed_access(descriptor, memory, wide, displacement)),
            priority=1,
        )


def _transfer_rules(
    operation: SourceMemoryOperation,
    elements: tuple[str, ...],
    element_bytes: int,
    lanes: int,
    *,
    fragment: bool = False,
    scalar_bytes: int = 0,
    address: _Address,
) -> Iterator[DescriptorRule]:
    load = operation is SourceMemoryOperation.LOAD
    width = lanes * element_bytes
    split_store = not load and width == 256
    if scalar_bytes:
        name = f"{operation.name.lower()}.r.{8 * scalar_bytes}"
    elif width == 256:
        name = "load.cm" if load else "store.dm.low"
    else:
        carrier = vector_transfer_view(
            8 * width, pair=width > AIE4_X_BYTES or "f32" in elements
        )
        name = f"{operation.name.lower()}.{carrier}"
    immediate = _descriptor(name)
    part_bytes = transfer_bytes(immediate)
    parts = width // part_bytes
    last_offset = (parts - 1) * part_bytes
    memory = indexed_memory(
        operation,
        immediate,
        address_layout=SourceMemoryAddressLayout.COMPACT_ROW_MAJOR
        if fragment
        else SourceMemoryAddressLayout.ANY,
        element_byte_count=element_bytes,
        vector_lane_count=1 if fragment else lanes,
        last_byte_offset=last_offset,
    )
    register_offset = address is not _Address.IMMEDIATE
    suffix = ".dj" if register_offset else ""
    descriptor = _descriptor(name + suffix) if register_offset else immediate
    payload = Scalar(elements) if scalar_bytes else Vector(elements, lanes=lanes)
    modifiers = ()
    if address is _Address.STATIC:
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
    elif address is _Address.DYNAMIC:
        if not load and not scalar_bytes and width < AIE4_X_BYTES:
            yield _row_store(immediate, memory, payload)
        memory = replace(
            memory,
            static_byte_offset_minimum=-(1 << 31),
            static_byte_offset_maximum=(1 << 31) - 1 - last_offset,
            dynamic_term_count=None,
            dynamic_term_count_minimum=1,
            allow_dynamic_stride_values=True,
            reuse_view_base=True,
            byte_offset_bit_count=AIE4_ADDRESS_INDEX_BITS,
        )
        modifiers = tuple(
            _dynamic_index(memory, i * part_bytes, ValueRef.temporary(f"index_{i}"))
            for i in range(parts)
        )
    guards = access_guards(memory, payload)
    source_op = vector.vector_load if load else vector.vector_store
    if scalar_bytes:
        source_op = view.view_load if load else view.view_store
    elif fragment:
        source_op = (
            vector.vector_fragment_load if load else vector.vector_fragment_store
        )
        guards += matrix_fragment_guards(elements[0])
    elif load:
        if f"i{8 * element_bytes}" in elements:
            yield from _unpack_loads(width, suffix, memory, guards, modifiers)
        if element_bytes == 2 and lanes in (32, 64):
            yield from _widening_float_loads(lanes, suffix, memory, modifiers)
    store_views = (
        (descriptor, _descriptor("store.dm.high" + suffix)) if split_store else ()
    )
    yield DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=guards,
        emit=indexed_transfer(
            descriptor, memory, parts, store_views=store_views, modifiers=modifiers
        ),
    )


AIE4_CORE_CONTRACT_DIALECT_OPS = {
    "buffer": ALL_BUFFER_OPS,
    "global": ALL_GLOBAL_OPS,
    "index": ALL_INDEX_OPS,
    "scalar": ALL_SCALAR_OPS,
    "scf": ALL_SCF_OPS,
    "vector": ALL_VECTOR_OPS,
    "view": ALL_VIEW_OPS,
}

# The transfer moves bits. F32 lanes share the Y view consumed and produced
# by native floating arithmetic even when only its low lanes are live.
_PAYLOADS = (
    (1, SCALAR_PAYLOADS[1]),
    (2, SCALAR_PAYLOADS[2]),
    (4, ("i32",)),
    (4, ("f32",)),
    (8, SCALAR_PAYLOADS[8]),
)
_WORD_ELEMENTS = tuple(
    element for size, elements in _PAYLOADS if size <= 4 for element in elements
)


def _transfers(operation: SourceMemoryOperation, address: _Address):
    for size, elements in SCALAR_PAYLOADS.items():
        # The halves of a scalar register pair can use independent
        # word transfers when a packed field only guarantees word alignment.
        for scalar_bytes in (8, 4) if size == 8 else (size,):
            yield from _transfer_rules(
                operation, elements, size, 1, scalar_bytes=scalar_bytes, address=address
            )
    for size, elements in _PAYLOADS:
        for width in AIE4_VECTOR_TRANSFER_BYTES:
            yield from _transfer_rules(
                operation,
                elements,
                size,
                width // size,
                address=address,
            )
    # Each matrix accumulator occupies two CM units. Fragment transfers
    # additionally require the compact layout.
    yield from _transfer_rules(operation, ("i32", "f32"), 4, 64, address=address)
    for element, size in (("i8", 1), ("i32", 4)):
        yield from _transfer_rules(
            operation,
            (element,),
            size,
            64,
            fragment=True,
            address=address,
        )


def _subword_transfers():
    fields = SubwordTransfer(
        move=_descriptor("mov.r"),
        shift=_descriptor("lshl.r"),
        bit_or=_descriptor("or.r"),
    )
    for part in (2, 1):
        for size, elements in SCALAR_PAYLOADS.items():
            if size <= part:
                continue
            for operation, source_op in (
                (SourceMemoryOperation.LOAD, view.view_load),
                (SourceMemoryOperation.STORE, view.view_store),
            ):
                descriptor = _descriptor(f"{operation.name.lower()}.r.{8 * part}")
                direct = indexed_memory(
                    operation,
                    descriptor,
                    element_byte_count=size,
                    vector_lane_count=1,
                    last_byte_offset=size - part,
                )
                for memory, setup, base in _POINTER.part_addresses(direct):
                    yield DescriptorRule(
                        source_op=source_op,
                        descriptor=descriptor,
                        guards=access_guards(memory, Scalar(elements)),
                        emit=(*setup, *fields.emit(descriptor, memory, base)),
                    )


# AIE4 VSHUFFLE selectors by (part bytes, parts per X).
_PREFIX_GATHER = {
    (16, 2): 34,  # T128_2x4_lo interleaves the low quarters.
    (16, 4): 20,  # T128_4x2_lo collects the even quarters.
    (32, 2): 18,  # T256_2x2_lo joins the low halves.
}


def _packet_transfers(descriptor, memory, pointer, *, float_prefix):
    """Keeps an X or Y packet intact across smaller aligned accesses."""
    width = memory.vector_lane_count * memory.element_byte_count
    part_bytes = transfer_bytes(descriptor)
    if part_bytes == AIE4_X_BYTES:
        yield from indexed_transfer(descriptor, memory, 2, rebased_pointer=pointer)
        return

    load = memory.operation is SourceMemoryOperation.LOAD
    value = ValueRef.result("result") if load else ValueRef.operand("value")
    paired = width > AIE4_X_BYTES
    units = (
        tuple(ValueRef.temporary(f"unit_{i}") for i in range(2)) if paired else (value,)
    )
    count = min(width, AIE4_X_BYTES) // part_bytes
    if load:
        control = ValueRef.temporary("control")
        yield constant(
            _descriptor("mov.rv8"), control, _PREFIX_GATHER[part_bytes, count]
        )
    for i, unit in enumerate(units):
        if not load and (paired or float_prefix):
            # Short F32 packets also occupy a Y. Read only its low X.
            unit = ValueRef.temporary(f"source_{i}")
            yield EmitRegisterSlice(value, unit, unit_offset=i, unit_count=1)
        parts = []
        for j in range(count):
            offset = i * AIE4_X_BYTES + j * part_bytes
            part = ValueRef.temporary(f"part_{offset}") if load or j else unit
            if not load and j:
                shift = ValueRef.temporary(f"shift_{offset}")
                yield constant(_descriptor("mov.r"), shift, j * part_bytes)
                yield register_op(_descriptor("vshift.x"), part, unit, unit, shift)
            yield indexed_access(
                descriptor,
                memory,
                part,
                offset if pointer else static_displacement(offset),
                pointer=pointer or ValueRef.source_memory_root(),
                result_type=DescriptorResultType() if load else None,
            )
            parts.append(part)
            if load and count == 4 and j % 2:
                # Gather each pair as [a _ b _]. The same selector then
                # picks [a b c d] from the even quarters of the two pairs.
                pair = ValueRef.temporary(f"half_{offset}")
                yield register_op(_descriptor("vshuffle.x"), pair, *parts[-2:], control)
                parts[-2:] = [pair]
        if load:
            shuffle = "vshuffle.y.low" if float_prefix else "vshuffle.x"
            yield register_op(_descriptor(shuffle), unit, *parts, control)
    if load and paired:
        yield EmitRegisterConcat(sources=units, result=value)


def _part_transfer_rules(operation, elements, size, width, part_bytes):
    carrier = vector_transfer_view(8 * part_bytes, pair=False)
    descriptor = _descriptor(f"{operation.name.lower()}.{carrier}")
    lanes = width // size
    direct = indexed_memory(
        operation,
        descriptor,
        element_byte_count=size,
        vector_lane_count=lanes,
        last_byte_offset=width - part_bytes,
    )
    load = operation is SourceMemoryOperation.LOAD
    for memory, prefix, base in _POINTER.part_addresses(direct):
        yield DescriptorRule(
            source_op=vector.vector_load if load else vector.vector_store,
            descriptor=descriptor,
            guards=access_guards(memory, Vector(elements, lanes=lanes)),
            emit=(
                *prefix,
                *_packet_transfers(
                    descriptor,
                    memory,
                    base,
                    float_prefix=width <= AIE4_X_BYTES and "f32" in elements,
                ),
            ),
        )


def _part_transfers():
    # Single transfers take priority. Within each packet try the largest
    # legal access first, independently of its address form.
    for width in AIE4_VECTOR_TRANSFER_BYTES:
        for part in reversed(AIE4_VECTOR_TRANSFER_BYTES):
            if part >= width:
                continue
            for size, elements in _PAYLOADS:
                for operation in (
                    SourceMemoryOperation.LOAD,
                    SourceMemoryOperation.STORE,
                ):
                    yield from _part_transfer_rules(
                        operation, elements, size, width, part
                    )


def _floating_estimates():
    result = ValueRef.result("result")
    scalar_f32 = Guard.value_type("result", Scalar("f32"))
    afn = Guard.instance_flags_has_all("fastmath", "afn")
    for source, name in (
        (scalar_math.scalar_sqrtf, "sqrt.f"),
        (scalar_math.scalar_rsqrtf, "invsqrt.f"),
    ):
        op = _descriptor(name)
        yield DescriptorRule(
            source_op=source,
            descriptor=op,
            guards=(scalar_f32, afn),
            emit=(register_op(op, result, ValueRef.operand("input")),),
        )
    inv = _descriptor("inv.f")
    guards = (scalar_f32, afn, Guard.instance_flags_has_all("fastmath", "arcp"))
    denominator = ValueRef.operand("rhs")
    yield DescriptorRule(
        source_op=scalar.scalar_divf,
        descriptor=inv,
        guards=(*guards, Guard.value_float_equals("lhs", 1.0)),
        emit=(register_op(inv, result, denominator),),
    )
    reciprocal = ValueRef.temporary("reciprocal")
    quotient = ValueRef.temporary("quotient")
    yield DescriptorRule(
        source_op=scalar.scalar_divf,
        descriptor=inv,
        guards=guards,
        emit=(
            register_op(inv, reciprocal, denominator),
            register_op(
                _descriptor("mul.f"),
                quotient,
                ValueRef.operand("lhs"),
                reciprocal,
                copy_operands=("srcx", "srcy"),
            ),
            EmitRegisterCopy(quotient, result),
        ),
    )


def _sum_reductions():
    # VADDR reads all 32 words, including any inactive lanes of a short
    # packet. Floating addition uses a tree and can flush subnormals.
    packet = dict(minimum_static_elements=32, maximum_static_elements=32)
    result = ValueRef.result("result")
    seed = ValueRef.operand("init")
    for seeded in (False, True):
        guards = (
            Guard.enum_attr_equals("kind", "addf"),
            Guard.value_type("input", Vector("f32", **packet)),
            Guard.instance_flags_has_all("fastmath", "afn"),
            Guard.instance_flags_has_all("fastmath", "reassoc"),
        )
        if not seeded:
            guards += (
                Guard.value_float_equals("init", 0.0),
                Guard.instance_flags_has_all("fastmath", "nsz"),
            )
        op = _descriptor("vaddr.f32.r" if seeded else "vaddr.f32")
        args = (seed,) if seeded else ()
        yield DescriptorRule(
            source_op=vector.vector_reduce,
            descriptor=op,
            guards=guards,
            emit=(register_op(op, result, ValueRef.operand("input"), *args),),
        )

    # Integer VADDR saturates even with crSat and crVecSat both clear.
    # Each unsigned halfword sum fits in 21 bits. Scalar MAC reconstructs
    # their sum modulo 2^32, including all carries from the low half.
    program = LaneProgram(_descriptor)
    source = packed_halves("input", True, program.emits)
    shift = program.literal("shift", "mov.s", 0)
    ups = program.literal("ups", "mov.ups", 0)
    sat = program.literal("sat", "mov.sat", 0)
    sums = []
    for part, mode in zip(("low", "high"), HALFWORD_UNZIP, strict=True):
        select = program.literal(f"{part}_mode", "mov.rv8", mode)
        half = program.op(part, "vshuffle.x", *source, select)
        words = program.op(f"{part}_words", "vups.2x.unsigned", half, shift, ups, sat)
        sums.append(program.op(f"{part}_sum", "vaddr.i32", words))
    scale = program.literal("scale", "mov.r.long", 1 << 16)
    low = program.op("seeded", "add.r", sums[0], seed)
    program.op(result, "mac.r", low, sums[1], scale)
    yield DescriptorRule(
        source_op=vector.vector_reduce,
        descriptor=_descriptor("vaddr.i32"),
        guards=(
            Guard.enum_attr_equals("kind", "addi"),
            Guard.value_type("input", Vector("i32", **packet)),
        ),
        emit=tuple(program.emits),
    )


def _word_extrema():
    # VMINR and VMAXR consume all 32 signed words of a Y register. Flipping
    # the sign bit maps unsigned ordering to signed ordering and back.
    packet = Vector("i32", minimum_static_elements=32, maximum_static_elements=32)
    for relation, signed_identity, unsigned_identity in (
        ("min", 0x7FFFFFFF, -1),
        ("max", -0x80000000, 0),
    ):
        for order, identity in (("si", signed_identity), ("ui", unsigned_identity)):
            for seeded in (False, True):
                guards = (
                    Guard.enum_attr_equals("kind", relation + order),
                    Guard.value_type("input", packet),
                )
                if not seeded:
                    guards += (Guard.value_i64_range("init", identity, identity),)
                program = LaneProgram(_descriptor)
                lanes = ValueRef.operand("input")
                seed = ValueRef.operand("init")
                result = ValueRef.result("result")
                if order == "ui":
                    sign = program.literal("sign", "mov.r.long", -0x80000000)
                    mask = program.op("mask", "vbroadcast.32.y", sign)
                    lanes = program.op("signed_lanes", "vbxor.y", lanes, mask)
                    if seeded:
                        seed = program.op("signed_seed", "xor.r", seed, sign)
                form = f"v{relation}r.i32" + (".r" if seeded else "")
                value = program.op(
                    result if order == "si" else "signed_result",
                    form,
                    lanes,
                    *((seed,) if seeded else ()),
                )
                if order == "ui":
                    program.op(result, "xor.r", value, sign)
                yield DescriptorRule(
                    source_op=vector.vector_reduce,
                    descriptor=_descriptor(form),
                    guards=guards,
                    emit=tuple(program.emits),
                )


def _product_ports(fields, *, commute):
    # A scalar can occupy the Y or seed port. A mixed product fixes
    # its integer input in X and cannot commute the physical ports.
    *seed, lhs, rhs = fields
    yield rhs, fields, ".r", ("srcy",)
    if commute:
        yield lhs, (*seed, rhs, lhs), ".r", ("srcy",)
    if seed:
        yield seed[0], fields, ".seed.r", ("srca",)
    yield None, fields, "", ()


def _product_rules(
    name, packet, fields, guards, setup, control, *, nodes=(), words=None, bank=""
):
    operands = {field: ValueRef.operand(field) for field in fields}
    if words is not None:
        operands[fields[-2]] = words
    for shared, ordered, suffix, copies in _product_ports(
        fields, commute=words is None
    ):
        op = _descriptor(f"v{name}.f32{bank}{suffix}")
        sources = tuple(
            ValueRef.uniform_element_origin_operand(field)
            if field == shared
            else operands[field]
            for field in ordered
        )
        port_guards = (
            (Guard.uniform_element_origin_type(shared, Scalar("f32")),)
            if shared
            else ()
        )
        yield DescriptorRule(
            source_op=packet,
            descriptor=op,
            guards=guards + port_guards,
            source_nodes=nodes,
            priority=len(nodes),
            emit=(
                *setup,
                register_op(
                    op,
                    ValueRef.result("result"),
                    *sources,
                    control,
                    copy_operands=copies,
                ),
            ),
        )


def _product_inputs(element, sign, last):
    program = LaneProgram(_descriptor)
    words, control = integer_product_input(
        program, ValueRef.operand("input", source_node="cast"), element, sign, last
    )
    yield (), program.emits, control, words, ""

    if element == "i32":
        return
    # Widen 64 bytes or halfwords into two CM units. Each product can
    # address its unit directly. When both halves have the same sign the
    # widening operations are identical and Low CSE shares the DM result.
    wide = LaneProgram(_descriptor)
    both, control = integer_product_input(
        wide, ValueRef.operand("source", source_node="slice"), element, sign, 64
    )
    for half in (0, 1):
        part = SourceNode.exclusive_definition(
            "slice",
            source_op=vector.vector_slice,
            parent="cast",
            parent_operand=ValueRef.operand("input"),
            node_result=ValueRef.result("result"),
            guards=static_slice_guards(
                Vector(element, lanes=64),
                Vector(element, lanes=32),
                32 * half,
                32 * half,
            ),
        )
        selected = ValueRef.temporary("selected")
        select = EmitRegisterSlice(both, selected, unit_offset=half, unit_count=1)
        yield (part,), (*wide.emits, select), control, selected, ".cm"


def _mixed_products(name, packet, fields, guards):
    # Every byte or halfword is an exact F32. For general words, folding
    # the conversion into the product would drop a rounding step.
    *seed, lhs, rhs = fields
    for sign, cast in (
        ("signed", vector.vector_sitofp),
        ("unsigned", vector.vector_uitofp),
    ):
        for element, first, last in (
            ("i8", 1, 32),
            ("i16", 1, 32),
            ("i32", 1, 16),
            ("i32", 17, 32),
        ):
            exact = ()
            if element == "i32":
                bound = 1 << 24
                exact = (
                    Guard.value_i64_range(
                        "input", -bound if sign == "signed" else 0, bound
                    ),
                )
            inputs = tuple(_product_inputs(element, sign, last))
            for x, y in ((lhs, rhs), (rhs, lhs)):
                source = SourceNode.exclusive_definition(
                    "cast",
                    source_op=cast,
                    parent_operand=ValueRef.operand(x),
                    node_result=ValueRef.result("result"),
                    guards=(
                        Guard.value_type(
                            "input",
                            Vector(
                                element,
                                minimum_static_elements=first,
                                maximum_static_elements=last,
                            ),
                        ),
                        *exact,
                    ),
                )
                for parts, setup, control, words, bank in inputs:
                    yield from _product_rules(
                        name,
                        packet,
                        (*seed, x, y),
                        guards,
                        setup,
                        control,
                        nodes=(source, *parts),
                        words=words,
                        bank=bank,
                    )


def _floating_arithmetic():
    # VADD/VSUB use the plain floating operation. VMUL/VMAC select two
    # signed F32 sources, a floating accumulator and the 32x32 data path.
    multiply = (3 << 8) | (3 << 3) | (1 << 1)
    for name, single, packet, fields, mode in (
        ("add", scalar.scalar_addf, vector.vector_addf, ("lhs", "rhs"), 0),
        ("sub", scalar.scalar_subf, vector.vector_subf, ("lhs", "rhs"), 0),
        ("mul", scalar.scalar_mulf, vector.vector_mulf, ("lhs", "rhs"), multiply),
        ("mac", scalar_math.scalar_fmaf, vector.vector_fmaf, ("c", "a", "b"), multiply),
    ):
        # Both datapaths treat subnormal inputs and results as signed zero.
        permission = Guard.instance_flags_has_all("fastmath", "afn")
        args = tuple(ValueRef.operand(field) for field in fields)
        # Scalar floating ports can only address R0..R7. Keep that
        # restriction local to the instruction and coalesce copies.
        op = _descriptor(f"{name}.f")
        result = ValueRef.temporary("restricted")
        yield DescriptorRule(
            source_op=single,
            descriptor=op,
            guards=(Guard.value_type("result", Scalar("f32")), permission),
            emit=(
                register_op(
                    op,
                    result,
                    *args,
                    copy_operands=tuple(o.field_name for o in op.operands[1:]),
                ),
                EmitRegisterCopy(result, ValueRef.result("result")),
            ),
        )
        control = ValueRef.temporary("control")
        setup = constant(_descriptor("mov.rv8"), control, mode)
        guards = (
            Guard.value_type(
                "result",
                Vector("f32", minimum_static_elements=1, maximum_static_elements=32),
            ),
            permission,
        )
        if name in ("mul", "mac"):
            yield from _mixed_products(name, packet, fields, guards)
            yield from _product_rules(name, packet, fields, guards, (setup,), control)
            continue
        op = _descriptor(f"v{name}.f32")
        yield DescriptorRule(
            source_op=packet,
            descriptor=op,
            guards=guards,
            emit=(
                setup,
                register_op(op, ValueRef.result("result"), *args, control),
            ),
        )


def _product16_control(lhs: str, rhs: str) -> int:
    # Signed X and Y, floating accumulator, 16x16 products. Each factor
    # independently selects BF16 over FP16.
    formats = ((lhs == "bf16") << 5) | ((rhs == "bf16") << 6)
    return (3 << 8) | formats | (1 << 3) | (1 << 1)


def _outer_product(lhs: str, rhs: str) -> DescriptorRule:
    # The dense 8, 8, 64 lane counts determine K = 1. Repeat each input
    # across an X register. Two halves of a transpose turn the repeated LHS
    # into rows of identical factors. The RHS already has column order.
    program = LaneProgram(_descriptor)
    for field in ("lhs", "rhs"):
        program.emits.append(
            EmitDescriptorOp(
                descriptor=_descriptor("vextbcst.128"),
                operands={"s1": ValueRef.operand(field)},
                immediates={"idx": 0},
                results={"dst": ValueRef.temporary(field)},
                result_types={"dst": DescriptorResultType()},
            )
        )
    mode = program.literal("mode", "mov.rv8", _product16_control(lhs, rhs))
    halves = []
    # AIE4 T16_8x8_lo/hi each produce four rows in an X register.
    for half, transpose in (("low", 54), ("high", 55)):
        control = program.literal(f"transpose_{half}", "mov.rv8", transpose)
        repeated = ValueRef.temporary("lhs")
        rows = program.op(f"rows_{half}", "vshuffle.x", repeated, repeated, control)
        # Even a positive-zero seed contributes to the sign of a zero result.
        seed = program.op(f"init_{half}", f"vmov.dm.{half}", ValueRef.operand("init"))
        result = program.op(
            f"result_{half}", "vmac.f", seed, rows, ValueRef.temporary("rhs"), mode
        )
        halves.append(program.op(half, "vmov.y", result))
    return DescriptorRule(
        source_op=vector.vector_mma,
        descriptor=_descriptor("vmac.f"),
        guards=(
            Guard.value_type("lhs", Vector(lhs, lanes=8)),
            Guard.value_type("rhs", Vector(rhs, lanes=8)),
            Guard.value_type("init", Vector("f32", lanes=64)),
            *(Guard.value_no_storage_schema(f) for f in ("lhs", "rhs", "init")),
        ),
        emit=(
            *program.emits,
            EmitRegisterConcat(sources=tuple(halves), result=ValueRef.result("result")),
        ),
    )


def _dot2f(element: str, *, wide: bool, zero: bool) -> DescriptorRule:
    # T16_32x2_lo/hi gather the even and odd halfwords of two X registers.
    # A single X supplies both ports when only the low 16 sums are live.
    slices = []

    move = _descriptor("mov.rv8")
    accumulate = _descriptor("vmac.f")
    control = ValueRef.temporary("accumulate_control")
    mode = _product16_control(element, element)
    even, odd = dot_terms(
        move,
        _descriptor("vshuffle.x"),
        HALFWORD_UNZIP,
        (_descriptor("vmul.f") if zero else accumulate, accumulate),
        control,
        None if zero else ValueRef.operand("acc"),
        ValueRef.result("result"),
        lhs=packed_halves("lhs", wide, slices),
        rhs=packed_halves("rhs", wide, slices),
    )
    inputs = Vector(
        element,
        minimum_static_elements=34 if wide else 2,
        maximum_static_elements=64 if wide else 32,
    )
    return DescriptorRule(
        source_op=vector.vector_dot2f,
        descriptor=accumulate,
        guards=(Guard.value_type("lhs", inputs),)
        + ((Guard.value_float_equals("acc", 0.0),) if zero else ()),
        emit=(
            *slices,
            even.selector,
            *even.gathers,
            odd.selector,
            *odd.gathers,
            constant(move, control, mode),
            even.product,
            odd.product,
        ),
    )


AIE4_CORE_CONTRACT_FRAGMENT = ContractFragment(
    name="amd.xdna.aie4.core",
    descriptor_set=AIE4_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/amd/xdna/aie4/core_contract.h",
    cases=(
        RecipeRule(source_op=global_load),
        # Scalarized lanes use the same math recipe as an authored scalar.
        UnsupportedRule(source_op=scalar.scalar_remf),
        *_word_rules(),
        *arithmetic.word_constants(_descriptor("mov.r"), _descriptor("mov.r.long")),
        arithmetic.word_select(
            _descriptor("sel.nez"),
            Scalar(("i1", "index", "offset", *_WORD_ELEMENTS)),
        ),
        *_WORD_CASTS.scalar_rules(),
        *WordToFloat(
            words=_WORD_CASTS,
            logical_shift=_descriptor("lshl.r"),
            bit_or=_descriptor("or.r"),
            constant_scale=_descriptor("mov.s2"),
            move_scale=_descriptor("mov.s2.r"),
            convert=_descriptor("fx2flt"),
        ).rules(),
        *arithmetic.word_comparisons(
            comparison.scalar_cmpi,
            (Scalar("i32"),),
            lambda mode: _descriptor(f"cmp.{mode}"),
        ),
        *word_pairs.rules(
            move=_descriptor("mov.r.long"),
            bit_and=_descriptor("and.r"),
            bit_or=_descriptor("or.r"),
            bit_xor=_descriptor("xor.r"),
            compare=lambda mode: _descriptor(f"cmp.{mode}"),
            select=_descriptor("sel.nez"),
        ),
        *word_pairs.carry_chains(
            add=_descriptor("add.carry"),
            add_carry=_descriptor("adc"),
            subtract=_descriptor("sub.borrow"),
            subtract_borrow=_descriptor("sbc"),
            read_flag=_descriptor("mov.carry"),
        ),
        word_pairs.multiply(
            move=_descriptor("mov.r"),
            halfword=_descriptor("extend.u16"),
            shift=_descriptor("lshl.r"),
            product=_descriptor("mul.r"),
            accumulate=_descriptor("mac.r"),
            add=_descriptor("add.r"),
        ),
        *word_pairs.shifts(
            move=_descriptor("mov.r"),
            logical=_descriptor("lshl.r"),
            signed=_descriptor("ashl.r"),
            subtract=_descriptor("sub.r"),
            add_immediate=_descriptor("add.r.imm"),
            bit_and=_descriptor("and.r"),
            bit_or=_descriptor("or.r"),
            less_than=_descriptor("cmp.ult"),
            select=_descriptor("sel.nez"),
        ),
        *word_pairs.counts(
            move=_descriptor("mov.r"),
            leading=_descriptor("clz.r"),
            population=_descriptor("popcount.r"),
            add=_descriptor("add.r"),
            add_immediate=_descriptor("add.r.imm"),
            bit_xor=_descriptor("xor.r"),
            bit_and=_descriptor("and.r"),
            select=_descriptor("sel.nez"),
        ),
        *_view_carriers(),
        *_floating_arithmetic(),
        *_floating_estimates(),
        *_sum_reductions(),
        *_word_extrema(),
        *logic_rules(_descriptor),
        *shift_rules(_descriptor),
        *address_word_aliases(),
        *lane_rules(_descriptor, _PAYLOADS),
        *panel_rules(_descriptor, _POINTER.emit),
        ValueAliasRule(
            source_op=vector.vector_fragment,
            source=ValueRef.operand("data"),
            result=ValueRef.result("result"),
            # Ordinary register fragments only relabel payload bits. Panel
            # rules own bank interpretations, including four-bit sign planes.
            guards=(
                Guard.value_type(
                    "data",
                    Vector(
                        tuple(
                            element for _, elements in _PAYLOADS for element in elements
                        ),
                        minimum_static_elements=1,
                        maximum_static_elements=128,
                    ),
                ),
            ),
        ),
        *(
            _outer_product(lhs, rhs)
            for lhs in ("bf16", "f16")
            for rhs in ("bf16", "f16")
        ),
        DescriptorMatrixRule(source_op=vector.vector_mma, source="vector_mma"),
        *(
            _dot2f(element, wide=wide, zero=zero)
            for element in ("bf16", "f16")
            for wide in (False, True)
            for zero in (True, False)
        ),
        *_POINTER.indexed_rules(
            rule
            # Prefer immediates whenever all parts of a transfer fit.
            for address in _Address
            for operation in (SourceMemoryOperation.LOAD, SourceMemoryOperation.STORE)
            for rule in _transfers(operation, address)
        ),
        *_POINTER.indexed_rules(_part_transfers()),
        *_POINTER.indexed_rules(_subword_transfers()),
    ),
)
