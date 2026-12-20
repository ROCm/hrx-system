# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.dialect.vector import defs as vector
from loom.dialect.view import defs as view
from loom.target.arch.amd.xdna.aie4.core_contract import AIE4_CORE_CONTRACT_FRAGMENT
from loom.target.contracts import EmitDescriptorOp, GuardKind, SourceMemoryProject


def test_split_accesses_cover_the_payload_widest_first() -> None:
    element_bytes = {
        "i8": 1,
        "f8E4M3": 1,
        "f8E5M2": 1,
        "i16": 2,
        "f16": 2,
        "bf16": 2,
        "i32": 4,
        "f32": 4,
        "i64": 8,
        "f64": 8,
    }
    packets = (16, 32, 64, 128)
    fields = element_bytes | {"index": 4, "offset": 4}
    for operation in (
        vector.vector_load,
        vector.vector_store,
        view.view_load,
        view.view_store,
    ):
        scalar = operation in (view.view_load, view.view_store)
        order = (
            {(ty, size): [] for ty, size in fields.items() if size > 1}
            if scalar
            else {(ty, width): [] for ty in element_bytes for width in packets}
        )
        for rule in AIE4_CORE_CONTRACT_FRAGMENT.cases:
            if rule.source_op is not operation:
                continue
            accesses = [
                emit
                for emit in rule.emit
                if isinstance(emit, EmitDescriptorOp) and emit.descriptor.effects
            ]
            memory = accesses[0].source_memory
            width = memory.vector_lane_count * memory.element_byte_count
            if width > max(packets):  # Accumulator transfers have their own views.
                continue
            part = memory.minimum_alignment
            if scalar and (part == width or part >= 4):
                continue  # Native scalar and register-pair transfers.
            assert len(accesses) * part == width
            for access in accesses:
                assert access.descriptor.effects[0].width_bits == part * 8
            payload = rule.guards[-1].type_pattern
            for ty in payload.elements:
                assert (1 if scalar else payload.lanes) * fields[ty] == width
                order[ty, width].append(part)
            if part == width:
                continue
            offsets = [access.immediates["imm"] for access in accesses]
            if isinstance(offsets[0], SourceMemoryProject):
                (immediate,) = rule.descriptor.immediates
                assert memory.static_byte_offset_minimum == immediate.signed_min
                assert (
                    memory.static_byte_offset_maximum + width - part
                    == immediate.unsigned_max
                )
                assert offsets == [
                    SourceMemoryProject.static_byte_offset(),
                    *(
                        SourceMemoryProject.static_byte_offset_plus(i)
                        for i in range(part, width, part)
                    ),
                ]
            else:
                assert offsets == list(range(0, width, part))
            assert all(
                access.operands["ptr"] == accesses[0].operands["ptr"]
                for access in accesses
            )

        for (_, width), parts in order.items():
            assert parts == sorted(parts, reverse=True)
            assert set(parts) == (
                {size for size in (1, 2) if size < width}
                if scalar
                else {size for size in packets if size <= width}
            )


def test_static_predicate_views_cover_every_live_window() -> None:
    # One bit per start position makes it cheap to check the whole domain,
    # including short final packets and intervals that cross a word.
    def widths(shape):
        first, last = shape.count_range or (shape.lanes, shape.lanes)
        return range(first, last + 1)

    slices = [[0] * 129 for _ in range(129)]
    joins = [0] * 129
    for rule in AIE4_CORE_CONTRACT_FRAGMENT.cases:
        if rule.source_op not in (vector.vector_slice, vector.vector_concat):
            continue
        shapes = {
            (guard.field, guard.element): widths(guard.type_pattern)
            for guard in rule.guards
            if guard.type_pattern and "i1" in guard.type_pattern.elements
        }
        if not shapes:
            continue

        if rule.source_op is vector.vector_slice:
            offset = next(
                guard
                for guard in rule.guards
                if guard.field == "static_offsets" and guard.minimum is not None
            )
            multiple = next(
                (
                    guard.count
                    for guard in rule.guards
                    if guard.kind is GuardKind.I64_ARRAY_ELEMENT_MULTIPLE
                ),
                1,
            )
            starts = sum(
                1 << bit
                for bit in range(offset.minimum, offset.maximum + 1)
                if bit % multiple == 0
            )
            for source in shapes["source", 0]:
                for result in shapes["result", 0]:
                    slices[source][result] |= starts
        else:
            right = shapes.get(("inputs", 1), range(1, 129))
            for result in shapes["result", 0]:
                for left in shapes["inputs", 0]:
                    if result - left in right:
                        joins[result] |= 1 << left

    for size in range(1, 129):
        for length in range(1, size + 1):
            valid = (1 << (size - length + 1)) - 1
            assert slices[size][length] & valid == valid, (size, length)
        assert joins[size] == (1 << size) - 2, size


def test_predicate_lanes_cover_static_and_dynamic_indices() -> None:
    for operation, field in (
        (vector.vector_extract, "source"),
        (vector.vector_insert, "dest"),
    ):
        coverage = {size: set() for size in range(1, 129)}
        for rule in AIE4_CORE_CONTRACT_FRAGMENT.cases:
            if rule.source_op is not operation:
                continue
            shapes = [g.type_pattern for g in rule.guards if g.field == field]
            if not shapes or "i1" not in shapes[0].elements:
                continue
            first, last = shapes[0].count_range
            (indices,) = (
                g for g in rule.guards if g.kind is GuardKind.OPERAND_SEGMENT_COUNT
            )
            for size in range(first, last + 1):
                if indices.count:
                    lanes = {None}
                else:
                    (slot,) = (
                        g
                        for g in rule.guards
                        if g.kind is GuardKind.I64_ARRAY_ELEMENT_RANGE
                    )
                    lanes = set(range(slot.minimum, min(size, slot.maximum + 1)))
                assert coverage[size].isdisjoint(lanes)
                coverage[size].update(lanes)
        for size, lanes in coverage.items():
            assert lanes == {None, *range(size)}


def _conversion_shapes(operation) -> set[tuple[str, str, int]]:
    coverage = set()
    for rule in AIE4_CORE_CONTRACT_FRAGMENT.cases:
        if rule.source_op is not operation or rule.source_nodes:
            continue
        shapes = {guard.field: guard.type_pattern for guard in rule.guards}
        (source,) = shapes["input"].elements
        (result,) = shapes["result"].elements
        first, last = shapes["input"].count_range
        assert (first, last) == shapes["result"].count_range
        for count in range(first, last + 1):
            shape = (source, result, count)
            assert shape not in coverage
            coverage.add(shape)
    return coverage


def test_truncation_covers_each_packet_prefix_once() -> None:
    assert _conversion_shapes(vector.vector_trunci) == {
        (f"i{source}", f"i{result}", count)
        for source in (16, 32, 64)
        for result in (8, 16, 32)
        if result < source
        for count in range(1, 1024 // source + 1)
    }


def test_float_to_integer_ports_cover_each_packet_once() -> None:
    for operation in (vector.vector_fptosi, vector.vector_fptoui):
        # Native inputs span 1024 bits. The ordinary conversion legalizer
        # widens a halfword float to F32 for word-sized results.
        assert _conversion_shapes(operation) == {
            (source, f"i{width}", count)
            for source, bits in (("f32", 32), ("bf16", 16), ("f16", 16))
            for width in (8, 16, 32)
            if width <= bits
            for count in range(1, 1024 // bits + 1)
        }


def test_shift_ports_cover_all_counts_and_packet_prefixes() -> None:
    # Each shape has one per-lane barrel, one scalar-origin path and an
    # exact partition of the legal immediate counts. Every accumulator
    # transfer must name the saturation state it reads.
    for operation in (vector.vector_shli, vector.vector_shrui, vector.vector_shrsi):
        coverage = {}
        for rule in AIE4_CORE_CONTRACT_FRAGMENT.cases:
            if rule.source_op is not operation:
                continue
            shape = rule.guards[0].type_pattern
            (element,) = shape.elements
            bits = int(element[1:])
            start, end = shape.count_range
            paths = {0: ("varying",), 1: ("shared",)}
            if rule.priority == 2:
                (guard,) = (
                    g for g in rule.guards if g.kind is GuardKind.VALUE_I64_RANGE
                )
                paths[2] = range(guard.minimum, guard.maximum + 1)
            for length in range(start, end + 1):
                seen = coverage.setdefault((bits, length), set())
                for count in paths[rule.priority]:
                    assert count not in seen
                    seen.add(count)
            instructions = [
                emit for emit in rule.emit if isinstance(emit, EmitDescriptorOp)
            ]
            ups = [emit for emit in instructions if ".vups." in emit.descriptor.key]
            srs = [emit for emit in instructions if ".vsrs." in emit.descriptor.key]
            assert all("crSat" in emit.operands for emit in (*ups, *srs))
            if bits < 64:
                # A DM accumulator handles 64 bytes or a full Y of
                # halfwords/words. Each variable stage shifts every packet.
                packets = 2 if bits == 8 and end > 64 else 1
                stages = bits.bit_length() - 1 if rule.priority == 0 else 1
                assert len(ups) == len(srs) == packets * stages

        for bits in (8, 16, 32, 64):
            expected = {"varying", "shared", *range(bits)}
            for length in range(1, 1024 // bits + 1):
                assert coverage[bits, length] == expected
