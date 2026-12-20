# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact physical-buffer transfers through naturally aligned integer packets."""

from dataclasses import replace

from loom.dialect.vector import defs as vector
from loom.dialect.view import defs as view
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
    recipe_result_type,
    vector_bitcast_emits,
)
from loom.target.arch.spirv.contracts.memory import (
    TRANSFER_COORDINATES,
    source_memory_address_feature_guards,
    storage_buffer_address_materializer,
    storage_buffer_alignment_diagnostic,
    storage_buffer_source_memory,
)
from loom.target.arch.spirv.contracts.narrow_payload import (
    i16_to_word_emits,
    word_to_i16_emits,
)
from loom.target.arch.spirv.scalar_memory import (
    PACKED_STORAGE_BUFFER_VECTORS,
    SOURCE_STORAGE_BUFFER_SCALARS,
    STORAGE_BUFFER_BYTE_PAIR,
    StorageBufferScalar,
    StorageBufferVector,
    storage_buffer_scalar_by_suffix,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    SourceMemoryAddressCoordinateType,
    SourceMemoryOperation,
    SourceMemoryProject,
    SourceValueKind,
    ValueRef,
    Vector,
    View,
)


def _bitcast(
    source_suffix: str, result_suffix: str, source: ValueRef, result: ValueRef
) -> EmitDescriptorOp:
    return emit_descriptor_op(
        descriptor=logical_core_descriptor(
            f"spirv.op_bitcast.{source_suffix}.{result_suffix}"
        ),
        operands={"input": source},
        results={"dst": result},
        result_types=(
            {"dst": DescriptorResultType()}
            if result.kind is SourceValueKind.TEMPORARY
            else None
        ),
    )


def _byte_pair_load(
    scalar: StorageBufferScalar, packed: ValueRef, *, bfloat_carrier: bool
) -> tuple[EmitDescriptorOp, ...]:
    # The storage-only packet widens each byte into an unsigned word lane.
    recipe = IntegerRecipe(32, 1)
    pair = recipe.emit("bitcast.v2u32.v2i32", {"input": packed})
    low, high = (
        recipe.emit(
            "composite_extract.v2i32.i32",
            {"composite": pair},
            immediates={"component_index": lane},
        )
        for lane in (0, 1)
    )
    shifted = recipe.binary("shift_left_logical", high, recipe.constant(8))
    result = ValueRef.result("result")
    bits = recipe.emit(
        "bitwise_or.i32",
        {"lhs": low, "rhs": shifted},
        result=result if bfloat_carrier else None,
    )
    if not bfloat_carrier:
        if scalar.source_type == "i16":
            recipe.emit("s_convert.i32.i16", {"input": bits}, result=result)
        else:
            recipe.export_float_bits(bits, scalar.suffix, 16)
    return tuple(recipe.emits)


def _byte_pair_store(
    scalar: StorageBufferScalar, packed: ValueRef, *, bfloat_carrier: bool
) -> tuple[EmitDescriptorOp, ...]:
    recipe = IntegerRecipe(32, 1)
    bits = ValueRef.operand("value")
    if not bfloat_carrier:
        if scalar.source_type == "i16":
            bits = recipe.emit("s_convert.i16.i32", {"input": bits})
        else:
            bits = recipe.import_float_bits(bits, scalar.suffix, 16)
    upper = recipe.binary("shift_right_logical", bits, recipe.constant(8))
    pair = recipe.emit(
        "composite_construct.v2i32", {"component0": bits, "component1": upper}
    )
    recipe.emit("bitcast.v2i32.v2u32", {"input": pair}, result=packed)
    return tuple(recipe.emits)


def _single_packet_emits(
    scalar: StorageBufferScalar,
    packet: StorageBufferVector,
    operation: SourceMemoryOperation,
    packed: ValueRef,
    memory: EmitDescriptorOp,
    *,
    bfloat_carrier: bool,
) -> tuple[EmitDescriptorOp, ...]:
    result = ValueRef.result("result")
    value = ValueRef.operand("value")
    is_load = operation is SourceMemoryOperation.LOAD
    if packet is STORAGE_BUFFER_BYTE_PAIR:
        if is_load:
            return (
                memory,
                *_byte_pair_load(scalar, packed, bfloat_carrier=bfloat_carrier),
            )
        return (
            *_byte_pair_store(scalar, packed, bfloat_carrier=bfloat_carrier),
            memory,
        )
    if bfloat_carrier:
        bits = ValueRef.temporary("bfloat_bits")
        if is_load:
            return (
                memory,
                _bitcast(packet.suffix, "i16", packed, bits),
                *i16_to_word_emits(bits, result),
            )
        return (
            *word_to_i16_emits(value, bits),
            _bitcast("i16", packet.suffix, bits, packed),
            memory,
        )
    if is_load:
        return (memory, _bitcast(packet.suffix, scalar.suffix, packed, result))
    return (_bitcast(scalar.suffix, packet.suffix, value, packed), memory)


def _packed_rule(
    scalar: StorageBufferScalar,
    packet: StorageBufferVector,
    operation: SourceMemoryOperation,
    coordinate: SourceMemoryAddressCoordinateType,
    *,
    bfloat_carrier: bool = False,
) -> DescriptorRule:
    is_load = operation is SourceMemoryOperation.LOAD
    memory_descriptor = logical_core_descriptor(
        f"spirv.op_{'load' if is_load else 'store'}.storage_buffer.{packet.suffix}"
    )
    address_materializer = storage_buffer_address_materializer(packet, coordinate)
    alignment = packet.component.byte_width
    source_memory = replace(
        storage_buffer_source_memory(operation, scalar),
        minimum_alignment=alignment,
        alignment_diagnostic=storage_buffer_alignment_diagnostic(alignment),
    )
    packet_count = scalar.byte_width // packet.byte_width

    def transfer(
        value: ValueRef, address: ValueRef, byte_offset: int = 0
    ) -> EmitDescriptorOp:
        # Both packets of a byte-aligned 64-bit value retain the enclosing
        # source footprint. Each issued access is a subset of that interval.
        return emit_descriptor_op(
            descriptor=memory_descriptor,
            operands={"ptr": address} | ({} if is_load else {"value": value}),
            results={"dst": value} if is_load else None,
            result_types={"dst": DescriptorResultType()} if is_load else None,
            immediates={
                "alignment_log2": SourceMemoryProject.minimum_alignment_log2(
                    byte_offset=byte_offset
                )
            },
            source_memory=source_memory,
            source_memory_address_materializer=address_materializer,
        )

    emits: list[EmitDescriptorOp] = []
    if packet_count == 1:
        packed = ValueRef.temporary("packed_value")
        memory = transfer(packed, ValueRef.source_memory_address())
        emits.extend(
            _single_packet_emits(
                scalar, packet, operation, packed, memory, bfloat_carrier=bfloat_carrier
            )
        )
    else:
        # SPIR-V vectors have at most four components. A byte-aligned 64-bit
        # payload therefore uses two four-byte packets, without overreading
        # either end or imposing Int64 on an F64 value.
        words = ValueRef.temporary("words")
        if not is_load:
            emits.append(
                _bitcast(scalar.suffix, "v2i32", ValueRef.operand("value"), words)
            )
        word_values = []
        for part in range(packet_count):
            byte_offset = part * packet.byte_width
            address = ValueRef.source_memory_address()
            if part:
                # Advance the typed pointer by one packet. The first transfer
                # uses the materialized address without a second displacement.
                displacement = ValueRef.temporary("packet_index")
                address = ValueRef.temporary("packet_address")
                emits.extend(
                    (
                        EmitDescriptorOp(
                            descriptor=logical_core_descriptor("spirv.op_constant.i32"),
                            results={"dst": displacement},
                            result_types={"dst": Scalar("i32")},
                            immediates={"i32_value": part},
                            form=DescriptorEmitForm.CONST,
                        ),
                        emit_descriptor_op(
                            descriptor=logical_core_descriptor(
                                f"spirv.op_ptr_access_chain.storage_buffer.{packet.suffix}.element_index"
                            ),
                            operands={
                                "lhs": ValueRef.source_memory_address(),
                                "rhs": displacement,
                            },
                            results={"dst": address},
                            result_types={"dst": DescriptorResultType()},
                            source_memory=source_memory,
                            source_memory_address_materializer=address_materializer,
                        ),
                    )
                )
            packed = ValueRef.temporary(f"packed_value_{part}")
            word = ValueRef.temporary(f"word_{part}")
            word_values.append(word)
            if is_load:
                emits.extend(
                    (
                        transfer(packed, address, byte_offset),
                        _bitcast(packet.suffix, "i32", packed, word),
                    )
                )
            else:
                emits.extend(
                    (
                        emit_descriptor_op(
                            descriptor=logical_core_descriptor(
                                "spirv.op_composite_extract.v2i32.i32"
                            ),
                            operands={"composite": words},
                            results={"dst": word},
                            result_types={"dst": DescriptorResultType()},
                            immediates={"component_index": part},
                        ),
                        _bitcast("i32", packet.suffix, word, packed),
                        transfer(packed, address, byte_offset),
                    )
                )
        if is_load:
            emits.extend(
                (
                    emit_descriptor_op(
                        descriptor=logical_core_descriptor(
                            "spirv.op_composite_construct.v2i32"
                        ),
                        operands={
                            f"component{part}": value
                            for part, value in enumerate(word_values)
                        },
                        results={"dst": words},
                        result_types={"dst": DescriptorResultType()},
                    ),
                    _bitcast("v2i32", scalar.suffix, words, ValueRef.result("result")),
                )
            )
    return DescriptorRule(
        source_op=view.view_load if is_load else view.view_store,
        descriptor=memory_descriptor,
        guards=(
            Guard.value_type("view", View(scalar.source_type)),
            Guard.value_type(
                "result" if is_load else "value", Scalar(scalar.source_type)
            ),
            *source_memory_address_feature_guards(address_materializer),
            *descriptor_feature_guards(*(step.descriptor for step in emits)),
        ),
        emit=tuple(emits),
    )


def packed_storage_buffer_rules() -> tuple[DescriptorRule, ...]:
    # Native scalar transfers precede these cases. Within this family, prefer
    # the widest supported component allowed by the retained alignment facts.
    packets = {
        (packet.byte_width, packet.component.byte_width): packet
        for packet in PACKED_STORAGE_BUFFER_VECTORS
    }
    rules = []
    for scalar in SOURCE_STORAGE_BUFFER_SCALARS:
        for alignment in (4, 2, 1):
            if alignment >= scalar.byte_width:
                continue
            packet = packets[(min(scalar.byte_width, alignment * 4), alignment)]
            # Native bitcasts are cheaper; width-only byte conversion is
            # available for halfwords when general Int8 arithmetic is absent.
            carriers = (
                (packet, STORAGE_BUFFER_BYTE_PAIR)
                if scalar.byte_width == 2
                else (packet,)
            )
            for carrier in carriers:
                for operation in (
                    SourceMemoryOperation.LOAD,
                    SourceMemoryOperation.STORE,
                ):
                    for coordinate in TRANSFER_COORDINATES:
                        rules.append(
                            _packed_rule(scalar, carrier, operation, coordinate)
                        )
                        if scalar.source_type == "bf16":
                            rules.append(
                                _packed_rule(
                                    scalar,
                                    carrier,
                                    operation,
                                    coordinate,
                                    bfloat_carrier=True,
                                )
                            )
    return tuple(rules)


def _bfloat_word_lanes(
    lane_count: int, operation: SourceMemoryOperation, words: ValueRef
) -> tuple[EmitDescriptorOp, ...]:
    # Software BF16 scalar operations carry the unmodified payload in bits 0:15
    # of an i32. Moving it between lanes and words must also preserve NaN bits.
    recipe = IntegerRecipe(32, 1)
    result = ValueRef.result("result")
    value = ValueRef.operand("value")

    def component(vector_value: ValueRef, count: int, lane: int) -> ValueRef:
        return recipe.emit(
            f"composite_extract.v{count}i32.i32",
            {"composite": vector_value},
            immediates={"component_index": lane},
        )

    def construct(lanes: list[ValueRef], dst: ValueRef) -> None:
        recipe.emit(
            f"composite_construct.v{len(lanes)}i32",
            {f"component{i}": lane for i, lane in enumerate(lanes)},
            result=dst,
        )

    shift = recipe.constant(16)
    mask = recipe.constant(0xFFFF)
    if operation is SourceMemoryOperation.LOAD:
        lanes = []
        for pair_index in range(lane_count // 2):
            word = (
                words
                if lane_count == 2
                else component(words, lane_count // 2, pair_index)
            )
            lanes.append(recipe.binary("bitwise_and", word, mask))
            lanes.append(recipe.binary("shift_right_logical", word, shift))
        construct(lanes, result)
    else:
        pairs = []
        for lane in range(0, lane_count, 2):
            low = component(value, lane_count, lane)
            high = component(value, lane_count, lane + 1)
            # The upper bits of either carrier are unspecified. The shift
            # discards them for the odd lane, the mask for the even lane.
            lower = recipe.binary("bitwise_and", low, mask)
            upper = recipe.binary("shift_left_logical", high, shift)
            pairs.append(
                recipe.emit(
                    "bitwise_or.i32",
                    {"lhs": lower, "rhs": upper},
                    result=words if lane_count == 2 else None,
                )
            )
        if len(pairs) > 1:
            construct(pairs, words)
    return tuple(recipe.emits)


def _vector_storage_rule(
    scalar: StorageBufferScalar,
    lane_count: int,
    packet: StorageBufferScalar | StorageBufferVector,
    operation: SourceMemoryOperation,
    coordinate: SourceMemoryAddressCoordinateType,
    *,
    bfloat_carrier: bool = False,
) -> DescriptorRule:
    is_load = operation is SourceMemoryOperation.LOAD
    descriptor = logical_core_descriptor(
        f"spirv.op_{operation.value}.storage_buffer.{packet.suffix}"
    )
    address = storage_buffer_address_materializer(packet, coordinate)
    # Each lane contributes its entire width. The address must satisfy the
    # component alignment, even when the packet contains several components.
    alignment = packet.minimum_alignment
    footprint = replace(
        storage_buffer_source_memory(operation, scalar),
        vector_lane_count=lane_count,
        minimum_alignment=alignment,
        alignment_diagnostic=storage_buffer_alignment_diagnostic(alignment),
    )
    packed = ValueRef.temporary("packet")
    memory = emit_descriptor_op(
        descriptor=descriptor,
        operands={"ptr": ValueRef.source_memory_address()}
        | ({} if is_load else {"value": packed}),
        results={"dst": packed} if is_load else None,
        result_types={"dst": recipe_result_type(descriptor)} if is_load else None,
        immediates={"alignment_log2": SourceMemoryProject.minimum_alignment_log2()},
        source_memory=footprint,
        source_memory_address_materializer=address,
    )
    if bfloat_carrier:
        convert = _bfloat_word_lanes(lane_count, operation, packed)
    else:
        suffix = f"v{lane_count}{scalar.suffix}"
        convert = (
            vector_bitcast_emits(
                packet.suffix, suffix, packed, ValueRef.result("result")
            )
            if is_load
            else vector_bitcast_emits(
                suffix, packet.suffix, ValueRef.operand("value"), packed
            )
        )
    return DescriptorRule(
        source_op=vector.vector_load if is_load else vector.vector_store,
        descriptor=descriptor,
        guards=(
            Guard.value_type("view", View(scalar.source_types)),
            Guard.value_type(
                "result" if is_load else "value",
                Vector(scalar.source_types, lanes=lane_count),
            ),
            *source_memory_address_feature_guards(address),
            *descriptor_feature_guards(
                descriptor, *(step.descriptor for step in convert)
            ),
        ),
        emit=(memory, *convert) if is_load else (*convert, memory),
    )


def packed_vector_storage_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    # Offer the widest proven component first. Grouping lanes without
    # widening the component can extend live ranges without saving loads.
    for suffix in ("i32", "i16"):
        component = storage_buffer_scalar_by_suffix(suffix)
        assert component is not None
        for scalar in SOURCE_STORAGE_BUFFER_SCALARS:
            if scalar.byte_width >= component.byte_width:
                continue
            for lane_count in (2, 4):
                count = lane_count * scalar.byte_width // component.byte_width
                if not count:
                    continue
                packet = (
                    component if count == 1 else StorageBufferVector(component, count)
                )
                for operation in (
                    SourceMemoryOperation.LOAD,
                    SourceMemoryOperation.STORE,
                ):
                    for coordinate in TRANSFER_COORDINATES:
                        rules.append(
                            _vector_storage_rule(
                                scalar, lane_count, packet, operation, coordinate
                            )
                        )
                        if scalar.source_type == "bf16":
                            rules.append(
                                _vector_storage_rule(
                                    scalar,
                                    lane_count,
                                    packet,
                                    operation,
                                    coordinate,
                                    bfloat_carrier=True,
                                )
                            )
    return tuple(rules)
