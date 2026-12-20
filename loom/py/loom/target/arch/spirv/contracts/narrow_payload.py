# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Narrow payload conversions between shader registers and physical storage."""

from collections.abc import Iterator

from loom.dialect.buffer import defs as buffer
from loom.dialect.scalar import conversion
from loom.dialect.vector import defs as vector
from loom.dialect.view import defs as view
from loom.dsl import Op
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
)
from loom.target.arch.spirv.contracts.integer_bits import bit_field_extract
from loom.target.arch.spirv.contracts.memory import (
    TRANSFER_COORDINATES,
    source_memory_address_feature_guards,
    storage_buffer_source_memory,
    storage_buffer_transfer_addresses,
    storage_payload_load_emits,
    storage_payload_store_emit,
    workgroup_address_materializer,
    workgroup_carrier_guard,
    workgroup_source_memory,
)
from loom.target.arch.spirv.ordinary_vector import NATIVE_ORDINARY_VECTOR_LANE_COUNTS
from loom.target.arch.spirv.scalar_alu import BYTE_FLOAT_TYPES, HALF_FLOAT_TYPES
from loom.target.arch.spirv.scalar_memory import (
    STORAGE_BUFFER_BYTE,
    STORAGE_PAYLOAD_SCALARS,
    storage_buffer_scalar_by_suffix,
)
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    SourceMemoryOperation,
    SourceMemoryProject,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    Vector,
    View,
)


def halfword_transfer(
    operation: SourceMemoryOperation, source: ValueRef, result: ValueRef
) -> EmitDescriptorOp:
    """Carries the low halfword through a native I16 storage component."""
    is_load = operation is SourceMemoryOperation.LOAD
    return emit_descriptor_op(
        descriptor=logical_core_descriptor(
            "spirv.op_s_convert.i16.i32" if is_load else "spirv.op_s_convert.i32.i16"
        ),
        operands={"input": source},
        results={"dst": result},
        result_types=None if is_load else {"dst": Scalar("i16")},
    )


def narrow_payload_memory_rules() -> tuple[DescriptorRule, ...]:
    """Moves encoded register values through same-width physical storage."""
    workgroup_scalar = storage_buffer_scalar_by_suffix("i16")
    assert workgroup_scalar is not None
    bits = ValueRef.temporary("stored_bits")
    result = ValueRef.result("result")
    value = ValueRef.operand("value")
    paths = (
        *(
            (
                scalar.source_types,
                "storage_buffer",
                scalar,
                address,
                (),
                storage_payload_load_emits(scalar, bits, result),
                (storage_payload_store_emit(scalar, value, bits),),
            )
            for scalar in STORAGE_PAYLOAD_SCALARS
            for address in storage_buffer_transfer_addresses(scalar)
        ),
        *(
            (
                ("bf16",),
                "workgroup",
                workgroup_scalar,
                workgroup_address_materializer(workgroup_scalar, coordinate_type),
                (workgroup_carrier_guard(workgroup_scalar.suffix),),
                (halfword_transfer(SourceMemoryOperation.LOAD, bits, result),),
                (halfword_transfer(SourceMemoryOperation.STORE, value, bits),),
            )
            for coordinate_type in TRANSFER_COORDINATES
        ),
    )
    rules: list[DescriptorRule] = []
    for (
        types,
        space,
        scalar,
        address_materializer,
        carrier_guards,
        unpack,
        pack,
    ) in paths:
        for operation in (SourceMemoryOperation.LOAD, SourceMemoryOperation.STORE):
            is_load = operation is SourceMemoryOperation.LOAD
            descriptor = logical_core_descriptor(
                f"spirv.op_{operation.value}.{space}.{scalar.suffix}"
            )
            footprint = (
                storage_buffer_source_memory(
                    operation, scalar, address=address_materializer
                )
                if space == "storage_buffer"
                else workgroup_source_memory(operation, scalar)
            )
            operands = {"ptr": ValueRef.source_memory_address()}
            if not is_load:
                operands["value"] = bits
            memory_emit = emit_descriptor_op(
                descriptor=descriptor,
                operands=operands,
                results={"dst": bits} if is_load else None,
                result_types={"dst": DescriptorResultType()} if is_load else None,
                immediates={
                    "alignment_log2": SourceMemoryProject.minimum_alignment_log2()
                }
                if space == "storage_buffer"
                else None,
                source_memory=footprint,
                source_memory_address_materializer=address_materializer,
            )
            emits = (memory_emit, *unpack) if is_load else (*pack, memory_emit)
            feature_guards = (
                *source_memory_address_feature_guards(address_materializer),
                *descriptor_feature_guards(*(step.descriptor for step in emits)),
            )
            rules.append(
                DescriptorRule(
                    source_op=view.view_load if is_load else view.view_store,
                    descriptor=descriptor,
                    guards=(
                        Guard.value_type("view", View(types)),
                        Guard.value_type(
                            "result" if is_load else "value", Scalar(types)
                        ),
                        *carrier_guards,
                        *feature_guards,
                    ),
                    emit=emits,
                )
            )
            if scalar is STORAGE_BUFFER_BYTE:
                # Raw bytes have a fixed i32 carrier. Their physical address,
                # alignment and payload conversions are the same as a view's.
                rules.append(
                    DescriptorRule(
                        source_op=buffer.buffer_load_i8_u
                        if is_load
                        else buffer.buffer_store_i8,
                        descriptor=descriptor,
                        guards=(
                            Guard.value_memory_space(
                                "source" if is_load else "target",
                                footprint.memory_spaces,
                            ),
                            *feature_guards,
                        ),
                        emit=emits,
                    )
                )
    return tuple(rules)


def _payload_alias(
    op: Op, input_type: TypePattern, result_type: TypePattern
) -> ValueAliasRule:
    return ValueAliasRule(
        source_op=op,
        source=ValueRef.operand("input"),
        result=ValueRef.result("result"),
        guards=(
            Guard.value_type("input", input_type),
            Guard.value_type("result", result_type),
        ),
    )


def _payload_pattern(elements: str | tuple[str, ...], lanes: int) -> TypePattern:
    return Vector(elements, lanes=lanes) if lanes else Scalar(elements)


def _bitcast_rules(lanes: int) -> Iterator[DescriptorRule | ValueAliasRule]:
    bitcast = vector.vector_bitcast if lanes else conversion.scalar_bitcast
    if not lanes:
        # Vector byte bitcasts are part of the ordinary bit-layout rules.
        byte_payload = Scalar(("i8", *BYTE_FLOAT_TYPES))
        yield _payload_alias(bitcast, byte_payload, byte_payload)

    # Both ends native was handled by a direct bitcast. At most one end
    # is still native. Each other value lives in the low half of an i32.
    half_types = ("i16", *HALF_FLOAT_TYPES)
    source = ValueRef.operand("input")
    result = ValueRef.result("result")
    for element in half_types:
        native = _payload_pattern(element, lanes)
        promoted = _payload_pattern(tuple(t for t in half_types if t != element), lanes)
        to_word = IntegerRecipe(32, max(1, lanes))
        from_word = IntegerRecipe(32, max(1, lanes))
        if element == "i16":
            to_word.signed_convert(source, 16, 32, result=result)
            from_word.signed_convert(source, 32, 16, result=result)
        else:
            # A pair of native half lanes exposes the low encoding even
            # without integer halfword arithmetic.
            to_word.import_float_bits(source, element, 16, result=result)
            from_word.export_float_bits(source, element, 16)
        yield to_word.rule(
            bitcast,
            Guard.value_type("input", native),
            Guard.value_type("result", promoted),
        )
        yield from_word.rule(
            bitcast,
            Guard.value_type("input", promoted),
            Guard.value_type("result", native),
        )
    half_payload = _payload_pattern(half_types, lanes)
    yield _payload_alias(bitcast, half_payload, half_payload)


def _truncation_rules(lanes: int) -> Iterator[DescriptorRule | ValueAliasRule]:
    op = vector.vector_trunci if lanes else conversion.scalar_trunci
    byte = _payload_pattern("i8", lanes)
    half = _payload_pattern("i16", lanes)
    narrow = _payload_pattern(("i8", "i16"), lanes)
    # Keep the low payload where it is unless the register width changes.
    yield _payload_alias(op, _payload_pattern("i32", lanes), narrow)
    for source, target, input_bits, output_bits in (
        (half, byte, 16, 32),
        (half, byte, 32, 8),
        (_payload_pattern("i64", lanes), narrow, 64, 32),
    ):
        recipe = IntegerRecipe(32, max(1, lanes))
        recipe.signed_convert(
            ValueRef.operand("input"),
            input_bits,
            output_bits,
            result=ValueRef.result("result"),
        )
        yield recipe.rule(
            op,
            Guard.value_type("input", source),
            Guard.value_type("result", target),
            report_key="promoted_integer_cast",
        )
    yield _payload_alias(op, half, byte)


def _extension_rules(lanes: int, *, signed: bool) -> Iterator[DescriptorRule]:
    if lanes:
        op = vector.vector_extsi if signed else vector.vector_extui
        # Try native endpoints before the shared word. The i8 -> i16
        # conversion can have either, both, or neither width in registers.
        paths = (
            (8, 8, ("i16",), 32),
            (8, 32, ("i16",), 16),
            (8, 32, ("i16", "i32"), 32),
            (16, 32, ("i32",), 32),
            (8, 32, ("i64",), 64),
            (16, 32, ("i64",), 64),
        )
    else:
        # Scalar legalization composes signed extensions from the unsigned
        # word. Keep sign normalization visible to affine address analysis,
        # which cancels lossless casts back to their narrow operands.
        op = conversion.scalar_extui
        paths = ((8, 32, ("i32",), 32), (16, 32, ("i32",), 32))
    for width, input_bits, destinations, output_bits in paths:
        recipe = IntegerRecipe(32, max(1, lanes))
        value = ValueRef.operand("input")
        result = ValueRef.result("result")
        word_result = result if output_bits == 32 else None
        if input_bits != 32:
            value = recipe.signed_convert(
                value, input_bits, 32, result=word_result if signed else None
            )
        if not signed:
            value = recipe.binary(
                "bitwise_and",
                value,
                recipe.constant((1 << width) - 1),
                result=word_result,
            )
        elif input_bits == 32:
            value = bit_field_extract(recipe, "s", value, 0, width, result=word_result)
        if output_bits != 32:
            # The unsigned payload fits in a positive signed word.
            recipe.signed_convert(value, 32, output_bits, result=result)
        yield recipe.rule(
            op,
            Guard.value_type("input", _payload_pattern(f"i{width}", lanes)),
            Guard.value_type("result", _payload_pattern(destinations, lanes)),
            report_key="promoted_integer_cast",
        )


def narrow_payload_conversion_rules() -> Iterator[DescriptorRule | ValueAliasRule]:
    """Crosses native and promoted carriers after all direct typed rules."""
    for lanes in (0, 1, *NATIVE_ORDINARY_VECTOR_LANE_COUNTS):
        yield from _bitcast_rules(lanes)
        yield from _truncation_rules(lanes)
        yield from _extension_rules(lanes, signed=False)
        if lanes:
            yield from _extension_rules(lanes, signed=True)
