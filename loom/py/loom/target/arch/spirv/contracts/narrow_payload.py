# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Narrow payload conversions between shader registers and physical storage."""

from loom.dialect.buffer import defs as buffer
from loom.dialect.scalar import conversion
from loom.dialect.view import defs as view
from loom.dsl import Op
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
)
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
from loom.target.arch.spirv.scalar_alu import BYTE_FLOAT_TYPES, HALF_FLOAT_TYPES
from loom.target.arch.spirv.scalar_memory import (
    STORAGE_BUFFER_BYTE,
    STORAGE_BUFFER_HALFWORD,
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
    View,
)


def word_to_i16_emits(
    source: ValueRef, result: ValueRef
) -> tuple[EmitDescriptorOp, ...]:
    descriptor = logical_core_descriptor("spirv.op_s_convert.i32.i16")
    return (
        emit_descriptor_op(
            descriptor=descriptor,
            operands={"input": source},
            results={"dst": result},
            result_types={"dst": Scalar("i16")},
        ),
    )


def i16_to_word_emits(
    source: ValueRef, result: ValueRef
) -> tuple[EmitDescriptorOp, ...]:
    signed_to_unsigned = logical_core_descriptor("spirv.op_bitcast.i16.u16")
    widen = logical_core_descriptor("spirv.op_u_convert.u16.u32")
    unsigned_to_signed = logical_core_descriptor("spirv.op_bitcast.u32.i32")
    return (
        emit_descriptor_op(
            descriptor=signed_to_unsigned,
            operands={"input": source},
            results={"dst": ValueRef.temporary("unsigned_bits")},
            result_types={"dst": DescriptorResultType()},
        ),
        emit_descriptor_op(
            descriptor=widen,
            operands={"input": ValueRef.temporary("unsigned_bits")},
            results={"dst": ValueRef.temporary("wide_unsigned_bits")},
            result_types={"dst": DescriptorResultType()},
        ),
        emit_descriptor_op(
            descriptor=unsigned_to_signed,
            operands={"input": ValueRef.temporary("wide_unsigned_bits")},
            results={"dst": result},
            result_types={"dst": Scalar("i32")},
        ),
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
                types,
                "storage_buffer",
                scalar,
                address,
                (),
                storage_payload_load_emits(scalar, bits, result),
                (storage_payload_store_emit(scalar, value, bits),),
            )
            for types, scalar in (
                (("i16", *HALF_FLOAT_TYPES), STORAGE_BUFFER_HALFWORD),
                (("i8", *BYTE_FLOAT_TYPES), STORAGE_BUFFER_BYTE),
            )
            for address in storage_buffer_transfer_addresses(scalar)
        ),
        *(
            (
                ("bf16",),
                "workgroup",
                workgroup_scalar,
                workgroup_address_materializer(workgroup_scalar, coordinate_type),
                (workgroup_carrier_guard(workgroup_scalar.suffix),),
                i16_to_word_emits(bits, result),
                word_to_i16_emits(value, bits),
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


def _payload_conversion(
    op: Op,
    input_type: TypePattern,
    result_type: TypePattern,
    emits: tuple[EmitDescriptorOp, ...] | list[EmitDescriptorOp],
) -> DescriptorRule:
    return DescriptorRule(
        source_op=op,
        descriptor=emits[-1].descriptor,
        guards=(
            Guard.value_type("input", input_type),
            Guard.value_type("result", result_type),
            *descriptor_feature_guards(*(step.descriptor for step in emits)),
        ),
        emit=tuple(emits),
    )


def narrow_payload_conversion_rules() -> tuple[DescriptorRule | ValueAliasRule, ...]:
    """Crosses native and word carriers after direct same-width contracts."""
    source = ValueRef.operand("input")
    result = ValueRef.result("result")
    byte_payload = Scalar(("i8", *BYTE_FLOAT_TYPES))
    half_payload = Scalar(("i16", *HALF_FLOAT_TYPES))
    half_float = Scalar(HALF_FLOAT_TYPES)
    byte, half, word = Scalar("i8"), Scalar("i16"), Scalar("i32")
    bitcast, truncate = conversion.scalar_bitcast, conversion.scalar_trunci
    rules: list[DescriptorRule | ValueAliasRule] = [
        _payload_alias(bitcast, byte_payload, byte_payload),
        _payload_conversion(
            bitcast, half, half_float, i16_to_word_emits(source, result)
        ),
        _payload_conversion(
            bitcast, half_float, half, word_to_i16_emits(source, result)
        ),
    ]
    # Truncation only reinterprets the low bits. An unsigned observer needs
    # a mask even for values supplied in a full-word launch parameter.
    both_widths = Scalar(("i8", "i16"))
    rules.append(_payload_alias(truncate, word, both_widths))
    for narrow, width in ((byte, 8), (half, 16)):
        recipe = IntegerRecipe(32, 1)
        recipe.emit(
            "bitwise_and.i32",
            {"lhs": source, "rhs": recipe.constant((1 << width) - 1)},
            result=result,
        )
        rules.append(
            _payload_conversion(conversion.scalar_extui, narrow, word, recipe.emits)
        )

    # Convert whichever end of a truncation has a native register. A pair of
    # word registers already carries the low byte in the same position.
    for logical_input, logical_result, descriptor in (
        (half, byte, "s_convert.i16.i32"),
        (half, byte, "s_convert.i32.i8"),
        (Scalar("i64"), both_widths, "s_convert.i64.i32"),
    ):
        recipe = IntegerRecipe(32, 1)
        recipe.emit(descriptor, {"input": source}, result=result)
        rules.append(
            _payload_conversion(truncate, logical_input, logical_result, recipe.emits)
        )
    rules.append(_payload_alias(truncate, half, byte))

    for element in HALF_FLOAT_TYPES:
        # When only one end is native, a pair of native half lanes
        # exposes its low 16 bits in one word. This works independently
        # of Int16, Float16, and BFloat16TypeKHR.
        other = Scalar(tuple(t for t in half_payload.elements if t != element))
        recipe = IntegerRecipe(32, 1)
        recipe.import_float_bits(source, element, 16, result=result)
        rules.append(_payload_conversion(bitcast, Scalar(element), other, recipe.emits))
        recipe = IntegerRecipe(32, 1)
        recipe.export_float_bits(source, element, 16)
        rules.append(_payload_conversion(bitcast, other, Scalar(element), recipe.emits))
    rules.append(_payload_alias(bitcast, half_payload, half_payload))
    return tuple(rules)
