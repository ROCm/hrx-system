# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from loom.gen.target.arch.spirv.spirv_packet_rows import (
    _descriptor_ref_constant_name,
    _interned_payloads,
    _interned_value_types,
    _packet_rows,
    _PacketRow,
    _validate_rows,
    generate_tables,
)
from loom.target.arch.spirv.atomic import (
    ATOMIC_FLOAT_OPERATIONS,
    ATOMIC_FLOAT_SCALARS,
    ATOMIC_INTEGER_OPERATIONS,
    ATOMIC_INTEGER_SCALARS,
    ATOMIC_ORDERINGS,
    ATOMIC_SCOPES,
    ATOMIC_STORAGE_CLASSES,
    atomic_descriptor_key,
    float_atomic_descriptor_key,
)
from loom.target.arch.spirv.barrier import CONTROL_BARRIER_CASES
from loom.target.arch.spirv.builtins import (
    BUILTIN_DIMENSIONS,
    BUILTIN_INDEX_QUERIES,
    BUILTIN_SCALAR_INDEX_QUERIES,
)
from loom.target.arch.spirv.cooperative_matrix import (
    COOPERATIVE_MATRIX_ARITHMETIC,
    COOPERATIVE_MATRIX_TYPES,
    cooperative_matrix_memory_variants,
)
from loom.target.arch.spirv.descriptors import SPIRV_LOGICAL_CORE_DESCRIPTOR_SET
from loom.target.arch.spirv.extended_math import (
    COOPERATIVE_MATRIX_MATH_INSTRUCTIONS,
    EXTENDED_MATH_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector import (
    ORDINARY_VECTOR_INSTRUCTIONS,
    ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS,
    ORDINARY_VECTOR_TYPES,
    OrdinaryVectorComponentKind,
    OrdinaryVectorComponentType,
    OrdinaryVectorInstruction,
    OrdinaryVectorInstructionType,
    OrdinaryVectorType,
)
from loom.target.arch.spirv.ordinary_vector_bit_layout import (
    ORDINARY_VECTOR_BIT_LAYOUT_DIRECT_CASES,
)
from loom.target.arch.spirv.ordinary_vector_conversion import (
    ORDINARY_VECTOR_CONVERSION_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector_float import (
    FUSED_MULTIPLY_ADD_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_BINARY_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_COMPARE_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_PRESERVE_COMPARE_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector_integer import (
    INTEGER_BIT_COUNT_INSTRUCTIONS,
    INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS,
    INTEGER_DOT_INSTRUCTIONS,
    ORDINARY_VECTOR_INTEGER_INSTRUCTIONS,
)
from loom.target.arch.spirv.scalar_alu import (
    BOOLEAN_BINARY_OPERATIONS,
    BOOLEAN_CONSTANTS,
    FLOAT_COMPARE_PREDICATES,
    FLOAT_COMPARE_TYPES,
    INTEGER_BITWISE_BINARY_OPERATIONS,
    INTEGER_SCALAR_ALU_TYPE_PAIRS,
    ORDERED_CLAMP_COMPARE_PREDICATES,
    SIGNED_INTEGER_COMPARE_PREDICATES,
    UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES,
    float_preservation_feature_bits,
)
from loom.target.arch.spirv.scalar_constant import FLOAT_CONSTANT_TYPES
from loom.target.arch.spirv.scalar_memory import (
    PACKED_STORAGE_BUFFER_VECTORS,
    STORAGE_BUFFER_SCALARS,
    STORAGE_BUFFER_TRANSFERS,
    STORAGE_PAYLOAD_VECTORS,
    StorageBufferVector,
    storage_payload_conversions,
)
from loom.target.arch.spirv.subgroup import (
    SPIRV_SUBGROUP_ARITHMETIC,
    SPIRV_SUBGROUP_BALLOT_BIT_EXTRACT_INSTRUCTION,
    SPIRV_SUBGROUP_SHUFFLES,
)
from loom.target.low_descriptors import Descriptor, ImmediateFlag, ImmediateKind


def _expect_row_validation_error(rows: tuple[_PacketRow, ...], expected_message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        _validate_rows(rows, SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors)


def _row_index(rows: tuple[_PacketRow, ...], descriptor_key: str) -> int:
    for index, row in enumerate(rows):
        if row.descriptor_key == descriptor_key:
            return index
    raise AssertionError(f"missing packet-row fixture '{descriptor_key}'")


def _packet_row(descriptor_key: str) -> _PacketRow:
    rows = _packet_rows()
    return rows[_row_index(rows, descriptor_key)]


@pytest.mark.parametrize("suffix", ["ballot.v4u32", "any.bool", "all.bool"])
def test_subgroup_predicate_rows_carry_the_subgroup_execution_scope(suffix: str) -> None:
    row = _packet_row(f"spirv.op_group_non_uniform_{suffix}")
    assert row.form == "LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_UNARY"
    assert row.result_count == 1
    assert row.group_operation_scope == "LOOM_SPIRV_SCOPE_SUBGROUP"
    assert row.payload_initializer() == "{ .group_non_uniform = { .execution_scope = LOOM_SPIRV_SCOPE_SUBGROUP, } }"


def test_generation_emits_the_complete_control_barrier_family() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows() if row.descriptor_key.startswith("spirv.op_control_barrier.")}
    assert set(rows) == {case.descriptor_key for case in CONTROL_BARRIER_CASES}
    for case in CONTROL_BARRIER_CASES:
        row = rows[case.descriptor_key]
        assert row.opcode == "LOOM_SPIRV_OP_CONTROL_BARRIER"
        assert row.form == "LOOM_SPIRV_PACKET_FORM_CONTROL_BARRIER"
        assert row.execution_scope == case.scope.execution_scope
        assert row.memory_scope == case.scope.memory_scope
        assert row.memory_semantics == case.memory_semantics


def test_subgroup_arithmetic_retains_group_mode_and_cluster_operand() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    for arithmetic in SPIRV_SUBGROUP_ARITHMETIC:
        instruction = arithmetic.instruction
        row = rows[instruction.key]
        assert row.form == "LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_ARITHMETIC"
        assert row.group_operation == instruction.group_operation
        assert row.group_operation_scope == "LOOM_SPIRV_SCOPE_SUBGROUP"
        assert row.immediate_count == int(instruction.clustered)
        assert row.result_count == 1
        assert row.operand_types == (row.result_type,)


def test_subgroup_shuffle_rows_retain_both_typed_operands() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    for shuffle in SPIRV_SUBGROUP_SHUFFLES:
        instruction = shuffle.instruction
        row = rows[instruction.key]
        assert row.form == "LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_BINARY"
        assert row.group_operation_scope == "LOOM_SPIRV_SCOPE_SUBGROUP"
        assert row.group_operation is None
        assert row.immediate_count == 0
        assert row.result_count == 1
        assert len(row.operand_types) == 2
        assert row.operand_types[0] == row.result_type
        assert "SCALAR_TYPE_U32" in row.operand_types[1]


def test_subgroup_ballot_bit_extract_retains_mask_and_lane_operands() -> None:
    row = _packet_row(SPIRV_SUBGROUP_BALLOT_BIT_EXTRACT_INSTRUCTION.key)
    assert row.form == "LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_BINARY"
    assert row.group_operation_scope == "LOOM_SPIRV_SCOPE_SUBGROUP"
    assert row.group_operation is None
    assert row.immediate_count == 0
    assert row.result_count == 1
    instruction = SPIRV_SUBGROUP_BALLOT_BIT_EXTRACT_INSTRUCTION
    assert row.result_type == _expected_ordinary_vector_value(instruction.result_type)
    assert row.operand_types == tuple(_expected_ordinary_vector_value(operand_type) for operand_type in instruction.operand_types)


def _packet_value_types(row: _PacketRow) -> tuple[str, ...]:
    return ((row.result_type,) if row.result_type is not None else ()) + row.operand_types


@pytest.mark.parametrize("change", ["missing", "extra", "unknown"])
def test_packet_result_arity_is_owned_by_its_type(change: str) -> None:
    rows = _packet_rows()
    has_result = change != "extra"
    index = next(index for index, row in enumerate(rows) if bool(row.result_count) == has_result)
    row = rows[index]
    value_types, value_type_refs = _interned_value_types(rows)
    _, payload_refs = _interned_payloads(rows)
    assert row.result_count == int(has_result)
    rendered = row.render(value_type_refs, payload_refs[index])
    assert ".result_count" not in rendered
    result_type_ref = value_type_refs[row.result_type] if has_result else 0
    assert bool(result_type_ref) == has_result
    assert f".result_type_ref = {result_type_ref}," in rendered

    mismatched_type = {
        "missing": None,
        "extra": next(row.result_type for row in rows if row.result_count),
        "unknown": value_types[0],
    }[change]
    _expect_row_validation_error(
        (*rows[:index], replace(row, result_type=mismatched_type), *rows[index + 1 :]),
        "packet result type must match descriptor result count",
    )


def _atomic_model_row(rows, attribute: str, value: str):
    return next(row for row in rows if getattr(row, attribute) == value)


@pytest.mark.parametrize("change", ["missing", "extra", "default", "ordinal"])
def test_validation_requires_direct_integer_immediate(change: str) -> None:
    descriptors = SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors
    descriptor = next(descriptor for descriptor in descriptors if descriptor.key == "spirv.op_constant.i32")
    immediate = descriptor.immediates[0]
    immediates = {
        "missing": (),
        "extra": (immediate, replace(immediate, field_name="extra")),
        "default": (replace(immediate, flags=(ImmediateFlag.DEFAULT_VALUE,)),),
        "ordinal": (replace(immediate, kind=ImmediateKind.ORDINAL),),
    }[change]
    descriptors = tuple(replace(row, immediates=immediates) if row.key == descriptor.key else row for row in descriptors)
    with pytest.raises(ValueError, match="emission requires one required integer immediate"):
        _validate_rows(_packet_rows(), descriptors)


def test_validation_rejects_duplicate_packet_descriptor_keys() -> None:
    rows = _packet_rows()
    i32_constant_index = _row_index(rows, "spirv.op_constant.i32")

    _expect_row_validation_error(
        (*rows, rows[i32_constant_index]),
        "SPIR-V packet descriptor keys must be unique: spirv.op_constant.i32",
    )


def test_validation_rejects_packet_rows_without_descriptors() -> None:
    rows = _packet_rows()
    rows_with_unknown_descriptor = (
        replace(rows[0], descriptor_key="spirv.op_missing.test"),
        *rows[1:],
    )

    _expect_row_validation_error(
        rows_with_unknown_descriptor,
        "SPIR-V packet rows reference missing descriptors: spirv.op_missing.test",
    )


def test_validation_rejects_descriptors_without_packet_rows() -> None:
    rows = _packet_rows()
    i32_constant_index = _row_index(rows, "spirv.op_constant.i32")
    rows_without_i32_constant = (
        *rows[:i32_constant_index],
        *rows[i32_constant_index + 1 :],
    )

    _expect_row_validation_error(
        rows_without_i32_constant,
        "SPIR-V descriptors are missing packet rows: spirv.op_constant.i32",
    )


def test_validation_rejects_rows_exceeding_packet_operand_maximum() -> None:
    rows = _packet_rows()
    rows_with_five_operands = (
        replace(rows[0], operand_types=("value",) * 5),
        *rows[1:],
    )

    _expect_row_validation_error(
        rows_with_five_operands,
        "SPIR-V packet rows exceed the 4-operand maximum: spirv.op_constant_false.bool",
    )


def test_validation_rejects_heterogeneous_four_operand_types() -> None:
    rows = _packet_rows()
    rows_with_unencodable_types = (
        replace(rows[0], operand_types=("first", "second", "third", "fourth")),
        *rows[1:],
    )

    _expect_row_validation_error(
        rows_with_unencodable_types,
        "SPIR-V packet rows exceed the operand-type capacity without a repeated type: spirv.op_constant_false.bool",
    )


def _generated_row(tables: str, descriptor_key: str) -> str:
    marker = f"[{_descriptor_ref_constant_name(descriptor_key)}] ="
    start = tables.index(marker)
    end = tables.index("\n        },", start)
    return tables[start:end]


def _descriptor(descriptor_key: str) -> Descriptor:
    for descriptor in SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors:
        if descriptor.key == descriptor_key:
            return descriptor
    raise AssertionError(f"missing descriptor fixture '{descriptor_key}'")


def test_generation_emits_scalar_memory_packet_rows() -> None:
    tables = generate_tables()

    for scalar in STORAGE_BUFFER_SCALARS:
        suffix = scalar.suffix.upper()
        assert f"SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_PTR_ACCESS_CHAIN_STORAGE_BUFFER_{suffix}_BYTE_OFFSET" in tables
        assert f"SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_LOAD_STORAGE_BUFFER_{suffix}" in tables
        assert f"SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_STORE_STORAGE_BUFFER_{suffix}" in tables
        assert scalar.scalar_enum in tables
        assert f".memory_alignment = {scalar.byte_width}" in tables

    assert "LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS" in tables
    assert "LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER" in tables


def test_storage_alignment_promises_start_at_the_component_width() -> None:
    for packet in STORAGE_BUFFER_TRANSFERS:
        component = packet.component if isinstance(packet, StorageBufferVector) else packet
        for operation in ("load", "store"):
            key = f"spirv.op_{operation}.storage_buffer.{packet.suffix}"
            row = _packet_row(key)
            (alignment,) = _descriptor(key).immediates
            assert row.memory_alignment == 1 << alignment.default_value == component.byte_width
            assert alignment.signed_min == alignment.default_value
            assert alignment.unsigned_max == 31


def test_packed_memory_alignment_follows_the_component() -> None:
    assert {packet.suffix for packet in PACKED_STORAGE_BUFFER_VECTORS} == {
        "v2i8",
        "v4i8",
        "v2i16",
        "v4i16",
        "v2i32",
    }
    for packet in (*PACKED_STORAGE_BUFFER_VECTORS, *STORAGE_PAYLOAD_VECTORS):
        pointer = _packet_row(f"spirv.op_ptr_access_chain.storage_buffer.{packet.suffix}.byte_offset").result_type
        assert "LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER" in pointer
        assert f".lane_count = {packet.lane_count}" in pointer
        assert packet.scalar_enum in pointer
        load = _packet_row(f"spirv.op_load.storage_buffer.{packet.suffix}")
        store = _packet_row(f"spirv.op_store.storage_buffer.{packet.suffix}")
        assert load.operand_types == (pointer,)
        assert store.operand_types == (pointer, load.result_type)
        assert "LOOM_SPIRV_VALUE_CLASS_VECTOR" in load.result_type
        assert f".lane_count = {packet.lane_count}" in load.result_type
        if packet in STORAGE_PAYLOAD_VECTORS:
            assert "LOOM_SPIRV_SCALAR_TYPE_S32" in load.result_type
        else:
            assert packet.scalar_enum in load.result_type
        assert load.memory_alignment == store.memory_alignment == packet.component.byte_width
        for operation in ("load", "store"):
            descriptor = _descriptor(f"spirv.op_{operation}.storage_buffer.{packet.suffix}")
            assert descriptor.effects[0].width_bits == packet.byte_width * 8


def test_storage_payload_conversions_match_the_transfer_and_register_types() -> None:
    for source, target in storage_payload_conversions():
        conversion = _packet_row(f"spirv.op_u_convert.storage_buffer.{source.suffix}.{target.suffix}")
        if source.suffix in ("u8", "u16"):
            load = _packet_row(f"spirv.op_load.storage_buffer.{source.suffix}")
            assert conversion.operand_types == (load.result_type,)
        assert source.scalar_enum in conversion.operand_types[0]
        assert target.scalar_enum in conversion.result_type
        if target.suffix in ("u8", "u16"):
            store = _packet_row(f"spirv.op_store.storage_buffer.{target.suffix}")
            assert conversion.result_type == store.operand_types[1]


def test_generation_emits_complete_float_constant_packet_rows() -> None:
    for scalar in FLOAT_CONSTANT_TYPES:
        row = _packet_row(f"spirv.op_constant.{scalar.suffix}")
        assert row.form == "LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT"
        assert scalar.scalar_enum in row.result_type
        assert row.literal_word_count == scalar.literal_word_count

        descriptor = _descriptor(f"spirv.op_constant.{scalar.suffix}")
        assert descriptor.feature_mask_words == ((scalar.feature_bits,) if scalar.feature_bits else ())


def test_cooperative_matrix_memory_packets_preserve_runtime_stride() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    for matrix_type in COOPERATIVE_MATRIX_TYPES:
        scalar = matrix_type.scalar
        for operation in ("load", "store"):
            for memory in cooperative_matrix_memory_variants(scalar):
                is_load = operation == "load"
                row = rows[matrix_type.memory_key(operation, memory)]
                assert row.opcode == ("LOOM_SPIRV_OP_COOPERATIVE_MATRIX_LOAD_KHR" if is_load else "LOOM_SPIRV_OP_COOPERATIVE_MATRIX_STORE_KHR")
                assert row.form == ("LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_LOAD" if is_load else "LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_STORE")
                assert len(row.operand_types) == (2 if is_load else 3)
                pointer_class = "PTR_WORKGROUP" if memory.space == "workgroup" else "PTR_PHYSICAL_STORAGE_BUFFER"
                assert f"LOOM_SPIRV_VALUE_CLASS_{pointer_class}" in row.operand_types[0]
                assert memory.carrier.scalar_enum in row.operand_types[0]
                value_type = row.result_type if is_load else row.operand_types[1]
                assert "LOOM_SPIRV_VALUE_CLASS_COOPERATIVE_MATRIX" in value_type
                assert scalar.scalar_enum in value_type
                assert matrix_type.use_c_expression in value_type
                assert "LOOM_SPIRV_VALUE_CLASS_SCALAR" in row.operand_types[-1]
                assert "LOOM_SPIRV_SCALAR_TYPE_U32" in row.operand_types[-1]
                assert row.memory_alignment == 16
                assert row.immediate_count == 1


def test_cooperative_constructors_use_one_exact_scalar_component() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    for value in COOPERATIVE_MATRIX_TYPES:
        row = rows[value.constructor_key]
        assert row.form == "LOOM_SPIRV_PACKET_FORM_COMPOSITE_CONSTRUCT"
        assert row.opcode == "LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT"
        assert len(row.operand_types) == 1
        assert "LOOM_SPIRV_VALUE_CLASS_SCALAR" in row.operand_types[0]
        assert value.scalar.scalar_enum in row.operand_types[0]
        assert "LOOM_SPIRV_VALUE_CLASS_COOPERATIVE_MATRIX" in row.result_type
        assert value.scalar.scalar_enum in row.result_type
        assert value.use_c_expression in row.result_type


def test_integer_matrix_packets_keep_independent_signs_and_saturation() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    # A, B, C, and Result use independent signed-component bits in SPIR-V.
    interpretations = (
        ("s8", "s32", ("S8", "S8", "S32"), ("A", "B", "C", "RESULT")),
        ("s8", "u32", ("S8", "S8", "U32"), ("A", "B")),
        ("s8_u8", "s32", ("S8", "U8", "S32"), ("A", "C", "RESULT")),
        ("s8_u8", "u32", ("S8", "U8", "U32"), ("A",)),
        ("u8_s8", "s32", ("U8", "S8", "S32"), ("B", "C", "RESULT")),
        ("u8_s8", "u32", ("U8", "S8", "U32"), ("B",)),
        ("u8", "s32", ("U8", "U8", "S32"), ("C", "RESULT")),
        ("u8", "u32", ("U8", "U8", "U32"), ()),
    )
    for element, accumulator, types, signed_roles in interpretations:
        for reduction in (16, 32):
            for saturating in (False, True):
                mode = ".saturating" if saturating else ""
                key = f"spirv.op_cooperative_matrix_mul_add_khr.{element}.m16n16k{reduction}.{accumulator}.subgroup{mode}"
                row = rows[key]
                flags = [f"LOOM_SPIRV_COOPERATIVE_MATRIX_OPERANDS_MATRIX_{role}_SIGNED_COMPONENTS_KHR_MASK" for role in signed_roles]
                if saturating:
                    flags.append("LOOM_SPIRV_COOPERATIVE_MATRIX_OPERANDS_SATURATING_ACCUMULATION_KHR_MASK")
                assert row.cooperative_matrix_operands == (" | ".join(flags) or None)
                for value, scalar in zip(row.operand_types, types, strict=True):
                    assert f".scalar_type = LOOM_SPIRV_SCALAR_TYPE_{scalar}," in value
                assert row.result_type == row.operand_types[2]


def test_generation_offsets_storage_buffer_address_before_pointer_conversion() -> None:
    access_row = _packet_row("spirv.op_ptr_access_chain.storage_buffer.f32.byte_offset")
    assert access_row.opcode == "LOOM_SPIRV_OP_CONVERT_U_TO_PTR"
    assert access_row.form == "LOOM_SPIRV_PACKET_FORM_PHYSICAL_ADDRESS"
    assert "LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER" in access_row.result_type
    assert "LOOM_SPIRV_SCALAR_TYPE_F32" in access_row.result_type
    assert "LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS" in access_row.operand_types[0]


@pytest.mark.parametrize("space", ["workgroup", "function"])
def test_logical_byte_coordinates_preserve_width_until_element_conversion(space: str) -> None:
    for scalar in STORAGE_BUFFER_SCALARS:
        byte_row = _packet_row(f"spirv.op_access_chain.{space}.{scalar.suffix}.byte_offset")
        index_row = _packet_row(f"spirv.op_access_chain.{space}.{scalar.suffix}.element_index")
        assert byte_row.result_type == index_row.result_type
        assert byte_row.operand_types[0] == index_row.operand_types[0]
        assert f"LOOM_SPIRV_VALUE_CLASS_PTR_{space.upper()}_ARRAY" in byte_row.operand_types[0]
        assert "LOOM_SPIRV_VALUE_CLASS_OFFSET64" in byte_row.operand_types[1]
        assert 1 << byte_row.coordinate_byte_shift == scalar.byte_width
        assert index_row.coordinate_byte_shift == 0
        load = _packet_row(f"spirv.op_load.{space}.{scalar.suffix}")
        store = _packet_row(f"spirv.op_store.{space}.{scalar.suffix}")
        assert load.operand_types[0] == byte_row.result_type
        assert store.operand_types == (byte_row.result_type, load.result_type)


def test_generation_emits_coordinate_arithmetic_packet_rows() -> None:
    tables = generate_tables()

    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_ISUB_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_FADD_F32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_FMUL_F64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SDIV_I16" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SREM_I64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_UDIV_U32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_UMOD_U64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_IMUL_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_IMUL_ADD_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SHIFT_LEFT_LOGICAL_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_ISUB_OFFSET64" in tables
    assert "LOOM_SPIRV_PACKET_FORM_INTEGER_MUL_ADD" in tables


def test_generation_emits_complete_integer_boolean_packet_matrix() -> None:
    assert tuple(
        (
            row.source_type,
            row.bit_width,
            row.signed.suffix,
            row.signed.scalar_enum,
            row.signed.feature_atoms,
            row.unsigned.suffix,
            row.unsigned.scalar_enum,
            row.unsigned.feature_atoms,
        )
        for row in INTEGER_SCALAR_ALU_TYPE_PAIRS
    ) == (
        ("i8", 8, "i8", "LOOM_SPIRV_SCALAR_TYPE_S8", ("int8",), "u8", "LOOM_SPIRV_SCALAR_TYPE_U8", ("int8",)),
        ("i16", 16, "i16", "LOOM_SPIRV_SCALAR_TYPE_S16", ("int16",), "u16", "LOOM_SPIRV_SCALAR_TYPE_U16", ("int16",)),
        ("i32", 32, "i32", "LOOM_SPIRV_SCALAR_TYPE_S32", (), "u32", "LOOM_SPIRV_SCALAR_TYPE_U32", ()),
        ("i64", 64, "i64", "LOOM_SPIRV_SCALAR_TYPE_S64", ("int64",), "u64", "LOOM_SPIRV_SCALAR_TYPE_U64", ("int64",)),
    )
    assert tuple(
        (
            row.source_op_key,
            row.descriptor_suffix,
            row.mnemonic,
            row.opcode,
        )
        for row in INTEGER_BITWISE_BINARY_OPERATIONS
    ) == (
        ("andi", "bitwise_and", "OpBitwiseAnd", "LOOM_SPIRV_OP_BITWISE_AND"),
        ("ori", "bitwise_or", "OpBitwiseOr", "LOOM_SPIRV_OP_BITWISE_OR"),
        ("xori", "bitwise_xor", "OpBitwiseXor", "LOOM_SPIRV_OP_BITWISE_XOR"),
        ("shli", "shift_left_logical", "OpShiftLeftLogical", "LOOM_SPIRV_OP_SHIFT_LEFT_LOGICAL"),
        ("shrsi", "shift_right_arithmetic", "OpShiftRightArithmetic", "LOOM_SPIRV_OP_SHIFT_RIGHT_ARITHMETIC"),
        ("shrui", "shift_right_logical", "OpShiftRightLogical", "LOOM_SPIRV_OP_SHIFT_RIGHT_LOGICAL"),
    )
    assert tuple(
        (
            row.source_op_key,
            row.descriptor_suffix,
            row.mnemonic,
            row.opcode,
        )
        for row in BOOLEAN_BINARY_OPERATIONS
    ) == (
        ("andi", "logical_and", "OpLogicalAnd", "LOOM_SPIRV_OP_LOGICAL_AND"),
        ("ori", "logical_or", "OpLogicalOr", "LOOM_SPIRV_OP_LOGICAL_OR"),
        ("xori", "logical_not_equal", "OpLogicalNotEqual", "LOOM_SPIRV_OP_LOGICAL_NOT_EQUAL"),
    )
    assert tuple((row.value, row.descriptor_suffix, row.mnemonic, row.opcode) for row in BOOLEAN_CONSTANTS) == (
        (0, "false", "OpConstantFalse", "LOOM_SPIRV_OP_CONSTANT_FALSE"),
        (1, "true", "OpConstantTrue", "LOOM_SPIRV_OP_CONSTANT_TRUE"),
    )

    for constant in BOOLEAN_CONSTANTS:
        descriptor_key = f"spirv.op_constant_{constant.descriptor_suffix}.bool"
        row = _packet_row(descriptor_key)
        assert row.opcode == constant.opcode
        assert row.form == "LOOM_SPIRV_PACKET_FORM_BOOLEAN_CONSTANT"
        assert "LOOM_SPIRV_VALUE_CLASS_BOOL" in row.result_type
        descriptor = _descriptor(descriptor_key)
        assert descriptor.mnemonic == f"{constant.mnemonic}.bool"
        assert descriptor.feature_mask_words == ()

    for operation in BOOLEAN_BINARY_OPERATIONS:
        descriptor_key = f"spirv.op_{operation.descriptor_suffix}.bool"
        row = _packet_row(descriptor_key)
        assert row.opcode == operation.opcode
        assert sum("LOOM_SPIRV_VALUE_CLASS_BOOL" in value_type for value_type in _packet_value_types(row)) == 3
        descriptor = _descriptor(descriptor_key)
        assert descriptor.mnemonic == f"{operation.mnemonic}.bool"
        assert descriptor.feature_mask_words == ()

    for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS:
        signed = scalar_pair.signed
        expected_feature_mask = (signed.feature_bits,) if signed.feature_bits else ()
        constant_descriptor_key = f"spirv.op_constant.{signed.suffix}"
        constant_row = _packet_row(constant_descriptor_key)
        assert signed.scalar_enum in constant_row.result_type
        assert constant_row.literal_word_count == scalar_pair.literal_word_count
        constant_descriptor = _descriptor(constant_descriptor_key)
        assert constant_descriptor.mnemonic == f"OpConstant.{signed.suffix}"
        assert constant_descriptor.feature_mask_words == expected_feature_mask
        assert len(constant_descriptor.immediates) == 1
        constant_immediate = constant_descriptor.immediates[0]
        assert constant_immediate.field_name == f"{scalar_pair.source_type}_value"
        assert constant_immediate.bit_width == scalar_pair.bit_width
        assert constant_immediate.signed_min == scalar_pair.signed_minimum
        assert constant_immediate.unsigned_max == scalar_pair.signed_maximum

        for operation in INTEGER_BITWISE_BINARY_OPERATIONS:
            descriptor_key = f"spirv.op_{operation.descriptor_suffix}.{signed.suffix}"
            operation_row = _packet_row(descriptor_key)
            assert operation_row.opcode == operation.opcode
            assert sum(signed.scalar_enum in value_type for value_type in _packet_value_types(operation_row)) == 3
            descriptor = _descriptor(descriptor_key)
            expected_mnemonic = operation.mnemonic if signed.suffix == "i32" else f"{operation.mnemonic}.{signed.suffix}"
            assert descriptor.mnemonic == expected_mnemonic
            assert descriptor.feature_mask_words == expected_feature_mask

        for predicate in SIGNED_INTEGER_COMPARE_PREDICATES:
            descriptor_key = f"spirv.op_{predicate.descriptor_suffix}.{signed.suffix}"
            compare_row = _packet_row(descriptor_key)
            assert compare_row.opcode == predicate.opcode
            assert sum(signed.scalar_enum in value_type for value_type in _packet_value_types(compare_row)) == 2
            descriptor = _descriptor(descriptor_key)
            assert descriptor.feature_mask_words == expected_feature_mask

        for predicate in UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES:
            descriptor_key = f"spirv.op_{predicate.descriptor_suffix}.{scalar_pair.unsigned.suffix}"
            compare_row = _packet_row(descriptor_key)
            assert compare_row.opcode == predicate.opcode
            assert sum(scalar_pair.unsigned.scalar_enum in value_type for value_type in _packet_value_types(compare_row)) == 2
            descriptor = _descriptor(descriptor_key)
            assert descriptor.feature_mask_words == expected_feature_mask

        for scalar in (scalar_pair.signed, scalar_pair.unsigned):
            select_descriptor_key = f"spirv.op_select.{scalar.suffix}"
            select_row = _packet_row(select_descriptor_key)
            assert sum(scalar.scalar_enum in value_type for value_type in _packet_value_types(select_row)) == 3
            select_descriptor = _descriptor(select_descriptor_key)
            assert select_descriptor.feature_mask_words == expected_feature_mask

    for scalar in FLOAT_COMPARE_TYPES:
        expected_feature_mask = (scalar.feature_bits,) if scalar.feature_bits else ()
        for predicate in FLOAT_COMPARE_PREDICATES:
            descriptor_key = f"spirv.op_{predicate.descriptor_suffix}.{scalar.suffix}"
            compare_row = _packet_row(descriptor_key)
            assert compare_row.opcode == predicate.opcode
            assert sum(scalar.scalar_enum in value_type for value_type in _packet_value_types(compare_row)) == 2
            descriptor = _descriptor(descriptor_key)
            assert descriptor.feature_mask_words == expected_feature_mask

        preserving_feature_mask = (float_preservation_feature_bits(scalar),)
        for predicate in ORDERED_CLAMP_COMPARE_PREDICATES:
            descriptor_key = f"spirv.op_{predicate.descriptor_suffix}.preserve.{scalar.suffix}"
            compare_row = _packet_row(descriptor_key)
            assert compare_row.opcode == predicate.opcode
            assert sum(scalar.scalar_enum in value_type for value_type in _packet_value_types(compare_row)) == 2
            descriptor = _descriptor(descriptor_key)
            assert descriptor.feature_mask_words == preserving_feature_mask

    bool_select_row = _packet_row("spirv.op_select.bool")
    assert sum("LOOM_SPIRV_VALUE_CLASS_BOOL" in value_type for value_type in _packet_value_types(bool_select_row)) == 4
    assert _descriptor("spirv.op_select.bool").feature_mask_words == ()


def test_generation_emits_compare_and_select_rows() -> None:
    tables = generate_tables()

    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_S_LESS_THAN_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_S_GREATER_THAN_I64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_U_LESS_THAN_U8" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_U_LESS_THAN_EQUAL_OFFSET64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_F_ORD_LESS_THAN_F32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_F_UNORD_NOT_EQUAL_F64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_ORDERED_" not in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_UNORDERED_" not in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SELECT_F32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SELECT_I64" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SELECT_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_SELECT_OFFSET64" in tables
    assert "LOOM_SPIRV_VALUE_CLASS_BOOL" in tables
    assert "LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE" in tables
    assert "LOOM_SPIRV_PACKET_FORM_SELECT" in tables


def test_generation_emits_complete_index_numeric_primitives() -> None:
    coordinate_copy = _packet_row("spirv.op_copy_object.i32")
    assert coordinate_copy.opcode == "LOOM_SPIRV_OP_COPY_OBJECT"
    assert sum("LOOM_SPIRV_SCALAR_TYPE_S32" in value_type for value_type in _packet_value_types(coordinate_copy)) == 2

    offset_multiply = _packet_row("spirv.op_imul.offset64")
    assert offset_multiply.opcode == "LOOM_SPIRV_OP_I_MUL"
    assert sum("LOOM_SPIRV_SCALAR_TYPE_U64" in value_type for value_type in _packet_value_types(offset_multiply)) == 3

    bit_count = _packet_row("spirv.op_bit_count.i32")
    assert bit_count.opcode == "LOOM_SPIRV_OP_BIT_COUNT"
    assert sum("LOOM_SPIRV_SCALAR_TYPE_S32" in value_type for value_type in _packet_value_types(bit_count)) == 2


def test_generation_emits_scalar_conversion_rows() -> None:
    tables = generate_tables()

    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_S_CONVERT_I8_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_S_CONVERT_I64_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_CONVERT_S_TO_F_I16_F32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_CONVERT_F_TO_S_F32_I16" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_U_CONVERT_U8_U32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_CONVERT_U_TO_F_U16_F32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_CONVERT_F_TO_U_F32_U16" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_BITCAST_I32_U32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_BITCAST_U32_I32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_F_CONVERT_F16_F32" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_F_CONVERT_F32_F16" in tables
    assert "SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_BITCAST_I32_F32" in tables
    assert "LOOM_SPIRV_PACKET_FORM_UNARY_TYPED" in tables


def test_signed_address_conversions_preserve_source_width_and_signedness() -> None:
    for suffix, scalar in (("i8", "S8"), ("i16", "S16"), ("i32", "S32")):
        row = _packet_row(f"spirv.op_s_convert.{suffix}.offset64")
        assert row.opcode == "LOOM_SPIRV_OP_S_CONVERT"
        assert row.form == "LOOM_SPIRV_PACKET_FORM_UNARY_TYPED"
        assert "LOOM_SPIRV_VALUE_CLASS_OFFSET64" in row.result_type
        assert f"LOOM_SPIRV_SCALAR_TYPE_{scalar}" in row.operand_types[0]


def test_generation_emits_complete_ordinary_vector_structural_matrix() -> None:
    tables = generate_tables()
    packet_rows_by_key = {row.descriptor_key: row for row in _packet_rows() if row.descriptor_key in {instruction.key for instruction in ORDINARY_VECTOR_INSTRUCTIONS}}

    assert len(ORDINARY_VECTOR_TYPES) == 30
    assert len(ORDINARY_VECTOR_INSTRUCTIONS) == 180
    assert len(packet_rows_by_key) == len(ORDINARY_VECTOR_INSTRUCTIONS)
    assert ('static_assert(LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT == 4, "generated packet operand maximum");') in tables
    assert ('static_assert(LOOM_SPIRV_PACKET_OPERAND_TYPE_CAPACITY == 3, "generated packet operand-type capacity");') in tables
    assert ('static_assert(LOOM_SPIRV_PACKET_VECTOR_SHUFFLE_MAX_RESULT_LANES == 4, "generated vector shuffle result-lane maximum");') in tables
    assert "operand_type_count" not in tables

    for vector_type in ORDINARY_VECTOR_TYPES:
        component_type = vector_type.component_type
        construct_key = f"spirv.op_composite_construct.{vector_type.suffix}"
        extract_key = f"spirv.op_composite_extract.{vector_type.suffix}.{component_type.suffix}"
        insert_key = f"spirv.op_composite_insert.{component_type.suffix}.{vector_type.suffix}"
        dynamic_extract_key = f"spirv.op_vector_extract_dynamic.{vector_type.suffix}.{component_type.suffix}"
        dynamic_insert_key = f"spirv.op_vector_insert_dynamic.{component_type.suffix}.{vector_type.suffix}"
        select_key = f"spirv.op_select.{vector_type.suffix}"

        construct = packet_rows_by_key[construct_key]
        assert construct.opcode == "LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT"
        assert construct.form == "LOOM_SPIRV_PACKET_FORM_COMPOSITE_CONSTRUCT"
        assert component_type.vector_value_class in construct.result_type
        assert component_type.scalar_value_class in construct.operand_types[0]
        assert f".lane_count = {vector_type.lane_count}" in construct.result_type
        assert len(construct.operand_types) == vector_type.lane_count

        extract = _generated_row(tables, extract_key)
        assert "LOOM_SPIRV_OP_COMPOSITE_EXTRACT" in extract
        assert "LOOM_SPIRV_PACKET_FORM_COMPOSITE_EXTRACT" in extract
        assert ".operand_count = 1" in extract

        insert = _generated_row(tables, insert_key)
        assert "LOOM_SPIRV_OP_COMPOSITE_INSERT" in insert
        assert "LOOM_SPIRV_PACKET_FORM_COMPOSITE_INSERT" in insert
        assert ".operand_count = 2" in insert

        dynamic_extract = packet_rows_by_key[dynamic_extract_key]
        assert dynamic_extract.opcode == "LOOM_SPIRV_OP_VECTOR_EXTRACT_DYNAMIC"
        assert dynamic_extract.form == "LOOM_SPIRV_PACKET_FORM_TYPED"
        assert dynamic_extract.result_type == _expected_ordinary_vector_value(component_type)
        assert dynamic_extract.operand_types == (
            _expected_ordinary_vector_value(vector_type),
            "{.value_class = LOOM_SPIRV_VALUE_CLASS_SCALAR, .scalar_type = LOOM_SPIRV_SCALAR_TYPE_S32}",
        )

        dynamic_insert = packet_rows_by_key[dynamic_insert_key]
        assert dynamic_insert.opcode == "LOOM_SPIRV_OP_VECTOR_INSERT_DYNAMIC"
        assert dynamic_insert.form == "LOOM_SPIRV_PACKET_FORM_TYPED"
        assert dynamic_insert.result_type == _expected_ordinary_vector_value(vector_type)
        assert dynamic_insert.operand_types == (
            _expected_ordinary_vector_value(vector_type),
            _expected_ordinary_vector_value(component_type),
            "{.value_class = LOOM_SPIRV_VALUE_CLASS_SCALAR, .scalar_type = LOOM_SPIRV_SCALAR_TYPE_S32}",
        )

        select = packet_rows_by_key[select_key]
        assert select.opcode == "LOOM_SPIRV_OP_SELECT"
        assert select.form == "LOOM_SPIRV_PACKET_FORM_SELECT"
        assert "LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR" in select.operand_types[0]
        assert len(select.operand_types) == 3

        expected_features = (component_type.feature_bits,) if component_type.feature_bits else ()
        for descriptor_key in (
            construct_key,
            extract_key,
            insert_key,
            dynamic_extract_key,
            dynamic_insert_key,
            select_key,
        ):
            assert _descriptor(descriptor_key).feature_mask_words == expected_features

        component_index_maximum = vector_type.lane_count - 1
        for descriptor_key in (extract_key, insert_key):
            descriptor = _descriptor(descriptor_key)
            assert len(descriptor.immediates) == 1
            assert descriptor.immediates[0].unsigned_max == component_index_maximum

        if component_type.kind == OrdinaryVectorComponentKind.OFFSET:
            construct_registers = tuple(operand.reg_alts[0].reg_class for operand in _descriptor(construct_key).operands)
            extract_registers = tuple(operand.reg_alts[0].reg_class for operand in _descriptor(extract_key).operands)
            insert_registers = tuple(operand.reg_alts[0].reg_class for operand in _descriptor(insert_key).operands)
            assert construct_registers == (
                "spirv.id",
                *(("spirv.offset64",) * vector_type.lane_count),
            )
            assert extract_registers == ("spirv.offset64", "spirv.id")
            assert insert_registers == (
                "spirv.id",
                "spirv.offset64",
                "spirv.id",
            )


def test_generation_emits_complete_ordinary_vector_shuffle_matrix() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows() if row.descriptor_key in {instruction.key for instruction in ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS}}
    assert len(rows) == len(ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS)

    for instruction in ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS:
        row = rows[instruction.key]
        assert row.opcode == instruction.opcode
        assert row.form == instruction.packet_form
        assert row.result_type == _expected_ordinary_vector_value(instruction.result_type)
        assert row.operand_types == (
            _expected_ordinary_vector_value(instruction.source0_type),
            _expected_ordinary_vector_value(instruction.source1_type),
        )
        assert row.immediate_count == instruction.result_type.lane_count


def _expected_ordinary_vector_value(
    value_type: OrdinaryVectorInstructionType,
) -> str:
    if isinstance(value_type, OrdinaryVectorType):
        component_type = value_type.component_type
        return f"{{.value_class = {component_type.vector_value_class}, .scalar_type = {component_type.scalar_enum}, .vector = {{.lane_count = {value_type.lane_count}}}}}"
    return f"{{.value_class = {value_type.scalar_value_class}, .scalar_type = {value_type.scalar_enum}}}"


def _assert_generated_ordinary_vector_instructions(
    instructions: tuple[OrdinaryVectorInstruction, ...],
    *,
    controls_contraction: bool = False,
) -> None:
    instruction_keys = {instruction.key for instruction in instructions}
    packet_rows_by_key = {row.descriptor_key: row for row in _packet_rows() if row.descriptor_key in instruction_keys}
    descriptors_by_key = {descriptor.key: descriptor for descriptor in SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors if descriptor.key in instruction_keys}

    assert packet_rows_by_key.keys() == instruction_keys
    assert descriptors_by_key.keys() == instruction_keys

    for instruction in instructions:
        row = packet_rows_by_key[instruction.key]
        assert row.opcode == instruction.opcode
        assert row.form == instruction.packet_form
        assert row.result_type == _expected_ordinary_vector_value(instruction.result_type)
        assert row.operand_types == tuple(_expected_ordinary_vector_value(operand_type) for operand_type in instruction.operand_types)
        assert row.result_count == 1
        assert row.immediate_count == int(controls_contraction)
        assert row.contraction_controlled == controls_contraction

        descriptor = descriptors_by_key[instruction.key]
        assert descriptor.mnemonic == instruction.mnemonic
        assert descriptor.semantic_tag == instruction.key
        assert descriptor.feature_mask_words == ((instruction.feature_bits,) if instruction.feature_bits else ())
        if controls_contraction:
            assert len(descriptor.immediates) == 1
            immediate = descriptor.immediates[0]
            assert immediate.field_name == "fastmath"
            assert immediate.kind is ImmediateKind.UNSIGNED
            assert immediate.flags == (ImmediateFlag.DEFAULT_VALUE,)
            assert immediate.bit_width == 7
            assert immediate.unsigned_max == 0x7F
            assert immediate.default_value == 0
        else:
            assert descriptor.immediates == ()
        assert tuple(operand.reg_alts[0].reg_class for operand in descriptor.operands) == ("spirv.id",) * (len(instruction.operand_types) + 1)


def test_generation_emits_complete_ordinary_vector_integer_matrix() -> None:
    assert len(ORDINARY_VECTOR_INTEGER_INSTRUCTIONS) == 309
    _assert_generated_ordinary_vector_instructions(ORDINARY_VECTOR_INTEGER_INSTRUCTIONS)


def test_byte_dots_encode_packed_format_without_packet_immediates() -> None:
    _assert_generated_ordinary_vector_instructions(INTEGER_DOT_INSTRUCTIONS)
    for operation in ("s_dot", "u_dot", "su_dot"):
        vector = _packet_row(f"spirv.op_{operation}.v4i8")
        packed = _packet_row(f"spirv.op_{operation}.packed4x8")
        assert vector.trailing_literal is None
        assert packed.trailing_literal == "LOOM_SPIRV_PACKED_VECTOR_FORMAT_PACKED_VECTOR_FORMAT4X8_BIT"
        assert packed.form == "LOOM_SPIRV_PACKET_FORM_TYPED_LITERAL"
        assert packed.immediate_count == 0
        assert packed.operand_types == ("{.value_class = LOOM_SPIRV_VALUE_CLASS_SCALAR, .scalar_type = LOOM_SPIRV_SCALAR_TYPE_S32}",) * 2
        assert packed.payload_initializer() == "{ .typed_literal = { .literal = LOOM_SPIRV_PACKED_VECTOR_FORMAT_PACKED_VECTOR_FORMAT4X8_BIT, } }"


def test_floating_packets_control_operation_contraction() -> None:
    _assert_generated_ordinary_vector_instructions(
        ORDINARY_VECTOR_FLOAT_BINARY_INSTRUCTIONS,
        controls_contraction=True,
    )
    _assert_generated_ordinary_vector_instructions(
        ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS,
        controls_contraction=True,
    )
    rows = {row.descriptor_key: row for row in _packet_rows()}
    expected_keys = {f"spirv.op_{operation}.{prefix}{scalar}" for operation in ("fadd", "fsub", "fmul", "fdiv", "frem") for prefix in ("", "v2", "v3", "v4") for scalar in ("f16", "f32", "f64")}
    expected_keys.update(f"spirv.op_vector_times_scalar.v{lanes}{element}" for lanes in (2, 3, 4) for element in ("f16", "f32", "f64"))
    for prefix in ("", "v2", "v3", "v4"):
        expected_keys.update(f"spirv.op_f_convert.{prefix}{source}.{prefix}{result}" for source in ("f16", "f32", "f64") for result in ("f16", "f32", "f64") if source != result)
        for width in (8, 16, 32, 64):
            for scalar in ("f16", "f32", "f64"):
                expected_keys.update(
                    (
                        f"spirv.op_convert_s_to_f.{prefix}i{width}.{prefix}{scalar}",
                        f"spirv.op_convert_u_to_f.{prefix}u{width}.{prefix}{scalar}",
                        f"spirv.op_convert_f_to_s.{prefix}{scalar}.{prefix}i{width}",
                        f"spirv.op_convert_f_to_u.{prefix}{scalar}.{prefix}u{width}",
                    )
                )
    expected_keys.update(("spirv.op_f_convert.bf16.f32", "spirv.op_f_convert.f32.bf16"))
    cooperative_keys = {
        matrix_type.arithmetic_key(operation)
        for matrix_type in COOPERATIVE_MATRIX_TYPES
        for operation in COOPERATIVE_MATRIX_ARITHMETIC
        if operation.supports(matrix_type) and operation.controls_contraction
    }
    expected_keys.update(cooperative_keys)
    expected_keys.update(row.key for row in FUSED_MULTIPLY_ADD_INSTRUCTIONS if row.no_contraction)
    assert {key for key, row in rows.items() if row.no_contraction} == expected_keys
    arithmetic_keys = {f"spirv.op_{operation}.{prefix}{scalar}" for operation in ("fadd", "fsub", "fmul", "fdiv", "frem") for prefix in ("", "v2", "v3", "v4") for scalar in ("f16", "f32", "f64")}
    arithmetic_keys.update(f"spirv.op_vector_times_scalar.v{lanes}{element}" for lanes in (2, 3, 4) for element in ("f16", "f32", "f64"))
    arithmetic_keys.update(cooperative_keys)
    assert {key for key, row in rows.items() if row.contraction_controlled} == arithmetic_keys
    assert {key for key, row in rows.items() if row.special_value_controlled} == {key for key in arithmetic_keys if ".cooperative." not in key and not key.startswith("spirv.op_frem.")}


def test_fma_packets_keep_three_operands_and_exclusive_arithmetic_controls() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    _assert_generated_ordinary_vector_instructions(FUSED_MULTIPLY_ADD_INSTRUCTIONS)
    assert len(FUSED_MULTIPLY_ADD_INSTRUCTIONS) == 48
    for instruction in FUSED_MULTIPLY_ADD_INSTRUCTIONS:
        row = rows[instruction.key]
        assert row.opcode == "LOOM_SPIRV_OP_FMA_KHR"
        assert row.form == "LOOM_SPIRV_PACKET_FORM_TYPED"
        assert row.operand_types == (row.result_type,) * 3
        assert row.immediate_count == 0
        assert not row.contraction_controlled
        assert row.fp_fast_math_none == ("nnan" not in instruction.required_fastmath_flags)
        assert row.no_contraction != row.fp_fast_math_none
    invalid = replace(rows["spirv.op_fma.f32"], no_contraction=True)
    with pytest.raises(ValueError, match="incompatible floating-point decorations"):
        _validate_rows(tuple(invalid if row.descriptor_key == invalid.descriptor_key else row for row in rows.values()), SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors)


def test_cooperative_arithmetic_preserves_native_component_shape_and_use() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    descriptors = {row.key: row for row in SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors}
    floating = {"addf", "subf", "mulf", "divf", "negf"}
    integer = {"addi", "subi", "muli", "divsi", "divui", "negi"}
    assert {operation.source for operation in COOPERATIVE_MATRIX_ARITHMETIC} == floating | integer
    for matrix_type in COOPERATIVE_MATRIX_TYPES:
        expected = floating if matrix_type.scalar.suffix in ("f16", "f32") else integer
        if matrix_type.scalar.suffix == "bf16":
            expected = set()
        elif matrix_type.scalar.suffix in ("i8", "i32"):
            expected = integer - {"divui"}
        for operation in COOPERATIVE_MATRIX_ARITHMETIC:
            key = matrix_type.arithmetic_key(operation)
            assert (key in rows) == (operation.source in expected)
            if key not in rows:
                continue
            row = rows[key]
            unary = operation.source in ("negf", "negi")
            assert row.form == ("LOOM_SPIRV_PACKET_FORM_UNARY_TYPED" if unary else "LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE")
            assert row.operand_types == (row.result_type,) * (1 if unary else 2)
            assert f".scalar_type = {matrix_type.scalar.scalar_enum}" in row.result_type
            assert f".rows = {matrix_type.rows}, .columns = {matrix_type.columns}" in row.result_type
            assert f".use = {matrix_type.use_c_expression}" in row.result_type
            assert descriptors[key].feature_mask_words == (matrix_type.feature_bits,)
            controls_contraction = operation.source in floating and not unary
            assert row.contraction_controlled == controls_contraction
            assert row.no_contraction == controls_contraction
            assert row.immediate_count == int(controls_contraction)


def test_component_math_reuses_scalar_semantics_for_every_native_matrix_type() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    descriptors = {row.key: row for row in SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors}
    scalar_instructions = {
        (row.operation.source_op_key, source_type): row for row in EXTENDED_MATH_INSTRUCTIONS if isinstance(row.value_type, OrdinaryVectorComponentType) for source_type in row.value_type.source_types
    }
    helpers = set()
    for instruction in COOPERATIVE_MATRIX_MATH_INSTRUCTIONS:
        matrix = instruction.value_type
        scalar = scalar_instructions[instruction.operation.source_op_key, matrix.scalar.source_type]
        assert instruction.operation == scalar.operation
        row = rows[instruction.descriptor_key]
        scalar_row = rows[scalar.descriptor_key]
        assert row.extended_instruction == scalar_row.extended_instruction
        assert row.extended_instruction_set == scalar_row.extended_instruction_set
        assert row.operand_types == (row.result_type,) * len(scalar.operation.operand_names)
        assert f".scalar_type = {matrix.scalar.scalar_enum}" in row.result_type
        assert f".use = {matrix.use_c_expression}" in row.result_type
        assert descriptors[instruction.descriptor_key].feature_mask_words == (matrix.feature_bits | scalar.feature_bits,)
        assert row.component_function not in helpers
        helpers.add(row.component_function)
    assert helpers == set(range(1, len(COOPERATIVE_MATRIX_MATH_INSTRUCTIONS) + 1))


@pytest.mark.parametrize("key", [COOPERATIVE_MATRIX_MATH_INSTRUCTIONS[0].descriptor_key, COOPERATIVE_MATRIX_TYPES[0].component_call_key(3)])
def test_component_math_rejects_mixed_carriers_at_generation(key: str) -> None:
    rows = _packet_rows()
    row = next(row for row in rows if row.descriptor_key == key)
    ordinary = next(row for row in rows if row.descriptor_key == "spirv.op_ext_inst.glsl_std_450.exp2f.f32")
    invalid = replace(row, operand_types=(ordinary.result_type, *row.operand_types[1:]))
    with pytest.raises(ValueError, match="same-typed matrix operands"):
        _validate_rows(tuple(invalid if entry is row else entry for entry in rows), SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors)


def test_generation_emits_complete_ordinary_vector_float_comparisons() -> None:
    assert len(ORDINARY_VECTOR_FLOAT_COMPARE_INSTRUCTIONS) == 108
    _assert_generated_ordinary_vector_instructions(ORDINARY_VECTOR_FLOAT_COMPARE_INSTRUCTIONS)

    assert len(ORDINARY_VECTOR_FLOAT_PRESERVE_COMPARE_INSTRUCTIONS) == 18
    _assert_generated_ordinary_vector_instructions(ORDINARY_VECTOR_FLOAT_PRESERVE_COMPARE_INSTRUCTIONS)


def test_vector_scale_rows_keep_the_scalar_operand_type() -> None:
    instructions = ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS
    assert {(row.result_type.component_type.suffix, row.result_type.lane_count) for row in instructions} == {(element, lanes) for element in ("f16", "f32", "f64") for lanes in (2, 3, 4)}
    for row in instructions:
        assert row.operand_types == (row.result_type, row.result_type.component_type)
        assert row.operand_names == ("vector", "scalar")
        assert row.packet_form == "LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE"
        assert row.opcode == "LOOM_SPIRV_OP_VECTOR_TIMES_SCALAR"


def test_generation_emits_complete_ordinary_vector_conversions() -> None:
    assert len(ORDINARY_VECTOR_CONVERSION_INSTRUCTIONS) == 216
    _assert_generated_ordinary_vector_instructions(ORDINARY_VECTOR_CONVERSION_INSTRUCTIONS)


def test_generation_emits_complete_ordinary_vector_bit_layout_rows() -> None:
    _assert_generated_ordinary_vector_instructions(tuple(case.instruction for case in ORDINARY_VECTOR_BIT_LAYOUT_DIRECT_CASES))


def test_generation_emits_complete_extended_math_matrix() -> None:
    rows = {row.descriptor_key: row for row in _packet_rows()}
    descriptors = {descriptor.key: descriptor for descriptor in SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors}
    for instruction in EXTENDED_MATH_INSTRUCTIONS:
        row = rows[instruction.descriptor_key]
        expected_value_type = _expected_ordinary_vector_value(instruction.value_type)
        assert row.opcode == "LOOM_SPIRV_OP_EXT_INST"
        assert row.form == "LOOM_SPIRV_PACKET_FORM_EXTENDED_INSTRUCTION"
        assert row.result_type == expected_value_type
        assert row.operand_types == tuple(expected_value_type for _ in instruction.operation.operand_names)
        assert row.result_count == 1
        assert row.extended_instruction_set == "LOOM_SPIRV_EXTENDED_INSTRUCTION_SET_GLSL_STD_450"
        assert row.extended_instruction == instruction.operation.instruction_c_enum

        descriptor = descriptors[instruction.descriptor_key]
        assert descriptor.mnemonic == instruction.mnemonic
        assert descriptor.semantic_tag == instruction.descriptor_key
        assert descriptor.immediates == ()


def test_native_bit_counts_use_vulkan_core_integer_width() -> None:
    assert {row.result_type.suffix for row in INTEGER_BIT_COUNT_INSTRUCTIONS} == {"i32", "v2i32", "v3i32", "v4i32"}
    _assert_generated_ordinary_vector_instructions(INTEGER_BIT_COUNT_INSTRUCTIONS)


def test_generation_compacts_only_repeated_four_operand_types() -> None:
    packet_rows_by_key = {row.descriptor_key: row for row in _packet_rows()}

    for vector_type in ORDINARY_VECTOR_TYPES:
        construct = packet_rows_by_key[f"spirv.op_composite_construct.{vector_type.suffix}"]
        assert len(construct.operand_types) == vector_type.lane_count
        if vector_type.lane_count == 4:
            assert construct.encoded_operand_types() == construct.operand_types[:1]
        else:
            assert construct.encoded_operand_types() == construct.operand_types


def test_generation_interns_packet_value_types() -> None:
    rows = _packet_rows()
    value_types, value_type_refs = _interned_value_types(rows)

    assert "LOOM_SPIRV_VALUE_CLASS_UNKNOWN" in value_types[0]
    assert len(value_types) < len(rows)
    for row in rows:
        result_type_ref = value_type_refs[row.result_type or value_types[0]]
        assert result_type_ref < len(value_types)
        assert bool(result_type_ref) == bool(row.result_count)
        for operand_type in row.encoded_operand_types():
            assert value_type_refs[operand_type] < len(value_types)

    tables = generate_tables()
    assert "const loom_spirv_value_type_t loom_spirv_packet_value_types[]" in tables
    assert ".result_type_ref = " in tables
    assert ".operand_type_refs =" in tables


def test_payload_sharing_preserves_member_and_value_identity() -> None:
    rows = tuple(
        _packet_row(key)
        for key in (
            "spirv.op_iadd.i32",
            "spirv.op_constant.i32",
            "spirv.op_constant.f32",
            "spirv.op_constant.f64",
            "spirv.op_access_chain.workgroup.f32.byte_offset",
        )
    )
    payloads, refs = _interned_payloads(rows)
    assert refs == (0, 1, 1, 2, 3)
    assert payloads == (
        "{}",
        "{ .scalar_constant = { .literal_word_count = 1, } }",
        "{ .scalar_constant = { .literal_word_count = 2, } }",
        "{ .access_chain = { .coordinate_byte_shift = 2, } }",
    )


def test_payload_initializers_brace_every_union_member() -> None:
    payloads, _ = _interned_payloads(_packet_rows())
    assert payloads[0] == "{}"
    members = set()
    for payload in payloads[1:]:
        match = re.fullmatch(r"\{ \.(\w+) = \{ (?:\.\w+ = [^,{}]+, )+\} \}", payload)
        assert match is not None, payload
        members.add(match[1])
    assert members == {
        "access_chain",
        "scalar_constant",
        "typed_literal",
        "builtin_load",
        "barrier",
        "group_non_uniform",
        "cooperative_matrix",
        "atomic",
        "extended_instruction",
    }


def test_generation_retains_every_packet_payload_reference() -> None:
    rows = _packet_rows()
    payloads, refs = _interned_payloads(rows)
    assert payloads[0] == "{}"
    assert len(payloads) == len(set(payloads)) < len(rows)
    assert len(refs) == len(rows)

    tables = generate_tables()
    expected_pool = "\n".join(
        (
            "const loom_spirv_packet_payload_t loom_spirv_packet_payloads[] = {",
            *(f"    {payload}," for payload in payloads),
            "};",
        )
    )
    assert expected_pool in tables
    generated_refs = dict(re.findall(r"\[(SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_\w+)\] =\s*\{\s*\.opcode = \w+,\s*\.payload_ref = (\d+),", tables))
    assert len(generated_refs) == len(rows)
    for row, ref in zip(rows, refs, strict=True):
        assert payloads[ref] == row.payload_initializer()
        assert int(generated_refs[_descriptor_ref_constant_name(row.descriptor_key)]) == ref


def test_generation_emits_complete_address_conversion_rows() -> None:
    tables = generate_tables()

    for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS:
        scalar = scalar_pair.signed if scalar_pair.bit_width == 64 else scalar_pair.unsigned
        operation = "bitcast" if scalar_pair.bit_width == 64 else "uconvert"
        opcode = "LOOM_SPIRV_OP_BITCAST" if scalar_pair.bit_width == 64 else "LOOM_SPIRV_OP_U_CONVERT"
        expected_feature_mask = (scalar.feature_bits,) if scalar.feature_bits else ()
        for descriptor_key in (
            f"spirv.op_{operation}.{scalar.suffix}.offset64",
            f"spirv.op_{operation}.offset64.{scalar.suffix}",
        ):
            row = _packet_row(descriptor_key)
            assert row.opcode == opcode
            assert row.form == "LOOM_SPIRV_PACKET_FORM_UNARY_TYPED"
            assert any(scalar.scalar_enum in value_type for value_type in _packet_value_types(row))
            assert any("LOOM_SPIRV_VALUE_CLASS_OFFSET64" in value_type for value_type in _packet_value_types(row))
            assert _descriptor(descriptor_key).feature_mask_words == expected_feature_mask

    for query in BUILTIN_INDEX_QUERIES:
        for dimension in BUILTIN_DIMENSIONS:
            suffix = f"{query.descriptor_suffix}_{dimension.source_keyword}".upper()
            assert f"SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_LOAD_BUILTIN_{suffix}" in tables
            assert query.builtin_enum in tables
            assert f".builtin_load = {{ .variable = {query.variable_enum}, .component_index = {dimension.component_index}, }}" in tables

    for query in BUILTIN_SCALAR_INDEX_QUERIES:
        suffix = query.descriptor_suffix.upper()
        assert f"SPIRV_LOGICAL_CORE_DESCRIPTOR_REF_OP_LOAD_BUILTIN_{suffix}" in tables
        assert query.builtin_enum in tables

    assert "LOOM_SPIRV_PACKET_FORM_LOAD_BUILTIN" in tables


def test_generation_emits_atomic_packet_forms_and_immediates() -> None:
    atomic_rows = tuple(row for row in _packet_rows() if row.descriptor_key.startswith("spirv.atomic."))
    assert len(atomic_rows) == 795

    i64 = _atomic_model_row(ATOMIC_INTEGER_SCALARS, "source_type", "i64")
    integer_subtract = _atomic_model_row(ATOMIC_INTEGER_OPERATIONS, "source_kind", "subi")
    workgroup = _atomic_model_row(ATOMIC_STORAGE_CLASSES, "suffix", "workgroup")
    subgroup = _atomic_model_row(ATOMIC_SCOPES, "source_keyword", "subgroup")
    for form, operands, results in (("load", 1, 1), ("store", 2, 0)):
        row = _packet_row(atomic_descriptor_key(form, i64, workgroup, subgroup))
        assert row.opcode == f"LOOM_SPIRV_OP_ATOMIC_{form.upper()}"
        assert len(row.operand_types) == operands
        assert row.result_count == results
        assert row.immediate_count == 1
    integer_rmw = _packet_row(
        atomic_descriptor_key(
            "rmw",
            i64,
            workgroup,
            subgroup,
            operation=integer_subtract,
        )
    )
    assert integer_rmw.opcode == "LOOM_SPIRV_OP_ATOMIC_I_SUB"
    assert integer_rmw.form == "LOOM_SPIRV_PACKET_FORM_ATOMIC"
    assert integer_rmw.result_count == 1
    assert integer_rmw.immediate_count == 1
    assert integer_rmw.atomic_scope == "LOOM_SPIRV_SCOPE_SUBGROUP"
    assert integer_rmw.atomic_storage_semantics == "LOOM_SPIRV_MEMORY_SEMANTICS_WORKGROUP_MEMORY_MASK"
    assert "LOOM_SPIRV_SCALAR_TYPE_S64" in integer_rmw.result_type
    assert "LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP" in integer_rmw.operand_types[0]

    acq_rel = _atomic_model_row(ATOMIC_ORDERINGS, "source_keyword", "acq_rel")
    integer_cmpxchg = _packet_row(
        atomic_descriptor_key(
            "cmpxchg",
            i64,
            workgroup,
            subgroup,
            success_ordering=acq_rel,
        )
    )
    assert integer_cmpxchg.form == "LOOM_SPIRV_PACKET_FORM_ATOMIC_COMPARE_EXCHANGE"
    assert integer_cmpxchg.atomic_success_ordering == acq_rel.ordinal
    assert len(integer_cmpxchg.operand_types) == 3

    f32 = _atomic_model_row(ATOMIC_FLOAT_SCALARS, "source_type", "f32")
    float_add = _atomic_model_row(ATOMIC_FLOAT_OPERATIONS, "source_kind", "addf")
    storage_buffer = _atomic_model_row(ATOMIC_STORAGE_CLASSES, "suffix", "storage_buffer")
    device = _atomic_model_row(ATOMIC_SCOPES, "source_keyword", "device")
    native_float_add = _packet_row(
        float_atomic_descriptor_key(
            "rmw",
            "native",
            f32,
            storage_buffer,
            device,
            operation=float_add,
        )
    )
    assert native_float_add.opcode == "LOOM_SPIRV_OP_ATOMIC_F_ADD_EXT"
    assert native_float_add.form == "LOOM_SPIRV_PACKET_FORM_ATOMIC"
    assert native_float_add.atomic_scope == "LOOM_SPIRV_SCOPE_DEVICE"
    assert native_float_add.atomic_storage_semantics == "LOOM_SPIRV_MEMORY_SEMANTICS_UNIFORM_MEMORY_MASK"
    assert "LOOM_SPIRV_SCALAR_TYPE_F32" in native_float_add.operand_types[0]

    preserving_add = _packet_row(float_atomic_descriptor_key("rmw", "cas_preserve", f32, storage_buffer, device, operation=float_add))
    assert preserving_add.form == "LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_CAS"
    assert preserving_add.atomic_float_operation == float_add.cas_operation
    assert preserving_add.atomic_integer_scalar == "LOOM_SPIRV_SCALAR_TYPE_S32"

    float_minimum = _atomic_model_row(ATOMIC_FLOAT_OPERATIONS, "source_kind", "minimumf")
    float_cas = _packet_row(
        float_atomic_descriptor_key(
            "reduce",
            "cas",
            f32,
            workgroup,
            subgroup,
            operation=float_minimum,
        )
    )
    assert float_cas.form == "LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_CAS"
    assert float_cas.result_count == 0
    assert float_cas.atomic_integer_scalar == "LOOM_SPIRV_SCALAR_TYPE_S32"
    assert float_cas.atomic_float_operation == float_minimum.cas_operation
    assert "LOOM_SPIRV_SCALAR_TYPE_S32" in float_cas.operand_types[0]

    f64 = _atomic_model_row(ATOMIC_FLOAT_SCALARS, "source_type", "f64")
    release = _atomic_model_row(ATOMIC_ORDERINGS, "source_keyword", "release")
    float_cmpxchg = _packet_row(
        float_atomic_descriptor_key(
            "cmpxchg",
            "bitcast",
            f64,
            storage_buffer,
            device,
            success_ordering=release,
        )
    )
    assert float_cmpxchg.form == "LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_COMPARE_EXCHANGE"
    assert float_cmpxchg.atomic_integer_scalar == "LOOM_SPIRV_SCALAR_TYPE_S64"
    assert float_cmpxchg.atomic_success_ordering == release.ordinal
    assert "LOOM_SPIRV_SCALAR_TYPE_S64" in float_cmpxchg.operand_types[0]
    assert all("LOOM_SPIRV_SCALAR_TYPE_F64" in operand_type for operand_type in float_cmpxchg.operand_types[1:])


def test_bit_field_extracts_keep_offsets_and_counts_scalar() -> None:
    assert {row.result_type.suffix for row in INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS} == {"i32", "v2i32", "v3i32", "v4i32"}
    for row in INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS:
        assert tuple(t.suffix for t in row.operand_types) == (row.result_type.suffix, "i32", "i32")
    _assert_generated_ordinary_vector_instructions(INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS)
