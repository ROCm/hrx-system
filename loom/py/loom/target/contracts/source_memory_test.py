# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from dataclasses import replace

import pytest

from loom.dialect.vector import defs as vector
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    SourceMemoryAddressLayout,
    SourceMemoryAddressMaterializer,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryConstraint,
    SourceMemoryIntegerConversion,
    SourceMemoryOperation,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import DescriptorOpKind, Immediate, ImmediateKind
from loom.target.test.descriptors import (
    TEST_LOW_ADD_I32_DESCRIPTOR,
    TEST_LOW_CONST_I32_DESCRIPTOR,
    TEST_LOW_CORE_DESCRIPTOR_SET,
    TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
    TEST_LOW_LOAD_V4I32_DESCRIPTOR,
    TEST_LOW_MUL_I32_DESCRIPTOR,
    TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
    TEST_LOW_SELECT_I32_DESCRIPTOR,
)


def _validate(
    conversions,
    *,
    descriptors=TEST_LOW_CORE_DESCRIPTOR_SET,
    index_ref=None,
    multiply_add=None,
    static_bias=None,
    increment=None,
    increment_immediate=None,
    reuse_view_base=False,
    minimum_dynamic_terms=1,
):
    if index_ref is None:
        index_ref = ValueRef.source_memory_dynamic_byte_offset()
    emit = EmitDescriptorOp(
        descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
        operands={
            "address": ValueRef.operand("view"),
            "index": index_ref,
        },
        results={"dst": ValueRef.result("result")},
        source_memory=SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=4,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
            dynamic_term_count=None,
            dynamic_term_count_minimum=minimum_dynamic_terms,
            reuse_view_base=reuse_view_base,
        ),
        source_memory_byte_offset_materializer=SourceMemoryByteOffsetMaterializer(
            constant=TEST_LOW_CONST_I32_DESCRIPTOR,
            add=TEST_LOW_ADD_I32_DESCRIPTOR,
            multiply=TEST_LOW_MUL_I32_DESCRIPTOR,
            shift_left=None,
            increment=increment,
            multiply_add=multiply_add,
            static_bias=static_bias,
            constant_immediate="i32_value",
            increment_immediate=increment_immediate,
            integer_conversions=conversions,
        ),
    )
    emit.validate(vector.vector_load, descriptors, set())
    return emit


def test_view_base_reuse_preserves_one_decomposition_across_memory_emits():
    emit = _validate((), reuse_view_base=True)
    rule = DescriptorRule(
        source_op=vector.vector_load,
        descriptor=emit.descriptor,
        emit=(emit,),
    )
    rule.validate(TEST_LOW_CORE_DESCRIPTOR_SET)
    unrelated = replace(
        emit,
        results={"dst": ValueRef.temporary("other")},
        result_types={"dst": Vector("i32", lanes=4)},
        source_memory=replace(emit.source_memory, reuse_view_base=False),
    )
    with pytest.raises(ValueError, match="must agree on view-base reuse"):
        replace(rule, emit=(unrelated, emit)).validate(TEST_LOW_CORE_DESCRIPTOR_SET)


def test_shared_displacement_requires_one_dynamic_offset_split():
    emit = _validate(())
    memory = replace(
        emit.source_memory,
        static_byte_offset_minimum=-512,
        static_byte_offset_maximum=448,
        shared_displacement_bit_count=10,
        byte_offset_bit_count=32,
    )
    with pytest.raises(ValueError, match="must fit its address recipe"):
        replace(memory, static_byte_offset_maximum=512)
    with pytest.raises(ValueError, match="requires dynamic byte terms"):
        replace(memory, dynamic_term_count_minimum=0)
    complete = _validate((), index_ref=ValueRef.source_memory_byte_offset())
    rule = DescriptorRule(
        source_op=vector.vector_load,
        descriptor=emit.descriptor,
        emit=(replace(complete, source_memory=memory),),
    )
    with pytest.raises(ValueError, match="requires a dynamic byte offset"):
        rule.validate(TEST_LOW_CORE_DESCRIPTOR_SET)
    other = replace(
        emit,
        results={"dst": ValueRef.temporary("other")},
        result_types={"dst": Vector("i32", lanes=4)},
    )
    with pytest.raises(ValueError, match="must agree on displacement width"):
        replace(rule, emit=(other, replace(emit, source_memory=memory))).validate(
            TEST_LOW_CORE_DESCRIPTOR_SET
        )


def test_complete_byte_offset_validates_fused_arithmetic_descriptors():
    multiply_add = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        key="test.multiply_add.i32",
        mnemonic="test.multiply_add.i32",
        semantic_tag="integer.multiply_add.i32",
        operands=(
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
            replace(TEST_LOW_ADD_I32_DESCRIPTOR.operands[1], field_name="accumulator"),
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[1],
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[2],
        ),
        asm_forms=(),
    )
    static_bias = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        key="test.static_bias.i32",
        mnemonic="test.static_bias.i32",
        semantic_tag="integer.static_bias.i32",
        op_kind=DescriptorOpKind.OP,
    )
    descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(
            *TEST_LOW_CORE_DESCRIPTOR_SET.descriptors,
            multiply_add,
            static_bias,
        ),
    )
    _validate(
        (),
        descriptors=descriptors,
        index_ref=ValueRef.source_memory_byte_offset(),
        multiply_add=multiply_add,
        static_bias=static_bias,
    )

    with pytest.raises(ValueError, match="exactly 3 packet inputs"):
        _validate((), multiply_add=TEST_LOW_ADD_I32_DESCRIPTOR)
    with pytest.raises(ValueError, match=r"must use low\.op"):
        _validate((), static_bias=TEST_LOW_CONST_I32_DESCRIPTOR)


def test_complete_byte_offset_accepts_static_and_optional_dynamic_terms():
    emit = _validate(
        (),
        index_ref=ValueRef.source_memory_byte_offset(),
        minimum_dynamic_terms=0,
        reuse_view_base=True,
    )
    replace(
        emit,
        source_memory=replace(
            emit.source_memory, dynamic_term_count=0, reuse_view_base=False
        ),
    ).validate(vector.vector_load, TEST_LOW_CORE_DESCRIPTOR_SET, set())
    with pytest.raises(ValueError, match="needs dynamic source memory"):
        _validate((), minimum_dynamic_terms=0)


def test_byte_offset_increment_is_unary_and_binds_its_immediate():
    increment = replace(
        TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        key="test.byte_offset_increment.i32",
        immediates=(
            Immediate(
                "increment",
                ImmediateKind.SIGNED,
                bit_width=8,
                signed_min=-128,
                unsigned_max=127,
            ),
        ),
    )
    descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, increment),
    )
    _validate(
        (),
        descriptors=descriptors,
        increment=increment,
        increment_immediate="increment",
    )

    with pytest.raises(ValueError, match="must be specified together"):
        _validate((), descriptors=descriptors, increment=increment)
    binary_increment = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        key="test.binary_increment.i32",
        immediates=increment.immediates,
    )
    binary_descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, binary_increment),
    )
    with pytest.raises(ValueError, match="exactly 1 packet inputs"):
        _validate(
            (),
            descriptors=binary_descriptors,
            increment=binary_increment,
            increment_immediate="increment",
        )


def test_integer_conversion_domains_are_unique_fixed_width_integers():
    conversion = SourceMemoryIntegerConversion(
        "i8", TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR
    )
    _validate((conversion,))
    with pytest.raises(ValueError, match="duplicate address conversion"):
        _validate((conversion, conversion))
    for source_type in ("index", "offset", "f32", "i128"):
        with pytest.raises(ValueError, match="requires a fixed-width integer"):
            _validate((replace(conversion, source_type=source_type),))


def test_integer_conversion_requires_unary_instruction_and_matching_carrier():
    for descriptor, message in (
        (TEST_LOW_CONST_I32_DESCRIPTOR, "must use low.op"),
        (TEST_LOW_ADD_I32_DESCRIPTOR, "exactly 1 packet inputs"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate((SourceMemoryIntegerConversion("i8", descriptor),))
    descriptor = TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR
    wide = replace(
        descriptor,
        key="test.convert.wide",
        operands=(
            replace(descriptor.operands[0], unit_count=2),
            *descriptor.operands[1:],
        ),
    )
    descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, wide),
    )
    with pytest.raises(
        ValueError, match="result does not use the materializer carrier"
    ):
        _validate((SourceMemoryIntegerConversion("i8", wide),), descriptors=descriptors)


def test_integer_conversion_selector_is_bound_and_range_checked():
    descriptor = replace(
        TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        key="test.convert.selected",
        immediates=(
            Immediate(
                "selector", ImmediateKind.UNSIGNED, bit_width=8, unsigned_max=255
            ),
        ),
    )
    descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, descriptor),
    )
    conversion = SourceMemoryIntegerConversion("i8", descriptor, ("selector", 255))
    _validate((conversion,), descriptors=descriptors)
    with pytest.raises(ValueError, match="additional required immediates"):
        _validate((replace(conversion, immediate=None),), descriptors=descriptors)
    for value in (-1, 256):
        with pytest.raises(ValueError, match="out of range"):
            _validate(
                (replace(conversion, immediate=("selector", value)),),
                descriptors=descriptors,
            )


def test_integer_conversion_features_fit_the_runtime_feature_word():
    descriptor = replace(
        TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        key="test.convert.wide_features",
        feature_mask_words=(0, 1),
    )
    descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, descriptor),
    )
    with pytest.raises(ValueError, match="features must fit in one u64"):
        _validate(
            (SourceMemoryIntegerConversion("i8", descriptor),), descriptors=descriptors
        )


def test_predicate_conversion_selects_numeric_carrier_values():
    conversion = SourceMemoryIntegerConversion("i1", TEST_LOW_SELECT_I32_DESCRIPTOR)
    assert conversion.input_count == 3
    _validate((conversion,))
    with pytest.raises(ValueError, match="exactly 1 packet inputs"):
        _validate((replace(conversion, source_type="i8"),))
    descriptor = replace(
        TEST_LOW_SELECT_I32_DESCRIPTOR,
        key="test.select.wide_true",
        operands=(
            *TEST_LOW_SELECT_I32_DESCRIPTOR.operands[:2],
            replace(TEST_LOW_SELECT_I32_DESCRIPTOR.operands[2], unit_count=2),
            TEST_LOW_SELECT_I32_DESCRIPTOR.operands[3],
        ),
    )
    descriptors = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, descriptor),
    )
    with pytest.raises(ValueError, match="does not accept the materializer carrier"):
        _validate(
            (replace(conversion, descriptor=descriptor),), descriptors=descriptors
        )


def test_complete_address_validates_its_canonical_integer_conversions():
    conversion = SourceMemoryIntegerConversion("i1", TEST_LOW_SELECT_I32_DESCRIPTOR)
    materializer = SourceMemoryAddressMaterializer(
        const_coordinate=TEST_LOW_CONST_I32_DESCRIPTOR,
        add_coordinate=TEST_LOW_ADD_I32_DESCRIPTOR,
        mul_coordinate=TEST_LOW_MUL_I32_DESCRIPTOR,
        address=TEST_LOW_ADD_I32_DESCRIPTOR,
        index_to_coordinate=TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        const_coordinate_immediate="i32_value",
        integer_conversions=(conversion,),
    )
    emit = EmitDescriptorOp(
        descriptor=TEST_LOW_LOAD_V4I32_DESCRIPTOR,
        operands={"address": ValueRef.source_memory_address()},
        results={"dst": ValueRef.result("result")},
        source_memory=SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=4,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
            dynamic_term_count=None,
        ),
        source_memory_address_materializer=materializer,
    )
    emit.validate(vector.vector_load, TEST_LOW_CORE_DESCRIPTOR_SET, set())
    for conversions, message in (
        ((conversion, conversion), "duplicate address conversion"),
        ((replace(conversion, source_type="offset"),), "fixed-width integer"),
        ((replace(conversion, source_type="i32"),), "exactly 1 packet inputs"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(
                emit,
                source_memory_address_materializer=replace(
                    materializer, integer_conversions=conversions
                ),
            ).validate(vector.vector_load, TEST_LOW_CORE_DESCRIPTOR_SET, set())


@pytest.mark.parametrize(
    "field", ["byte_offset_bit_count", "dynamic_offset_unsigned_bit_count"]
)
def test_byte_offset_widths_cover_the_integer_fact_domain(field):
    constraint = SourceMemoryConstraint(
        operation=SourceMemoryOperation.LOAD,
        memory_spaces=("global",),
        element_byte_count=4,
        vector_lane_count=1,
        vector_lane_byte_stride=4,
        static_byte_offset=0,
    )
    for width in (0, 32, 64):
        replace(constraint, **{field: width})
    for width in (-1, 65):
        with pytest.raises(ValueError, match="width must be in"):
            replace(constraint, **{field: width})


@pytest.mark.parametrize(
    "layout",
    [SourceMemoryAddressLayout.ROW_MAJOR, SourceMemoryAddressLayout.COLUMN_MAJOR],
)
def test_element_stride_width_requires_a_matrix_layout(layout):
    constraint = SourceMemoryConstraint(
        operation=SourceMemoryOperation.LOAD,
        memory_spaces=("global",),
        address_layout=layout,
        element_byte_count=4,
        vector_lane_count=1,
        vector_lane_byte_stride=4,
        static_byte_offset=0,
    )
    for width in (0, 32, 64):
        replace(constraint, element_stride_unsigned_bit_count=width)
    for width in (-1, 65):
        with pytest.raises(ValueError, match="width must be in"):
            replace(constraint, element_stride_unsigned_bit_count=width)
    for invalid_layout in (
        SourceMemoryAddressLayout.ANY,
        SourceMemoryAddressLayout.COMPACT_ROW_MAJOR,
    ):
        with pytest.raises(ValueError, match="requires a row/column layout"):
            replace(
                constraint,
                address_layout=invalid_layout,
                element_stride_unsigned_bit_count=32,
            )
