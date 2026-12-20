# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Descriptor input data for the SPIR-V logical target."""

from __future__ import annotations

from pathlib import Path

from loom.ir import parse_scalar_type_kind
from loom.target.arch.spirv.atomic import (
    ATOMIC_FLOAT_OPERATIONS,
    ATOMIC_FLOAT_SCALARS,
    ATOMIC_INTEGER_OPERATIONS,
    ATOMIC_INTEGER_SCALARS,
    ATOMIC_ORDERINGS,
    ATOMIC_STORAGE_CLASSES,
    AtomicFloatOperation,
    AtomicFloatScalar,
    AtomicIntegerOperation,
    AtomicIntegerScalar,
    AtomicOrdering,
    AtomicScope,
    AtomicStorageClass,
    atomic_descriptor_key,
    atomic_feature_bits,
    cmpxchg_failure_orderings,
    float_atomic_cas_feature_bits,
    float_atomic_cas_strategies,
    float_atomic_descriptor_key,
    float_atomic_native_feature_bits,
    native_atomic_scopes,
)
from loom.target.arch.spirv.barrier import (
    CONTROL_BARRIER_CASES,
    ControlBarrierCase,
)
from loom.target.arch.spirv.builtins import (
    BUILTIN_DIMENSIONS,
    BUILTIN_INDEX_QUERIES,
    BUILTIN_SCALAR_INDEX_QUERIES,
)
from loom.target.arch.spirv.cooperative_matrix import (
    COOPERATIVE_MATRIX_ARITHMETIC,
    COOPERATIVE_MATRIX_CASES,
    COOPERATIVE_MATRIX_TYPES,
    CooperativeMatrixArithmetic,
    CooperativeMatrixCase,
    CooperativeMatrixMemory,
    CooperativeMatrixType,
    cooperative_matrix_descriptor_key,
    cooperative_matrix_memory_variants,
)
from loom.target.arch.spirv.extended_math import (
    COOPERATIVE_MATRIX_MATH_INSTRUCTIONS,
    EXTENDED_MATH_INSTRUCTIONS,
    CooperativeMatrixMathInstruction,
    ExtendedMathInstruction,
)
from loom.target.arch.spirv.features import feature_bit_value
from loom.target.arch.spirv.ordinary_vector import (
    ORDINARY_VECTOR_INSTRUCTIONS,
    ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS,
    OrdinaryVectorComponentKind,
    OrdinaryVectorComponentType,
    OrdinaryVectorInstruction,
    OrdinaryVectorInstructionType,
    OrdinaryVectorShuffleInstruction,
    OrdinaryVectorType,
)
from loom.target.arch.spirv.ordinary_vector_bit_layout import (
    ORDINARY_VECTOR_BIT_LAYOUT_INSTRUCTIONS,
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
    FLOAT_BINARY_OPERATIONS,
    FLOAT_COMPARE_PREDICATES,
    FLOAT_COMPARE_TYPES,
    FLOAT_SCALAR_ALU_TYPES,
    INTEGER_BITWISE_BINARY_OPERATIONS,
    INTEGER_SCALAR_ALU_TYPE_PAIRS,
    OFFSET64_ALU_TYPE,
    OFFSET64_COMPARE_PREDICATES,
    ORDERED_CLAMP_COMPARE_PREDICATES,
    SCALAR_SELECT_TYPES,
    SIGNED_INTEGER_BINARY_OPERATIONS,
    SIGNED_INTEGER_COMPARE_PREDICATES,
    SIGNED_INTEGER_SCALAR_ALU_TYPES,
    UNSIGNED_INTEGER_BINARY_OPERATIONS,
    UNSIGNED_INTEGER_SCALAR_ALU_TYPES,
    UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES,
    BooleanConstant,
    ComparePredicate,
    IntegerAluTypePair,
    ScalarAluType,
    ScalarBinaryOperation,
    float_preservation_feature_bits,
)
from loom.target.arch.spirv.scalar_constant import (
    BFLOAT16_CONSTANT_TYPE,
    FLOAT_CONSTANT_TYPES,
    FloatConstantType,
)
from loom.target.arch.spirv.scalar_conversion import (
    INTEGER_VALUE_VIEW_CONVERSIONS,
    LOW_SCALAR_CONVERSIONS,
    IntegerValueViewConversion,
    ScalarConversion,
)
from loom.target.arch.spirv.scalar_memory import (
    STORAGE_BUFFER_ADDRESS_CASTS,
    STORAGE_BUFFER_ADDRESS_WORDS,
    STORAGE_BUFFER_SCALARS,
    STORAGE_BUFFER_TRANSFERS,
    StorageBufferScalar,
    StorageBufferVector,
    storage_buffer_index_opcodes,
    storage_payload_conversions,
)
from loom.target.arch.spirv.subgroup import (
    SPIRV_SUBGROUP_BALLOT_PACKING_INSTRUCTIONS,
    SPIRV_SUBGROUP_INSTRUCTIONS,
    SpirvSubgroupInstruction,
)
from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    AsmResultValueType,
    Descriptor,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    Effect,
    EffectFlag,
    EffectKind,
    EnumDomain,
    EnumValue,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    IssueUse,
    LatencyKind,
    MemorySpace,
    ModelQuality,
    Operand,
    OperandRole,
    RegClass,
    RegClassAlt,
    RegClassFlag,
    Resource,
    ResourceKind,
    ScheduleClass,
    ScheduleClassFlag,
    SpillSlotSpace,
)

_REG_ID = "spirv.id"
_REG_OFFSET64 = "spirv.offset64"
_REG_PTR_STORAGE_BUFFER = "spirv.ptr.storage_buffer"

_RESOURCE_ALU = "spirv.alu"
_RESOURCE_ATOMIC = "spirv.atomic"
_RESOURCE_LOAD = "spirv.load"
_RESOURCE_MATRIX = "spirv.matrix"
_RESOURCE_STORE = "spirv.store"
_RESOURCE_VARIABLE = "spirv.variable"

_SCHEDULE_ALU = "spirv.alu"
_SCHEDULE_ATOMIC = "spirv.atomic"
_SCHEDULE_LOAD = "spirv.load"
_SCHEDULE_MATRIX = "spirv.matrix"
_SCHEDULE_STORE = "spirv.store"
_SCHEDULE_VARIABLE = "spirv.variable"

_ATOMIC_ORDERING_ENUM = "spirv.atomic_ordering"
_ATOMIC_RELAXED_ORDERING_ENUM = "spirv.atomic_ordering.relaxed"
_ATOMIC_ACQUIRE_OR_WEAKER_ORDERING_ENUM = "spirv.atomic_ordering.acquire_or_weaker"
_ATOMIC_RELEASE_OR_WEAKER_ORDERING_ENUM = "spirv.atomic_ordering.release_or_weaker"

_ID_ALT = (RegClassAlt(_REG_ID),)
_OFFSET64_ALT = (RegClassAlt(_REG_OFFSET64),)
_PTR_STORAGE_BUFFER_ALT = (RegClassAlt(_REG_PTR_STORAGE_BUFFER),)

_OFFSET64_VALUE_IMMEDIATE = Immediate(
    "offset64_value",
    ImmediateKind.SIGNED,
    bit_width=64,
    signed_min=-(2**63),
    unsigned_max=(2**63) - 1,
)

_FASTMATH_IMMEDIATE = Immediate(
    "fastmath",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=7,
    unsigned_max=0x7F,
)


def _integer_constant_immediate(scalar_pair: IntegerAluTypePair) -> Immediate:
    return Immediate(
        f"{scalar_pair.source_type}_value",
        ImmediateKind.SIGNED,
        bit_width=scalar_pair.bit_width,
        signed_min=scalar_pair.signed_minimum,
        unsigned_max=scalar_pair.signed_maximum,
    )


def _float_constant_immediate(scalar: FloatConstantType) -> Immediate:
    return Immediate(
        f"{scalar.source_type}_bits",
        ImmediateKind.UNSIGNED,
        bit_width=scalar.bit_width,
        unsigned_max=(2**scalar.bit_width) - 1,
    )


def _atomic_ordering_immediate(scope: AtomicScope, form: str) -> Immediate:
    if len(scope.orderings) == 1:
        enum_domain = _ATOMIC_RELAXED_ORDERING_ENUM
    elif form == "load":
        enum_domain = _ATOMIC_ACQUIRE_OR_WEAKER_ORDERING_ENUM
    elif form == "store":
        enum_domain = _ATOMIC_RELEASE_OR_WEAKER_ORDERING_ENUM
    else:
        enum_domain = _ATOMIC_ORDERING_ENUM
    return Immediate(
        "ordering",
        ImmediateKind.ENUM,
        enum_domain=enum_domain,
    )


def _atomic_failure_ordering_immediate(
    success_ordering: AtomicOrdering,
) -> Immediate:
    failure_orderings = cmpxchg_failure_orderings(success_ordering)
    enum_domain = (
        _ATOMIC_RELAXED_ORDERING_ENUM
        if len(failure_orderings) == 1
        else _ATOMIC_ACQUIRE_OR_WEAKER_ORDERING_ENUM
    )
    return Immediate(
        "failure_ordering",
        ImmediateKind.ENUM,
        enum_domain=enum_domain,
    )


def _asm(
    *,
    results: tuple[str, ...] = (),
    operands: tuple[str, ...] = (),
    immediates: tuple[str, ...] = (),
    result_value_types: tuple[AsmResultValueType | None, ...] = (),
) -> tuple[AsmForm, ...]:
    return (
        AsmForm(
            results=results,
            operands=operands,
            immediates=tuple(AsmImmediate(field_name) for field_name in immediates),
            result_value_types=result_value_types,
        ),
    )


def _scalar_result_value_type(source_type: str) -> AsmResultValueType:
    element_type = parse_scalar_type_kind(source_type)
    if element_type is None:
        raise ValueError(f"unknown Loom scalar result type '{source_type}'")
    return AsmResultValueType(element_type)


def _scalar_alu_result_value_type(
    scalar: ScalarAluType,
) -> AsmResultValueType | None:
    if scalar in UNSIGNED_INTEGER_SCALAR_ALU_TYPES:
        return None
    return _scalar_result_value_type(scalar.source_type)


def _single_result_value_types(
    result_value_type: AsmResultValueType | None,
) -> tuple[AsmResultValueType, ...]:
    return () if result_value_type is None else (result_value_type,)


def _id_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _ID_ALT)


def _id_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _ID_ALT)


def _offset64_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _OFFSET64_ALT)


def _offset64_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _OFFSET64_ALT)


def _logical_pointer_operand(
    space: str,
    scalar: StorageBufferScalar,
    field_name: str,
    role: OperandRole = OperandRole.RESOURCE,
    *,
    array: bool = False,
) -> Operand:
    shape = "array." if array else ""
    return Operand(
        field_name, role, (RegClassAlt(f"spirv.ptr.{space}.{shape}{scalar.suffix}"),)
    )


def _ptr_workgroup_scalar_operand(
    scalar: StorageBufferScalar, field_name: str
) -> Operand:
    return _logical_pointer_operand("workgroup", scalar, field_name)


def _ptr_storage_buffer_result(field_name: str = "ptr") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _PTR_STORAGE_BUFFER_ALT)


def _ptr_storage_buffer_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.RESOURCE, _PTR_STORAGE_BUFFER_ALT)


def _binary_same_type_descriptor(
    *,
    key: str,
    mnemonic: str,
    semantic_tag: str,
    operands: tuple[Operand, Operand, Operand],
    result_value_type: AsmResultValueType | None,
    feature_bits: int = 0,
    immediates: tuple[Immediate, ...] = (),
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=operands,
        immediates=immediates,
        feature_mask_words=(feature_bits,) if feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("lhs", "rhs"),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _compare_descriptor(
    predicate: ComparePredicate,
    *,
    scalar: ScalarAluType,
    feature_bits: int,
    operands: tuple[Operand, Operand, Operand],
    variant: str | None = None,
) -> Descriptor:
    suffix = scalar.suffix
    descriptor_suffix = predicate.descriptor_suffix
    mnemonic = predicate.mnemonic
    if variant:
        descriptor_suffix = f"{descriptor_suffix}.{variant}"
        mnemonic = f"{mnemonic}.{variant}"
    key = f"spirv.op_{descriptor_suffix}.{suffix}"
    mnemonic = mnemonic if suffix == "i32" else f"{mnemonic}.{suffix}"
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=key,
        operands=operands,
        feature_mask_words=(feature_bits,) if feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("lhs", "rhs"),
            result_value_types=(_scalar_result_value_type("i1"),),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _select_descriptor(
    *,
    key: str,
    mnemonic: str,
    operands: tuple[Operand, Operand, Operand, Operand],
    result_value_type: AsmResultValueType | None,
    feature_bits: int = 0,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=key,
        operands=operands,
        feature_mask_words=(feature_bits,) if feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("condition", "true_value", "false_value"),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _conversion_descriptor(row: ScalarConversion) -> Descriptor:
    result_value_type = _scalar_alu_result_value_type(row.result_type)
    return Descriptor(
        key=row.key,
        mnemonic=row.display_mnemonic,
        typed_bitcast=row.source_op_key == "bitcast",
        semantic_tag=row.key,
        operands=(_id_result(), _id_operand("input")),
        feature_mask_words=(row.feature_bits,) if row.feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("input",),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _integer_value_view_descriptor(row: IntegerValueViewConversion) -> Descriptor:
    result_value_type = _scalar_alu_result_value_type(row.result_type)
    return Descriptor(
        key=row.key,
        mnemonic=row.display_mnemonic,
        semantic_tag=row.key,
        operands=(_id_result(), _id_operand("input")),
        feature_mask_words=(row.feature_bits,) if row.feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("input",),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _builtin_index_descriptor(
    query_suffix: str,
    mnemonic_suffix: str,
    dimension: str,
) -> Descriptor:
    key = f"spirv.op_load_builtin.{query_suffix}.{dimension}"
    return Descriptor(
        key=key,
        mnemonic=f"OpLoadBuiltin.{mnemonic_suffix}.{dimension}",
        semantic_tag=key,
        operands=(_id_result(),),
        asm_forms=_asm(
            results=("dst",),
            result_value_types=(_scalar_result_value_type("index"),),
        ),
        schedule_class=_SCHEDULE_LOAD,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _builtin_index_descriptors() -> tuple[Descriptor, ...]:
    return tuple(
        _builtin_index_descriptor(
            query.descriptor_suffix,
            query.mnemonic_suffix,
            dimension.source_keyword,
        )
        for query in BUILTIN_INDEX_QUERIES
        for dimension in BUILTIN_DIMENSIONS
    )


def _builtin_scalar_index_descriptors() -> tuple[Descriptor, ...]:
    return tuple(
        Descriptor(
            key=f"spirv.op_load_builtin.{query.descriptor_suffix}",
            mnemonic=f"OpLoadBuiltin.{query.mnemonic_suffix}",
            semantic_tag=f"spirv.op_load_builtin.{query.descriptor_suffix}",
            operands=(_id_result(),),
            feature_mask_words=(query.feature_bits,) if query.feature_bits else (),
            asm_forms=_asm(
                results=("dst",),
                result_value_types=(_scalar_result_value_type("index"),),
            ),
            schedule_class=_SCHEDULE_LOAD,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )
        for query in BUILTIN_SCALAR_INDEX_QUERIES
    )


def _carrier_copy_descriptors() -> tuple[Descriptor, ...]:
    return (
        *(
            _unary_typed_descriptor(
                key=f"spirv.op_copy_object.{scalar.suffix}",
                mnemonic=f"OpCopyObject.{scalar.suffix}",
                semantic_tag=f"spirv.op_copy_object.{scalar.suffix}",
                operands=(_id_result(), _id_operand("input")),
                result_value_type=_scalar_alu_result_value_type(scalar),
                feature_bits=scalar.feature_bits,
            )
            for scalar in SCALAR_SELECT_TYPES
        ),
        _unary_typed_descriptor(
            key="spirv.op_copy_object.offset64",
            mnemonic="OpCopyObject.offset64",
            semantic_tag="spirv.op_copy_object.offset64",
            operands=(_offset64_result(), _offset64_operand("input")),
            result_value_type=None,
        ),
        _unary_typed_descriptor(
            key="spirv.op_copy_object.storage_buffer",
            mnemonic="OpCopyObject.storage_buffer",
            semantic_tag="spirv.op_copy_object.storage_buffer",
            operands=(
                _ptr_storage_buffer_result("dst"),
                _ptr_storage_buffer_operand("input"),
            ),
            result_value_type=None,
        ),
    )


def _conversion_descriptors() -> tuple[Descriptor, ...]:
    return (
        *(tuple(_conversion_descriptor(row) for row in LOW_SCALAR_CONVERSIONS)),
        *(
            tuple(
                _integer_value_view_descriptor(row)
                for row in INTEGER_VALUE_VIEW_CONVERSIONS
            )
        ),
    )


def _ternary_same_type_descriptor(
    *,
    key: str,
    mnemonic: str,
    semantic_tag: str,
    operands: tuple[Operand, Operand, Operand, Operand],
    result_value_type: AsmResultValueType,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=operands,
        asm_forms=_asm(
            results=("dst",),
            operands=("a", "b", "c"),
            result_value_types=(result_value_type,),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _unary_typed_descriptor(
    *,
    key: str,
    mnemonic: str,
    semantic_tag: str,
    operands: tuple[Operand, Operand],
    result_value_type: AsmResultValueType | None,
    feature_bits: int = 0,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=operands,
        feature_mask_words=(feature_bits,) if feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("input",),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _ordinary_vector_result(
    value_type: OrdinaryVectorInstructionType,
) -> Operand:
    if (
        isinstance(value_type, OrdinaryVectorComponentType)
        and value_type.kind == OrdinaryVectorComponentKind.OFFSET
    ):
        return _offset64_result()
    return _id_result()


def _ordinary_vector_operand(
    field_name: str,
    value_type: OrdinaryVectorInstructionType,
) -> Operand:
    if (
        isinstance(value_type, OrdinaryVectorComponentType)
        and value_type.kind == OrdinaryVectorComponentKind.OFFSET
    ):
        return _offset64_operand(field_name)
    return _id_operand(field_name)


def _ordinary_vector_result_value_type(
    value_type: OrdinaryVectorInstructionType,
) -> AsmResultValueType | None:
    component_type = (
        value_type.component_type
        if isinstance(value_type, OrdinaryVectorType)
        else value_type
    )
    if not component_type.source_types:
        return None
    if (
        isinstance(value_type, OrdinaryVectorComponentType)
        and component_type.kind == OrdinaryVectorComponentKind.OFFSET
    ):
        return None
    source_type = component_type.source_types[0]
    element_type = parse_scalar_type_kind(source_type)
    if element_type is None:
        raise ValueError(
            f"ordinary-vector component '{component_type.suffix}' has unknown "
            f"Loom source type '{source_type}'"
        )
    lane_count = (
        value_type.lane_count if isinstance(value_type, OrdinaryVectorType) else 0
    )
    return AsmResultValueType(element_type, vector_lane_count=lane_count)


def _ordinary_vector_descriptor(
    row: OrdinaryVectorInstruction,
    *,
    controls_contraction: bool = False,
    typed_bitcast: bool = False,
) -> Descriptor:
    has_component_index = row.component_index_maximum is not None
    result_value_type = _ordinary_vector_result_value_type(row.result_type)
    immediates = (
        (
            Immediate(
                "component_index",
                ImmediateKind.UNSIGNED,
                bit_width=32,
                unsigned_max=row.component_index_maximum,
            ),
        )
        if has_component_index
        else ()
    )
    if controls_contraction:
        immediates += (_FASTMATH_IMMEDIATE,)
    return Descriptor(
        key=row.key,
        mnemonic=row.mnemonic,
        typed_bitcast=typed_bitcast,
        semantic_tag=row.key,
        operands=(
            _ordinary_vector_result(row.result_type),
            *(
                _ordinary_vector_operand(name, operand_type)
                for name, operand_type in zip(
                    row.operand_names, row.operand_types, strict=True
                )
            ),
        ),
        immediates=immediates,
        feature_mask_words=(row.feature_bits,) if row.feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=row.operand_names,
            immediates=("component_index",) if has_component_index else (),
            result_value_types=(
                (result_value_type,) if result_value_type is not None else ()
            ),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _ordinary_vector_shuffle_descriptor(
    row: OrdinaryVectorShuffleInstruction,
) -> Descriptor:
    return Descriptor(
        key=row.key,
        mnemonic=row.mnemonic,
        semantic_tag=row.key,
        operands=(
            _ordinary_vector_result(row.result_type),
            _ordinary_vector_operand("source0", row.source0_type),
            _ordinary_vector_operand("source1", row.source1_type),
        ),
        immediates=tuple(
            Immediate(
                name,
                ImmediateKind.UNSIGNED,
                bit_width=32,
                unsigned_max=row.selector_maximum,
            )
            for name in row.selector_names
        ),
        feature_mask_words=(row.feature_bits,) if row.feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("source0", "source1"),
            immediates=row.selector_names,
            result_value_types=(_ordinary_vector_result_value_type(row.result_type),),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _subgroup_instruction_descriptor(row: SpirvSubgroupInstruction) -> Descriptor:
    result_value_type = _ordinary_vector_result_value_type(row.result_type)
    return Descriptor(
        key=row.key,
        mnemonic=row.mnemonic,
        semantic_tag=row.key,
        instruction_classes=(InstructionClass.OTHER,),
        operands=(
            _ordinary_vector_result(row.result_type),
            *(
                _ordinary_vector_operand(name, operand_type)
                for name, operand_type in zip(
                    row.operand_names, row.operand_types, strict=True
                )
            ),
        ),
        immediates=(
            (
                Immediate(
                    "cluster_size",
                    ImmediateKind.UNSIGNED,
                    bit_width=32,
                    unsigned_max=(1 << 32) - 1,
                ),
            )
            if row.clustered
            else ()
        ),
        effects=(
            Effect(
                EffectKind.CONVERGENT,
                flags=(EffectFlag.ORDERED,),
            ),
        ),
        feature_mask_words=(row.feature_bits,),
        asm_forms=_asm(
            results=("dst",),
            operands=row.operand_names,
            immediates=("cluster_size",) if row.clustered else (),
            result_value_types=(
                (result_value_type,) if result_value_type is not None else ()
            ),
        ),
        schedule_class=_SCHEDULE_VARIABLE,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _extended_math_descriptor(row: ExtendedMathInstruction) -> Descriptor:
    result_value_type = _ordinary_vector_result_value_type(row.value_type)
    return Descriptor(
        key=row.descriptor_key,
        mnemonic=row.mnemonic,
        semantic_tag=row.descriptor_key,
        operands=(
            _ordinary_vector_result(row.value_type),
            *(
                _ordinary_vector_operand(operand_name, row.value_type)
                for operand_name in row.operation.operand_names
            ),
        ),
        feature_mask_words=((row.feature_bits,) if row.feature_bits else ()),
        asm_forms=_asm(
            results=("dst",),
            operands=row.operation.operand_names,
            result_value_types=(
                (result_value_type,) if result_value_type is not None else ()
            ),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _address_conversion_descriptors() -> tuple[Descriptor, ...]:
    descriptors: list[Descriptor] = []
    for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS:
        scalar = (
            scalar_pair.signed if scalar_pair.bit_width == 64 else scalar_pair.unsigned
        )
        suffix = scalar.suffix
        feature_bits = scalar_pair.signed.feature_bits
        if scalar_pair.bit_width == 64:
            to_offset_opcode = "bitcast"
            to_offset_mnemonic = "OpBitcast"
        else:
            to_offset_opcode = "uconvert"
            to_offset_mnemonic = "OpUConvert"
        descriptors.append(
            _unary_typed_descriptor(
                key=f"spirv.op_{to_offset_opcode}.{suffix}.offset64",
                mnemonic=f"{to_offset_mnemonic}.{suffix}.offset64",
                semantic_tag=f"spirv.op_{to_offset_opcode}.{suffix}.offset64",
                operands=(_offset64_result(), _id_operand("input")),
                result_value_type=None,
                feature_bits=feature_bits,
            )
        )
        if scalar_pair.bit_width < 64:
            signed_suffix = scalar_pair.signed.suffix
            descriptors.append(
                _unary_typed_descriptor(
                    key=f"spirv.op_s_convert.{signed_suffix}.offset64",
                    mnemonic=f"OpSConvert.{signed_suffix}.offset64",
                    semantic_tag=f"spirv.op_s_convert.{signed_suffix}.offset64",
                    operands=(_offset64_result(), _id_operand("input")),
                    result_value_type=None,
                    feature_bits=feature_bits,
                )
            )

        if scalar_pair.bit_width == 64:
            from_offset_opcode = "bitcast"
            from_offset_mnemonic = "OpBitcast"
        else:
            from_offset_opcode = "uconvert"
            from_offset_mnemonic = "OpUConvert"
        descriptors.append(
            _unary_typed_descriptor(
                key=f"spirv.op_{from_offset_opcode}.offset64.{suffix}",
                mnemonic=f"{from_offset_mnemonic}.offset64.{suffix}",
                semantic_tag=f"spirv.op_{from_offset_opcode}.offset64.{suffix}",
                operands=(_id_result(), _offset64_operand("input")),
                result_value_type=_scalar_alu_result_value_type(scalar),
                feature_bits=feature_bits,
            )
        )
    return tuple(descriptors)


# OpLoad, OpStore and the corresponding cooperative matrix instructions
# take Memory Operands. Atomic operations have distinct operand layouts.
_MEMORY_OPERAND_FLAGS = (EffectFlag.DEPENDENCY, EffectFlag.SUPPORTS_NON_TEMPORAL)


def _storage_buffer_effect(
    kind: EffectKind,
    scalar: StorageBufferScalar | StorageBufferVector,
) -> Effect:
    return Effect(
        kind,
        memory_space=MemorySpace.GLOBAL,
        flags=_MEMORY_OPERAND_FLAGS,
        width_bits=scalar.byte_width * 8,
    )


def _logical_storage_effect(
    space: str,
    kind: EffectKind,
    scalar: StorageBufferScalar,
) -> Effect:
    return Effect(
        kind,
        memory_space=MemorySpace.WORKGROUP
        if space == "workgroup"
        else MemorySpace.STACK,
        flags=_MEMORY_OPERAND_FLAGS,
        width_bits=scalar.byte_width * 8,
    )


def _cooperative_matrix_effect(kind: EffectKind, memory_space: str) -> Effect:
    # The stride operand determines the footprint; a compact tile byte count
    # would understate padded or transposed accesses.
    return Effect(
        kind,
        memory_space=(
            MemorySpace.WORKGROUP if memory_space == "workgroup" else MemorySpace.GLOBAL
        ),
        flags=_MEMORY_OPERAND_FLAGS,
    )


def _atomic_effects(
    storage_class: AtomicStorageClass,
    scalar: AtomicIntegerScalar | AtomicFloatScalar,
    form: str,
) -> tuple[Effect, ...]:
    memory_space = (
        MemorySpace.GLOBAL
        if storage_class.suffix == "storage_buffer"
        else MemorySpace.WORKGROUP
    )
    kinds = {
        "load": (EffectKind.READ,),
        "store": (EffectKind.WRITE,),
    }.get(form, (EffectKind.READ, EffectKind.WRITE))
    return tuple(
        Effect(
            kind,
            memory_space=memory_space,
            # Atomic observations are visible even inside a resultless loop.
            flags=(EffectFlag.DEPENDENCY, EffectFlag.ORDERED),
            width_bits=scalar.byte_width * 8,
        )
        for kind in kinds
    )


def _atomic_pointer_operand(
    storage_class: AtomicStorageClass,
    scalar_suffix: str,
) -> Operand:
    if storage_class.suffix == "storage_buffer":
        return _ptr_storage_buffer_operand("ptr")
    if storage_class.suffix == "workgroup":
        return Operand(
            "ptr",
            OperandRole.RESOURCE,
            (RegClassAlt(f"spirv.ptr.workgroup.{scalar_suffix}"),),
        )
    raise ValueError(f"unknown atomic storage class '{storage_class.suffix}'")


def _atomic_descriptor(
    form: str,
    scalar: AtomicIntegerScalar,
    storage_class: AtomicStorageClass,
    scope: AtomicScope,
    *,
    operation: AtomicIntegerOperation | None = None,
    success_ordering: AtomicOrdering | None = None,
) -> Descriptor:
    key = atomic_descriptor_key(
        form,
        scalar,
        storage_class,
        scope,
        operation=operation,
        success_ordering=success_ordering,
    )
    pointer = _atomic_pointer_operand(storage_class, scalar.suffix)
    if form == "cmpxchg":
        if success_ordering is None:
            raise ValueError("compare-exchange descriptor requires success ordering")
        mnemonic = f"OpAtomicCompareExchange.{success_ordering.source_keyword}.{form}"
        operands = (
            _id_result("old"),
            pointer,
            _id_operand("replacement"),
            _id_operand("expected"),
        )
        immediates = (_atomic_failure_ordering_immediate(success_ordering),)
        asm_results = ("old",)
        asm_operands = ("ptr", "replacement", "expected")
        asm_immediates = ("failure_ordering",)
    else:
        if form in ("load", "store"):
            mnemonic = "OpAtomic" + form.title()
        else:
            assert operation is not None
            mnemonic = f"{operation.mnemonic}.{form}"
        asm_results = ("old",) if form in ("load", "rmw") else ()
        asm_operands = ("ptr",) if form == "load" else ("ptr", "value")
        operands = (
            *(_id_result(name) for name in asm_results),
            pointer,
            *(_id_operand(name) for name in asm_operands[1:]),
        )
        immediates = (_atomic_ordering_immediate(scope, form),)
        asm_immediates = ("ordering",)
    feature_bits = atomic_feature_bits(scalar, storage_class, scope)
    return Descriptor(
        key=key,
        mnemonic=(
            f"{mnemonic}.{storage_class.suffix}.{scalar.suffix}.{scope.source_keyword}"
        ),
        semantic_tag=key,
        operands=operands,
        immediates=immediates,
        feature_mask_words=(feature_bits,) if feature_bits else (),
        asm_forms=_asm(
            results=asm_results,
            operands=asm_operands,
            immediates=asm_immediates,
            result_value_types=(
                (_scalar_result_value_type(scalar.source_type),) if asm_results else ()
            ),
        ),
        effects=_atomic_effects(storage_class, scalar, form),
        schedule_class=_SCHEDULE_ATOMIC,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _atomic_descriptors() -> tuple[Descriptor, ...]:
    descriptors: list[Descriptor] = []
    for scalar in ATOMIC_INTEGER_SCALARS:
        for storage_class in ATOMIC_STORAGE_CLASSES:
            for scope in native_atomic_scopes(storage_class):
                descriptors.extend(
                    _atomic_descriptor(form, scalar, storage_class, scope)
                    for form in ("load", "store")
                )
                for operation in ATOMIC_INTEGER_OPERATIONS:
                    if operation.supports_reduce:
                        descriptors.append(
                            _atomic_descriptor(
                                "reduce",
                                scalar,
                                storage_class,
                                scope,
                                operation=operation,
                            )
                        )
                    descriptors.append(
                        _atomic_descriptor(
                            "rmw",
                            scalar,
                            storage_class,
                            scope,
                            operation=operation,
                        )
                    )
                descriptors.extend(
                    _atomic_descriptor(
                        "cmpxchg",
                        scalar,
                        storage_class,
                        scope,
                        success_ordering=success_ordering,
                    )
                    for success_ordering in scope.orderings
                )
    return tuple(descriptors)


def _float_atomic_descriptor(
    form: str,
    strategy: str,
    scalar: AtomicFloatScalar,
    storage_class: AtomicStorageClass,
    scope: AtomicScope,
    *,
    operation: AtomicFloatOperation | None = None,
    success_ordering: AtomicOrdering | None = None,
) -> Descriptor:
    key = float_atomic_descriptor_key(
        form,
        strategy,
        scalar,
        storage_class,
        scope,
        operation=operation,
        success_ordering=success_ordering,
    )
    pointer_suffix = scalar.suffix
    if strategy != "native":
        if scalar.integer_suffix is None:
            raise ValueError(f"{scalar.source_type} has no integer atomic carrier")
        pointer_suffix = scalar.integer_suffix
    pointer = _atomic_pointer_operand(storage_class, pointer_suffix)
    if form == "cmpxchg":
        if success_ordering is None or strategy != "bitcast":
            raise ValueError("floating compare-exchange requires bitcast strategy")
        mnemonic = f"OpAtomicCompareExchange.{success_ordering.source_keyword}.bitcast"
        operands = (
            _id_result("old"),
            pointer,
            _id_operand("replacement"),
            _id_operand("expected"),
        )
        immediates = (_atomic_failure_ordering_immediate(success_ordering),)
        asm_results = ("old",)
        asm_operands = ("ptr", "replacement", "expected")
        asm_immediates = ("failure_ordering",)
    else:
        if operation is None:
            raise ValueError(f"{form} descriptor requires an atomic operation")
        if strategy == "native":
            if operation.native_mnemonic is None:
                raise ValueError(
                    f"{operation.source_kind} has no native SPIR-V instruction"
                )
            mnemonic = operation.native_mnemonic
        elif strategy == "bitcast":
            if operation.source_kind != "xchgf":
                raise ValueError("only floating exchange has a direct bitcast form")
            mnemonic = "OpAtomicExchange.bitcast"
        elif strategy in ("cas", "cas_preserve"):
            if operation.source_kind == "xchgf":
                raise ValueError("floating exchange uses the direct bitcast form")
            mnemonic = f"OpAtomicCompareExchange.loop.{operation.suffix}"
            if strategy == "cas_preserve":
                mnemonic += ".noftz"
        else:
            raise ValueError(f"unknown floating atomic strategy '{strategy}'")
        operands = (
            *((_id_result("old"),) if form == "rmw" else ()),
            pointer,
            _id_operand("value"),
        )
        immediates = (_atomic_ordering_immediate(scope, form),)
        asm_results = ("old",) if form == "rmw" else ()
        asm_operands = ("ptr", "value")
        asm_immediates = ("ordering",)
    feature_bits = (
        float_atomic_native_feature_bits(scalar, operation, storage_class, scope)
        if strategy == "native" and operation is not None
        else float_atomic_cas_feature_bits(scalar, storage_class, scope)
    )
    if strategy == "cas_preserve":
        feature_bits |= feature_bit_value("float32_denorm_preserve")
    return Descriptor(
        key=key,
        mnemonic=(
            f"{mnemonic}.{form}.{storage_class.suffix}.{scalar.suffix}."
            f"{scope.source_keyword}"
        ),
        semantic_tag=key,
        operands=operands,
        immediates=immediates,
        feature_mask_words=(feature_bits,) if feature_bits else (),
        asm_forms=_asm(
            results=asm_results,
            operands=asm_operands,
            immediates=asm_immediates,
            result_value_types=(
                (_scalar_result_value_type(scalar.source_type),) if asm_results else ()
            ),
        ),
        effects=_atomic_effects(storage_class, scalar, form),
        schedule_class=_SCHEDULE_ATOMIC,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _float_atomic_descriptors() -> tuple[Descriptor, ...]:
    descriptors: list[Descriptor] = []
    for scalar in ATOMIC_FLOAT_SCALARS:
        for storage_class in ATOMIC_STORAGE_CLASSES:
            for scope in native_atomic_scopes(storage_class):
                for operation in ATOMIC_FLOAT_OPERATIONS:
                    if operation.native_opcode is not None:
                        if operation.supports_reduce:
                            descriptors.append(
                                _float_atomic_descriptor(
                                    "reduce",
                                    "native",
                                    scalar,
                                    storage_class,
                                    scope,
                                    operation=operation,
                                )
                            )
                        descriptors.append(
                            _float_atomic_descriptor(
                                "rmw",
                                "native",
                                scalar,
                                storage_class,
                                scope,
                                operation=operation,
                            )
                        )
                    if scalar.integer_scalar_enum is None:
                        continue
                    if operation.source_kind == "xchgf":
                        descriptors.append(
                            _float_atomic_descriptor(
                                "rmw",
                                "bitcast",
                                scalar,
                                storage_class,
                                scope,
                                operation=operation,
                            )
                        )
                        continue
                    descriptors.extend(
                        _float_atomic_descriptor(
                            form,
                            strategy,
                            scalar,
                            storage_class,
                            scope,
                            operation=operation,
                        )
                        for strategy in float_atomic_cas_strategies(scalar, operation)
                        for form in (
                            ("reduce", "rmw") if operation.supports_reduce else ("rmw",)
                        )
                    )
                if scalar.integer_scalar_enum is None:
                    continue
                descriptors.extend(
                    _float_atomic_descriptor(
                        "cmpxchg",
                        "bitcast",
                        scalar,
                        storage_class,
                        scope,
                        success_ordering=success_ordering,
                    )
                    for success_ordering in scope.orderings
                )
    return tuple(descriptors)


def _ptr_access_chain_storage_buffer_descriptor(
    scalar: StorageBufferScalar | StorageBufferVector,
) -> Descriptor:
    return Descriptor(
        key=f"spirv.op_ptr_access_chain.storage_buffer.{scalar.suffix}.byte_offset",
        mnemonic=f"OpPtrAccessChain.storage_buffer.{scalar.suffix}.byte_offset",
        semantic_tag=f"spirv.op_ptr_access_chain.storage_buffer.{scalar.suffix}.byte_offset",
        operands=(
            _ptr_storage_buffer_result(),
            _ptr_storage_buffer_operand("base"),
            _offset64_operand("byte_offset"),
        ),
        feature_mask_words=(
            feature_bit_value("physical_storage_buffer")
            | feature_bit_value("int64")
            | scalar.storage_feature_bits,
        ),
        asm_forms=_asm(results=("ptr",), operands=("base", "byte_offset")),
        schedule_class=_SCHEDULE_VARIABLE,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
        instruction_classes=(InstructionClass.OTHER,),
    )


def storage_buffer_alignment_immediate(minimum_alignment: int) -> Immediate:
    # A physical access may promise stronger alignment than its component
    # requires. Restrict the exponent to powers of two representable in u32.
    minimum = minimum_alignment.bit_length() - 1
    return Immediate(
        "alignment_log2",
        ImmediateKind.SIGNED,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        bit_width=6,
        signed_min=minimum,
        unsigned_max=31,
        default_value=minimum,
    )


def _load_storage_buffer_descriptor(
    scalar: StorageBufferScalar | StorageBufferVector,
) -> Descriptor:
    result_value_type = (
        _scalar_result_value_type(scalar.source_type)
        if isinstance(scalar, StorageBufferScalar) and scalar.source_rule_enabled
        else None
    )
    return Descriptor(
        key=f"spirv.op_load.storage_buffer.{scalar.suffix}",
        mnemonic=f"OpLoad.storage_buffer.{scalar.suffix}",
        semantic_tag=f"spirv.op_load.storage_buffer.{scalar.suffix}",
        operands=(_id_result(), _ptr_storage_buffer_operand("ptr")),
        immediates=(storage_buffer_alignment_immediate(scalar.minimum_alignment),),
        effects=(_storage_buffer_effect(EffectKind.READ, scalar),),
        feature_mask_words=(scalar.storage_feature_bits,)
        if scalar.storage_feature_bits
        else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("ptr",),
            immediates=("alignment_log2",),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_LOAD,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _store_storage_buffer_descriptor(
    scalar: StorageBufferScalar | StorageBufferVector,
) -> Descriptor:
    return Descriptor(
        key=f"spirv.op_store.storage_buffer.{scalar.suffix}",
        mnemonic=f"OpStore.storage_buffer.{scalar.suffix}",
        semantic_tag=f"spirv.op_store.storage_buffer.{scalar.suffix}",
        operands=(_ptr_storage_buffer_operand("ptr"), _id_operand("value")),
        immediates=(storage_buffer_alignment_immediate(scalar.minimum_alignment),),
        effects=(_storage_buffer_effect(EffectKind.WRITE, scalar),),
        feature_mask_words=(scalar.storage_feature_bits,)
        if scalar.storage_feature_bits
        else (),
        asm_forms=_asm(operands=("ptr", "value"), immediates=("alignment_log2",)),
        schedule_class=_SCHEDULE_STORE,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _storage_buffer_descriptors() -> tuple[Descriptor, ...]:
    # The published table is read-only for the duration of the dispatch.
    # Its entries and base pointer each occupy two 32-bit words.
    address_words = STORAGE_BUFFER_ADDRESS_WORDS
    address_type = parse_scalar_type_kind(address_words.component.source_type)
    assert address_type is not None
    descriptors = [
        Descriptor(
            key="spirv.op_load.address_table.v2i32",
            mnemonic="OpLoad.address_table.v2i32",
            semantic_tag="spirv.op_load.address_table.v2i32",
            operands=(_id_result(), _id_operand("base"), _id_operand("index")),
            feature_mask_words=(feature_bit_value("physical_storage_buffer"),),
            effects=(_storage_buffer_effect(EffectKind.READ, address_words),),
            asm_forms=_asm(
                results=("dst",),
                operands=("base", "index"),
                result_value_types=(
                    AsmResultValueType(address_type, vector_lane_count=2),
                ),
            ),
            schedule_class=_SCHEDULE_LOAD,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
    ]
    for bits, cast in STORAGE_BUFFER_ADDRESS_CASTS:
        mnemonic = "Op" + cast.title().replace("_", "")
        bits_type = (
            AsmResultValueType(address_type, vector_lane_count=bits.lane_count)
            if isinstance(bits, StorageBufferVector)
            else _scalar_result_value_type(bits.source_type)
        )
        for suffix, operands, result_type in (
            (
                f"{bits.suffix}.address",
                (_ptr_storage_buffer_result("dst"), _id_operand("input")),
                None,
            ),
            (
                f"address.{bits.suffix}",
                (_id_result(), _ptr_storage_buffer_operand("input")),
                bits_type,
            ),
        ):
            key = f"spirv.op_{cast}.{suffix}"
            descriptors.append(
                _unary_typed_descriptor(
                    key=key,
                    mnemonic=f"{mnemonic}.{suffix}",
                    semantic_tag=key,
                    operands=operands,
                    result_value_type=result_type,
                    feature_bits=feature_bit_value("physical_storage_buffer")
                    | bits.storage_feature_bits,
                )
            )
    for scalar in STORAGE_BUFFER_TRANSFERS:
        address_features = (
            feature_bit_value("physical_storage_buffer") | scalar.storage_feature_bits
        )
        key = f"spirv.op_bitcast.v2i32.storage_buffer.{scalar.suffix}"
        descriptors.append(
            _unary_typed_descriptor(
                key=key,
                mnemonic=f"OpBitcast.v2i32.storage_buffer.{scalar.suffix}",
                semantic_tag=key,
                operands=(_ptr_storage_buffer_result("dst"), _id_operand("input")),
                result_value_type=None,
                feature_bits=address_features,
            )
        )
        key = f"spirv.op_bitcast.storage_buffer.{scalar.suffix}.address"
        descriptors.append(
            _unary_typed_descriptor(
                key=key,
                mnemonic=f"OpBitcast.storage_buffer.{scalar.suffix}.address",
                semantic_tag=key,
                operands=(
                    _ptr_storage_buffer_result("dst"),
                    _ptr_storage_buffer_operand("input"),
                ),
                result_value_type=None,
                feature_bits=address_features,
            )
        )
        # An element_index advances an already typed pointer. An
        # address_index starts at the untyped address of a buffer root.
        for opcode, base in (
            ("ptr_access_chain", "element_index"),
            *((op, "address_index") for op in storage_buffer_index_opcodes(scalar)),
        ):
            suffix = f"storage_buffer.{scalar.suffix}.{base}"
            key = f"spirv.op_{opcode}.{suffix}"
            descriptors.append(
                _binary_same_type_descriptor(
                    key=key,
                    mnemonic=f"Op{opcode.title().replace('_', '')}.{suffix}",
                    semantic_tag=key,
                    operands=(
                        _ptr_storage_buffer_result("dst"),
                        _ptr_storage_buffer_operand("lhs"),
                        _id_operand("rhs"),
                    ),
                    result_value_type=None,
                    feature_bits=address_features,
                )
            )
        descriptors.append(_ptr_access_chain_storage_buffer_descriptor(scalar))
        descriptors.append(_load_storage_buffer_descriptor(scalar))
        descriptors.append(_store_storage_buffer_descriptor(scalar))
    return tuple(descriptors)


def _storage_payload_conversion(
    source: StorageBufferScalar, target: StorageBufferScalar
) -> Descriptor:
    key = f"spirv.op_u_convert.storage_buffer.{source.suffix}.{target.suffix}"
    return _unary_typed_descriptor(
        key=key,
        mnemonic=f"OpUConvert.storage_buffer.{source.suffix}.{target.suffix}",
        semantic_tag=key,
        operands=(_id_result(), _id_operand("input")),
        result_value_type=None,
        feature_bits=source.storage_feature_bits | target.storage_feature_bits,
    )


def _access_chain_logical_descriptor(
    space: str,
    scalar: StorageBufferScalar,
    coordinate: str,
) -> Descriptor:
    return Descriptor(
        key=f"spirv.op_access_chain.{space}.{scalar.suffix}.{coordinate}",
        mnemonic=f"OpAccessChain.{space}.{scalar.suffix}.{coordinate}",
        semantic_tag=f"spirv.op_access_chain.{space}.{scalar.suffix}.{coordinate}",
        operands=(
            _logical_pointer_operand(space, scalar, "ptr", OperandRole.RESULT),
            _logical_pointer_operand(space, scalar, "base", array=True),
            _offset64_operand(coordinate)
            if coordinate == "byte_offset"
            else _id_operand(coordinate),
        ),
        feature_mask_words=(scalar.register_feature_bits,)
        if scalar.register_feature_bits
        else (),
        asm_forms=_asm(results=("ptr",), operands=("base", coordinate)),
        schedule_class=_SCHEDULE_VARIABLE,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
        instruction_classes=(InstructionClass.OTHER,),
    )


def _load_logical_descriptor(space: str, scalar: StorageBufferScalar) -> Descriptor:
    result_value_type = (
        _scalar_result_value_type(scalar.source_type)
        if scalar.source_rule_enabled
        else None
    )
    return Descriptor(
        key=f"spirv.op_load.{space}.{scalar.suffix}",
        mnemonic=f"OpLoad.{space}.{scalar.suffix}",
        semantic_tag=f"spirv.op_load.{space}.{scalar.suffix}",
        operands=(_id_result(), _logical_pointer_operand(space, scalar, "ptr")),
        effects=(_logical_storage_effect(space, EffectKind.READ, scalar),),
        feature_mask_words=(scalar.register_feature_bits,)
        if scalar.register_feature_bits
        else (),
        asm_forms=_asm(
            results=("dst",),
            operands=("ptr",),
            result_value_types=_single_result_value_types(result_value_type),
        ),
        schedule_class=_SCHEDULE_LOAD,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _store_logical_descriptor(space: str, scalar: StorageBufferScalar) -> Descriptor:
    return Descriptor(
        key=f"spirv.op_store.{space}.{scalar.suffix}",
        mnemonic=f"OpStore.{space}.{scalar.suffix}",
        semantic_tag=f"spirv.op_store.{space}.{scalar.suffix}",
        operands=(
            _logical_pointer_operand(space, scalar, "ptr"),
            _id_operand("value"),
        ),
        effects=(_logical_storage_effect(space, EffectKind.WRITE, scalar),),
        feature_mask_words=(scalar.register_feature_bits,)
        if scalar.register_feature_bits
        else (),
        asm_forms=_asm(operands=("ptr", "value")),
        schedule_class=_SCHEDULE_STORE,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _logical_storage_descriptors(space: str) -> tuple[Descriptor, ...]:
    descriptors: list[Descriptor] = []
    for scalar in STORAGE_BUFFER_SCALARS:
        descriptors.extend(
            _access_chain_logical_descriptor(space, scalar, coordinate)
            for coordinate in ("element_index", "byte_offset")
        )
        descriptors.append(_load_logical_descriptor(space, scalar))
        descriptors.append(_store_logical_descriptor(space, scalar))
    return tuple(descriptors)


def _control_barrier_descriptor(case: ControlBarrierCase) -> Descriptor:
    memory_space = {
        "global": MemorySpace.GLOBAL,
        "workgroup": MemorySpace.WORKGROUP,
    }[case.memory_space.source_keyword]
    return Descriptor(
        key=case.descriptor_key,
        mnemonic=case.mnemonic,
        semantic_tag=case.descriptor_key,
        instruction_classes=(InstructionClass.EXECUTION_BARRIER,),
        operands=(),
        effects=(
            Effect(
                EffectKind.BARRIER,
                memory_space=memory_space,
                flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
            ),
            Effect(
                EffectKind.CONVERGENT,
                flags=(EffectFlag.ORDERED,),
            ),
        ),
        asm_forms=_asm(),
        schedule_class=_SCHEDULE_VARIABLE,
        flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.BARRIER),
    )


def _control_barrier_descriptors() -> tuple[Descriptor, ...]:
    return tuple(_control_barrier_descriptor(case) for case in CONTROL_BARRIER_CASES)


_COOPERATIVE_MATRIX_LAYOUT_IMMEDIATE = Immediate(
    "memory_layout", ImmediateKind.UNSIGNED, bit_width=1, unsigned_max=1
)


def _cooperative_matrix_load_descriptor(
    *,
    matrix_type: CooperativeMatrixType,
    memory: CooperativeMatrixMemory,
) -> Descriptor:
    key = matrix_type.memory_key("load", memory)
    feature_bits = matrix_type.feature_bits | memory.feature_bits
    pointer = (
        _ptr_workgroup_scalar_operand(memory.carrier, "ptr")
        if memory.space == "workgroup"
        else _ptr_storage_buffer_operand("ptr")
    )
    return Descriptor(
        key=key,
        mnemonic=key.replace(
            "spirv.op_cooperative_matrix_load_khr", "OpCooperativeMatrixLoadKHR"
        ),
        semantic_tag=key,
        operands=(_id_result(), pointer, _id_operand("stride")),
        immediates=(_COOPERATIVE_MATRIX_LAYOUT_IMMEDIATE,),
        effects=(
            _cooperative_matrix_effect(EffectKind.READ, memory.space),
            Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),
        ),
        feature_mask_words=(feature_bits,),
        asm_forms=_asm(
            results=("dst",), operands=("ptr", "stride"), immediates=("memory_layout",)
        ),
        schedule_class=_SCHEDULE_LOAD,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _cooperative_matrix_store_descriptor(
    *,
    matrix_type: CooperativeMatrixType,
    memory: CooperativeMatrixMemory,
) -> Descriptor:
    key = matrix_type.memory_key("store", memory)
    feature_bits = matrix_type.feature_bits | memory.feature_bits
    pointer = (
        _ptr_workgroup_scalar_operand(memory.carrier, "ptr")
        if memory.space == "workgroup"
        else _ptr_storage_buffer_operand("ptr")
    )
    return Descriptor(
        key=key,
        mnemonic=key.replace(
            "spirv.op_cooperative_matrix_store_khr", "OpCooperativeMatrixStoreKHR"
        ),
        semantic_tag=key,
        operands=(pointer, _id_operand("value"), _id_operand("stride")),
        immediates=(_COOPERATIVE_MATRIX_LAYOUT_IMMEDIATE,),
        effects=(
            _cooperative_matrix_effect(EffectKind.WRITE, memory.space),
            Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),
        ),
        feature_mask_words=(feature_bits,),
        asm_forms=_asm(
            operands=("ptr", "value", "stride"), immediates=("memory_layout",)
        ),
        schedule_class=_SCHEDULE_STORE,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _cooperative_matrix_mul_add_descriptor(
    *,
    case: CooperativeMatrixCase,
) -> Descriptor:
    key = cooperative_matrix_descriptor_key(
        "op_cooperative_matrix_mul_add_khr",
        element=case.element,
        m_size=case.m_size,
        n_size=case.n_size,
        k_size=case.k_size,
        accumulator=case.accumulator,
        scope="subgroup",
        operand_mode=case.operand_mode,
    )
    operand_mode_part = f".{case.operand_mode}" if case.operand_mode else ""
    return Descriptor(
        key=key,
        mnemonic=(
            f"OpCooperativeMatrixMulAddKHR.{case.element}."
            f"{case.m_size}x{case.n_size}x{case.k_size}."
            f"{case.accumulator}.subgroup"
            f"{operand_mode_part}"
        ),
        semantic_tag=key,
        operands=(
            _id_result(),
            _id_operand("lhs"),
            _id_operand("rhs"),
            _id_operand("acc"),
        ),
        feature_mask_words=(case.feature_bits,),
        asm_forms=_asm(results=("dst",), operands=("lhs", "rhs", "acc")),
        schedule_class=_SCHEDULE_MATRIX,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _cooperative_matrix_arithmetic_descriptor(
    matrix_type: CooperativeMatrixType, operation: CooperativeMatrixArithmetic
) -> Descriptor:
    key = matrix_type.arithmetic_key(operation)
    names = ("lhs", "rhs") if operation.operand_count == 2 else ("value",)
    immediates = (_FASTMATH_IMMEDIATE,) if operation.controls_contraction else ()
    return Descriptor(
        key=key,
        mnemonic=key.replace(f"spirv.op_{operation.suffix}", operation.mnemonic),
        semantic_tag=key,
        operands=(_id_result(), *(_id_operand(name) for name in names)),
        immediates=immediates,
        feature_mask_words=(matrix_type.feature_bits,),
        effects=(Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),),
        asm_forms=_asm(results=("dst",), operands=names),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _cooperative_matrix_descriptors() -> tuple[Descriptor, ...]:
    descriptors = [
        Descriptor(
            key=matrix_type.constructor_key,
            mnemonic=matrix_type.constructor_key.replace(
                "spirv.op_composite_construct", "OpCompositeConstruct"
            ),
            semantic_tag=matrix_type.constructor_key,
            operands=(_id_result(), _id_operand("component")),
            feature_mask_words=(matrix_type.feature_bits,),
            effects=(Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),),
            asm_forms=_asm(results=("dst",), operands=("component",)),
            schedule_class=_SCHEDULE_ALU,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )
        for matrix_type in COOPERATIVE_MATRIX_TYPES
    ]
    descriptors.extend(
        _cooperative_matrix_arithmetic_descriptor(matrix_type, operation)
        for matrix_type in COOPERATIVE_MATRIX_TYPES
        for operation in COOPERATIVE_MATRIX_ARITHMETIC
        if operation.supports(matrix_type)
    )
    descriptors.extend(
        _cooperative_matrix_math_descriptor(row)
        for row in COOPERATIVE_MATRIX_MATH_INSTRUCTIONS
    )
    for matrix_type in COOPERATIVE_MATRIX_TYPES:
        for arity in range(1, 4):
            key = matrix_type.component_call_key(arity)
            names = ("x", "y", "z")[:arity]
            descriptors.append(
                Descriptor(
                    key=key,
                    mnemonic=key.replace("spirv.op_function_call", "OpFunctionCall"),
                    semantic_tag=key,
                    operands=(_id_result(), *(_id_operand(name) for name in names)),
                    immediates=(
                        Immediate("callee", ImmediateKind.SYMBOL, bit_width=32),
                    ),
                    feature_mask_words=(matrix_type.feature_bits,),
                    effects=(
                        Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),
                    ),
                    asm_forms=_asm(
                        results=("dst",), operands=names, immediates=("callee",)
                    ),
                    schedule_class=_SCHEDULE_ALU,
                    flags=(DescriptorFlag.DEAD_REMOVABLE,),
                )
            )
    descriptors.extend(
        descriptor
        for matrix_type in COOPERATIVE_MATRIX_TYPES
        for memory in cooperative_matrix_memory_variants(matrix_type.scalar)
        for descriptor in (
            _cooperative_matrix_load_descriptor(matrix_type=matrix_type, memory=memory),
            _cooperative_matrix_store_descriptor(
                matrix_type=matrix_type, memory=memory
            ),
        )
    )
    descriptors.extend(
        _cooperative_matrix_mul_add_descriptor(case=case)
        for case in COOPERATIVE_MATRIX_CASES
    )
    return tuple(descriptors)


def _cooperative_matrix_math_descriptor(
    row: CooperativeMatrixMathInstruction,
) -> Descriptor:
    return Descriptor(
        key=row.descriptor_key,
        mnemonic=row.mnemonic,
        semantic_tag=row.descriptor_key,
        operands=(
            _id_result(),
            *(_id_operand(name) for name in row.operation.operand_names),
        ),
        feature_mask_words=(row.feature_bits,),
        effects=(Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),),
        asm_forms=_asm(results=("dst",), operands=row.operation.operand_names),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _scalar_binary_descriptor(
    scalar: ScalarAluType,
    operation: ScalarBinaryOperation,
    *,
    controls_contraction: bool = False,
) -> Descriptor:
    key = f"spirv.op_{operation.descriptor_suffix}.{scalar.suffix}"
    mnemonic = (
        operation.mnemonic
        if scalar.suffix == "i32"
        else f"{operation.mnemonic}.{scalar.suffix}"
    )
    return _binary_same_type_descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=key,
        operands=(_id_result(), _id_operand("lhs"), _id_operand("rhs")),
        result_value_type=_scalar_alu_result_value_type(scalar),
        feature_bits=scalar.feature_bits,
        immediates=((_FASTMATH_IMMEDIATE,) if controls_contraction else ()),
    )


def _integer_constant_descriptor(scalar_pair: IntegerAluTypePair) -> Descriptor:
    scalar = scalar_pair.signed
    key = f"spirv.op_constant.{scalar.suffix}"
    immediate = _integer_constant_immediate(scalar_pair)
    return Descriptor(
        key=key,
        mnemonic=f"OpConstant.{scalar.suffix}",
        semantic_tag=key,
        operands=(_id_result(),),
        op_kind=DescriptorOpKind.CONST,
        immediates=(immediate,),
        feature_mask_words=(scalar.feature_bits,) if scalar.feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            immediates=(immediate.field_name,),
            result_value_types=(_scalar_result_value_type(scalar_pair.source_type),),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_constant_descriptor(scalar: FloatConstantType) -> Descriptor:
    key = f"spirv.op_constant.{scalar.suffix}"
    immediate = _float_constant_immediate(scalar)
    return Descriptor(
        key=key,
        mnemonic=f"OpConstant.{scalar.suffix}",
        semantic_tag=key,
        operands=(_id_result(),),
        op_kind=DescriptorOpKind.CONST,
        immediates=(immediate,),
        feature_mask_words=(scalar.feature_bits,) if scalar.feature_bits else (),
        asm_forms=_asm(
            results=("dst",),
            immediates=(immediate.field_name,),
            result_value_types=(_scalar_result_value_type(scalar.source_type),),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _boolean_constant_descriptor(row: BooleanConstant) -> Descriptor:
    key = f"spirv.op_constant_{row.descriptor_suffix}.bool"
    return Descriptor(
        key=key,
        mnemonic=f"{row.mnemonic}.bool",
        semantic_tag=key,
        operands=(_id_result(),),
        op_kind=DescriptorOpKind.CONST,
        asm_forms=_asm(
            results=("dst",),
            result_value_types=(_scalar_result_value_type("i1"),),
        ),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _boolean_binary_descriptor(operation: ScalarBinaryOperation) -> Descriptor:
    key = f"spirv.op_{operation.descriptor_suffix}.bool"
    return _binary_same_type_descriptor(
        key=key,
        mnemonic=f"{operation.mnemonic}.bool",
        semantic_tag=key,
        operands=(_id_result(), _id_operand("lhs"), _id_operand("rhs")),
        result_value_type=_scalar_result_value_type("i1"),
    )


def _scalar_binary_descriptors() -> tuple[Descriptor, ...]:
    descriptors = [
        _scalar_binary_descriptor(scalar, operation)
        for scalar in SIGNED_INTEGER_SCALAR_ALU_TYPES
        for operation in SIGNED_INTEGER_BINARY_OPERATIONS
    ]
    descriptors.extend(
        _scalar_binary_descriptor(scalar, operation)
        for scalar in SIGNED_INTEGER_SCALAR_ALU_TYPES
        for operation in INTEGER_BITWISE_BINARY_OPERATIONS
    )
    descriptors.extend(
        _scalar_binary_descriptor(scalar_pair.unsigned, operation)
        for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS
        for operation in UNSIGNED_INTEGER_BINARY_OPERATIONS
    )
    descriptors.extend(
        _scalar_binary_descriptor(
            scalar,
            operation,
            controls_contraction=True,
        )
        for scalar in FLOAT_SCALAR_ALU_TYPES
        for operation in FLOAT_BINARY_OPERATIONS
    )
    descriptors.extend(
        _boolean_binary_descriptor(operation) for operation in BOOLEAN_BINARY_OPERATIONS
    )
    return tuple(descriptors)


def _compare_descriptors() -> tuple[Descriptor, ...]:
    descriptors = [
        _compare_descriptor(
            predicate,
            scalar=scalar,
            feature_bits=scalar.feature_bits,
            operands=(
                _id_result(),
                _id_operand("lhs"),
                _id_operand("rhs"),
            ),
        )
        for scalar in SIGNED_INTEGER_SCALAR_ALU_TYPES
        for predicate in SIGNED_INTEGER_COMPARE_PREDICATES
    ]
    descriptors.extend(
        [
            _compare_descriptor(
                predicate,
                scalar=scalar_pair.unsigned,
                feature_bits=scalar_pair.unsigned.feature_bits,
                operands=(
                    _id_result(),
                    _id_operand("lhs"),
                    _id_operand("rhs"),
                ),
            )
            for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS
            for predicate in UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES
        ]
    )
    descriptors.extend(
        _compare_descriptor(
            predicate,
            scalar=scalar,
            feature_bits=float_preservation_feature_bits(scalar),
            operands=(
                _id_result(),
                _id_operand("lhs"),
                _id_operand("rhs"),
            ),
            variant="preserve",
        )
        for scalar in FLOAT_COMPARE_TYPES
        for predicate in ORDERED_CLAMP_COMPARE_PREDICATES
    )
    descriptors.extend(
        [
            _compare_descriptor(
                predicate,
                scalar=scalar,
                feature_bits=scalar.feature_bits,
                operands=(
                    _id_result(),
                    _id_operand("lhs"),
                    _id_operand("rhs"),
                ),
            )
            for scalar in FLOAT_COMPARE_TYPES
            for predicate in FLOAT_COMPARE_PREDICATES
        ]
    )
    descriptors.extend(
        [
            _compare_descriptor(
                predicate,
                scalar=OFFSET64_ALU_TYPE,
                feature_bits=OFFSET64_ALU_TYPE.feature_bits,
                operands=(
                    _id_result(),
                    _offset64_operand("lhs"),
                    _offset64_operand("rhs"),
                ),
            )
            for predicate in OFFSET64_COMPARE_PREDICATES
        ]
    )
    return tuple(descriptors)


def _select_descriptors() -> tuple[Descriptor, ...]:
    descriptors = [
        _select_descriptor(
            key=f"spirv.op_select.{scalar.suffix}",
            mnemonic="OpSelect"
            if scalar.suffix == "i32"
            else f"OpSelect.{scalar.suffix}",
            operands=(
                _id_result(),
                _id_operand("condition"),
                _id_operand("true_value"),
                _id_operand("false_value"),
            ),
            result_value_type=_scalar_alu_result_value_type(scalar),
            feature_bits=scalar.feature_bits,
        )
        for scalar in SCALAR_SELECT_TYPES
    ]
    descriptors.append(
        _select_descriptor(
            key="spirv.op_select.bf16",
            mnemonic="OpSelect.bf16",
            operands=(
                _id_result(),
                _id_operand("condition"),
                _id_operand("true_value"),
                _id_operand("false_value"),
            ),
            result_value_type=_scalar_result_value_type("bf16"),
            feature_bits=BFLOAT16_CONSTANT_TYPE.feature_bits,
        )
    )
    descriptors.append(
        _select_descriptor(
            key="spirv.op_select.bool",
            mnemonic="OpSelect.bool",
            operands=(
                _id_result(),
                _id_operand("condition"),
                _id_operand("true_value"),
                _id_operand("false_value"),
            ),
            result_value_type=_scalar_result_value_type("i1"),
        )
    )
    descriptors.append(
        _select_descriptor(
            key="spirv.op_select.offset64",
            mnemonic="OpSelect.offset64",
            operands=(
                _offset64_result(),
                _id_operand("condition"),
                _offset64_operand("true_value"),
                _offset64_operand("false_value"),
            ),
            result_value_type=None,
        )
    )
    descriptors.append(
        _select_descriptor(
            key="spirv.op_select.storage_buffer",
            mnemonic="OpSelect.storage_buffer",
            operands=(
                _ptr_storage_buffer_result("dst"),
                _id_operand("condition"),
                _ptr_storage_buffer_operand("true_value"),
                _ptr_storage_buffer_operand("false_value"),
            ),
            result_value_type=None,
        )
    )
    return tuple(descriptors)


# Permanent IDs for workgroup array, workgroup element, function array, and
# function element pointer classes. New scalar types get four new IDs.
_POINTER_CLASS_IDS = {
    "i8": (3, 4, 27, 28),
    "u8": (5, 6, 29, 30),
    "i16": (7, 8, 31, 32),
    "u16": (9, 10, 33, 34),
    "i32": (11, 12, 35, 36),
    "u32": (13, 14, 37, 38),
    "i64": (15, 16, 39, 40),
    "u64": (17, 18, 41, 42),
    "f16": (19, 20, 43, 44),
    "bf16": (21, 22, 45, 46),
    "f32": (23, 24, 47, 48),
    "f64": (25, 26, 49, 50),
}


def _logical_pointer_reg_classes() -> tuple[RegClass, ...]:
    return tuple(
        RegClass(
            f"spirv.ptr.{kind}.{suffix}",
            32,
            SpillSlotSpace.PRIVATE,
            class_id=class_id,
            flags=(RegClassFlag.VIRTUAL_ONLY, RegClassFlag.UNSPILLABLE),
        )
        for suffix, (
            workgroup_array,
            workgroup,
            function_array,
            function,
        ) in _POINTER_CLASS_IDS.items()
        for kind, class_id in (
            ("workgroup.array", workgroup_array),
            ("workgroup", workgroup),
            ("function.array", function_array),
            ("function", function),
        )
    )


SPIRV_LOGICAL_CORE_DESCRIPTOR_SET = DescriptorSet(
    key="spirv.logical.core",
    inline_schedule_model_key="spirv.logical.core",
    requires_structured_control_flow=True,
    target_key="spirv",
    feature_key="spirv.logical.v1",
    c_header_path=Path("loom/src/loom/target/arch/spirv/descriptors.h"),
    c_source_path=Path("loom/src/loom/target/arch/spirv/descriptors.c"),
    header_guard="LOOM_TARGET_ARCH_SPIRV_DESCRIPTORS_H_",
    public_header="loom/target/arch/spirv/descriptors/descriptors.h",
    function_name="loom_spirv_logical_core_descriptor_set",
    c_table_prefix="SpirvLogicalCore",
    c_enum_prefix="SPIRV_LOGICAL_CORE",
    generator_version=1,
    reg_classes=(
        RegClass(
            _REG_ID,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=0,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
        RegClass(
            _REG_OFFSET64,
            64,
            SpillSlotSpace.PRIVATE,
            class_id=1,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
        RegClass(
            _REG_PTR_STORAGE_BUFFER,
            64,
            SpillSlotSpace.PRIVATE,
            class_id=2,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
        *_logical_pointer_reg_classes(),
    ),
    resources=(
        Resource(_RESOURCE_ALU, capacity_per_cycle=1, kind=ResourceKind.SCALAR_ALU),
        Resource(_RESOURCE_ATOMIC, capacity_per_cycle=1, kind=ResourceKind.STORE),
        Resource(_RESOURCE_LOAD, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_MATRIX, capacity_per_cycle=1, kind=ResourceKind.MATRIX),
        Resource(_RESOURCE_STORE, capacity_per_cycle=1, kind=ResourceKind.STORE),
        Resource(_RESOURCE_VARIABLE, capacity_per_cycle=1, kind=ResourceKind.ADDRESS),
    ),
    schedule_classes=(
        ScheduleClass(
            _SCHEDULE_ALU,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_ALU, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_ATOMIC,
            latency_kind=LatencyKind.VARIABLE,
            issue_uses=(IssueUse(_RESOURCE_ATOMIC, cycles=1, units=1),),
            flags=(ScheduleClassFlag.MAY_LOAD, ScheduleClassFlag.MAY_STORE),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_LOAD,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=4,
            minimum_issue_separation_cycles=4,
            issue_uses=(IssueUse(_RESOURCE_LOAD, cycles=1, units=1),),
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_MATRIX,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=4,
            minimum_issue_separation_cycles=4,
            issue_uses=(IssueUse(_RESOURCE_MATRIX, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_STORE,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=4,
            minimum_issue_separation_cycles=4,
            issue_uses=(IssueUse(_RESOURCE_STORE, cycles=1, units=1),),
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_VARIABLE,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_VARIABLE, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
    ),
    descriptors=(
        *(_boolean_constant_descriptor(row) for row in BOOLEAN_CONSTANTS),
        *(
            _integer_constant_descriptor(scalar_pair)
            for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS
        ),
        *(_float_constant_descriptor(scalar) for scalar in FLOAT_CONSTANT_TYPES),
        Descriptor(
            key="spirv.op_constant.offset64",
            mnemonic="OpConstant.offset64",
            semantic_tag="spirv.op_constant.offset64",
            operands=(_offset64_result(),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_OFFSET64_VALUE_IMMEDIATE,),
            asm_forms=_asm(results=("dst",), immediates=("offset64_value",)),
            schedule_class=_SCHEDULE_ALU,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="spirv.op_constant.storage_buffer",
            mnemonic="OpConstant.storage_buffer",
            semantic_tag="spirv.op_constant.storage_buffer",
            operands=(_ptr_storage_buffer_result("dst"),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_OFFSET64_VALUE_IMMEDIATE,),
            asm_forms=_asm(results=("dst",), immediates=("offset64_value",)),
            schedule_class=_SCHEDULE_ALU,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        *(
            Descriptor(
                key=f"spirv.op_{suffix}.storage_buffer",
                mnemonic=f"{mnemonic}.storage_buffer",
                semantic_tag=f"spirv.op_{suffix}.storage_buffer",
                operands=(
                    _id_result(),
                    _ptr_storage_buffer_operand("lhs"),
                    _ptr_storage_buffer_operand("rhs"),
                ),
                asm_forms=_asm(
                    results=("dst",),
                    operands=("lhs", "rhs"),
                    result_value_types=(_scalar_result_value_type("i1"),),
                ),
                schedule_class=_SCHEDULE_ALU,
                flags=(DescriptorFlag.DEAD_REMOVABLE,),
            )
            for suffix, mnemonic in (
                ("iequal", "OpIEqual"),
                ("inotequal", "OpINotEqual"),
            )
        ),
        *_scalar_binary_descriptors(),
        *_conversion_descriptors(),
        *(_ordinary_vector_descriptor(row) for row in ORDINARY_VECTOR_INSTRUCTIONS),
        *(_ordinary_vector_descriptor(row) for row in FUSED_MULTIPLY_ADD_INSTRUCTIONS),
        *(
            _ordinary_vector_shuffle_descriptor(row)
            for row in ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS
        ),
        *(
            _ordinary_vector_descriptor(row, controls_contraction=True)
            for row in (
                *ORDINARY_VECTOR_FLOAT_BINARY_INSTRUCTIONS,
                *ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS,
            )
        ),
        *(
            _ordinary_vector_descriptor(row)
            for row in (
                *ORDINARY_VECTOR_FLOAT_COMPARE_INSTRUCTIONS,
                *ORDINARY_VECTOR_FLOAT_PRESERVE_COMPARE_INSTRUCTIONS,
            )
        ),
        *(
            _ordinary_vector_descriptor(row)
            for row in ORDINARY_VECTOR_INTEGER_INSTRUCTIONS
        ),
        *(
            _ordinary_vector_descriptor(row)
            for row in ORDINARY_VECTOR_CONVERSION_INSTRUCTIONS
        ),
        # Signed and unsigned integer views share one signless Low type.
        # Only the ordinary bit layouts identify both endpoints by type.
        *(
            _ordinary_vector_descriptor(row, typed_bitcast=True)
            for row in ORDINARY_VECTOR_BIT_LAYOUT_INSTRUCTIONS
        ),
        *(
            _ordinary_vector_descriptor(row)
            for row in SPIRV_SUBGROUP_BALLOT_PACKING_INSTRUCTIONS
        ),
        *(_subgroup_instruction_descriptor(row) for row in SPIRV_SUBGROUP_INSTRUCTIONS),
        *(_extended_math_descriptor(row) for row in EXTENDED_MATH_INSTRUCTIONS),
        *_carrier_copy_descriptors(),
        _binary_same_type_descriptor(
            key="spirv.op_iadd.nuw.i32",
            mnemonic="OpIAdd.nuw",
            semantic_tag="spirv.op_iadd.nuw.i32",
            operands=(_id_result(), _id_operand("lhs"), _id_operand("rhs")),
            result_value_type=_scalar_result_value_type("i32"),
        ),
        _binary_same_type_descriptor(
            key="spirv.op_iadd.storage_buffer.byte_offset",
            mnemonic="OpIAdd.storage_buffer.byte_offset",
            semantic_tag="spirv.op_iadd.storage_buffer.byte_offset",
            feature_bits=feature_bit_value("int64"),
            operands=(
                _ptr_storage_buffer_result("dst"),
                _ptr_storage_buffer_operand("lhs"),
                _offset64_operand("rhs"),
            ),
            result_value_type=None,
        ),
        _ternary_same_type_descriptor(
            key="spirv.op_imul_add.i32",
            mnemonic="OpIMulAdd",
            semantic_tag="spirv.op_imul_add.i32",
            operands=(
                _id_result(),
                _id_operand("a"),
                _id_operand("b"),
                _id_operand("c"),
            ),
            result_value_type=_scalar_result_value_type("i32"),
        ),
        _binary_same_type_descriptor(
            key="spirv.op_iadd.offset64",
            mnemonic="OpIAdd.offset64",
            semantic_tag="spirv.op_iadd.offset64",
            operands=(
                _offset64_result(),
                _offset64_operand("lhs"),
                _offset64_operand("rhs"),
            ),
            result_value_type=None,
        ),
        _binary_same_type_descriptor(
            key="spirv.op_isub.offset64",
            mnemonic="OpISub.offset64",
            semantic_tag="spirv.op_isub.offset64",
            operands=(
                _offset64_result(),
                _offset64_operand("lhs"),
                _offset64_operand("rhs"),
            ),
            result_value_type=None,
        ),
        _binary_same_type_descriptor(
            key="spirv.op_imul.offset64",
            mnemonic="OpIMul.offset64",
            semantic_tag="spirv.op_imul.offset64",
            operands=(
                _offset64_result(),
                _offset64_operand("lhs"),
                _offset64_operand("rhs"),
            ),
            result_value_type=None,
        ),
        *(_ordinary_vector_descriptor(row) for row in INTEGER_BIT_COUNT_INSTRUCTIONS),
        *(
            _ordinary_vector_descriptor(row)
            for row in INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS
        ),
        *(_ordinary_vector_descriptor(row) for row in INTEGER_DOT_INSTRUCTIONS),
        *_address_conversion_descriptors(),
        *_builtin_index_descriptors(),
        *_builtin_scalar_index_descriptors(),
        *_compare_descriptors(),
        *_select_descriptors(),
        *_storage_buffer_descriptors(),
        *(
            _storage_payload_conversion(source, target)
            for source, target in storage_payload_conversions()
        ),
        *_logical_storage_descriptors("workgroup"),
        *_logical_storage_descriptors("function"),
        *_atomic_descriptors(),
        *_float_atomic_descriptors(),
        *_control_barrier_descriptors(),
        *_cooperative_matrix_descriptors(),
    ),
    enum_domains=(
        EnumDomain(
            _ATOMIC_ORDERING_ENUM,
            tuple(
                EnumValue(ordering.source_keyword, ordering.ordinal)
                for ordering in ATOMIC_ORDERINGS
            ),
        ),
        EnumDomain(
            _ATOMIC_RELAXED_ORDERING_ENUM,
            (EnumValue("relaxed", 0),),
        ),
        EnumDomain(
            _ATOMIC_ACQUIRE_OR_WEAKER_ORDERING_ENUM,
            (
                EnumValue("relaxed", 0),
                EnumValue("acquire", 1),
            ),
        ),
        EnumDomain(
            _ATOMIC_RELEASE_OR_WEAKER_ORDERING_ENUM,
            (EnumValue("relaxed", 0), EnumValue("release", 2)),
        ),
    ),
)
