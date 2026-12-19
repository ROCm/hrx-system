# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generator: SPIR-V target-low descriptors -> compact packet emission rows."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def _ensure_runtime_py_on_path() -> None:
    runtime_py = Path(__file__).resolve().parents[5]
    runtime_py_string = str(runtime_py)
    if runtime_py_string not in sys.path:
        sys.path.insert(0, runtime_py_string)


_ensure_runtime_py_on_path()

from loom.gen.support.c import CIdentifierCase, c_identifier  # noqa: E402
from loom.gen.support.files import write_text_file  # noqa: E402
from loom.gen.support.generated_file import line_comment_header  # noqa: E402
from loom.target.arch.spirv.atomic import (  # noqa: E402
    ATOMIC_FLOAT_OPERATIONS,
    ATOMIC_FLOAT_SCALARS,
    ATOMIC_INTEGER_OPERATIONS,
    ATOMIC_INTEGER_SCALARS,
    ATOMIC_STORAGE_CLASSES,
    AtomicFloatScalar,
    AtomicIntegerScalar,
    AtomicScope,
    AtomicStorageClass,
    atomic_descriptor_key,
    float_atomic_cas_strategies,
    float_atomic_descriptor_key,
    native_atomic_scopes,
)
from loom.target.arch.spirv.barrier import CONTROL_BARRIER_CASES  # noqa: E402
from loom.target.arch.spirv.builtins import (  # noqa: E402
    BUILTIN_DIMENSIONS,
    BUILTIN_INDEX_QUERIES,
    BUILTIN_SCALAR_INDEX_QUERIES,
)
from loom.target.arch.spirv.cooperative_matrix import (  # noqa: E402
    COOPERATIVE_MATRIX_ARITHMETIC,
    COOPERATIVE_MATRIX_CASES,
    COOPERATIVE_MATRIX_TYPES,
    CooperativeMatrixCase,
    cooperative_matrix_memory_variants,
)
from loom.target.arch.spirv.descriptors import (  # noqa: E402
    SPIRV_LOGICAL_CORE_DESCRIPTOR_SET,
    storage_buffer_alignment_immediate,
)
from loom.target.arch.spirv.extended_math import (  # noqa: E402
    COOPERATIVE_MATRIX_MATH_INSTRUCTIONS,
    EXTENDED_MATH_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector import (  # noqa: E402
    NATIVE_ORDINARY_VECTOR_LANE_COUNTS,
    ORDINARY_VECTOR_INSTRUCTIONS,
    ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS,
    OrdinaryVectorComponentType,
    OrdinaryVectorInstructionType,
    OrdinaryVectorType,
)
from loom.target.arch.spirv.ordinary_vector_bit_layout import (  # noqa: E402
    ORDINARY_VECTOR_BIT_LAYOUT_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector_conversion import (  # noqa: E402
    ORDINARY_VECTOR_CONVERSION_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector_float import (  # noqa: E402
    FUSED_MULTIPLY_ADD_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_BINARY_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_COMPARE_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_PRESERVE_COMPARE_INSTRUCTIONS,
    ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS,
)
from loom.target.arch.spirv.ordinary_vector_integer import (  # noqa: E402
    INTEGER_BIT_COUNT_INSTRUCTIONS,
    INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS,
    INTEGER_DOT_INSTRUCTIONS,
    ORDINARY_VECTOR_INTEGER_INSTRUCTIONS,
)
from loom.target.arch.spirv.scalar_alu import (  # noqa: E402
    BOOLEAN_BINARY_OPERATIONS,
    BOOLEAN_CONSTANTS,
    FLOAT_BINARY_OPERATIONS,
    FLOAT_COMPARE_PREDICATES,
    FLOAT_COMPARE_TYPES,
    FLOAT_SCALAR_ALU_TYPES,
    INTEGER_BITWISE_BINARY_OPERATIONS,
    INTEGER_SCALAR_ALU_TYPE_PAIRS,
    OFFSET64_COMPARE_PREDICATES,
    ORDERED_CLAMP_COMPARE_PREDICATES,
    SCALAR_SELECT_TYPES,
    SIGNED_INTEGER_BINARY_OPERATIONS,
    SIGNED_INTEGER_COMPARE_PREDICATES,
    SIGNED_INTEGER_SCALAR_ALU_TYPES,
    UNSIGNED_INTEGER_BINARY_OPERATIONS,
    UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES,
    BooleanConstant,
    IntegerAluTypePair,
    ScalarAluType,
    ScalarBinaryOperation,
)
from loom.target.arch.spirv.scalar_constant import (  # noqa: E402
    BFLOAT16_CONSTANT_TYPE,
    FLOAT_CONSTANT_TYPES,
    FloatConstantType,
)
from loom.target.arch.spirv.scalar_conversion import (  # noqa: E402
    INTEGER_VALUE_VIEW_CONVERSIONS,
    LOW_SCALAR_CONVERSIONS,
    IntegerValueViewConversion,
    ScalarConversion,
)
from loom.target.arch.spirv.scalar_memory import (  # noqa: E402
    STORAGE_BUFFER_ADDRESS_CASTS,
    STORAGE_BUFFER_ADDRESS_WORDS,
    STORAGE_BUFFER_SCALARS,
    STORAGE_BUFFER_TRANSFERS,
    StorageBufferScalar,
    StorageBufferType,
    StorageBufferVector,
    storage_buffer_index_opcodes,
    storage_payload_conversions,
)
from loom.target.arch.spirv.subgroup import (  # noqa: E402
    SPIRV_SUBGROUP_BALLOT_PACKING_INSTRUCTIONS,
    SPIRV_SUBGROUP_INSTRUCTIONS,
)
from loom.target.low_descriptors import (  # noqa: E402
    Descriptor,
    ImmediateFlag,
    ImmediateKind,
    OperandRole,
    descriptor_set_relative_name,
)

_PACKET_MAX_OPERAND_COUNT = 4
_PACKET_OPERAND_TYPE_CAPACITY = 3
_FLOAT_BINARY_OPCODES = frozenset(row.opcode for row in (*FLOAT_BINARY_OPERATIONS, *ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS))
# Core arithmetic covered by the legacy Vulkan preservation execution mode.
_SPECIAL_VALUE_OPCODES = frozenset(
    {
        "LOOM_SPIRV_OP_F_ADD",
        "LOOM_SPIRV_OP_F_SUB",
        "LOOM_SPIRV_OP_F_MUL",
        "LOOM_SPIRV_OP_F_DIV",
        "LOOM_SPIRV_OP_VECTOR_TIMES_SCALAR",
    }
)
_FLOAT_CONVERSION_OPCODES = frozenset(
    {
        "LOOM_SPIRV_OP_F_CONVERT",
        "LOOM_SPIRV_OP_CONVERT_S_TO_F",
        "LOOM_SPIRV_OP_CONVERT_U_TO_F",
        "LOOM_SPIRV_OP_CONVERT_F_TO_S",
        "LOOM_SPIRV_OP_CONVERT_F_TO_U",
    }
)


def _c_identifier(value: str) -> str:
    return c_identifier(value, case=CIdentifierCase.LOWER, empty="empty")


def _descriptor_ref_constant_name(descriptor_key: str) -> str:
    descriptor_name = descriptor_set_relative_name(SPIRV_LOGICAL_CORE_DESCRIPTOR_SET, descriptor_key)
    return f"{SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.c_enum_prefix}_DESCRIPTOR_REF_{_c_identifier(descriptor_name).upper()}"


def _value_type(
    value_class: str,
    scalar_enum: str = "LOOM_SPIRV_SCALAR_TYPE_UNKNOWN",
) -> str:
    return f"{{.value_class = {value_class}, .scalar_type = {scalar_enum}}}"


def _cooperative_matrix_value(
    *,
    scalar_enum: str,
    rows: int,
    columns: int,
    matrix_use: str,
) -> str:
    return (
        "{.value_class = LOOM_SPIRV_VALUE_CLASS_COOPERATIVE_MATRIX, "
        f".scalar_type = {scalar_enum}, "
        ".cooperative_matrix = {"
        f".rows = {rows}, "
        f".columns = {columns}, "
        ".scope = LOOM_SPIRV_SCOPE_SUBGROUP, "
        f".use = {matrix_use}}}}}"
    )


def _scalar_value(scalar: StorageBufferScalar) -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", scalar.scalar_enum)


def _alu_scalar_value(scalar: ScalarAluType) -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", scalar.scalar_enum)


def _ordinary_vector_value(vector_type: OrdinaryVectorType) -> str:
    component_type = vector_type.component_type
    return f"{{.value_class = {component_type.vector_value_class}, .scalar_type = {component_type.scalar_enum}, .vector = {{.lane_count = {vector_type.lane_count}}}}}"


def _ordinary_vector_component_value(
    component_type: OrdinaryVectorComponentType,
) -> str:
    return _value_type(
        component_type.scalar_value_class,
        component_type.scalar_enum,
    )


def _ordinary_vector_instruction_value(
    value_type: OrdinaryVectorInstructionType,
) -> str:
    if isinstance(value_type, OrdinaryVectorType):
        return _ordinary_vector_value(value_type)
    return _ordinary_vector_component_value(value_type)


def _storage_buffer_address_value() -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS")


def _physical_storage_buffer_pointer_value(
    scalar: StorageBufferScalar | StorageBufferVector,
) -> str:
    if isinstance(scalar, StorageBufferVector):
        return f"{{.value_class = LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER, .scalar_type = {scalar.scalar_enum}, .vector = {{.lane_count = {scalar.lane_count}}}}}"
    return _value_type("LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER", scalar.scalar_enum)


def _workgroup_pointer_value(scalar: StorageBufferScalar) -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP", scalar.scalar_enum)


def _offset64_value() -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_OFFSET64", "LOOM_SPIRV_SCALAR_TYPE_U64")


def _bool_value() -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_BOOL")


def _unknown_value() -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_UNKNOWN")


@dataclass(frozen=True, slots=True)
class _PacketRow:
    descriptor_key: str
    opcode: str
    form: str
    result_type: str | None = None
    operand_types: tuple[str, ...] = ()
    immediate_count: int = 0
    literal_word_count: int = 0
    # Fixed instruction literal following the typed value operands.
    trailing_literal: str | None = None
    memory_alignment: int = 0
    no_unsigned_wrap: bool = False
    no_contraction: bool = False
    contraction_controlled: bool = False
    # Preserve special values and evaluation order with FPFastMathMode None.
    fp_fast_math_none: bool = False
    # Legacy float controls apply to this ordinary scalar or vector result.
    special_value_controlled: bool = False
    coordinate_byte_shift: int = 0
    builtin_variable: str | None = None
    component_index: int | None = None
    execution_scope: str | None = None
    group_operation_scope: str | None = None
    # SPIR-V GroupOperation literal, present only for arithmetic collectives.
    group_operation: str | None = None
    memory_scope: str | None = None
    memory_semantics: str | None = None
    cooperative_matrix_operands: str | None = None
    atomic_scope: str | None = None
    atomic_storage_semantics: str | None = None
    atomic_success_ordering: int | None = None
    atomic_integer_scalar: str | None = None
    atomic_float_operation: int | None = None
    extended_instruction_set: str | None = None
    extended_instruction: str | None = None
    # Dense helper ordinal plus one; absent for a direct OpExtInst.
    component_function: int | None = None

    @property
    def result_count(self) -> int:
        return int(self.result_type is not None)

    def encoded_operand_types(self) -> tuple[str, ...]:
        if len(self.operand_types) <= _PACKET_OPERAND_TYPE_CAPACITY:
            return self.operand_types
        if len(self.operand_types) <= _PACKET_MAX_OPERAND_COUNT and len(set(self.operand_types)) == 1:
            return self.operand_types[:1]
        raise ValueError(f"{self.descriptor_key}: packet operand types do not fit")

    def payload_initializer(self) -> str:
        # Member names are part of the identity: equal object bytes do not make
        # different active union members interchangeable. Explicitly brace each
        # nested aggregate instead of relying on flattened member designators.
        members = {
            "scalar_constant": {
                "literal_word_count": self.literal_word_count or None,
            },
            "typed_literal": {
                "literal": self.trailing_literal,
            },
            "access_chain": {
                "coordinate_byte_shift": self.coordinate_byte_shift or None,
            },
            "builtin_load": {
                "variable": self.builtin_variable,
                "component_index": self.component_index,
            },
            "barrier": {
                "execution_scope": self.execution_scope,
                "memory_scope": self.memory_scope,
                "memory_semantics": self.memory_semantics,
            },
            "group_non_uniform": {
                "execution_scope": self.group_operation_scope,
                "operation": self.group_operation,
            },
            "cooperative_matrix": {
                "operands": self.cooperative_matrix_operands,
            },
            "atomic": {
                "memory_scope": self.atomic_scope,
                "storage_semantics": self.atomic_storage_semantics,
                "success_ordering": self.atomic_success_ordering,
                "integer_scalar": self.atomic_integer_scalar,
                "float_operation": self.atomic_float_operation,
            },
            "extended_instruction": {
                "instruction_set": self.extended_instruction_set,
                "instruction": self.extended_instruction,
                "component_function": self.component_function,
            },
        }
        initializers = []
        for member, fields in members.items():
            field_initializers = [f".{name} = {value}," for name, value in fields.items() if value is not None]
            if field_initializers:
                initializers.append(f".{member} = {{ {' '.join(field_initializers)} }}")
        return "{ " + ", ".join(initializers) + " }" if initializers else "{}"

    def render(self, value_type_refs: dict[str, int], payload_ref: int) -> str:
        encoded_operand_types = self.encoded_operand_types()
        lines = [
            f"    [{_descriptor_ref_constant_name(self.descriptor_key)}] =",
            "        {",
            f"            .opcode = {self.opcode},",
            f"            .payload_ref = {payload_ref},",
            f"            .form = {self.form},",
            f"            .result_type_ref = {value_type_refs[self.result_type or _unknown_value()]},",
        ]
        if encoded_operand_types:
            lines.append("            .operand_type_refs =")
            lines.append("                {")
            lines.extend(f"                    {value_type_refs[operand_type]}," for operand_type in encoded_operand_types)
            lines.append("                },")
        lines.append(f"            .operand_count = {len(self.operand_types)},")
        if self.memory_alignment:
            lines.append(f"            .memory_alignment = {self.memory_alignment},")
        flags = []
        if self.no_unsigned_wrap:
            flags.append("LOOM_SPIRV_PACKET_FLAG_NO_UNSIGNED_WRAP")
        if self.no_contraction:
            flags.append("LOOM_SPIRV_PACKET_FLAG_NO_CONTRACTION")
        if self.contraction_controlled:
            flags.append("LOOM_SPIRV_PACKET_FLAG_CONTRACTION_CONTROLLED")
        if self.special_value_controlled:
            flags.append("LOOM_SPIRV_PACKET_FLAG_SPECIAL_VALUE_CONTROLLED")
        if self.fp_fast_math_none:
            flags.append("LOOM_SPIRV_PACKET_FLAG_FP_FAST_MATH_NONE")
        if flags:
            lines.append(f"            .flags = {' | '.join(flags)},")
        lines.append("        },")
        return "\n".join(lines)


def _control_barrier_rows() -> list[_PacketRow]:
    return [
        _PacketRow(
            case.descriptor_key,
            opcode="LOOM_SPIRV_OP_CONTROL_BARRIER",
            form="LOOM_SPIRV_PACKET_FORM_CONTROL_BARRIER",
            execution_scope=case.scope.execution_scope,
            memory_scope=case.scope.memory_scope,
            memory_semantics=case.memory_semantics,
        )
        for case in CONTROL_BARRIER_CASES
    ]


def _atomic_scalar_value(scalar: AtomicIntegerScalar) -> str:
    return _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", scalar.scalar_enum)


def _atomic_pointer_value(
    scalar: AtomicIntegerScalar | AtomicFloatScalar,
    storage_class: AtomicStorageClass,
) -> str:
    return _atomic_pointer_value_for_scalar(
        scalar.scalar_enum,
        storage_class,
    )


def _atomic_pointer_value_for_scalar(
    scalar_enum: str,
    storage_class: AtomicStorageClass,
) -> str:
    value_class = "LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER" if storage_class.suffix == "storage_buffer" else "LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP"
    return _value_type(value_class, scalar_enum)


def _atomic_rows_for_scope(
    scalar: AtomicIntegerScalar,
    storage_class: AtomicStorageClass,
    scope: AtomicScope,
) -> tuple[_PacketRow, ...]:
    scalar_value = _atomic_scalar_value(scalar)
    pointer_value = _atomic_pointer_value(scalar, storage_class)
    common = {
        "atomic_scope": scope.spirv_scope,
        "atomic_storage_semantics": storage_class.memory_semantics,
    }
    rows = [
        _PacketRow(
            atomic_descriptor_key("load", scalar, storage_class, scope),
            opcode="LOOM_SPIRV_OP_ATOMIC_LOAD",
            form="LOOM_SPIRV_PACKET_FORM_ATOMIC",
            result_type=scalar_value,
            operand_types=(pointer_value,),
            immediate_count=1,
            **common,
        ),
        _PacketRow(
            atomic_descriptor_key("store", scalar, storage_class, scope),
            opcode="LOOM_SPIRV_OP_ATOMIC_STORE",
            form="LOOM_SPIRV_PACKET_FORM_ATOMIC",
            operand_types=(pointer_value, scalar_value),
            immediate_count=1,
            **common,
        ),
    ]
    for operation in ATOMIC_INTEGER_OPERATIONS:
        if operation.supports_reduce:
            rows.append(
                _PacketRow(
                    atomic_descriptor_key(
                        "reduce",
                        scalar,
                        storage_class,
                        scope,
                        operation=operation,
                    ),
                    opcode=operation.opcode,
                    form="LOOM_SPIRV_PACKET_FORM_ATOMIC",
                    operand_types=(pointer_value, scalar_value),
                    immediate_count=1,
                    **common,
                )
            )
        rows.append(
            _PacketRow(
                atomic_descriptor_key(
                    "rmw",
                    scalar,
                    storage_class,
                    scope,
                    operation=operation,
                ),
                opcode=operation.opcode,
                form="LOOM_SPIRV_PACKET_FORM_ATOMIC",
                result_type=scalar_value,
                operand_types=(pointer_value, scalar_value),
                immediate_count=1,
                **common,
            )
        )
    rows.extend(
        _PacketRow(
            atomic_descriptor_key(
                "cmpxchg",
                scalar,
                storage_class,
                scope,
                success_ordering=success_ordering,
            ),
            opcode="LOOM_SPIRV_OP_ATOMIC_COMPARE_EXCHANGE",
            form="LOOM_SPIRV_PACKET_FORM_ATOMIC_COMPARE_EXCHANGE",
            result_type=scalar_value,
            operand_types=(pointer_value, scalar_value, scalar_value),
            immediate_count=1,
            atomic_success_ordering=success_ordering.ordinal,
            **common,
        )
        for success_ordering in scope.orderings
    )
    return tuple(rows)


def _atomic_rows() -> list[_PacketRow]:
    return [
        row
        for scalar in ATOMIC_INTEGER_SCALARS
        for storage_class in ATOMIC_STORAGE_CLASSES
        for scope in native_atomic_scopes(storage_class)
        for row in _atomic_rows_for_scope(scalar, storage_class, scope)
    ]


def _float_atomic_rows_for_scope(
    scalar: AtomicFloatScalar,
    storage_class: AtomicStorageClass,
    scope: AtomicScope,
) -> tuple[_PacketRow, ...]:
    scalar_value = _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", scalar.scalar_enum)
    pointer_value = _atomic_pointer_value(scalar, storage_class)
    common = {
        "atomic_scope": scope.spirv_scope,
        "atomic_storage_semantics": storage_class.memory_semantics,
    }
    rows: list[_PacketRow] = []
    for operation in ATOMIC_FLOAT_OPERATIONS:
        if operation.native_opcode is not None:
            if operation.supports_reduce:
                rows.append(
                    _PacketRow(
                        float_atomic_descriptor_key(
                            "reduce",
                            "native",
                            scalar,
                            storage_class,
                            scope,
                            operation=operation,
                        ),
                        opcode=operation.native_opcode,
                        form="LOOM_SPIRV_PACKET_FORM_ATOMIC",
                        operand_types=(pointer_value, scalar_value),
                        immediate_count=1,
                        **common,
                    )
                )
            rows.append(
                _PacketRow(
                    float_atomic_descriptor_key(
                        "rmw",
                        "native",
                        scalar,
                        storage_class,
                        scope,
                        operation=operation,
                    ),
                    opcode=operation.native_opcode,
                    form="LOOM_SPIRV_PACKET_FORM_ATOMIC",
                    result_type=scalar_value,
                    operand_types=(pointer_value, scalar_value),
                    immediate_count=1,
                    **common,
                )
            )
        if scalar.integer_scalar_enum is None:
            continue
        integer_pointer_value = _atomic_pointer_value_for_scalar(
            scalar.integer_scalar_enum,
            storage_class,
        )
        integer_common = {
            **common,
            "atomic_integer_scalar": scalar.integer_scalar_enum,
        }
        if operation.source_kind == "xchgf":
            rows.append(
                _PacketRow(
                    float_atomic_descriptor_key(
                        "rmw",
                        "bitcast",
                        scalar,
                        storage_class,
                        scope,
                        operation=operation,
                    ),
                    opcode="LOOM_SPIRV_OP_ATOMIC_EXCHANGE",
                    form="LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_BITCAST",
                    result_type=scalar_value,
                    operand_types=(integer_pointer_value, scalar_value),
                    immediate_count=1,
                    **integer_common,
                )
            )
            continue
        rows.extend(
            _PacketRow(
                float_atomic_descriptor_key(
                    form,
                    strategy,
                    scalar,
                    storage_class,
                    scope,
                    operation=operation,
                ),
                opcode="LOOM_SPIRV_OP_ATOMIC_COMPARE_EXCHANGE",
                form="LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_CAS",
                result_type=scalar_value if form == "rmw" else None,
                operand_types=(integer_pointer_value, scalar_value),
                immediate_count=1,
                atomic_float_operation=operation.cas_operation,
                **integer_common,
            )
            for strategy in float_atomic_cas_strategies(scalar, operation)
            for form in (("reduce", "rmw") if operation.supports_reduce else ("rmw",))
        )
    if scalar.integer_scalar_enum is not None:
        rows.extend(
            _PacketRow(
                float_atomic_descriptor_key(
                    "cmpxchg",
                    "bitcast",
                    scalar,
                    storage_class,
                    scope,
                    success_ordering=success_ordering,
                ),
                opcode="LOOM_SPIRV_OP_ATOMIC_COMPARE_EXCHANGE",
                form="LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_COMPARE_EXCHANGE",
                result_type=scalar_value,
                operand_types=(
                    integer_pointer_value,
                    scalar_value,
                    scalar_value,
                ),
                immediate_count=1,
                atomic_success_ordering=success_ordering.ordinal,
                atomic_integer_scalar=scalar.integer_scalar_enum,
                **common,
            )
            for success_ordering in scope.orderings
        )
    return tuple(rows)


def _float_atomic_rows() -> list[_PacketRow]:
    return [
        row
        for scalar in ATOMIC_FLOAT_SCALARS
        for storage_class in ATOMIC_STORAGE_CLASSES
        for scope in native_atomic_scopes(storage_class)
        for row in _float_atomic_rows_for_scope(scalar, storage_class, scope)
    ]


def _storage_value_type(scalar: StorageBufferType) -> str:
    if isinstance(scalar, StorageBufferVector):
        return f"{{.value_class = LOOM_SPIRV_VALUE_CLASS_VECTOR, .scalar_type = {scalar.register_component.scalar_enum}, .vector = {{.lane_count = {scalar.lane_count}}}}}"
    return _scalar_value(scalar)


def _storage_buffer_rows_for_type(scalar: StorageBufferType) -> tuple[_PacketRow, ...]:
    value_type = _storage_value_type(scalar)
    pointer_type = _physical_storage_buffer_pointer_value(scalar)
    return (
        _PacketRow(
            f"spirv.op_bitcast.v2i32.storage_buffer.{scalar.suffix}",
            opcode="LOOM_SPIRV_OP_BITCAST",
            form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
            result_type=pointer_type,
            operand_types=(_storage_value_type(STORAGE_BUFFER_ADDRESS_WORDS),),
        ),
        _PacketRow(
            f"spirv.op_bitcast.storage_buffer.{scalar.suffix}.address",
            opcode="LOOM_SPIRV_OP_BITCAST",
            form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
            result_type=_storage_buffer_address_value(),
            operand_types=(pointer_type,),
        ),
        _PacketRow(
            f"spirv.op_ptr_access_chain.storage_buffer.{scalar.suffix}.element_index",
            opcode="LOOM_SPIRV_OP_PTR_ACCESS_CHAIN",
            form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
            result_type=pointer_type,
            operand_types=(pointer_type, _scalar_value(STORAGE_BUFFER_ADDRESS_WORDS.component)),
        ),
        *(
            _PacketRow(
                f"spirv.op_{opcode}.storage_buffer.{scalar.suffix}.address_index",
                opcode=f"LOOM_SPIRV_OP_{opcode.upper()}",
                form="LOOM_SPIRV_PACKET_FORM_PHYSICAL_ADDRESS",
                result_type=pointer_type,
                operand_types=(_storage_buffer_address_value(), _scalar_value(STORAGE_BUFFER_ADDRESS_WORDS.component)),
            )
            for opcode in storage_buffer_index_opcodes(scalar)
        ),
        _PacketRow(
            f"spirv.op_ptr_access_chain.storage_buffer.{scalar.suffix}.byte_offset",
            opcode="LOOM_SPIRV_OP_CONVERT_U_TO_PTR",
            form="LOOM_SPIRV_PACKET_FORM_PHYSICAL_ADDRESS",
            result_type=pointer_type,
            operand_types=(
                _storage_buffer_address_value(),
                _offset64_value(),
            ),
        ),
        _PacketRow(
            f"spirv.op_load.storage_buffer.{scalar.suffix}",
            opcode="LOOM_SPIRV_OP_LOAD",
            form="LOOM_SPIRV_PACKET_FORM_LOAD_ALIGNED",
            result_type=value_type,
            operand_types=(pointer_type,),
            immediate_count=1,
            memory_alignment=scalar.minimum_alignment,
        ),
        _PacketRow(
            f"spirv.op_store.storage_buffer.{scalar.suffix}",
            opcode="LOOM_SPIRV_OP_STORE",
            form="LOOM_SPIRV_PACKET_FORM_STORE_ALIGNED",
            operand_types=(pointer_type, value_type),
            immediate_count=1,
            memory_alignment=scalar.minimum_alignment,
        ),
    )


def _storage_buffer_rows() -> list[_PacketRow]:
    address = _storage_value_type(STORAGE_BUFFER_ADDRESS_WORDS)
    return [
        _PacketRow(
            "spirv.op_load.address_table.v2i32",
            opcode="LOOM_SPIRV_OP_LOAD",
            form="LOOM_SPIRV_PACKET_FORM_LOAD_ADDRESS_TABLE",
            result_type=address,
            operand_types=(address, _scalar_value(STORAGE_BUFFER_ADDRESS_WORDS.component)),
        ),
        *(
            _PacketRow(
                f"spirv.op_{cast}.{suffix}",
                opcode=f"LOOM_SPIRV_OP_{cast.upper()}",
                form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
                result_type=target,
                operand_types=(source,),
            )
            for bits, cast in STORAGE_BUFFER_ADDRESS_CASTS
            for suffix, source, target in (
                (f"{bits.suffix}.address", _storage_value_type(bits), _storage_buffer_address_value()),
                (f"address.{bits.suffix}", _storage_buffer_address_value(), _storage_value_type(bits)),
            )
        ),
        *(row for scalar in STORAGE_BUFFER_TRANSFERS for row in _storage_buffer_rows_for_type(scalar)),
    ]


def _storage_payload_conversion_row(source: StorageBufferScalar, target: StorageBufferScalar) -> _PacketRow:
    return _PacketRow(
        f"spirv.op_u_convert.storage_buffer.{source.suffix}.{target.suffix}",
        opcode="LOOM_SPIRV_OP_U_CONVERT",
        form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
        result_type=_scalar_value(target),
        operand_types=(_scalar_value(source),),
    )


def _logical_storage_rows(space: str) -> list[_PacketRow]:
    rows: list[_PacketRow] = []
    for scalar in STORAGE_BUFFER_SCALARS:
        if scalar.byte_width & (scalar.byte_width - 1):
            raise ValueError(f"{scalar.suffix}: access-chain byte units must be a power of two")
        pointer = _value_type(f"LOOM_SPIRV_VALUE_CLASS_PTR_{space.upper()}", scalar.scalar_enum)
        array_pointer = _value_type(f"LOOM_SPIRV_VALUE_CLASS_PTR_{space.upper()}_ARRAY", scalar.scalar_enum)
        rows.append(
            _PacketRow(
                f"spirv.op_access_chain.{space}.{scalar.suffix}.byte_offset",
                opcode="LOOM_SPIRV_OP_ACCESS_CHAIN",
                form="LOOM_SPIRV_PACKET_FORM_ACCESS_CHAIN",
                result_type=pointer,
                operand_types=(
                    array_pointer,
                    _offset64_value(),
                ),
                coordinate_byte_shift=scalar.byte_width.bit_length() - 1,
            )
        )
        rows.append(
            _PacketRow(
                f"spirv.op_access_chain.{space}.{scalar.suffix}.element_index",
                opcode="LOOM_SPIRV_OP_ACCESS_CHAIN",
                form="LOOM_SPIRV_PACKET_FORM_ACCESS_CHAIN",
                result_type=pointer,
                operand_types=(
                    array_pointer,
                    _value_type(
                        "LOOM_SPIRV_VALUE_CLASS_SCALAR",
                        "LOOM_SPIRV_SCALAR_TYPE_S32",
                    ),
                ),
            )
        )
        rows.append(
            _PacketRow(
                f"spirv.op_load.{space}.{scalar.suffix}",
                opcode="LOOM_SPIRV_OP_LOAD",
                form="LOOM_SPIRV_PACKET_FORM_LOAD_ALIGNED",
                result_type=_scalar_value(scalar),
                operand_types=(pointer,),
                memory_alignment=scalar.byte_width,
            )
        )
        rows.append(
            _PacketRow(
                f"spirv.op_store.{space}.{scalar.suffix}",
                opcode="LOOM_SPIRV_OP_STORE",
                form="LOOM_SPIRV_PACKET_FORM_STORE_ALIGNED",
                operand_types=(
                    pointer,
                    _scalar_value(scalar),
                ),
                memory_alignment=scalar.byte_width,
            )
        )
    return rows


def _cooperative_matrix_mul_add_row(case: CooperativeMatrixCase) -> _PacketRow:
    lhs_scalar = case.lhs_scalar
    rhs_scalar = case.rhs_scalar
    accumulator_scalar = case.accumulator_scalar
    result_scalar = case.result_scalar
    lhs_value = _cooperative_matrix_value(
        scalar_enum=lhs_scalar.scalar_enum,
        rows=case.lhs_rows,
        columns=case.lhs_columns,
        matrix_use="LOOM_SPIRV_COOPERATIVE_MATRIX_USE_MATRIX_AKHR",
    )
    rhs_value = _cooperative_matrix_value(
        scalar_enum=rhs_scalar.scalar_enum,
        rows=case.rhs_rows,
        columns=case.rhs_columns,
        matrix_use="LOOM_SPIRV_COOPERATIVE_MATRIX_USE_MATRIX_BKHR",
    )
    accumulator_value = _cooperative_matrix_value(
        scalar_enum=accumulator_scalar.scalar_enum,
        rows=case.accumulator_rows,
        columns=case.accumulator_columns,
        matrix_use="LOOM_SPIRV_COOPERATIVE_MATRIX_USE_MATRIX_ACCUMULATOR_KHR",
    )
    result_value = _cooperative_matrix_value(
        scalar_enum=result_scalar.scalar_enum,
        rows=case.accumulator_rows,
        columns=case.accumulator_columns,
        matrix_use="LOOM_SPIRV_COOPERATIVE_MATRIX_USE_MATRIX_ACCUMULATOR_KHR",
    )
    return _PacketRow(
        case.descriptor_key("op_cooperative_matrix_mul_add_khr", include_operand_mode=True),
        opcode="LOOM_SPIRV_OP_COOPERATIVE_MATRIX_MUL_ADD_KHR",
        form="LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_MUL_ADD",
        result_type=result_value,
        operand_types=(lhs_value, rhs_value, accumulator_value),
        cooperative_matrix_operands=case.packet_operand_mask,
    )


def _cooperative_matrix_rows() -> list[_PacketRow]:
    rows: list[_PacketRow] = []
    stride_type = _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", "LOOM_SPIRV_SCALAR_TYPE_U32")
    for matrix_type in COOPERATIVE_MATRIX_TYPES:
        value = _cooperative_matrix_value(
            scalar_enum=matrix_type.scalar.scalar_enum,
            rows=matrix_type.rows,
            columns=matrix_type.columns,
            matrix_use=matrix_type.use_c_expression,
        )
        rows.append(
            _PacketRow(
                matrix_type.constructor_key,
                opcode="LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT",
                form="LOOM_SPIRV_PACKET_FORM_COMPOSITE_CONSTRUCT",
                result_type=value,
                operand_types=(_scalar_value(matrix_type.scalar),),
            )
        )
        rows.extend(
            _PacketRow(
                matrix_type.arithmetic_key(operation),
                opcode=operation.opcode,
                form=("LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE" if operation.operand_count == 2 else "LOOM_SPIRV_PACKET_FORM_UNARY_TYPED"),
                result_type=value,
                operand_types=(value,) * operation.operand_count,
                immediate_count=int(operation.controls_contraction),
                no_contraction=operation.controls_contraction,
                contraction_controlled=operation.controls_contraction,
            )
            for operation in COOPERATIVE_MATRIX_ARITHMETIC
            if operation.supports(matrix_type)
        )
        rows.extend(
            _PacketRow(
                matrix_type.component_call_key(arity),
                opcode="LOOM_SPIRV_OP_FUNCTION_CALL",
                form="LOOM_SPIRV_PACKET_FORM_COMPONENT_CALL",
                result_type=value,
                operand_types=(value,) * arity,
                immediate_count=1,
            )
            for arity in range(1, 4)
        )
        for operation in ("load", "store"):
            is_load = operation == "load"
            for memory in cooperative_matrix_memory_variants(matrix_type.scalar):
                pointer_type = _workgroup_pointer_value if memory.space == "workgroup" else _physical_storage_buffer_pointer_value
                pointer = pointer_type(memory.carrier)
                rows.append(
                    _PacketRow(
                        matrix_type.memory_key(operation, memory),
                        opcode="LOOM_SPIRV_OP_COOPERATIVE_MATRIX_LOAD_KHR" if is_load else "LOOM_SPIRV_OP_COOPERATIVE_MATRIX_STORE_KHR",
                        form="LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_LOAD" if is_load else "LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_STORE",
                        result_type=value if is_load else None,
                        operand_types=(pointer, stride_type) if is_load else (pointer, value, stride_type),
                        memory_alignment=16,
                        immediate_count=1,
                    )
                )
    rows.extend(_cooperative_matrix_mul_add_row(case) for case in COOPERATIVE_MATRIX_CASES)
    return rows


def _scalar_binary_row(scalar: ScalarAluType, operation: ScalarBinaryOperation) -> _PacketRow:
    scalar_value = _alu_scalar_value(scalar)
    controls_contraction = operation.opcode in _FLOAT_BINARY_OPCODES
    return _PacketRow(
        f"spirv.op_{operation.descriptor_suffix}.{scalar.suffix}",
        opcode=operation.opcode,
        form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
        result_type=scalar_value,
        operand_types=(scalar_value, scalar_value),
        immediate_count=int(controls_contraction),
        no_contraction=controls_contraction,
        contraction_controlled=controls_contraction,
        special_value_controlled=operation.opcode in _SPECIAL_VALUE_OPCODES,
    )


def _integer_constant_row(scalar_pair: IntegerAluTypePair) -> _PacketRow:
    scalar = scalar_pair.signed
    return _PacketRow(
        f"spirv.op_constant.{scalar.suffix}",
        opcode="LOOM_SPIRV_OP_CONSTANT",
        form="LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT",
        result_type=_alu_scalar_value(scalar),
        immediate_count=1,
        literal_word_count=scalar_pair.literal_word_count,
    )


def _float_constant_row(scalar: FloatConstantType) -> _PacketRow:
    return _PacketRow(
        f"spirv.op_constant.{scalar.suffix}",
        opcode="LOOM_SPIRV_OP_CONSTANT",
        form="LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT",
        result_type=_value_type(
            "LOOM_SPIRV_VALUE_CLASS_SCALAR",
            scalar.scalar_enum,
        ),
        immediate_count=1,
        literal_word_count=scalar.literal_word_count,
    )


def _boolean_constant_row(row: BooleanConstant) -> _PacketRow:
    return _PacketRow(
        f"spirv.op_constant_{row.descriptor_suffix}.bool",
        opcode=row.opcode,
        form="LOOM_SPIRV_PACKET_FORM_BOOLEAN_CONSTANT",
        result_type=_bool_value(),
    )


def _boolean_binary_row(operation: ScalarBinaryOperation) -> _PacketRow:
    bool_value = _bool_value()
    return _PacketRow(
        f"spirv.op_{operation.descriptor_suffix}.bool",
        opcode=operation.opcode,
        form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
        result_type=bool_value,
        operand_types=(bool_value, bool_value),
    )


def _scalar_binary_rows() -> list[_PacketRow]:
    rows = [_scalar_binary_row(scalar, operation) for scalar in SIGNED_INTEGER_SCALAR_ALU_TYPES for operation in SIGNED_INTEGER_BINARY_OPERATIONS]
    rows.extend(_scalar_binary_row(scalar, operation) for scalar in SIGNED_INTEGER_SCALAR_ALU_TYPES for operation in INTEGER_BITWISE_BINARY_OPERATIONS)
    rows.extend(_scalar_binary_row(scalar_pair.unsigned, operation) for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS for operation in UNSIGNED_INTEGER_BINARY_OPERATIONS)
    rows.extend(_scalar_binary_row(scalar, operation) for scalar in FLOAT_SCALAR_ALU_TYPES for operation in FLOAT_BINARY_OPERATIONS)
    rows.extend(_boolean_binary_row(operation) for operation in BOOLEAN_BINARY_OPERATIONS)
    return rows


def _conversion_row(row: ScalarConversion) -> _PacketRow:
    return _PacketRow(
        row.key,
        opcode=row.opcode,
        form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
        result_type=_alu_scalar_value(row.result_type),
        operand_types=(_alu_scalar_value(row.source_type),),
        no_contraction=row.opcode in _FLOAT_CONVERSION_OPCODES,
    )


def _integer_value_view_row(row: IntegerValueViewConversion) -> _PacketRow:
    return _PacketRow(
        row.key,
        opcode="LOOM_SPIRV_OP_BITCAST",
        form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
        result_type=_alu_scalar_value(row.result_type),
        operand_types=(_alu_scalar_value(row.source_type),),
    )


def _conversion_rows() -> list[_PacketRow]:
    rows = [_conversion_row(row) for row in LOW_SCALAR_CONVERSIONS]
    rows.extend(_integer_value_view_row(row) for row in INTEGER_VALUE_VIEW_CONVERSIONS)
    for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS:
        scalar = scalar_pair.signed if scalar_pair.bit_width == 64 else scalar_pair.unsigned
        suffix = scalar.suffix
        opcode = "LOOM_SPIRV_OP_BITCAST" if scalar_pair.bit_width == 64 else "LOOM_SPIRV_OP_U_CONVERT"
        descriptor_opcode = "bitcast" if scalar_pair.bit_width == 64 else "uconvert"
        scalar_value = _alu_scalar_value(scalar)
        rows.append(
            _PacketRow(
                f"spirv.op_{descriptor_opcode}.{suffix}.offset64",
                opcode=opcode,
                form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
                result_type=_offset64_value(),
                operand_types=(scalar_value,),
            )
        )
        if scalar_pair.bit_width < 64:
            rows.append(
                _PacketRow(
                    f"spirv.op_s_convert.{scalar_pair.signed.suffix}.offset64",
                    opcode="LOOM_SPIRV_OP_S_CONVERT",
                    form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
                    result_type=_offset64_value(),
                    operand_types=(_alu_scalar_value(scalar_pair.signed),),
                )
            )
        rows.append(
            _PacketRow(
                f"spirv.op_{descriptor_opcode}.offset64.{suffix}",
                opcode=opcode,
                form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
                result_type=scalar_value,
                operand_types=(_offset64_value(),),
            )
        )
    return rows


def _ordinary_vector_rows() -> list[_PacketRow]:
    rows = []
    for row in (
        *ORDINARY_VECTOR_INSTRUCTIONS,
        *FUSED_MULTIPLY_ADD_INSTRUCTIONS,
        *ORDINARY_VECTOR_FLOAT_BINARY_INSTRUCTIONS,
        *ORDINARY_VECTOR_FLOAT_SCALE_INSTRUCTIONS,
        *ORDINARY_VECTOR_FLOAT_COMPARE_INSTRUCTIONS,
        *ORDINARY_VECTOR_FLOAT_PRESERVE_COMPARE_INSTRUCTIONS,
        *ORDINARY_VECTOR_INTEGER_INSTRUCTIONS,
        *INTEGER_BIT_COUNT_INSTRUCTIONS,
        *INTEGER_BIT_FIELD_EXTRACT_INSTRUCTIONS,
        *INTEGER_DOT_INSTRUCTIONS,
        *ORDINARY_VECTOR_CONVERSION_INSTRUCTIONS,
        *ORDINARY_VECTOR_BIT_LAYOUT_INSTRUCTIONS,
        *SPIRV_SUBGROUP_BALLOT_PACKING_INSTRUCTIONS,
    ):
        controls_contraction = row.opcode in _FLOAT_BINARY_OPCODES
        rows.append(
            _PacketRow(
                row.key,
                opcode=row.opcode,
                form=row.packet_form,
                result_type=_ordinary_vector_instruction_value(row.result_type),
                operand_types=tuple(_ordinary_vector_instruction_value(operand_type) for operand_type in row.operand_types),
                immediate_count=int(row.component_index_maximum is not None) + int(controls_contraction),
                trailing_literal=row.trailing_literal,
                no_contraction=row.no_contraction or controls_contraction or row.opcode in _FLOAT_CONVERSION_OPCODES,
                contraction_controlled=controls_contraction,
                special_value_controlled=row.opcode in _SPECIAL_VALUE_OPCODES,
                fp_fast_math_none=row.fp_fast_math_none,
            )
        )
    return rows


def _ordinary_vector_shuffle_rows() -> list[_PacketRow]:
    return [
        _PacketRow(
            row.key,
            opcode=row.opcode,
            form=row.packet_form,
            result_type=_ordinary_vector_instruction_value(row.result_type),
            operand_types=(
                _ordinary_vector_instruction_value(row.source0_type),
                _ordinary_vector_instruction_value(row.source1_type),
            ),
            immediate_count=len(row.selector_names),
        )
        for row in ORDINARY_VECTOR_SHUFFLE_INSTRUCTIONS
    ]


def _subgroup_rows() -> list[_PacketRow]:
    return [
        _PacketRow(
            row.key,
            opcode=row.opcode,
            form=row.packet_form,
            result_type=_ordinary_vector_instruction_value(row.result_type),
            operand_types=tuple(_ordinary_vector_instruction_value(operand_type) for operand_type in row.operand_types),
            group_operation_scope="LOOM_SPIRV_SCOPE_SUBGROUP",
            group_operation=row.group_operation,
            immediate_count=int(row.clustered),
        )
        for row in SPIRV_SUBGROUP_INSTRUCTIONS
    ]


def _extended_math_rows() -> list[_PacketRow]:
    rows = [
        _PacketRow(
            row.descriptor_key,
            opcode="LOOM_SPIRV_OP_EXT_INST",
            form="LOOM_SPIRV_PACKET_FORM_EXTENDED_INSTRUCTION",
            result_type=_ordinary_vector_instruction_value(row.value_type),
            operand_types=tuple(_ordinary_vector_instruction_value(row.value_type) for _ in row.operation.operand_names),
            extended_instruction_set=("LOOM_SPIRV_EXTENDED_INSTRUCTION_SET_GLSL_STD_450"),
            extended_instruction=row.operation.instruction_c_enum,
        )
        for row in EXTENDED_MATH_INSTRUCTIONS
    ]
    for ordinal, row in enumerate(COOPERATIVE_MATRIX_MATH_INSTRUCTIONS, start=1):
        matrix = row.value_type
        value = _cooperative_matrix_value(
            scalar_enum=matrix.scalar.scalar_enum,
            rows=matrix.rows,
            columns=matrix.columns,
            matrix_use=matrix.use_c_expression,
        )
        rows.append(
            _PacketRow(
                row.descriptor_key,
                opcode="LOOM_SPIRV_OP_EXT_INST",
                form="LOOM_SPIRV_PACKET_FORM_EXTENDED_INSTRUCTION",
                result_type=value,
                operand_types=(value,) * len(row.operation.operand_names),
                extended_instruction_set="LOOM_SPIRV_EXTENDED_INSTRUCTION_SET_GLSL_STD_450",
                extended_instruction=row.operation.instruction_c_enum,
                component_function=ordinal,
            )
        )
    if len(COOPERATIVE_MATRIX_MATH_INSTRUCTIONS) > 0xFFFF:
        raise ValueError("cooperative component-function ordinals exceed uint16_t storage")
    return rows


def _builtin_index_rows() -> list[_PacketRow]:
    return [
        _PacketRow(
            f"spirv.op_load_builtin.{query.descriptor_suffix}.{dimension.source_keyword}",
            opcode="LOOM_SPIRV_OP_LOAD",
            form="LOOM_SPIRV_PACKET_FORM_LOAD_BUILTIN",
            result_type=_value_type(
                "LOOM_SPIRV_VALUE_CLASS_SCALAR",
                "LOOM_SPIRV_SCALAR_TYPE_S32",
            ),
            builtin_variable=query.variable_enum,
            component_index=dimension.component_index,
        )
        for query in BUILTIN_INDEX_QUERIES
        for dimension in BUILTIN_DIMENSIONS
    ]


def _builtin_scalar_index_rows() -> list[_PacketRow]:
    return [
        _PacketRow(
            f"spirv.op_load_builtin.{query.descriptor_suffix}",
            opcode="LOOM_SPIRV_OP_LOAD",
            form="LOOM_SPIRV_PACKET_FORM_LOAD_BUILTIN",
            result_type=_value_type(
                "LOOM_SPIRV_VALUE_CLASS_SCALAR",
                "LOOM_SPIRV_SCALAR_TYPE_S32",
            ),
            builtin_variable=query.variable_enum,
        )
        for query in BUILTIN_SCALAR_INDEX_QUERIES
    ]


def _coordinate_binary_rows() -> list[_PacketRow]:
    i32 = _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", "LOOM_SPIRV_SCALAR_TYPE_S32")
    offset64_value = _offset64_value()
    rows = [
        _PacketRow(
            "spirv.op_iadd.nuw.i32",
            opcode="LOOM_SPIRV_OP_I_ADD",
            form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
            result_type=i32,
            operand_types=(i32, i32),
            no_unsigned_wrap=True,
        ),
        _PacketRow(
            "spirv.op_iadd.offset64",
            opcode="LOOM_SPIRV_OP_I_ADD",
            form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
            result_type=offset64_value,
            operand_types=(offset64_value, offset64_value),
        ),
        _PacketRow(
            "spirv.op_isub.offset64",
            opcode="LOOM_SPIRV_OP_I_SUB",
            form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
            result_type=offset64_value,
            operand_types=(offset64_value, offset64_value),
        ),
        _PacketRow(
            "spirv.op_imul.offset64",
            opcode="LOOM_SPIRV_OP_I_MUL",
            form="LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE",
            result_type=offset64_value,
            operand_types=(offset64_value, offset64_value),
        ),
        _PacketRow(
            "spirv.op_iadd.storage_buffer.byte_offset",
            opcode="LOOM_SPIRV_OP_BITCAST",
            form="LOOM_SPIRV_PACKET_FORM_PHYSICAL_ADDRESS",
            result_type=_storage_buffer_address_value(),
            operand_types=(_storage_buffer_address_value(), offset64_value),
        ),
    ]
    return rows


def _coordinate_unary_rows() -> list[_PacketRow]:
    return [
        *(
            _PacketRow(
                f"spirv.op_copy_object.{scalar.suffix}",
                opcode="LOOM_SPIRV_OP_COPY_OBJECT",
                form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
                result_type=_alu_scalar_value(scalar),
                operand_types=(_alu_scalar_value(scalar),),
            )
            for scalar in SCALAR_SELECT_TYPES
        ),
        *(
            _PacketRow(
                f"spirv.op_copy_object.{suffix}",
                opcode="LOOM_SPIRV_OP_COPY_OBJECT",
                form="LOOM_SPIRV_PACKET_FORM_UNARY_TYPED",
                result_type=value_type,
                operand_types=(value_type,),
            )
            for suffix, value_type in (
                ("offset64", _offset64_value()),
                ("storage_buffer", _storage_buffer_address_value()),
            )
        ),
    ]


def _mul_add_rows() -> list[_PacketRow]:
    i32_value = _value_type("LOOM_SPIRV_VALUE_CLASS_SCALAR", "LOOM_SPIRV_SCALAR_TYPE_S32")
    return [
        _PacketRow(
            "spirv.op_imul_add.i32",
            opcode="LOOM_SPIRV_OP_I_MUL",
            form="LOOM_SPIRV_PACKET_FORM_INTEGER_MUL_ADD",
            result_type=i32_value,
            operand_types=(i32_value, i32_value, i32_value),
        ),
    ]


def _compare_rows() -> list[_PacketRow]:
    offset64_value = _offset64_value()
    bool_value = _bool_value()
    rows = [
        _PacketRow(
            f"spirv.op_{predicate.descriptor_suffix}.{scalar.suffix}",
            opcode=predicate.opcode,
            form="LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE",
            result_type=bool_value,
            operand_types=(_alu_scalar_value(scalar), _alu_scalar_value(scalar)),
        )
        for scalar in SIGNED_INTEGER_SCALAR_ALU_TYPES
        for predicate in SIGNED_INTEGER_COMPARE_PREDICATES
    ]
    rows.extend(
        [
            _PacketRow(
                f"spirv.op_{predicate.descriptor_suffix}.{scalar_pair.unsigned.suffix}",
                opcode=predicate.opcode,
                form="LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE",
                result_type=bool_value,
                operand_types=(
                    _alu_scalar_value(scalar_pair.unsigned),
                    _alu_scalar_value(scalar_pair.unsigned),
                ),
            )
            for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS
            for predicate in UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES
        ]
    )
    rows.extend(
        [
            _PacketRow(
                f"spirv.op_{predicate.descriptor_suffix}.{scalar.suffix}",
                opcode=predicate.opcode,
                form="LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE",
                result_type=bool_value,
                operand_types=(
                    _alu_scalar_value(scalar),
                    _alu_scalar_value(scalar),
                ),
            )
            for scalar in FLOAT_COMPARE_TYPES
            for predicate in FLOAT_COMPARE_PREDICATES
        ]
    )
    rows.extend(
        [
            _PacketRow(
                f"spirv.op_{predicate.descriptor_suffix}.preserve.{scalar.suffix}",
                opcode=predicate.opcode,
                form="LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE",
                result_type=bool_value,
                operand_types=(
                    _alu_scalar_value(scalar),
                    _alu_scalar_value(scalar),
                ),
            )
            for scalar in FLOAT_COMPARE_TYPES
            for predicate in ORDERED_CLAMP_COMPARE_PREDICATES
        ]
    )
    rows.extend(
        [
            _PacketRow(
                f"spirv.op_{predicate.descriptor_suffix}.offset64",
                opcode=predicate.opcode,
                form="LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE",
                result_type=bool_value,
                operand_types=(offset64_value, offset64_value),
            )
            for predicate in OFFSET64_COMPARE_PREDICATES
        ]
    )
    return rows


def _select_rows() -> list[_PacketRow]:
    offset64_value = _offset64_value()
    buffer_address = _storage_buffer_address_value()
    bool_value = _bool_value()
    rows = [
        _PacketRow(
            f"spirv.op_select.{scalar.suffix}",
            opcode="LOOM_SPIRV_OP_SELECT",
            form="LOOM_SPIRV_PACKET_FORM_SELECT",
            result_type=_alu_scalar_value(scalar),
            operand_types=(
                bool_value,
                _alu_scalar_value(scalar),
                _alu_scalar_value(scalar),
            ),
        )
        for scalar in SCALAR_SELECT_TYPES
    ]
    bf16_value = _value_type(
        "LOOM_SPIRV_VALUE_CLASS_SCALAR",
        BFLOAT16_CONSTANT_TYPE.scalar_enum,
    )
    rows.append(
        _PacketRow(
            "spirv.op_select.bf16",
            opcode="LOOM_SPIRV_OP_SELECT",
            form="LOOM_SPIRV_PACKET_FORM_SELECT",
            result_type=bf16_value,
            operand_types=(bool_value, bf16_value, bf16_value),
        )
    )
    rows.append(
        _PacketRow(
            "spirv.op_select.bool",
            opcode="LOOM_SPIRV_OP_SELECT",
            form="LOOM_SPIRV_PACKET_FORM_SELECT",
            result_type=bool_value,
            operand_types=(bool_value, bool_value, bool_value),
        )
    )
    rows.append(
        _PacketRow(
            "spirv.op_select.offset64",
            opcode="LOOM_SPIRV_OP_SELECT",
            form="LOOM_SPIRV_PACKET_FORM_SELECT",
            result_type=offset64_value,
            operand_types=(bool_value, offset64_value, offset64_value),
        )
    )
    rows.append(
        _PacketRow(
            "spirv.op_select.storage_buffer",
            opcode="LOOM_SPIRV_OP_SELECT",
            form="LOOM_SPIRV_PACKET_FORM_SELECT",
            result_type=buffer_address,
            operand_types=(bool_value, buffer_address, buffer_address),
        )
    )
    return rows


def _packet_rows() -> tuple[_PacketRow, ...]:
    return (
        *(_boolean_constant_row(row) for row in BOOLEAN_CONSTANTS),
        *(_integer_constant_row(scalar_pair) for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS),
        *(_float_constant_row(scalar) for scalar in FLOAT_CONSTANT_TYPES),
        _PacketRow(
            "spirv.op_constant.offset64",
            opcode="LOOM_SPIRV_OP_CONSTANT",
            form="LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT",
            result_type=_offset64_value(),
            immediate_count=1,
            literal_word_count=2,
        ),
        _PacketRow(
            "spirv.op_constant.storage_buffer",
            opcode="LOOM_SPIRV_OP_CONSTANT",
            form="LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT",
            result_type=_storage_buffer_address_value(),
            immediate_count=1,
            literal_word_count=2,
        ),
        *(
            _PacketRow(
                f"spirv.op_{suffix}.storage_buffer",
                opcode=opcode,
                form="LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE",
                result_type=_bool_value(),
                operand_types=(
                    _storage_buffer_address_value(),
                    _storage_buffer_address_value(),
                ),
            )
            for suffix, opcode in (("iequal", "LOOM_SPIRV_OP_I_EQUAL"), ("inotequal", "LOOM_SPIRV_OP_I_NOT_EQUAL"))
        ),
        *_scalar_binary_rows(),
        *_conversion_rows(),
        *_ordinary_vector_rows(),
        *_ordinary_vector_shuffle_rows(),
        *_subgroup_rows(),
        *_extended_math_rows(),
        *_builtin_index_rows(),
        *_builtin_scalar_index_rows(),
        *_coordinate_binary_rows(),
        *_coordinate_unary_rows(),
        *_mul_add_rows(),
        *_compare_rows(),
        *_select_rows(),
        *_storage_buffer_rows(),
        *(_storage_payload_conversion_row(source, target) for source, target in storage_payload_conversions()),
        *_logical_storage_rows("workgroup"),
        *_logical_storage_rows("function"),
        *_atomic_rows(),
        *_float_atomic_rows(),
        *_control_barrier_rows(),
        *_cooperative_matrix_rows(),
    )


def _validate_rows(rows: tuple[_PacketRow, ...], descriptors: tuple[Descriptor, ...]) -> None:
    descriptors_by_key = {descriptor.key: descriptor for descriptor in descriptors}
    descriptor_keys = set(descriptors_by_key)
    row_keys = tuple(row.descriptor_key for row in rows)
    row_key_counts = Counter(row_keys)
    duplicate_row_keys = sorted(key for key, count in row_key_counts.items() if count > 1)
    if duplicate_row_keys:
        raise ValueError("SPIR-V packet descriptor keys must be unique: " + ", ".join(duplicate_row_keys))

    emitted_row_keys = set(row_keys)
    unknown_row_keys = sorted(emitted_row_keys - descriptor_keys)
    if unknown_row_keys:
        raise ValueError("SPIR-V packet rows reference missing descriptors: " + ", ".join(unknown_row_keys))

    missing_row_keys = sorted(descriptor_keys - emitted_row_keys)
    if missing_row_keys:
        raise ValueError("SPIR-V descriptors are missing packet rows: " + ", ".join(missing_row_keys))

    for row in rows:
        descriptor = descriptors_by_key[row.descriptor_key]
        if (row.trailing_literal is not None) != (row.form == "LOOM_SPIRV_PACKET_FORM_TYPED_LITERAL"):
            raise ValueError(f"{row.descriptor_key}: typed-literal packets require a literal")
        primitive = row.component_function is not None
        component_call = row.form == "LOOM_SPIRV_PACKET_FORM_COMPONENT_CALL"
        if (primitive or component_call) and (
            (primitive and row.form != "LOOM_SPIRV_PACKET_FORM_EXTENDED_INSTRUCTION")
            or row.result_type is None
            or "LOOM_SPIRV_VALUE_CLASS_COOPERATIVE_MATRIX" not in row.result_type
            or not 1 <= len(row.operand_types) <= (2 if primitive else 3)
            or any(operand != row.result_type for operand in row.operand_types)
        ):
            raise ValueError(f"{row.descriptor_key}: component math requires same-typed matrix operands")
        if row.no_contraction and row.fp_fast_math_none:
            raise ValueError(f"{row.descriptor_key}: incompatible floating-point decorations")
        result_count = sum(operand.role is OperandRole.RESULT for operand in descriptor.operands)
        if row.result_type == _unknown_value() or row.result_count != result_count:
            raise ValueError(f"{row.descriptor_key}: packet result type must match descriptor result count")
        immediates = descriptor.immediates
        if row.contraction_controlled:
            valid_immediates = (
                row.no_contraction
                and row.immediate_count == 1
                and len(immediates) == 1
                and immediates[0].field_name == "fastmath"
                and immediates[0].kind is ImmediateKind.UNSIGNED
                and immediates[0].flags == (ImmediateFlag.DEFAULT_VALUE,)
                and immediates[0].bit_width == 7
                and immediates[0].unsigned_max == 0x7F
                and immediates[0].default_value == 0
            )
            expected = "one defaulted 7-bit fastmath immediate"
        elif component_call:
            valid_immediates = row.immediate_count == len(immediates) == 1 and immediates[0].kind == ImmediateKind.SYMBOL and not immediates[0].flags
            expected = "one required callee symbol"
        elif row.form in ("LOOM_SPIRV_PACKET_FORM_LOAD_ALIGNED", "LOOM_SPIRV_PACKET_FORM_STORE_ALIGNED") and row.immediate_count:
            valid_immediates = row.immediate_count == 1 and immediates == (storage_buffer_alignment_immediate(row.memory_alignment),)
            expected = "one defaulted alignment exponent"
        else:
            valid_immediates = len(immediates) == row.immediate_count and all(
                immediate.kind in (ImmediateKind.SIGNED, ImmediateKind.UNSIGNED, ImmediateKind.ENUM) and ImmediateFlag.DEFAULT_VALUE not in immediate.flags for immediate in immediates
            )
            expected = "no immediates" if row.immediate_count == 0 else ("one required integer immediate" if row.immediate_count == 1 else f"{row.immediate_count} required integer immediates")
        if not valid_immediates:
            raise ValueError(f"{row.descriptor_key}: emission requires {expected}")

    component_functions = sorted(row.component_function for row in rows if row.component_function is not None)
    if component_functions != list(range(1, len(COOPERATIVE_MATRIX_MATH_INSTRUCTIONS) + 1)):
        raise ValueError("component math requires unique dense helper ordinals")

    over_capacity_rows = sorted(row.descriptor_key for row in rows if len(row.operand_types) > _PACKET_MAX_OPERAND_COUNT)
    if over_capacity_rows:
        raise ValueError(f"SPIR-V packet rows exceed the {_PACKET_MAX_OPERAND_COUNT}-operand maximum: " + ", ".join(over_capacity_rows))

    unencodable_type_rows = sorted(row.descriptor_key for row in rows if len(row.operand_types) > _PACKET_OPERAND_TYPE_CAPACITY and len(set(row.operand_types)) != 1)
    if unencodable_type_rows:
        raise ValueError("SPIR-V packet rows exceed the operand-type capacity without a repeated type: " + ", ".join(unencodable_type_rows))

    suffixes = [scalar.suffix for scalar in STORAGE_BUFFER_SCALARS]
    if len(set(suffixes)) != len(suffixes):
        raise ValueError("SPIR-V storage-buffer scalar suffixes must be unique")


def _interned_value_types(
    rows: tuple[_PacketRow, ...],
) -> tuple[tuple[str, ...], dict[str, int]]:
    value_types: list[str] = []
    value_type_refs: dict[str, int] = {}

    def intern(value_type: str) -> None:
        if value_type in value_type_refs:
            return
        value_type_refs[value_type] = len(value_types)
        value_types.append(value_type)

    intern(_unknown_value())
    for row in rows:
        intern(row.result_type or _unknown_value())
        for operand_type in row.encoded_operand_types():
            intern(operand_type)
    if len(value_types) > 0xFFFF:
        raise ValueError("SPIR-V packet value-type refs exceed uint16_t storage")
    return tuple(value_types), value_type_refs


def _interned_payloads(rows: tuple[_PacketRow, ...]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    payloads = {"{}": 0}
    row_refs = []
    for row in rows:
        payload = row.payload_initializer()
        row_refs.append(payloads.setdefault(payload, len(payloads)))
    if len(payloads) > 1 << 16:
        raise ValueError("SPIR-V packet payload refs exceed uint16_t storage")
    return tuple(payloads), tuple(row_refs)


def generate_tables() -> str:
    rows = _packet_rows()
    _validate_rows(rows, SPIRV_LOGICAL_CORE_DESCRIPTOR_SET.descriptors)
    value_types, value_type_refs = _interned_value_types(rows)
    payloads, payload_refs = _interned_payloads(rows)
    builtin_queries = (*BUILTIN_INDEX_QUERIES, *BUILTIN_SCALAR_INDEX_QUERIES)
    lines = [
        "// Copyright 2026 The IREE Authors",
        "//",
        "// Licensed under the Apache License v2.0 with LLVM Exceptions.",
        "// See https://llvm.org/LICENSE.txt for license information.",
        "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "",
        *line_comment_header("//", generator="loom.gen.target.arch.spirv.spirv_packet_rows"),
        "",
        f'static_assert(LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT == {_PACKET_MAX_OPERAND_COUNT}, "generated packet operand maximum");',
        f'static_assert(LOOM_SPIRV_PACKET_OPERAND_TYPE_CAPACITY == {_PACKET_OPERAND_TYPE_CAPACITY}, "generated packet operand-type capacity");',
        f'static_assert(LOOM_SPIRV_PACKET_VECTOR_SHUFFLE_MAX_RESULT_LANES == {max(NATIVE_ORDINARY_VECTOR_LANE_COUNTS)}, "generated vector shuffle result-lane maximum");',
        f'static_assert(LOOM_SPIRV_BUILTIN_VARIABLE_COUNT == {len(builtin_queries)}, "generated builtin variable count");',
        "",
        "const loom_spirv_builtin_variable_info_t loom_spirv_builtin_variables[] = {",
        *(
            f'    [{query.variable_enum}] = {{ .name = IREE_SVL("{query.mnemonic_suffix}"), .builtin = {query.builtin_enum}, .component_count = {query.component_count} }},'
            for query in builtin_queries
        ),
        "};",
        "",
        "const loom_spirv_value_type_t loom_spirv_packet_value_types[] = {",
        *(f"    {value_type}," for value_type in value_types),
        "};",
        "",
        "const loom_spirv_packet_payload_t loom_spirv_packet_payloads[] = {",
        *(f"    {payload}," for payload in payloads),
        "};",
        "",
        f"const uint16_t loom_spirv_component_math_function_count = {len(COOPERATIVE_MATRIX_MATH_INSTRUCTIONS)};",
        "",
        "static const loom_spirv_packet_row_t kSpirvLogicalCorePacketRows[] = {",
        *(row.render(value_type_refs, payload_ref) for row, payload_ref in zip(rows, payload_refs, strict=True)),
        "};",
        "",
    ]
    return "\n".join(lines)


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_arguments(argv)
    tables = generate_tables()
    if args.check:
        return 0
    if args.tables is None:
        sys.stdout.write(tables)
    else:
        write_text_file(args.tables, tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
