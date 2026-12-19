# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""SPIR-V logical memory constraints and address materializers."""

from dataclasses import replace

from loom.error.spirv import ERR_SPIRV_028, ERR_SPIRV_029
from loom.error.target import ERR_TARGET_050
from loom.target.arch.spirv.contracts.descriptor_rule import (
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
)
from loom.target.arch.spirv.scalar_memory import (
    StorageBufferScalar,
    StorageBufferType,
    storage_buffer_index_opcodes,
)
from loom.target.contracts import (
    DescriptorResultType,
    EmitDescriptorOp,
    Guard,
    GuardDiagnostic,
    Scalar,
    SourceMemoryAddressBase,
    SourceMemoryAddressCoordinateType,
    SourceMemoryAddressMaterializer,
    SourceMemoryConstraint,
    SourceMemoryDynamicIndexSource,
    SourceMemoryIntegerConversion,
    SourceMemoryOperation,
    SourceMemoryRootKind,
    ValueRef,
    i64_param,
    source_memory_minimum_alignment_param,
    string_param,
    target_diagnostic,
    u32_param,
    value_type_param,
)

WRITABLE_STORAGE_BUFFER_MEMORY_SPACES = ("unknown", "generic", "global", "descriptor")
STORAGE_BUFFER_MEMORY_SPACES = (*WRITABLE_STORAGE_BUFFER_MEMORY_SPACES, "constant")
WORKGROUP_MEMORY_SPACES = ("workgroup",)
TRANSFER_COORDINATES = (
    SourceMemoryAddressCoordinateType.INDEX,
    SourceMemoryAddressCoordinateType.OFFSET,
)


def storage_payload_load_emits(
    scalar: StorageBufferScalar, source: ValueRef, result: ValueRef
) -> tuple[EmitDescriptorOp, ...]:
    """Zero-extends a restricted storage value before it reaches arithmetic."""
    wide = ValueRef.temporary("unsigned_payload")
    return (
        emit_descriptor_op(
            descriptor=logical_core_descriptor(
                f"spirv.op_u_convert.storage_buffer.{scalar.suffix}.u32"
            ),
            operands={"input": source},
            results={"dst": wide},
            result_types={"dst": DescriptorResultType()},
        ),
        emit_descriptor_op(
            descriptor=logical_core_descriptor("spirv.op_bitcast.u32.i32"),
            operands={"input": wide},
            results={"dst": result},
            result_types={"dst": Scalar("i32")},
        ),
    )


def storage_payload_store_emit(
    scalar: StorageBufferScalar, source: ValueRef, result: ValueRef
) -> EmitDescriptorOp:
    """Truncates a register payload directly into its final storage type."""
    return emit_descriptor_op(
        descriptor=logical_core_descriptor(
            f"spirv.op_u_convert.storage_buffer.i32.{scalar.suffix}"
        ),
        operands={"input": source},
        results={"dst": result},
        result_types={"dst": DescriptorResultType()},
    )


def storage_buffer_memory_spaces(operation: SourceMemoryOperation) -> tuple[str, ...]:
    # Constant device storage has the same address representation as global
    # storage, but never admits writes or read-modify-write operations.
    if operation in (
        SourceMemoryOperation.LOAD,
        SourceMemoryOperation.PREFETCH,
        SourceMemoryOperation.VIEW_CARRIER,
    ):
        return STORAGE_BUFFER_MEMORY_SPACES
    return WRITABLE_STORAGE_BUFFER_MEMORY_SPACES


def storage_buffer_alignment_diagnostic(required_alignment: int) -> GuardDiagnostic:
    return GuardDiagnostic(
        ref=target_diagnostic(
            ERR_TARGET_050,
            value_type_param("value_type", "view"),
            u32_param("required_alignment", required_alignment),
            source_memory_minimum_alignment_param("known_alignment"),
        )
    )


def _storage_buffer_address_diagnostic() -> GuardDiagnostic:
    return GuardDiagnostic(
        ref=target_diagnostic(
            ERR_SPIRV_028,
            i64_param("required_range_lo", -(2**31)),
            i64_param("required_range_hi", (2**31) - 1),
            string_param(
                "constraint_key",
                "source_memory.address_numeric_carriers",
            ),
        )
    )


def storage_buffer_address_materializer(
    scalar: StorageBufferType,
    coordinate_type: SourceMemoryAddressCoordinateType = (
        SourceMemoryAddressCoordinateType.OFFSET
    ),
) -> SourceMemoryAddressMaterializer:
    if coordinate_type is SourceMemoryAddressCoordinateType.INDEX:
        # Vulkan guarantees signed 32-bit buffer indexing in bytes. The
        # access plan proves the complete displacement and divisibility by
        # the pointee stride before using OpPtrAccessChain.
        stride = scalar.byte_width
        return _element_address_materializer(
            f"spirv.op_ptr_access_chain.storage_buffer.{scalar.suffix}.address_index",
            SourceMemoryAddressBase.ROOT,
            stride,
            -(2**31 // stride),
            (2**31 - 1) // stride,
            _storage_buffer_address_diagnostic(),
            physical_packet=scalar if stride > 1 else None,
        )
    # Native-width byte arithmetic preserves the complete coordinate even
    # when conservative range analysis cannot bound a loop-carried base.
    return SourceMemoryAddressMaterializer(
        const_coordinate=logical_core_descriptor("spirv.op_constant.offset64"),
        add_coordinate=logical_core_descriptor("spirv.op_iadd.offset64"),
        mul_coordinate=logical_core_descriptor("spirv.op_imul.offset64"),
        shl_coordinate=None,
        index_to_coordinate=logical_core_descriptor("spirv.op_s_convert.i32.offset64"),
        integer_conversions=tuple(
            SourceMemoryIntegerConversion(source_type, logical_core_descriptor(key))
            for source_type, key in (
                ("i1", "spirv.op_select.offset64"),
                ("i8", "spirv.op_s_convert.i8.offset64"),
                ("i16", "spirv.op_s_convert.i16.offset64"),
                ("i32", "spirv.op_s_convert.i32.offset64"),
                ("i64", "spirv.op_bitcast.i64.offset64"),
            )
        ),
        address=logical_core_descriptor(
            f"spirv.op_ptr_access_chain.storage_buffer.{scalar.suffix}.byte_offset"
        ),
        base=SourceMemoryAddressBase.ROOT,
        coordinate_type=SourceMemoryAddressCoordinateType.OFFSET,
        const_coordinate_immediate="offset64_value",
        diagnostic=_storage_buffer_address_diagnostic(),
    )


def storage_buffer_transfer_addresses(
    packet: StorageBufferType,
) -> tuple[SourceMemoryAddressMaterializer, ...]:
    index = storage_buffer_address_materializer(
        packet, SourceMemoryAddressCoordinateType.INDEX
    )
    offset = storage_buffer_address_materializer(packet)
    if "in_bounds_access_chain" not in storage_buffer_index_opcodes(packet):
        return index, offset
    # A load/store must touch accessible storage. Starting at the buffer,
    # a nonnegative displacement therefore indexes its runtime array. A
    # materialized view may start before storage and cannot make that promise.
    in_bounds = replace(
        index,
        base=SourceMemoryAddressBase.BUFFER,
        coordinate_minimum=0,
        add_coordinate_nuw=logical_core_descriptor("spirv.op_iadd.nuw.i32"),
        address=logical_core_descriptor(
            f"spirv.op_in_bounds_access_chain.storage_buffer.{packet.suffix}.address_index"
        ),
    )
    return in_bounds, index, offset


def source_memory_address_feature_guards(
    materializer: SourceMemoryAddressMaterializer,
) -> tuple[Guard, ...]:
    descriptors = (
        materializer.const_coordinate,
        materializer.add_coordinate,
        materializer.add_coordinate_nuw,
        materializer.mul_coordinate,
        materializer.shl_coordinate,
        materializer.index_to_coordinate,
        materializer.address,
    )
    return tuple(
        guard
        for descriptor in descriptors
        if descriptor is not None
        for guard in descriptor_feature_guards(descriptor)
    )


def storage_buffer_source_memory(
    operation: SourceMemoryOperation,
    scalar: StorageBufferScalar,
    *,
    address: SourceMemoryAddressMaterializer | None = None,
) -> SourceMemoryConstraint:
    is_carrier = operation is SourceMemoryOperation.VIEW_CARRIER
    byte_width = 1 if is_carrier else scalar.byte_width
    return SourceMemoryConstraint(
        operation=operation,
        root_kind=SourceMemoryRootKind.ANY,
        memory_spaces=storage_buffer_memory_spaces(operation),
        element_byte_count=byte_width,
        vector_lane_count=1,
        vector_lane_byte_stride=byte_width,
        static_byte_offset_minimum=-(2**63) if is_carrier else 0,
        static_byte_offset_maximum=(2**63) - 1,
        minimum_alignment=byte_width,
        dynamic_term_count=None,
        # A constant index already communicates its sign to the driver.
        dynamic_term_count_minimum=(
            1 if address and address.base is SourceMemoryAddressBase.BUFFER else 0
        ),
        dynamic_index_source=SourceMemoryDynamicIndexSource.NONE,
        alignment_diagnostic=(
            None if byte_width == 1 else storage_buffer_alignment_diagnostic(byte_width)
        ),
    )


def workgroup_source_memory(
    operation: SourceMemoryOperation,
    scalar: StorageBufferScalar,
) -> SourceMemoryConstraint:
    return SourceMemoryConstraint(
        operation=operation,
        root_kind=SourceMemoryRootKind.ALLOCA,
        memory_spaces=WORKGROUP_MEMORY_SPACES,
        element_byte_count=scalar.byte_width,
        vector_lane_count=1,
        vector_lane_byte_stride=scalar.byte_width,
        static_byte_offset_minimum=0,
        static_byte_offset_maximum=(2**63) - 1,
        minimum_alignment=scalar.byte_width,
        dynamic_term_count=None,
        dynamic_index_source=SourceMemoryDynamicIndexSource.NONE,
        alignment_diagnostic=storage_buffer_alignment_diagnostic(scalar.byte_width),
    )


def _workgroup_address_diagnostic(
    scalar: StorageBufferScalar,
) -> GuardDiagnostic:
    return GuardDiagnostic(
        ref=target_diagnostic(
            ERR_SPIRV_029,
            u32_param("element_byte_count", scalar.byte_width),
            i64_param("required_range_lo", 0),
            i64_param("required_range_hi", (2**31) - 1),
            string_param(
                "constraint_key",
                "source_memory.workgroup_element_index_non_negative_s32",
            ),
        )
    )


def workgroup_address_materializer(
    scalar: StorageBufferScalar,
    coordinate_type: SourceMemoryAddressCoordinateType,
) -> SourceMemoryAddressMaterializer:
    if coordinate_type == SourceMemoryAddressCoordinateType.OFFSET:
        # The shared access plan proves alignment and the complete byte range.
        # The address packet converts aligned bytes to typed array elements.
        return replace(
            storage_buffer_address_materializer(scalar),
            address=logical_core_descriptor(
                f"spirv.op_access_chain.workgroup.{scalar.suffix}.byte_offset"
            ),
            base=SourceMemoryAddressBase.BASE_VIEW,
            coordinate_minimum=0,
            coordinate_maximum=((2**31) - 1) * scalar.byte_width,
            diagnostic=_workgroup_address_diagnostic(scalar),
        )
    return _element_address_materializer(
        f"spirv.op_access_chain.workgroup.{scalar.suffix}.element_index",
        SourceMemoryAddressBase.BASE_VIEW,
        scalar.byte_width,
        0,
        (2**31) - 1,
        _workgroup_address_diagnostic(scalar),
    )


def _element_address_materializer(
    address: str,
    base: SourceMemoryAddressBase,
    stride: int,
    minimum: int,
    maximum: int,
    diagnostic: GuardDiagnostic,
    *,
    physical_packet: StorageBufferType | None = None,
) -> SourceMemoryAddressMaterializer:
    return SourceMemoryAddressMaterializer(
        const_coordinate=logical_core_descriptor("spirv.op_constant.i32"),
        add_coordinate=logical_core_descriptor("spirv.op_iadd.i32"),
        mul_coordinate=logical_core_descriptor("spirv.op_imul.i32"),
        shl_coordinate=logical_core_descriptor("spirv.op_shift_left_logical.i32"),
        integer_conversions=tuple(
            SourceMemoryIntegerConversion(source_type, logical_core_descriptor(key))
            for source_type, key in (
                ("i1", "spirv.op_select.i32"),
                ("i8", "spirv.op_s_convert.i8.i32"),
                ("i16", "spirv.op_s_convert.i16.i32"),
                ("i32", "spirv.op_copy_object.i32"),
                ("i64", "spirv.op_s_convert.i64.i32"),
            )
        ),
        address=logical_core_descriptor(address),
        advance_address=(
            logical_core_descriptor(
                f"spirv.op_ptr_access_chain.storage_buffer.{physical_packet.suffix}.element_index"
            )
            if physical_packet
            else None
        ),
        address_to_base=(
            logical_core_descriptor(
                f"spirv.op_bitcast.storage_buffer.{physical_packet.suffix}.address"
            )
            if physical_packet
            else None
        ),
        base=base,
        coordinate_type=SourceMemoryAddressCoordinateType.INDEX,
        coordinate_unit_byte_count=stride,
        coordinate_minimum=minimum,
        coordinate_maximum=maximum,
        const_coordinate_immediate="i32_value",
        diagnostic=diagnostic,
    )


def workgroup_carrier_guard(scalar_suffix: str) -> Guard:
    return Guard.low_value_register_class(
        "view", f"spirv.ptr.workgroup.array.{scalar_suffix}"
    )


def storage_element_format_guards(
    field: str,
    scalar: StorageBufferScalar,
) -> tuple[Guard, ...]:
    if not scalar.source_type.startswith("i"):
        return ()
    numeric_format = scalar.numeric_format_c_expression
    if numeric_format is None:
        return ()
    return (
        Guard.value_storage_element_format(
            field,
            numeric_format,
        ),
    )
