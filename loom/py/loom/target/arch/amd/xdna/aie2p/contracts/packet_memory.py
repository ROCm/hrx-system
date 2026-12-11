# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AMD XDNA AIE2P packet-converting memory selection rules."""

from __future__ import annotations

from dataclasses import replace

from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie.memory import (
    access_guards,
    indexed_memory,
    local_memory_spaces,
    transfer_bytes,
)
from loom.target.arch.amd.xdna.aie2p.contracts.bfp import (
    BFP16EBS8_SCHEMA,
    BFP_ENCODE_GUARDS,
    bfp_encode_emits,
    bfp_unpack_emits,
)
from loom.target.arch.amd.xdna.aie2p.contracts.data_path import (
    BF16_CONVERSION_ROUNDING,
)
from loom.target.arch.amd.xdna.aie2p.contracts.memory import (
    _address_constraint,
    _descriptor,
    _indexed_memory,
    _memory_access_emits,
    _MemoryAddressForm,
    _pointer_address_emits,
    _pointer_offset_emits,
)
from loom.target.arch.amd.xdna.aie2p.contracts.packet_conversion import (
    FLOAT_PACKET_LANE_COUNTS,
    I4_UNPACK_SOURCE_LANE_COUNTS,
    INTEGER_PACK_INSTRUCTIONS,
    INTEGER_WIDEN_INSTRUCTIONS,
    IntegerPackInstruction,
    IntegerWidenInstruction,
    integer_pack_state_emits,
    integer_unpack_state_emits,
    integer_widen_result_emits,
    integer_widen_state_emits,
)
from loom.target.contracts import (
    ContractEmit,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    Guard,
    SourceMemoryConstraint,
    SourceMemoryOperation,
    SourceNode,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor


def _fused_i4_unpack_load_rule(
    address_form: _MemoryAddressForm,
    *,
    source_op: Op,
    source_kind: str,
    source_lane_count: int,
    volatile: bool,
) -> DescriptorRule:
    result_lane_count = source_lane_count * 2
    source_type = Vector("i8", lanes=source_lane_count)
    result_type = Vector("i8", lanes=result_lane_count)
    signedness = "unsigned" if source_kind == "u" else "signed"
    memory_descriptor, source_memory = _indexed_memory(
        SourceMemoryOperation.LOAD,
        address_form,
        f"amd.xdna.aie2p.load.unpack.{source_kind}4x{result_lane_count}.to."
        f"{source_kind}8x{result_lane_count}.configured.indexed",
        element_byte_count=1,
        vector_lane_count=source_lane_count,
        volatile=volatile,
    )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=memory_descriptor,
        source_nodes=(
            SourceNode.adjacent_unique_user(
                "convert",
                source_op=source_op,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("source"),
                guards=(
                    Guard.value_type("source", source_type),
                    Guard.value_type("result", result_type),
                    Guard.attr_kind("width", "i64"),
                    Guard.i64_range("width", 4, 4),
                ),
            ),
        ),
        guards=access_guards(source_memory, source_type, volatile=volatile),
        emit=_memory_access_emits(
            address_form,
            memory_descriptor,
            source_memory,
            ValueRef.result("result", source_node="convert"),
            access_preamble=integer_unpack_state_emits(),
        ),
        priority=1,
        report_key=(
            f"native_memory_load_{signedness}_i4x{result_lane_count}_to_"
            f"i8x{result_lane_count}"
        ),
    )


def _fused_float_load_rule(
    address_form: _MemoryAddressForm,
    *,
    lane_count: int,
    result_in_accumulator: bool,
    volatile: bool,
) -> DescriptorRule:
    source_type = Vector("bf16", lanes=lane_count)
    result_type = Vector("f32", lanes=lane_count)
    source_shape = f"bf16x{lane_count}"
    result_shape = f"f32x{lane_count}"
    memory_descriptor, source_memory = _indexed_memory(
        SourceMemoryOperation.LOAD,
        address_form,
        f"amd.xdna.aie2p.load.convert.{source_shape}.to.{result_shape}.indexed",
        element_byte_count=2,
        vector_lane_count=lane_count,
        volatile=volatile,
    )
    converted_result = ValueRef.result("result", source_node="convert")
    native_result = converted_result
    native_result_type = None
    output_emits: tuple[ContractEmit, ...] = ()
    if lane_count == 16:
        native_result = ValueRef.temporary("converted_accumulator")
        native_result_type = DescriptorResultType()
        output_emits = (
            (
                EmitRegisterCopy(
                    source=native_result,
                    result=converted_result,
                )
            )
            if result_in_accumulator
            else (
                EmitDescriptorOp(
                    descriptor=_descriptor(
                        "amd.xdna.aie2p.move.accumulator512.to.vector512"
                    ),
                    operands={"src": native_result},
                    results={"dst": converted_result},
                    form=DescriptorEmitForm.OP,
                )
            ),
        )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=memory_descriptor,
        source_nodes=(
            SourceNode.adjacent_unique_user(
                "convert",
                source_op=vector.vector_extf,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("input"),
                guards=(
                    Guard.value_type("input", source_type),
                    Guard.value_type("result", result_type),
                    Guard.value_not_subnormal_or_instance_flags_has_all(
                        "input", "subnormal", "daz"
                    ),
                    *(
                        (
                            Guard.low_value_register_class(
                                "result",
                                (
                                    "aie2p.ebmll"
                                    if result_in_accumulator
                                    else "aie2p.vec256"
                                ),
                            ),
                        )
                        if lane_count == 16
                        else ()
                    ),
                ),
            ),
        ),
        guards=access_guards(source_memory, source_type, volatile=volatile),
        emit=(
            *_memory_access_emits(
                address_form,
                memory_descriptor,
                source_memory,
                native_result,
                result_type=native_result_type,
            ),
            *output_emits,
        ),
        priority=1,
        report_key=f"native_memory_load_{source_shape}_to_{result_shape}",
    )


def _fused_bfp_encode_load_rule(
    address_form: _MemoryAddressForm,
    *,
    volatile: bool,
) -> DescriptorRule:
    source_type = Vector("bf16", lanes=64)
    memory_descriptor, source_memory = _indexed_memory(
        SourceMemoryOperation.LOAD,
        address_form,
        "amd.xdna.aie2p.load.convert.bf16x32.to.f32x32.indexed",
        element_byte_count=2,
        vector_lane_count=64,
        part_count=2,
        volatile=volatile,
    )
    emits: list[ContractEmit] = []
    float_halves = (
        ValueRef.temporary("float_half_0"),
        ValueRef.temporary("float_half_1"),
    )
    half_bytes = transfer_bytes(memory_descriptor)
    for half_index, float_half in enumerate(float_halves):
        emits.extend(
            _memory_access_emits(
                address_form,
                memory_descriptor,
                source_memory,
                float_half,
                result_type=DescriptorResultType(),
                additional_static_byte_offset=half_index * half_bytes,
                temporary_suffix=f"_{half_index}",
            )
        )
    emits.extend(
        bfp_encode_emits(float_halves, ValueRef.result("result", source_node="encode"))
    )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=memory_descriptor,
        source_nodes=(
            SourceNode.adjacent_unique_user(
                "encode",
                source_op=vector.vector_encode,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("source"),
                guards=BFP_ENCODE_GUARDS,
            ),
        ),
        guards=access_guards(source_memory, source_type, volatile=volatile),
        emit=tuple(emits),
        priority=1,
        report_key="native_memory_load_bf16x64_to_bfp16ebs8",
    )


def _fused_bfp_payload_load_rule(
    address_form: _MemoryAddressForm,
    *,
    volatile: bool,
) -> DescriptorRule:
    """Loads an isolated interleaved record without reading beyond its 72 bytes."""

    # The two scalar words following the X have a smaller immediate field.
    # Materialize their offsets even when the X uses an immediate address.
    suffix = ".volatile" if volatile else ""
    head_key = "amd.xdna.aie2p.load.a.i8x64.indexed"
    immediate = _descriptor(f"{head_key}.immediate{suffix}")
    if address_form is _MemoryAddressForm.IMMEDIATE:
        head = immediate
        tail_address_form = _MemoryAddressForm.MATERIALIZED_STATIC
    else:
        head = _descriptor(f"{head_key}.register{suffix}")
        tail_address_form = address_form
    tail = _descriptor(f"amd.xdna.aie2p.load.scalar.i32.indexed.register{suffix}")
    tail_offset = transfer_bytes(head)
    last_byte_offset = tail_offset + transfer_bytes(tail)
    source_memory = _address_constraint(
        indexed_memory(
            SourceMemoryOperation.LOAD,
            immediate,
            element_byte_count=1,
            vector_lane_count=72,
            last_byte_offset=last_byte_offset,
        ),
        address_form,
        last_byte_offset,
    )
    emits: list[ContractEmit] = []
    low_bytes = ValueRef.temporary("packed_low")
    tail_words = (ValueRef.temporary("tail_low"), ValueRef.temporary("tail_high"))
    for component_address_form, memory_descriptor, result, byte_offset in (
        (address_form, head, low_bytes, 0),
        (tail_address_form, tail, tail_words[0], tail_offset),
        (tail_address_form, tail, tail_words[1], last_byte_offset),
    ):
        emits.extend(
            _memory_access_emits(
                component_address_form,
                memory_descriptor,
                source_memory,
                result,
                result_type=DescriptorResultType(),
                additional_static_byte_offset=byte_offset,
                temporary_suffix=f"_{byte_offset}",
            )
        )
    tail_splat = ValueRef.temporary("tail_splat")
    high_bytes = ValueRef.temporary("packed_high")
    emits.extend(
        (
            EmitDescriptorOp(
                descriptor=_descriptor("amd.xdna.aie2p.splat.i32x16"),
                operands={"src": tail_words[1]},
                results={"dst": tail_splat},
                result_types={"dst": DescriptorResultType()},
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                descriptor=_descriptor("amd.xdna.aie2p.insert.i32.zero"),
                operands={"s1": tail_splat, "src": tail_words[0]},
                results={"dst": high_bytes},
                result_types={"dst": DescriptorResultType()},
                form=DescriptorEmitForm.OP,
            ),
            *bfp_unpack_emits(
                low_bytes, high_bytes, ValueRef.result("result", source_node="fragment")
            ),
        )
    )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=head,
        source_nodes=(
            SourceNode.exclusive_user(
                "fragment",
                source_op=vector.vector_fragment,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("data"),
                guards=(
                    Guard.value_storage_operand_schema("result", BFP16EBS8_SCHEMA),
                ),
            ),
        ),
        guards=access_guards(source_memory, Vector("i8", lanes=72), volatile=volatile),
        emit=emits,
        priority=1,
        report_key="native_memory_load_packed_bfp16ebs8",
    )


def _fifo_memory(
    operation: SourceMemoryOperation,
    address_form: _MemoryAddressForm,
    alignment: int,
) -> SourceMemoryConstraint:
    """FIFO instructions use a base pointer with no indexed displacement."""
    return _address_constraint(
        SourceMemoryConstraint(
            operation=operation,
            memory_spaces=local_memory_spaces(operation),
            element_byte_count=1,
            vector_lane_count=None,
            vector_lane_byte_stride=1,
            static_byte_offset=0,
            minimum_alignment=alignment,
        ),
        address_form,
    )


def _bfp_group_load_rule(
    address_form: _MemoryAddressForm,
    *,
    static_modifier: Descriptor | None,
    volatile: bool,
    loop_carried: bool,
) -> DescriptorRule:
    """Consumes complete FIFO groups without resetting their stream state."""

    memory = _fifo_memory(SourceMemoryOperation.LOAD, address_form, 64)
    if static_modifier is not None:
        (immediate,) = static_modifier.immediates
        memory = replace(
            memory,
            static_byte_offset_minimum=immediate.signed_min,
            static_byte_offset_maximum=immediate.unsigned_max,
        )
    pointer = ValueRef.temporary("group_pointer")
    emits: list[ContractEmit] = [
        EmitDescriptorOp(
            descriptor=_descriptor("amd.xdna.aie2p.move.load-fifo.pointer"),
            operands={"src": ValueRef.source_memory_root()},
            results={"dst": pointer},
            result_types={"dst": DescriptorResultType()},
            source_memory=memory,
            form=(
                DescriptorEmitForm.POST_INCREMENT_ADDRESS
                if loop_carried and address_form is _MemoryAddressForm.IMMEDIATE
                else DescriptorEmitForm.OP
            ),
        )
    ]
    if address_form is not _MemoryAddressForm.IMMEDIATE:
        adjusted = ValueRef.temporary("group_base")
        emits.extend(
            _pointer_offset_emits(
                memory,
                static_modifier=static_modifier,
                root=pointer,
                result=adjusted,
            )
        )
        pointer = adjusted
    fifo = ValueRef.temporary("group_fifo")
    position = ValueRef.temporary("group_position")
    ordered_suffix = ".volatile" if volatile else ""
    port = "b" if loop_carried else "a"
    fill_key = f"amd.xdna.aie2p.load.{port}.fifo.fill.512"
    load = _descriptor(
        (
            fill_key + ".empty"
            if loop_carried
            else "amd.xdna.aie2p.load.load-fifo.low512"
        )
        + ordered_suffix
    )
    if not loop_carried:
        emits.append(
            EmitDescriptorOp(
                descriptor=load,
                operands={"ptr": pointer},
                immediates={"imm": 0},
                results={"dst": fifo},
                result_types={"dst": DescriptorResultType()},
                source_memory=memory,
                form=DescriptorEmitForm.OP,
            )
        )
    emits.append(
        EmitDescriptorOp(
            descriptor=_descriptor("amd.xdna.aie2p.constant.i32.fifo-position"),
            immediates={"i": 0 if loop_carried else 64},
            results={"dst": position},
            result_types={"dst": DescriptorResultType()},
            form=(
                DescriptorEmitForm.RESTORED_CONST
                if loop_carried
                else DescriptorEmitForm.CONST
            ),
        )
    )
    fill = EmitDescriptorOp(
        descriptor=_descriptor(
            fill_key + (".empty" if loop_carried else "") + ordered_suffix
        ),
        operands={
            "ptr": pointer,
            **({} if loop_carried else {"fifo_reg": fifo}),
            "pos": position,
        },
        results={"ptr_out": pointer, "fifo_reg_out": fifo, "pos_out": position},
        result_types={
            "ptr_out": DescriptorResultType(),
            "fifo_reg_out": DescriptorResultType(),
            "pos_out": DescriptorResultType(),
        },
        source_memory=memory,
        form=DescriptorEmitForm.PER_LANE_SEQUENCE,
        skip_last_lane=not loop_carried,
    )
    if loop_carried:
        emits.append(fill)
    values = []
    for index in range(8):
        value = ValueRef.temporary(f"group_value_{index}")
        next_fifo = ValueRef.temporary(f"group_fifo_{index}") if loop_carried else fifo
        suffix = ".buffered64" if index == 0 else ""
        emits.append(
            EmitDescriptorOp(
                descriptor=_descriptor(
                    f"amd.xdna.aie2p.load.{port}.bfp16ebs8.fifo.pop"
                    + suffix
                    + ordered_suffix
                ),
                operands={"ptr": pointer, "fifo_reg": fifo, "pos": position},
                results={
                    "dst": value,
                    "ptr_out": pointer,
                    "fifo_reg_out": next_fifo,
                    "pos_out": position,
                },
                result_types={
                    "dst": DescriptorResultType(),
                    "ptr_out": DescriptorResultType(),
                    "fifo_reg_out": DescriptorResultType(),
                    "pos_out": DescriptorResultType(),
                },
                source_memory=memory,
                form=DescriptorEmitForm.PER_LANE_SEQUENCE,
            )
        )
        values.append(value)
        fifo = next_fifo
    if not loop_carried:
        emits.append(fill)
    emits.append(
        EmitRegisterConcat(
            sources=values,
            result=ValueRef.result("result", source_node="fragment"),
            unit_count=8,
            form=DescriptorEmitForm.PER_LANE_SEQUENCE,
        )
    )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=load,
        source_nodes=(
            SourceNode.exclusive_user(
                "fragment",
                source_op=vector.vector_fragment,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("data"),
                guards=(
                    Guard.value_storage_operand_schema("result", BFP16EBS8_SCHEMA),
                ),
            ),
        ),
        guards=(
            *((Guard.value_loop_carried("view"),) if loop_carried else ()),
            *access_guards(
                memory,
                Vector("i8", minimum_lanes=576, maximum_lanes=72 * 65535),
                volatile=volatile,
            ),
            Guard.value_static_dim0_multiple("result", 576),
        ),
        emit=emits,
        sequence_carried=(
            (pointer.field, position.field)
            if loop_carried
            else (pointer.field, fifo.field, position.field)
        ),
        priority=2 if loop_carried else 1,
        target_query=not loop_carried,
        report_key=(
            "native_memory_load_bfp16ebs8_carried_group"
            if loop_carried
            else "native_memory_load_bfp16ebs8_group"
        ),
    )


def _bfp_store_rule(
    address_form: _MemoryAddressForm,
    *,
    static_modifier: Descriptor | None,
    volatile: bool,
) -> DescriptorRule:
    """Serializes native records through the FIFO with exact logical extents."""

    memory = _fifo_memory(SourceMemoryOperation.STORE, address_form, 8)
    if static_modifier is not None:
        (immediate,) = static_modifier.immediates
        memory = replace(
            memory,
            static_byte_offset_minimum=immediate.signed_min,
            static_byte_offset_maximum=immediate.unsigned_max,
        )
    base = ValueRef.source_memory_root()
    emits: list[ContractEmit] = []
    if address_form is not _MemoryAddressForm.IMMEDIATE:
        base = ValueRef.temporary("store_base")
        emits.extend(
            _pointer_address_emits(
                memory,
                static_modifier=static_modifier,
                result=base,
                pointer_type=ValueRef.operand("view"),
            )
        )
    pointer = ValueRef.temporary("store_pointer")
    emits.append(
        EmitDescriptorOp(
            descriptor=_descriptor("amd.xdna.aie2p.move.store-fifo.pointer"),
            operands={"src": base},
            results={"dst": pointer},
            result_types={"dst": DescriptorResultType()},
            source_memory=memory,
            form=DescriptorEmitForm.OP,
        )
    )
    position = ValueRef.temporary("store_position")
    fifo = ValueRef.temporary("store_fifo")
    emits.append(
        EmitDescriptorOp(
            descriptor=_descriptor("amd.xdna.aie2p.constant.i32.store-fifo-position"),
            immediates={"i": 0},
            results={"dst": position},
            result_types={"dst": DescriptorResultType()},
            form=DescriptorEmitForm.CONST,
        )
    )
    suffix = ".volatile" if volatile else ""
    push = _descriptor("amd.xdna.aie2p.store.bfp16ebs8.fifo.push.empty" + suffix)
    for descriptor, operands in (
        (push, {"src": ValueRef.operand("value")}),
        (
            _descriptor("amd.xdna.aie2p.store.fifo.flush.512" + suffix),
            {"fifo_reg": fifo},
        ),
    ):
        emits.append(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands={**operands, "ptr": pointer, "avail": position},
                results={
                    "fifo_reg_out": fifo
                    if descriptor is push
                    else ValueRef.temporary("empty_fifo"),
                    "ptr_out": pointer,
                    "avail_out": position,
                },
                result_types={
                    "fifo_reg_out": DescriptorResultType(),
                    "ptr_out": DescriptorResultType(),
                    "avail_out": DescriptorResultType(),
                },
                source_memory=memory,
                form=DescriptorEmitForm.PER_LANE_SEQUENCE,
            )
        )
    return DescriptorRule(
        source_op=vector.vector_store,
        descriptor=push,
        guards=(
            *access_guards(
                memory,
                Vector("i8", minimum_lanes=72, maximum_lanes=72 * 65535),
                volatile=volatile,
            ),
            Guard.value_static_dim0_multiple("value", 72),
            Guard.value_storage_operand_schema("value", BFP16EBS8_SCHEMA),
        ),
        emit=emits,
        sequence_carried=(pointer.field, position.field),
        priority=1,
        report_key="native_memory_store_bfp16ebs8",
    )


def _fused_integer_widen_load_rule(
    address_form: _MemoryAddressForm,
    *,
    source_op: Op,
    signedness: str,
    instruction: IntegerWidenInstruction,
    volatile: bool,
) -> DescriptorRule:
    source_type = Vector(instruction.input_element, lanes=instruction.native_lane_count)
    result_type = Vector(
        instruction.result_element, lanes=instruction.native_lane_count
    )
    memory_descriptor, source_memory = _indexed_memory(
        SourceMemoryOperation.LOAD,
        address_form,
        f"amd.xdna.aie2p.load.widen.{instruction.physical_shape}."
        f"{signedness}.configured.indexed",
        element_byte_count=int(instruction.input_element[1:]) // 8,
        vector_lane_count=instruction.native_lane_count,
        volatile=volatile,
    )
    shift, state_emits = integer_widen_state_emits(instruction.ups_mode)
    converted_result = ValueRef.result("result", source_node="convert")
    native_result, output_emits = integer_widen_result_emits(
        instruction,
        converted_result,
    )
    return DescriptorRule(
        source_op=vector.vector_load,
        descriptor=memory_descriptor,
        source_nodes=(
            SourceNode.adjacent_unique_user(
                "convert",
                source_op=source_op,
                parent_result=ValueRef.result("result"),
                node_operand=ValueRef.operand("input"),
                guards=(
                    Guard.value_type("input", source_type),
                    Guard.value_type("result", result_type),
                ),
            ),
        ),
        guards=access_guards(source_memory, source_type, volatile=volatile),
        emit=(
            *_memory_access_emits(
                address_form,
                memory_descriptor,
                source_memory,
                native_result,
                access_preamble=state_emits,
                shift=shift,
                result_type=None
                if instruction.direct_accumulator_result
                else DescriptorResultType(),
            ),
            *output_emits,
        ),
        priority=1,
        report_key=(
            f"native_memory_load_{signedness}_{instruction.input_element}x"
            f"{instruction.native_lane_count}_to_{instruction.result_element}x"
            f"{instruction.native_lane_count}"
        ),
    )


def _fused_float_store_rule(
    address_form: _MemoryAddressForm,
    *,
    lane_count: int,
    input_in_accumulator: bool,
    volatile: bool,
) -> DescriptorRule:
    source_type = Vector("f32", lanes=lane_count)
    result_type = Vector("bf16", lanes=lane_count)
    source_shape = f"f32x{lane_count}"
    result_shape = f"bf16x{lane_count}"
    memory_descriptor, source_memory = _indexed_memory(
        SourceMemoryOperation.STORE,
        address_form,
        f"amd.xdna.aie2p.store.convert.{source_shape}.to.{result_shape}.indexed",
        element_byte_count=2,
        vector_lane_count=lane_count,
        volatile=volatile,
    )
    native_source = ValueRef.operand("input", source_node="convert")
    access_preamble: list[ContractEmit] = []
    if lane_count == 16 and not input_in_accumulator:
        accumulator_source = ValueRef.temporary("converted_accumulator")
        access_preamble.append(
            EmitDescriptorOp(
                descriptor=_descriptor(
                    "amd.xdna.aie2p.move.vector512.to.accumulator512"
                ),
                operands={"src": native_source},
                results={"dst": accumulator_source},
                result_types={"dst": DescriptorResultType()},
                form=DescriptorEmitForm.OP,
            )
        )
        native_source = accumulator_source
    access_preamble.append(
        EmitDescriptorOp(
            descriptor=_descriptor("amd.xdna.aie2p.state.rounding.immediate"),
            immediates={"i": BF16_CONVERSION_ROUNDING},
            form=DescriptorEmitForm.OP,
        )
    )
    return DescriptorRule(
        source_op=vector.vector_store,
        descriptor=memory_descriptor,
        source_nodes=(
            SourceNode.adjacent_definition(
                "convert",
                source_op=vector.vector_fptrunc,
                parent_operand=ValueRef.operand("value"),
                node_result=ValueRef.result("result"),
                guards=(
                    Guard.value_type("input", source_type),
                    Guard.value_type("result", result_type),
                    Guard.value_not_subnormal_or_instance_flags_has_all(
                        "input", "subnormal", "daz"
                    ),
                    *(
                        (
                            Guard.low_value_register_class(
                                "input",
                                (
                                    "aie2p.ebmll"
                                    if input_in_accumulator
                                    else "aie2p.vec256"
                                ),
                            ),
                        )
                        if lane_count == 16
                        else ()
                    ),
                ),
            ),
        ),
        guards=access_guards(source_memory, result_type, volatile=volatile),
        emit=_memory_access_emits(
            address_form,
            memory_descriptor,
            source_memory,
            native_source,
            access_preamble=tuple(access_preamble),
            copy_operands=("src",) if input_in_accumulator else (),
        ),
        priority=1,
        report_key=f"native_memory_store_{source_shape}_to_{result_shape}",
    )


def _fused_integer_pack_store_rule(
    address_form: _MemoryAddressForm,
    *,
    pack_instruction: IntegerPackInstruction,
    volatile: bool,
) -> DescriptorRule:
    source_type = Vector(
        pack_instruction.input_element,
        lanes=pack_instruction.native_lane_count,
    )
    result_type = Vector(
        pack_instruction.result_element,
        lanes=pack_instruction.result_lanes,
    )
    memory_descriptor, source_memory = _indexed_memory(
        SourceMemoryOperation.STORE,
        address_form,
        f"amd.xdna.aie2p.store.pack.{pack_instruction.physical_width}.trunc."
        "configured.indexed",
        element_byte_count=int(pack_instruction.result_element[1:]) // 8,
        vector_lane_count=pack_instruction.result_lanes,
        volatile=volatile,
    )
    return DescriptorRule(
        source_op=vector.vector_store,
        descriptor=memory_descriptor,
        source_nodes=(
            SourceNode.adjacent_definition(
                "convert",
                source_op=pack_instruction.source_op,
                parent_operand=ValueRef.operand("value"),
                node_result=ValueRef.result("result"),
                guards=(
                    Guard.value_type(pack_instruction.source_field, source_type),
                    Guard.value_type("result", result_type),
                    *(
                        (
                            Guard.attr_kind("width", "i64"),
                            Guard.i64_range(
                                "width",
                                pack_instruction.bit_width,
                                pack_instruction.bit_width,
                            ),
                        )
                        if pack_instruction.bit_width is not None
                        else ()
                    ),
                ),
            ),
        ),
        guards=access_guards(source_memory, result_type, volatile=volatile),
        emit=_memory_access_emits(
            address_form,
            memory_descriptor,
            source_memory,
            ValueRef.operand(pack_instruction.source_field, source_node="convert"),
            access_preamble=integer_pack_state_emits(pack_instruction.pack_size),
        ),
        priority=1,
        report_key=f"native_memory_store_{pack_instruction.report_key}",
    )


def _fused_memory_rules(*, volatile: bool) -> tuple[DescriptorRule, ...]:
    return (
        *(
            _fused_bfp_payload_load_rule(
                address_form,
                volatile=volatile,
            )
            for address_form in _MemoryAddressForm
        ),
        *(
            _fused_i4_unpack_load_rule(
                address_form,
                source_op=source_op,
                source_kind=source_kind,
                source_lane_count=source_lane_count,
                volatile=volatile,
            )
            for source_op, source_kind in (
                (vector.vector_bitunpacku, "u"),
                (vector.vector_bitunpacks, "s"),
            )
            for source_lane_count in I4_UNPACK_SOURCE_LANE_COUNTS
            for address_form in _MemoryAddressForm
        ),
        *(
            _fused_float_load_rule(
                address_form,
                lane_count=lane_count,
                result_in_accumulator=result_in_accumulator,
                volatile=volatile,
            )
            for lane_count in FLOAT_PACKET_LANE_COUNTS
            for result_in_accumulator in (
                (False, True) if lane_count == 16 else (False,)
            )
            for address_form in _MemoryAddressForm
        ),
        *(
            _fused_bfp_encode_load_rule(
                address_form,
                volatile=volatile,
            )
            for address_form in _MemoryAddressForm
        ),
        *(
            _fused_integer_widen_load_rule(
                address_form,
                source_op=source_op,
                signedness=signedness,
                instruction=instruction,
                volatile=volatile,
            )
            for source_op, signedness in (
                (vector.vector_extui, "unsigned"),
                (vector.vector_extsi, "signed"),
            )
            for instruction in INTEGER_WIDEN_INSTRUCTIONS
            for address_form in _MemoryAddressForm
        ),
        *(
            _fused_float_store_rule(
                address_form,
                lane_count=lane_count,
                input_in_accumulator=input_in_accumulator,
                volatile=volatile,
            )
            for lane_count in FLOAT_PACKET_LANE_COUNTS
            for input_in_accumulator in (
                (False, True) if lane_count == 16 else (False,)
            )
            for address_form in _MemoryAddressForm
        ),
        *(
            _fused_integer_pack_store_rule(
                address_form,
                pack_instruction=pack_instruction,
                volatile=volatile,
            )
            for pack_instruction in INTEGER_PACK_INSTRUCTIONS
            for address_form in _MemoryAddressForm
        ),
    )


AIE2P_INDEXED_PACKET_MEMORY_RULES: tuple[DescriptorRule, ...] = (
    *_fused_memory_rules(volatile=True),
    *_fused_memory_rules(volatile=False),
)


AIE2P_BFP_GROUP_MEMORY_RULES: tuple[DescriptorRule, ...] = tuple(
    _bfp_group_load_rule(
        address_form,
        static_modifier=static_modifier,
        volatile=volatile,
        loop_carried=loop_carried,
    )
    for volatile in (True, False)
    for loop_carried in (True, False)
    for address_form, static_modifier in (
        (_MemoryAddressForm.IMMEDIATE, None),
        *(
            (
                _MemoryAddressForm.MATERIALIZED_STATIC,
                _descriptor(f"amd.xdna.aie2p.constant.modifier.{form}"),
            )
            for form in ("mova", "movxm")
        ),
        (_MemoryAddressForm.DYNAMIC_FULL_STATIC, None),
    )
)

AIE2P_PACKET_MEMORY_RULES = (
    *AIE2P_BFP_GROUP_MEMORY_RULES,
    *(
        _bfp_store_rule(
            address_form,
            static_modifier=static_modifier,
            volatile=volatile,
        )
        for volatile in (True, False)
        for address_form, static_modifier in (
            (_MemoryAddressForm.IMMEDIATE, None),
            *(
                (
                    _MemoryAddressForm.MATERIALIZED_STATIC,
                    _descriptor(f"amd.xdna.aie2p.constant.modifier.{form}"),
                )
                for form in ("mova", "movxm")
            ),
            (_MemoryAddressForm.DYNAMIC_FULL_STATIC, None),
        )
    ),
    *AIE2P_INDEXED_PACKET_MEMORY_RULES,
)
