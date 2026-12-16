# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


# ruff: noqa: F403, F405

"""RDNA 3, RDNA 3.5, and RDNA 4 hardware BVH ray-tracing descriptors."""

from __future__ import annotations

from dataclasses import replace

from loom.target.arch.amdgpu.encoding import (
    AMDGPU_ENCODING_FORMAT_MIMG,
    AMDGPU_ENCODING_FORMAT_MIMG_NSA1,
    AMDGPU_ENCODING_FORMAT_VIMAGE,
)

from .common import *


def _encoded_operand(operand: Operand, field_name: str) -> Operand:
    return replace(operand, encoding_field_id=amdgpu_encoding_field_id(field_name))


def _bvh_read_effect(counter_id: int) -> Effect:
    return Effect(
        EffectKind.READ,
        memory_space=MemorySpace.GLOBAL,
        flags=(EffectFlag.DEPENDENCY,),
        counter_id=counter_id,
    )


def _gfx11_bvh_intersect_contiguous_descriptor(
    *,
    is_64bit: bool,
) -> Descriptor:
    """RDNA 3 / 3.5 ENC_MIMG contiguous-VADDR image_bvh[64]_intersect_ray."""
    suffix = "64" if is_64bit else ""
    vaddr_units = 12 if is_64bit else 11
    opcode = 26 if is_64bit else 25
    key = f"amdgpu.image_bvh{suffix}_intersect_ray"
    mnemonic = f"image_bvh{suffix}_intersect_ray"
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=f"bvh.intersect.ray{suffix}",
        operands=(
            _encoded_operand(_vgpr_result("dst", units=4), "VDATA"),
            _encoded_operand(_vgpr_operand("vaddr", units=vaddr_units), "VADDR"),
            _encoded_operand(_sgpr_resource("resource", units=4), "SRSRC"),
        ),
        encoding_field_values=(
            EncodingFieldValue(amdgpu_encoding_field_id("NSA"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("DIM"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("UNORM"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("DMASK"), 0xF),
            EncodingFieldValue(amdgpu_encoding_field_id("SLC"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("DLC"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("GLC"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("R128"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("A16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("D16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("TFE"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("LWE"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("SSAMP"), 0),
        ),
        asm_forms=_asm(
            mnemonic=mnemonic,
            results=("dst",),
            operands=("vaddr", "resource"),
            native_assembly_values=(
                _native_result("dst"),
                _native_operand("vaddr"),
                _native_operand("resource"),
            ),
        ),
        effects=(_bvh_read_effect(_COUNTER_VMEM_LOAD),),
        schedule_class=_SCHEDULE_BVH_INTERSECT,
        encoding_format_id=AMDGPU_ENCODING_FORMAT_MIMG,
        encoding_id=opcode,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _gfx11_bvh_intersect_nsa_descriptor(
    *,
    is_64bit: bool,
) -> Descriptor:
    """RDNA 3 / 3.5 MIMG_NSA1 5-operand image_bvh[64]_intersect_ray."""
    suffix = "64" if is_64bit else ""
    node_units = 2 if is_64bit else 1
    opcode = 26 if is_64bit else 25
    key = f"amdgpu.image_bvh{suffix}_intersect_ray.nsa"
    mnemonic = f"image_bvh{suffix}_intersect_ray_nsa"
    native_mnemonic = f"image_bvh{suffix}_intersect_ray"
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=f"bvh.intersect.ray{suffix}.nsa",
        operands=(
            _encoded_operand(_vgpr_result("dst", units=4), "VDATA"),
            _encoded_operand(_vgpr_operand("node_ptr", units=node_units), "VADDR"),
            _encoded_operand(_vgpr_operand("ray_extent", units=1), "VADDRA"),
            _encoded_operand(_vgpr_operand("origin", units=3), "VADDRB"),
            _encoded_operand(_vgpr_operand("dir", units=3), "VADDRC"),
            _encoded_operand(_vgpr_operand("inv_dir", units=3), "VADDRD"),
            _encoded_operand(_sgpr_resource("resource", units=4), "SRSRC"),
        ),
        encoding_field_values=(
            EncodingFieldValue(amdgpu_encoding_field_id("NSA"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("DIM"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("UNORM"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("DMASK"), 0xF),
            EncodingFieldValue(amdgpu_encoding_field_id("SLC"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("DLC"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("GLC"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("R128"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("A16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("D16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("TFE"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("LWE"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("SSAMP"), 0),
        ),
        asm_forms=_asm(
            mnemonic=mnemonic,
            native_assembly_mnemonic=native_mnemonic,
            results=("dst",),
            operands=("node_ptr", "ray_extent", "origin", "dir", "inv_dir", "resource"),
            native_assembly_values=(
                _native_result("dst"),
                _native_literal("["),
                _native_operand("node_ptr"),
                _native_operand("ray_extent"),
                _native_operand("origin"),
                _native_operand("dir"),
                _native_operand("inv_dir"),
                _native_literal("]"),
                _native_operand("resource"),
            ),
        ),
        effects=(_bvh_read_effect(_COUNTER_VMEM_LOAD),),
        schedule_class=_SCHEDULE_BVH_INTERSECT,
        encoding_format_id=AMDGPU_ENCODING_FORMAT_MIMG_NSA1,
        encoding_id=opcode,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _gfx12_bvh4_intersect_descriptor(
    *,
    is_64bit: bool,
) -> Descriptor:
    """RDNA 4 ENC_VIMAGE image_bvh[64]_intersect_ray."""
    suffix = "64" if is_64bit else ""
    node_units = 2 if is_64bit else 1
    opcode = 26 if is_64bit else 25
    key = f"amdgpu.image_bvh{suffix}_intersect_ray.nsa"
    mnemonic = f"image_bvh{suffix}_intersect_ray_nsa"
    native_mnemonic = f"image_bvh{suffix}_intersect_ray"
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=f"bvh.intersect.ray{suffix}.nsa",
        operands=(
            _encoded_operand(_vgpr_result("dst", units=4), "VDATA"),
            _encoded_operand(_vgpr_operand("node_ptr", units=node_units), "VADDR0"),
            _encoded_operand(_vgpr_operand("ray_extent", units=1), "VADDR1"),
            _encoded_operand(_vgpr_operand("origin", units=3), "VADDR2"),
            _encoded_operand(_vgpr_operand("dir", units=3), "VADDR3"),
            _encoded_operand(_vgpr_operand("inv_dir", units=3), "VADDR4"),
            _encoded_operand(_sgpr_resource("resource", units=4), "RSRC"),
        ),
        encoding_field_values=(
            EncodingFieldValue(amdgpu_encoding_field_id("DIM"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("R128"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("D16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("A16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("NV"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("DMASK"), 0xF),
            EncodingFieldValue(amdgpu_encoding_field_id("SCOPE"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("TH"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("TFE"), 0),
        ),
        asm_forms=_asm(
            mnemonic=mnemonic,
            native_assembly_mnemonic=native_mnemonic,
            results=("dst",),
            operands=("node_ptr", "ray_extent", "origin", "dir", "inv_dir", "resource"),
            native_assembly_values=(
                _native_result("dst"),
                _native_literal("["),
                _native_operand("node_ptr"),
                _native_operand("ray_extent"),
                _native_operand("origin"),
                _native_operand("dir"),
                _native_operand("inv_dir"),
                _native_literal("]"),
                _native_operand("resource"),
            ),
        ),
        effects=(_bvh_read_effect(_COUNTER_BVH),),
        schedule_class=_SCHEDULE_BVH_INTERSECT,
        encoding_format_id=AMDGPU_ENCODING_FORMAT_VIMAGE,
        encoding_id=opcode,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _gfx12_bvh8_or_dual_intersect_descriptor(
    *,
    is_dual: bool,
) -> Descriptor:
    """RDNA 4 ENC_VIMAGE image_bvh8_intersect_ray / image_bvh_dual_intersect_ray.

    Both instructions return 10 VGPRs in VDATA. VADDR2 (origin) and VADDR3
    (dir) are read-only inputs when T#.instance_en is disabled (box/triangle
    node intersection).
    """
    node_units = 2 if is_dual else 1
    opcode = 128 if is_dual else 129
    key = (
        "amdgpu.image_bvh_dual_intersect_ray"
        if is_dual
        else "amdgpu.image_bvh8_intersect_ray"
    )
    mnemonic = (
        "image_bvh_dual_intersect_ray" if is_dual else "image_bvh8_intersect_ray"
    )
    semantic_tag = "bvh.dual.intersect.ray" if is_dual else "bvh.bvh8.intersect.ray"
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _encoded_operand(_vgpr_result("dst", units=10), "VDATA"),
            _encoded_operand(_vgpr_operand("bvh_base", units=2), "VADDR0"),
            _encoded_operand(_vgpr_operand("extent_mask", units=2), "VADDR1"),
            _encoded_operand(_vgpr_operand("origin", units=3), "VADDR2"),
            _encoded_operand(_vgpr_operand("dir", units=3), "VADDR3"),
            _encoded_operand(_vgpr_operand("node_ptr", units=node_units), "VADDR4"),
            _encoded_operand(_sgpr_resource("resource", units=4), "RSRC"),
        ),
        encoding_field_values=(
            EncodingFieldValue(amdgpu_encoding_field_id("DIM"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("R128"), 1),
            EncodingFieldValue(amdgpu_encoding_field_id("D16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("A16"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("NV"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("DMASK"), 0xF),
            EncodingFieldValue(amdgpu_encoding_field_id("SCOPE"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("TH"), 0),
            EncodingFieldValue(amdgpu_encoding_field_id("TFE"), 0),
        ),
        asm_forms=_asm(
            mnemonic=mnemonic,
            results=("dst",),
            operands=("bvh_base", "extent_mask", "origin", "dir", "node_ptr", "resource"),
            native_assembly_values=(
                _native_result("dst"),
                _native_literal("["),
                _native_operand("bvh_base"),
                _native_operand("extent_mask"),
                _native_operand("origin"),
                _native_operand("dir"),
                _native_operand("node_ptr"),
                _native_literal("]"),
                _native_operand("resource"),
            ),
        ),
        effects=(_bvh_read_effect(_COUNTER_BVH),),
        schedule_class=_SCHEDULE_BVH_INTERSECT,
        encoding_format_id=AMDGPU_ENCODING_FORMAT_VIMAGE,
        encoding_id=opcode,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _s_wait_bvhcnt_overlay() -> AmdgpuDescriptorOverlay:
    return AmdgpuDescriptorOverlay(
        descriptor_key="amdgpu.s_wait_bvhcnt",
        instruction_name="S_WAIT_BVHCNT",
        mnemonic="s_wait_bvhcnt",
        encoding_name="ENC_SOPP",
        semantic_tag="control.waitcnt.bvh",
        schedule_class=_SCHEDULE_WAIT_BVH,
        operands=(),
        immediate_fields=("SIMM16",),
        immediates=(_BVHCNT_IMMEDIATE,),
        asm_forms=_asm(
            immediates=("bvhcnt",),
            named_immediates=True,
            native_assembly_values=(_native_i64_immediate("bvhcnt"),),
        ),
        effects=(_BVH_WAIT_EFFECT,),
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _ds_bvh_stack_overlay(
    *,
    descriptor_key: str,
    instruction_name: str,
    mnemonic: str,
    encoding_name: str,
    vdst_units: int,
    data1_units: int,
    semantic_tag: str,
    fixed_encoding_fields: tuple[tuple[str, AmdgpuFixedEncodingValue], ...],
    implicit_operands: tuple[AmdgpuImplicitOperandOverlay, ...] = (),
) -> AmdgpuDescriptorOverlay:
    # Operands layout:
    # 0: dst (VDST, 1 or 2 VGPRs, RESULT)
    # 1: addr_out (ADDR, 1 VGPR, RESULT, tied to operand 2)
    # 2: addr (ADDR, 1 VGPR, OPERAND)
    # 3: data0 (DATA0, 1 VGPR, OPERAND)
    # 4: data1 (DATA1, 4 or 8 VGPRs, OPERAND)
    return AmdgpuDescriptorOverlay(
        descriptor_key=descriptor_key,
        instruction_name=instruction_name,
        mnemonic=mnemonic,
        encoding_name=encoding_name,
        semantic_tag=semantic_tag,
        schedule_class=_SCHEDULE_LDS_ATOMIC,
        operands=(
            AmdgpuOperandOverlay("VDST", _vgpr_result("dst", units=vdst_units)),
            AmdgpuOperandOverlay("ADDR", _vgpr_result("addr_out", units=1)),
            AmdgpuOperandOverlay(
                "ADDR",
                _vgpr_operand("addr", units=1),
                role_exception_reason=(
                    "DS BVH stack instructions read and update ADDR in place"
                ),
            ),
            AmdgpuOperandOverlay("DATA0", _vgpr_operand("data0", units=1)),
            AmdgpuOperandOverlay("DATA1", _vgpr_operand("data1", units=data1_units)),
        ),
        implicit_operands=implicit_operands,
        immediates=(_ds_offset_immediate(),),
        fixed_encoding_fields=_ds_fixed_fields_without_offset1(fixed_encoding_fields),
        constraints=(
            Constraint(ConstraintKind.TIED, 1, 2),
            Constraint(ConstraintKind.DESTRUCTIVE, 1, 2),
        ),
        asm_forms=_asm(
            mnemonic=mnemonic,
            results=("dst", "addr_out"),
            operands=("addr", "data0", "data1"),
            immediates=("offset",),
            named_immediates=True,
            native_assembly_values=(
                _native_result("dst"),
                _native_operand("addr"),
                _native_operand("data0"),
                _native_operand("data1"),
                _native_amdgpu_named_i64_immediate("offset", name="offset"),
            ),
        ),
        effects=(
            _workgroup_memory_effect(EffectKind.READ, 32 * vdst_units),
            _workgroup_memory_effect(EffectKind.WRITE, 32 * data1_units),
        ),
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )


def _ds_bvh_stack_rtn_b32_overlay() -> AmdgpuDescriptorOverlay:
    return _ds_bvh_stack_overlay(
        descriptor_key="amdgpu.ds_bvh_stack_rtn_b32",
        instruction_name="DS_BVH_STACK_RTN_B32",
        mnemonic="ds_bvh_stack_rtn_b32",
        encoding_name="ENC_DS",
        vdst_units=1,
        data1_units=4,
        semantic_tag="bvh.stack.push4.pop1",
        fixed_encoding_fields=(("OFFSET1", 0), ("GDS", 0)),
        implicit_operands=(
            _ignore_workgroup_memory(width_bits=32, is_input=True),
            _ignore_workgroup_memory(width_bits=32, is_input=False),
        ),
    )


def _ds_bvh_stack_push4_pop1_rtn_b32_overlay() -> AmdgpuDescriptorOverlay:
    return _ds_bvh_stack_overlay(
        descriptor_key="amdgpu.ds_bvh_stack_push4_pop1_rtn_b32",
        instruction_name="DS_BVH_STACK_PUSH4_POP1_RTN_B32",
        mnemonic="ds_bvh_stack_push4_pop1_rtn_b32",
        encoding_name="ENC_VDS",
        vdst_units=1,
        data1_units=4,
        semantic_tag="bvh.stack.push4.pop1",
        fixed_encoding_fields=(("OFFSET1", 0),),
    )


def _ds_bvh_stack_push8_pop1_rtn_b32_overlay() -> AmdgpuDescriptorOverlay:
    return _ds_bvh_stack_overlay(
        descriptor_key="amdgpu.ds_bvh_stack_push8_pop1_rtn_b32",
        instruction_name="DS_BVH_STACK_PUSH8_POP1_RTN_B32",
        mnemonic="ds_bvh_stack_push8_pop1_rtn_b32",
        encoding_name="ENC_VDS",
        vdst_units=1,
        data1_units=8,
        semantic_tag="bvh.stack.push8.pop1",
        fixed_encoding_fields=(("OFFSET1", 0),),
    )


def _ds_bvh_stack_push8_pop2_rtn_b64_overlay() -> AmdgpuDescriptorOverlay:
    return _ds_bvh_stack_overlay(
        descriptor_key="amdgpu.ds_bvh_stack_push8_pop2_rtn_b64",
        instruction_name="DS_BVH_STACK_PUSH8_POP2_RTN_B64",
        mnemonic="ds_bvh_stack_push8_pop2_rtn_b64",
        encoding_name="ENC_VDS",
        vdst_units=2,
        data1_units=8,
        semantic_tag="bvh.stack.push8.pop2",
        fixed_encoding_fields=(("OFFSET1", 0),),
    )


def _gfx11_bvh_descriptors() -> tuple[Descriptor, ...]:
    return (
        _gfx11_bvh_intersect_contiguous_descriptor(is_64bit=False),
        _gfx11_bvh_intersect_contiguous_descriptor(is_64bit=True),
        _gfx11_bvh_intersect_nsa_descriptor(is_64bit=False),
        _gfx11_bvh_intersect_nsa_descriptor(is_64bit=True),
    )


def _gfx12_bvh_descriptors() -> tuple[Descriptor, ...]:
    return (
        _gfx12_bvh4_intersect_descriptor(is_64bit=False),
        _gfx12_bvh4_intersect_descriptor(is_64bit=True),
        _gfx12_bvh8_or_dual_intersect_descriptor(is_dual=False),
        _gfx12_bvh8_or_dual_intersect_descriptor(is_dual=True),
    )


def _gfx11_bvh_overlays() -> tuple[AmdgpuDescriptorOverlay, ...]:
    return (_ds_bvh_stack_rtn_b32_overlay(),)


def _gfx12_bvh_overlays() -> tuple[AmdgpuDescriptorOverlay, ...]:
    return (
        _s_wait_bvhcnt_overlay(),
        _ds_bvh_stack_push4_pop1_rtn_b32_overlay(),
        _ds_bvh_stack_push8_pop1_rtn_b32_overlay(),
        _ds_bvh_stack_push8_pop2_rtn_b64_overlay(),
    )


__all__ = (
    "_ds_bvh_stack_push4_pop1_rtn_b32_overlay",
    "_ds_bvh_stack_push8_pop1_rtn_b32_overlay",
    "_ds_bvh_stack_push8_pop2_rtn_b64_overlay",
    "_ds_bvh_stack_rtn_b32_overlay",
    "_gfx11_bvh_descriptors",
    "_gfx11_bvh_overlays",
    "_gfx12_bvh_descriptors",
    "_gfx12_bvh_overlays",
    "_s_wait_bvhcnt_overlay",
)
