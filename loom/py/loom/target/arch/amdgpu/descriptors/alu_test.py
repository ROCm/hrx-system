# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Arithmetic descriptor coverage across native AMDGPU families."""

import pytest

from loom.target.arch.amdgpu.descriptors import _REG_SGPR, _REG_VGPR
from loom.target.arch.amdgpu.descriptors.api import (
    _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS,
)
from loom.target.low_descriptors import (
    ConstraintKind,
    DescriptorOpKind,
    EffectKind,
    OperandAddressMapKind,
    OperandFormImmediateAction,
    OperandFormMatchKind,
    OperandRole,
    RegClassAlt,
)


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
def test_word_copy_selects_constant_packet_from_exact_payload(target: str) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    copy = overlays["amdgpu.v_mov_b32_copy"]
    literal = overlays["amdgpu.v_mov_b32"]
    (form,) = copy.operand_forms
    assert form.replacement_descriptor == literal.descriptor_key
    assert literal.op_kind is DescriptorOpKind.CONST
    assert form.immediate_action is OperandFormImmediateAction.SET_MATCHED_I64
    assert form.immediate_field == "imm32"
    assert form.immediate_source_operand == "src"
    (match,) = form.matches
    assert match.source_operand == "src"
    assert match.match_kind is OperandFormMatchKind.ALL_EQUAL_EXACT_I64


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
@pytest.mark.parametrize(
    "operation",
    [
        "add_u32",
        "add_f32",
        "mul_f32",
        "min_f32",
        "max_f32",
        "min_i32",
        "max_i32",
        "min_u32",
        "max_u32",
        "and_b32",
        "or_b32",
        "xor_b32",
    ],
)
def test_commutative_immediate_family_declares_asymmetric_receiving_classes(
    target: str, operation: str
) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    descriptor = overlays[f"amdgpu.v_{operation}"]
    assert [
        (item.lhs_operand_index, item.rhs_operand_index)
        for item in descriptor.constraints
        if item.kind is ConstraintKind.COMMUTABLE
    ] == [(1, 2)]
    left, right = (row.descriptor_operand for row in descriptor.operands[1:])
    assert {alt.reg_class for alt in left.reg_alts} == {_REG_SGPR, _REG_VGPR}
    assert {alt.reg_class for alt in right.reg_alts} == {_REG_VGPR}
    assert descriptor.immediates == ()
    assert len(descriptor.operand_forms) == 2
    for form in descriptor.operand_forms:
        assert form.immediate_source_operand == left.field_name
        replacement = overlays[form.replacement_descriptor]
        assert replacement.operands[1].descriptor_operand.reg_alts == right.reg_alts


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
def test_half_wave_exchange_has_a_convergent_vgpr_contract(target: str) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    exchange = overlays.get("amdgpu.v_permlane64_b32")
    if target.startswith(("cdna", "gfx9_4")):
        assert exchange is None
        return
    assert exchange is not None
    assert exchange.instruction_name == "V_PERMLANE64_B32"
    assert exchange.encoding_name == "ENC_VOP1"
    result, source = (row.descriptor_operand for row in exchange.operands)
    assert result.role is OperandRole.RESULT
    assert source.role is OperandRole.OPERAND
    assert result.reg_alts == source.reg_alts == (RegClassAlt(_REG_VGPR),)
    assert result.unit_count == source.unit_count == 1
    # The ISA snapshots both halves before writing, including when D == S0.
    assert exchange.constraints == ()
    assert tuple(effect.kind for effect in exchange.effects) == (EffectKind.CONVERGENT,)


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
def test_physical_lane_id_packets_span_every_family(target: str) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    low = overlays["amdgpu.v_mbcnt_lo_u32_b32.lane_id"]
    high = overlays["amdgpu.v_mbcnt_hi_u32_b32.lane_id"]

    assert low.instruction_name == "V_MBCNT_LO_U32_B32"
    assert tuple(operand.descriptor_operand.field_name for operand in low.operands) == (
        "dst",
    )
    assert tuple(
        (field_name, value.value_name, value.operand_type)
        for field_name, value in low.fixed_encoding_fields
    ) == (("SRC0", "-1", "OPR_SRC"), ("SRC1", "0", "OPR_SRC"))

    assert high.instruction_name == "V_MBCNT_HI_U32_B32"
    assert tuple(
        operand.descriptor_operand.field_name for operand in high.operands
    ) == ("dst", "low_lane")
    assert tuple(
        (field_name, value.value_name, value.operand_type)
        for field_name, value in high.fixed_encoding_fields
    ) == (("SRC0", "-1", "OPR_SRC"),)


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
@pytest.mark.parametrize("bit_width", [32, 64])
def test_fma_residuals_use_operand_modifiers_on_every_family(target, bit_width) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    for suffix, fields in (
        ("", ("dst", "a", "b", "c")),
        (".neg_a", ("dst", "a", "b", "c")),
        (".neg_a_one", ("dst", "a", "b")),
    ):
        descriptor = overlays[f"amdgpu.v_fma_f{bit_width}{suffix}"]
        assert descriptor.instruction_name == f"V_FMA_F{bit_width}"
        assert descriptor.immediates == ()
        operands = tuple(operand.descriptor_operand for operand in descriptor.operands)
        assert tuple(operand.field_name for operand in operands) == fields
        assert all(operand.unit_count == bit_width // 32 for operand in operands)
        fixed = dict(descriptor.fixed_encoding_fields)
        assert fixed.get("NEG", 0) == (1 if suffix else 0)
        assert ("SRC2" in fixed) == (suffix == ".neg_a_one")


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
@pytest.mark.parametrize("bit_width", [16, 32, 64])
def test_exponent_descriptors_preserve_mixed_operand_and_result_widths(
    target, bit_width: int
) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    exponent_width = min(bit_width, 32)
    for operation, result_width in (
        ("ldexp", bit_width),
        ("frexp_mant", bit_width),
        (f"frexp_exp_i{exponent_width}", exponent_width),
    ):
        descriptor = overlays[f"amdgpu.v_{operation}_f{bit_width}"]
        assert descriptor.instruction_name == f"V_{operation.upper()}_F{bit_width}"
        result, input_value, *exponents = (
            operand.descriptor_operand for operand in descriptor.operands
        )
        assert result.role is OperandRole.RESULT
        assert result.unit_count == max(1, result_width // 32)
        assert input_value.role is OperandRole.OPERAND
        assert input_value.unit_count == max(1, bit_width // 32)
        if bit_width == 16:
            assert input_value.reg_alts == (
                RegClassAlt(_REG_VGPR, register_part="amdgpu.vgpr.low16"),
            )
            assert result.reg_alts == input_value.reg_alts
        else:
            assert input_value.reg_alts == (
                RegClassAlt(_REG_SGPR),
                RegClassAlt(_REG_VGPR),
            )
        assert len(exponents) == (operation == "ldexp")
        if exponents:
            assert exponents[0].unit_count == 1
            assert exponents[0].reg_alts == input_value.reg_alts


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
def test_unsigned_subtract_accepts_an_inline_lhs_on_every_family(target) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    descriptor = overlays["amdgpu.v_sub_u32.src0_inline"]

    assert descriptor.instruction_name == (
        "V_SUB_U32" if target.startswith(("cdna", "gfx9_4")) else "V_SUB_NC_U32"
    )
    assert descriptor.semantic_tag == "integer.sub.u32"
    assert tuple(
        operand.descriptor_operand.field_name for operand in descriptor.operands
    ) == ("dst", "rhs")
    assert descriptor.immediates[0].field_name == "imm32"
    assert descriptor.immediates[0].unsigned_max == 64


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
def test_wide_shifts_preserve_placement_and_require_a_representable_neighbor(
    target,
) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    needs_neighbor = target.startswith(("cdna", "gfx9_4"))
    for mnemonic in ("v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64"):
        descriptor = overlays[f"amdgpu.{mnemonic}"]
        result, shift, value = (
            operand.descriptor_operand for operand in descriptor.operands
        )
        assert result.unit_count == value.unit_count == 2
        assert shift.unit_count == 1
        assert shift.reg_alts == (RegClassAlt(_REG_SGPR), RegClassAlt(_REG_VGPR))
        assert shift.addressable_unit_count == (255 if needs_neighbor else 0)
        assert shift.address_map_kind is (
            OperandAddressMapKind.LOW_SUBSET
            if needs_neighbor
            else OperandAddressMapKind.DIRECT
        )
        inline = overlays[f"amdgpu.{mnemonic}.src0_inline"]
        assert tuple(operand.descriptor_operand for operand in inline.operands) == (
            result,
            value,
        )


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
def test_byte_conversions_read_only_the_selected_register_half(target: str) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    # Every family has unsigned-byte conversion. Native FP8 conversion first
    # appears on CDNA3 (FNUZ); CDNA4 and RDNA4 use OCP formats.
    rows = [(f"amdgpu.v_cvt_f32_ubyte{byte}", byte) for byte in range(4)]
    has_fp8 = target in ("cdna3", "cdna4") or target.startswith(("rdna4", "gfx12"))
    if has_fp8:
        semantics = "fnuz" if target == "cdna3" else "ocp"
        for source_type in ("fp8", "bf8"):
            rows.extend(
                (f"amdgpu.{operation}_{source_type}.{semantics}", 0)
                for operation in ("v_cvt_f32", "v_cvt_pk_f32")
            )
            if target.startswith(("rdna4", "gfx12")):
                rows.extend(
                    (f"amdgpu.v_cvt_f32_{source_type}.{semantics}.byte{byte}", byte)
                    for byte in (1, 2, 3)
                )
                rows.append((f"amdgpu.v_cvt_pk_f32_{source_type}.{semantics}.high", 2))
            if "125" in target or target == "gfx12_5_generic":
                rows.extend(
                    (f"amdgpu.v_cvt_f16_{source_type}.{semantics}.byte{byte}", byte)
                    for byte in range(4)
                )
    if target == "cdna4":
        # SCALEF32_PK reads two consecutive values starting at the
        # selected bit position (CDNA4 ISA, VOP3A & VOP3B).
        for source_name, bits in (("fp4", 4), ("fp8", 8), ("bf8", 8)):
            for destination in ("f16", "bf16", "f32"):
                base = f"amdgpu.v_cvt_scalef32_pk_{destination}_{source_name}.ocp"
                for byte in range(4):
                    key = base + (f".byte{byte}" if byte else "")
                    if byte * 8 % (2 * bits):
                        assert key not in overlays
                        continue
                    fields = dict(overlays[key].fixed_encoding_fields)
                    assert fields.get("OP_SEL", 0) * 2 * bits == byte * 8, key
                    rows.append((key, byte))

    for key, byte in rows:
        source = overlays[key].operands[1].descriptor_operand
        part = "low16" if byte < 2 else "high16"
        assert source.role is OperandRole.OPERAND
        assert source.unit_count == 1
        assert source.reg_alts == (
            RegClassAlt(_REG_SGPR, register_part=f"amdgpu.sgpr.{part}"),
            RegClassAlt(_REG_VGPR, register_part=f"amdgpu.vgpr.{part}"),
        ), (target, key)
        compact_pair = key.startswith("amdgpu.v_cvt_pk_f32_") and byte == 0
        assert source.addressable_unit_count == (128 if compact_pair else 0)
        assert source.address_map_kind is (
            OperandAddressMapKind.LOW_SUBSET
            if compact_pair
            else OperandAddressMapKind.DIRECT
        )


@pytest.mark.parametrize("target", _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS)
@pytest.mark.parametrize("mnemonic", ["v_sad_u8", "v_sad_hi_u8"])
def test_sad_u8_family_exposes_inline_and_rdna_literal_forms(
    target: str, mnemonic: str
) -> None:
    overlays = {
        overlay.descriptor_key: overlay
        for overlay in _AMDGPU_CORE_DESCRIPTOR_SET_BUILDERS[target].overlay_rows()
    }
    base = overlays[f"amdgpu.{mnemonic}"]
    assert [row.xml_field_name for row in base.operands] == [
        "VDST",
        "SRC0",
        "SRC1",
        "SRC2",
    ]
    is_cdna = target.startswith(("cdna", "gfx9"))
    expected_modes = ("inline",) if is_cdna else ("inline", "lit")
    expected_replacements = {
        f"amdgpu.{mnemonic}.{source}_{mode}"
        for mode in expected_modes
        for source in ("src0", "src1", "src2")
    }
    assert {
        form.replacement_descriptor for form in base.operand_forms
    } == expected_replacements
    for key in expected_replacements:
        assert key in overlays
    if is_cdna:
        for source in ("src0", "src1", "src2"):
            assert f"amdgpu.{mnemonic}.{source}_lit" not in overlays
