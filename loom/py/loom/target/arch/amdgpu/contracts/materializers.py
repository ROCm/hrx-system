# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AMDGPU source value materializers and register shape guards."""

from loom.target.contracts import Guard, ValueMaterializer

REGISTERS_VGPR_MATERIALIZER = ValueMaterializer(
    name="registers_vgpr",
    result_type="loom_amdgpu_materialized_vgpr_register_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_registers",
    materialize="loom_amdgpu_lookup_or_materialize_vgpr_registers",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

REGISTERS_SGPR_MATERIALIZER = ValueMaterializer(
    name="registers_sgpr",
    result_type="loom_amdgpu_materialized_sgpr_register_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_sgpr_registers",
    materialize="loom_amdgpu_lookup_or_materialize_sgpr_registers",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

I64_LOW_WORDS_MATERIALIZER = ValueMaterializer(
    name="i64_low_words",
    result_type="loom_amdgpu_materialized_i64_low_words_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_registers",
    materialize="loom_amdgpu_materialize_i64_low_words",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

VOP3_BINARY_RHS_MATERIALIZER = ValueMaterializer(
    name="vop3_binary_rhs",
    result_type="loom_amdgpu_materialized_vop3_binary_rhs_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vop3_binary_rhs",
    materialize="loom_amdgpu_lookup_or_materialize_vop3_binary_rhs",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

I32_VGPR_MATERIALIZER = ValueMaterializer(
    name="i32_vgpr",
    result_type="loom_amdgpu_materialized_vgpr_register_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_i32",
    prepare="loom_amdgpu_prepare_vgpr_literal",
    materialize="loom_amdgpu_emit_prepared_vgpr_value",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

F32_VGPR_MATERIALIZER = ValueMaterializer(
    name="f32_vgpr",
    result_type="loom_amdgpu_materialized_vgpr_register_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_f32",
    prepare="loom_amdgpu_prepare_vgpr_literal",
    materialize="loom_amdgpu_emit_prepared_vgpr_value",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

I64_VGPR_MATERIALIZER = ValueMaterializer(
    name="i64_vgpr",
    result_type="loom_amdgpu_materialized_vgpr_register_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_i64",
    materialize="loom_amdgpu_lookup_or_materialize_vgpr_i64",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

ADDRESS_VGPR_MATERIALIZER = ValueMaterializer(
    name="address_vgpr",
    result_type="loom_amdgpu_materialized_vgpr_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_address",
    prepare="loom_amdgpu_prepare_vgpr_literal",
    materialize="loom_amdgpu_emit_prepared_vgpr_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

ADDRESS_REGISTER_MATERIALIZER = ValueMaterializer(
    name="address_register",
    result_type="loom_amdgpu_materialized_address_register_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_address",
    materialize="loom_amdgpu_lookup_address_register",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

ADDRESS_SGPR_MATERIALIZER = ValueMaterializer(
    name="address_sgpr",
    result_type="loom_amdgpu_materialized_sgpr_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_sgpr_address",
    materialize="loom_amdgpu_lookup_or_materialize_sgpr_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

ADDRESS_SGPR64_MATERIALIZER = ValueMaterializer(
    name="address_sgpr64",
    result_type="loom_amdgpu_materialized_sgpr64_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_sgpr_address",
    prepare="loom_amdgpu_prepare_address_pair",
    materialize="loom_amdgpu_emit_prepared_sgpr64_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

ADDRESS_VGPR64_MATERIALIZER = ValueMaterializer(
    name="address_vgpr64",
    result_type="loom_amdgpu_materialized_vgpr64_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_vgpr_address",
    prepare="loom_amdgpu_prepare_address_pair",
    materialize="loom_amdgpu_emit_prepared_vgpr64_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

WIDE_INDEX_SGPR_MATERIALIZER = ValueMaterializer(
    name="wide_index_sgpr",
    result_type="loom_amdgpu_materialized_sgpr64_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_wide_index",
    prepare="loom_amdgpu_prepare_address_pair",
    materialize="loom_amdgpu_emit_prepared_sgpr64_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

WIDE_INDEX_VGPR_MATERIALIZER = ValueMaterializer(
    name="wide_index_vgpr",
    result_type="loom_amdgpu_materialized_vgpr64_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_wide_index",
    prepare="loom_amdgpu_prepare_address_pair",
    materialize="loom_amdgpu_emit_prepared_vgpr64_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

ADDRESS_COMPARE_SGPR_MATERIALIZER = ValueMaterializer(
    name="address_compare_sgpr",
    result_type="loom_amdgpu_materialized_sgpr_address_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_sgpr_address_compare",
    materialize="loom_amdgpu_lookup_or_materialize_sgpr_address",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)

I1_NATIVE_MASK_MATERIALIZER = ValueMaterializer(
    name="i1_native_mask",
    result_type="loom_amdgpu_materialized_native_i1_mask_type",
    can_materialize="loom_amdgpu_value_can_materialize_as_native_i1_mask",
    prepare="loom_amdgpu_prepare_native_i1_mask",
    materialize="loom_amdgpu_emit_prepared_native_i1_mask",
    header="loom/target/arch/amdgpu/lower/materializers.h",
)


def native_i1_mask_guards(field: str) -> tuple[Guard, Guard]:
    # Low reserves a pair for lane masks even on wave32. A saved uniform
    # Boolean shares the SGPR class and holds 0 or 1 in a single word.
    return (
        Guard.low_value_register_class(field, "amdgpu.sgpr"),
        Guard.low_value_register_unit_count(field, 2),
    )
