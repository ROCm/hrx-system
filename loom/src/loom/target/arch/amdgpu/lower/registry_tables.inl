// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU source-to-low dispatch rows.

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuIndexDispatchRows[LOOM_OP_INDEX_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_CONSTANT)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_ROW(
                LOOM_OP_INDEX_CONSTANT, loom_amdgpu_constant_plan_t,
                loom_amdgpu_select_constant_dispatch,
                loom_amdgpu_emit_constant_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_CAST)] =
            LOOM_AMDGPU_VALUE_STRUCTURAL_DATA_STORAGE_ROW(
                LOOM_OP_INDEX_CAST, loom_amdgpu_index_cast_plan_t,
                loom_amdgpu_select_index_cast_dispatch,
                loom_amdgpu_emit_index_cast_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_VALUE_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_ADD)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_INDEX_ADD, loom_amdgpu_address_i64_alu_plan_t,
                loom_amdgpu_select_address_i64_alu_dispatch,
                loom_amdgpu_emit_address_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_address_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_SUB)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_INDEX_SUB, loom_amdgpu_address_i64_alu_plan_t,
                loom_amdgpu_select_address_i64_alu_dispatch,
                loom_amdgpu_emit_address_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_address_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_MUL)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_INDEX_MUL, loom_amdgpu_address_i64_alu_plan_t,
                loom_amdgpu_select_address_i64_alu_dispatch,
                loom_amdgpu_emit_address_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_address_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_MADD)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_INDEX_MADD, loom_amdgpu_address_i64_alu_plan_t,
                loom_amdgpu_select_address_i64_alu_dispatch,
                loom_amdgpu_emit_address_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_address_i64_alu, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_SCALE)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_INDEX_SCALE, loom_amdgpu_address_i64_alu_plan_t,
                loom_amdgpu_select_address_i64_alu_dispatch,
                loom_amdgpu_emit_address_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_address_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_CMP)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_INDEX_CMP, loom_amdgpu_i64_compare_plan_t,
                loom_amdgpu_select_index_cmp_i64_dispatch,
                loom_amdgpu_emit_i64_compare_dispatch,
                loom_amdgpu_low_legality_verify_address_compare, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_DIV)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW(
                LOOM_OP_INDEX_DIV, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_DIVREM)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_INDEX_DIVREM, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_INDEX_REM)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW(
                LOOM_OP_INDEX_REM, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuScalarDispatchRows[LOOM_OP_SCALAR_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CONSTANT)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_ROW(
                LOOM_OP_SCALAR_CONSTANT, loom_amdgpu_constant_plan_t,
                loom_amdgpu_select_constant_dispatch,
                loom_amdgpu_emit_constant_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_ADDI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_ADDI, loom_amdgpu_scalar_i64_alu_plan_t,
                loom_amdgpu_select_scalar_i64_alu_dispatch,
                loom_amdgpu_emit_scalar_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_scalar_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_ADDCARRYUI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_ADDCARRYUI,
                loom_amdgpu_scalar_i64_alu_plan_t,
                loom_amdgpu_select_scalar_i64_alu_dispatch,
                loom_amdgpu_emit_scalar_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_scalar_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CMPI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_CMPI, loom_amdgpu_i64_compare_plan_t,
                loom_amdgpu_select_scalar_cmpi_i64_dispatch,
                loom_amdgpu_emit_i64_compare_dispatch,
                loom_amdgpu_low_legality_verify_scalar_cmpi_i64, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CTPOPI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_CTPOPI, loom_amdgpu_scalar_i64_ctpop_plan_t,
                loom_amdgpu_select_scalar_i64_ctpop_dispatch,
                loom_amdgpu_emit_scalar_i64_ctpop_dispatch,
                loom_amdgpu_low_legality_verify_scalar_i64_ctpop, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CTLZI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_CTLZI, loom_amdgpu_scalar_bit_scan_plan_t,
                loom_amdgpu_select_scalar_bit_scan_dispatch,
                loom_amdgpu_emit_scalar_bit_scan_dispatch,
                loom_amdgpu_low_legality_verify_scalar_bit_scan, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CTTZI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_CTTZI, loom_amdgpu_scalar_bit_scan_plan_t,
                loom_amdgpu_select_scalar_bit_scan_dispatch,
                loom_amdgpu_emit_scalar_bit_scan_dispatch,
                loom_amdgpu_low_legality_verify_scalar_bit_scan, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_DIVUI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW(
                LOOM_OP_SCALAR_DIVUI, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_DIVSI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW(
                LOOM_OP_SCALAR_DIVSI, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_DIVREMUI)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_SCALAR_DIVREMUI, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_DIVREMSI)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_SCALAR_DIVREMSI, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_REMUI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW(
                LOOM_OP_SCALAR_REMUI, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_REMSI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW(
                LOOM_OP_SCALAR_REMSI, loom_amdgpu_integer_division_plan_t,
                loom_amdgpu_select_integer_division_dispatch,
                loom_amdgpu_emit_integer_division_dispatch,
                loom_amdgpu_low_legality_verify_wide_division,
                LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_MULI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_MULI, loom_amdgpu_scalar_i64_alu_plan_t,
                loom_amdgpu_select_scalar_i64_alu_dispatch,
                loom_amdgpu_emit_scalar_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_scalar_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_SUBI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_SUBI, loom_amdgpu_scalar_i64_alu_plan_t,
                loom_amdgpu_select_scalar_i64_alu_dispatch,
                loom_amdgpu_emit_scalar_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_scalar_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_SUBBORROWUI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_SUBBORROWUI,
                loom_amdgpu_scalar_i64_alu_plan_t,
                loom_amdgpu_select_scalar_i64_alu_dispatch,
                loom_amdgpu_emit_scalar_i64_alu_dispatch,
                loom_amdgpu_low_legality_verify_scalar_i64_alu, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_TRUNCI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_TRUNCI, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_EXTF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_EXTF, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_FPTRUNC)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_FPTRUNC, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_EXTSI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_EXTSI, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_EXTUI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_EXTUI, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_SITOFP)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_SITOFP, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_UITOFP)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_UITOFP, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_FPTOSI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_FPTOSI, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_FPTOUI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_FPTOUI, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_BITCAST)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_BITCAST, loom_amdgpu_scalar_conversion_plan_t,
                loom_amdgpu_select_scalar_conversion_dispatch,
                loom_amdgpu_emit_scalar_conversion_dispatch,
                loom_amdgpu_low_legality_verify_scalar_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CMPF)] =
            LOOM_AMDGPU_LEGALITY_ROW(LOOM_OP_SCALAR_CMPF, NULL),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_CLAMPF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_CLAMPF, loom_amdgpu_clampf_plan_t,
                loom_amdgpu_select_scalar_clampf_dispatch,
                loom_amdgpu_emit_scalar_clampf_dispatch,
                loom_amdgpu_low_legality_verify_clampf, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_MULF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_MULF, loom_amdgpu_mulf_mix_plan_t,
                loom_amdgpu_select_scalar_mulf_mix_dispatch,
                loom_amdgpu_emit_scalar_mulf_mix_dispatch, NULL, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCALAR_FMAF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_SCALAR_FMAF, loom_amdgpu_fma_mix_plan_t,
                loom_amdgpu_select_scalar_fmaf_mix_dispatch,
                loom_amdgpu_emit_scalar_fmaf_mix_dispatch, NULL, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN_FMA_DIAGNOSTIC),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuScfDispatchRows[LOOM_OP_SCF_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SCF_SELECT)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_SCF_SELECT, loom_amdgpu_vector_select_plan_t,
                loom_amdgpu_select_scf_select_dispatch,
                loom_amdgpu_emit_scf_select_dispatch, NULL, 3),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuGlobalDispatchRows[LOOM_OP_GLOBAL_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_GLOBAL_LOAD)] =
            LOOM_AMDGPU_RECIPE_DIRECT_STORAGE_ROW(
                LOOM_OP_GLOBAL_LOAD, loom_amdgpu_select_buffer_dispatch,
                loom_amdgpu_emit_buffer_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_NONE),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuBufferDispatchRows[LOOM_OP_BUFFER_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_BUFFER_FENCE)] =
            LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_ROW(
                LOOM_OP_BUFFER_FENCE, loom_amdgpu_memory_fence_plan_t,
                loom_amdgpu_select_memory_fence_dispatch,
                loom_amdgpu_emit_memory_fence_dispatch,
                loom_amdgpu_low_legality_verify_memory_fence,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_BUFFER_ALLOCA)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_BUFFER_ALLOCA, loom_amdgpu_select_buffer_dispatch,
                loom_amdgpu_emit_buffer_dispatch,
                loom_amdgpu_low_legality_record_buffer_op,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_BUFFER_LOAD_I8_U)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_BUFFER_LOAD_I8_U, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_load_dispatch,
                loom_amdgpu_emit_memory_load_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_BUFFER_STORE_I8)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_BUFFER_STORE_I8, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_store_dispatch,
                loom_amdgpu_emit_memory_store_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuSanitizerDispatchRows[LOOM_OP_SANITIZER_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SANITIZER_ASSERT_ACCESS)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_SANITIZER_ASSERT_ACCESS,
                loom_amdgpu_sanitizer_access_plan_t,
                loom_amdgpu_select_sanitizer_assert_access_dispatch,
                loom_amdgpu_emit_sanitizer_assert_access_dispatch,
                loom_amdgpu_low_legality_verify_sanitizer_assert_access,
                LOOM_AMDGPU_STORAGE_SANITIZER_ACCESS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SANITIZER_ASSERT_ACCESSES)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_SANITIZER_ASSERT_ACCESSES,
                loom_amdgpu_sanitizer_access_plan_t,
                loom_amdgpu_select_sanitizer_assert_access_dispatch,
                loom_amdgpu_emit_sanitizer_assert_access_dispatch,
                loom_amdgpu_low_legality_verify_sanitizer_assert_access,
                LOOM_AMDGPU_STORAGE_SANITIZER_ACCESS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SANITIZER_RACE_ACCESS)] =
            LOOM_AMDGPU_RECIPE_DATA_ROW(
                LOOM_OP_SANITIZER_RACE_ACCESS,
                loom_amdgpu_sanitizer_race_access_plan_t,
                loom_amdgpu_select_sanitizer_race_access_dispatch,
                loom_amdgpu_emit_sanitizer_race_access_dispatch,
                loom_amdgpu_low_legality_verify_sanitizer_race_access),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SANITIZER_RACE_FRAGMENT_ACCESS)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_SANITIZER_RACE_FRAGMENT_ACCESS,
                loom_amdgpu_sanitizer_race_fragment_access_plan_t,
                loom_amdgpu_select_sanitizer_race_fragment_access_dispatch,
                loom_amdgpu_emit_sanitizer_race_fragment_access_dispatch,
                loom_amdgpu_low_legality_verify_sanitizer_race_fragment_access,
                LOOM_AMDGPU_STORAGE_FRAGMENT_MEMORY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_SANITIZER_RACE_SYNC)] =
            LOOM_AMDGPU_RECIPE_DATA_ROW(
                LOOM_OP_SANITIZER_RACE_SYNC,
                loom_amdgpu_sanitizer_race_sync_plan_t,
                loom_amdgpu_select_sanitizer_race_sync_dispatch,
                loom_amdgpu_emit_sanitizer_race_sync_dispatch,
                loom_amdgpu_low_legality_verify_sanitizer_race_sync),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuViewDispatchRows[LOOM_OP_VIEW_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_ATOMIC_LOAD)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_ATOMIC_LOAD, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_load_dispatch,
                loom_amdgpu_emit_memory_load_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_ATOMIC_STORE)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_ATOMIC_STORE, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_store_dispatch,
                loom_amdgpu_emit_memory_store_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_LOAD)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_LOAD, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_load_dispatch,
                loom_amdgpu_emit_memory_load_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_STORE)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_STORE, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_store_dispatch,
                loom_amdgpu_emit_memory_store_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_ATOMIC_REDUCE)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_ATOMIC_REDUCE, loom_amdgpu_atomic_plan_t,
                loom_amdgpu_select_atomic_dispatch,
                loom_amdgpu_emit_atomic_dispatch,
                loom_amdgpu_low_legality_verify_atomic,
                LOOM_AMDGPU_STORAGE_ATOMIC,
                LOOM_AMDGPU_REPORT_ATOMIC_MEMORY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_ATOMIC_RMW)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_ATOMIC_RMW, loom_amdgpu_atomic_plan_t,
                loom_amdgpu_select_atomic_dispatch,
                loom_amdgpu_emit_atomic_dispatch,
                loom_amdgpu_low_legality_verify_atomic,
                LOOM_AMDGPU_STORAGE_ATOMIC,
                LOOM_AMDGPU_REPORT_ATOMIC_MEMORY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_ATOMIC_CMPXCHG)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VIEW_ATOMIC_CMPXCHG, loom_amdgpu_atomic_plan_t,
                loom_amdgpu_select_atomic_dispatch,
                loom_amdgpu_emit_atomic_dispatch,
                loom_amdgpu_low_legality_verify_atomic,
                LOOM_AMDGPU_STORAGE_ATOMIC,
                LOOM_AMDGPU_REPORT_ATOMIC_MEMORY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VIEW_PREFETCH)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_ROW(
                LOOM_OP_VIEW_PREFETCH, loom_amdgpu_prefetch_plan_t,
                loom_amdgpu_select_view_prefetch_dispatch,
                loom_amdgpu_emit_view_prefetch_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_PREFETCH),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuVectorDispatchRows[LOOM_OP_VECTOR_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SPLATI)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_ROW(
                LOOM_OP_VECTOR_SPLATI, loom_amdgpu_constant_plan_t,
                loom_amdgpu_select_constant_dispatch,
                loom_amdgpu_emit_constant_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SPLATF)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_ROW(
                LOOM_OP_VECTOR_SPLATF, loom_amdgpu_constant_plan_t,
                loom_amdgpu_select_constant_dispatch,
                loom_amdgpu_emit_constant_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_IOTA)] =
            LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_VECTOR_IOTA,
                loom_amdgpu_select_vector_construct_dispatch,
                loom_amdgpu_emit_vector_construct_dispatch,
                loom_amdgpu_low_legality_verify_vector_iota,
                LOOM_AMDGPU_STORAGE_VECTOR_CONSTRUCT_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SPLAT)] =
            LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_VECTOR_SPLAT,
                loom_amdgpu_select_vector_construct_dispatch,
                loom_amdgpu_emit_vector_construct_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_VECTOR_CONSTRUCT_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_DOTF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_DOTF, loom_amdgpu_dotf_plan_t,
                loom_amdgpu_select_vector_dotf_dispatch,
                loom_amdgpu_emit_vector_dotf_dispatch, NULL, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_MULF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_MULF, loom_amdgpu_mulf_mix_plan_t,
                loom_amdgpu_select_vector_mulf_mix_dispatch,
                loom_amdgpu_emit_vector_mulf_mix_dispatch, NULL, 2,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FMAF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_FMAF, loom_amdgpu_packed_ternary_plan_t,
                loom_amdgpu_select_vector_packed_fmaf_dispatch,
                loom_amdgpu_emit_vector_packed_ternary_dispatch, NULL, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN_FMA_DIAGNOSTIC),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FMAI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_FMAI, loom_amdgpu_packed_ternary_plan_t,
                loom_amdgpu_select_vector_packed_fmai_dispatch,
                loom_amdgpu_emit_vector_packed_ternary_dispatch, NULL, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_EXTSI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_EXTSI, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_EXTUI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_EXTUI, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_TRUNCI)] =
            LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_TRUNCI, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SITOFP)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_SITOFP, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_UITOFP)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_UITOFP, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FPTOSI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_FPTOSI, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FPTOUI)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_FPTOUI, loom_amdgpu_vector_conversion_plan_t,
                loom_amdgpu_select_vector_conversion_dispatch,
                loom_amdgpu_emit_vector_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_conversion, 1,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_CMPI)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_CMPI, loom_amdgpu_vector_compare_plan_t,
                loom_amdgpu_select_vector_cmpi_dispatch,
                loom_amdgpu_emit_vector_cmpi_dispatch, NULL, 2),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_CMPF)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_CMPF, loom_amdgpu_vector_compare_plan_t,
                loom_amdgpu_select_vector_cmpf_dispatch,
                loom_amdgpu_emit_vector_cmpf_dispatch, NULL, 2),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_ISNANF)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_ISNANF,
                loom_amdgpu_vector_float_classification_plan_t,
                loom_amdgpu_select_vector_float_classification_dispatch,
                loom_amdgpu_emit_vector_float_classification_dispatch, NULL, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_ISINFF)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_ISINFF,
                loom_amdgpu_vector_float_classification_plan_t,
                loom_amdgpu_select_vector_float_classification_dispatch,
                loom_amdgpu_emit_vector_float_classification_dispatch, NULL, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_ISFINITEF)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_ISFINITEF,
                loom_amdgpu_vector_float_classification_plan_t,
                loom_amdgpu_select_vector_float_classification_dispatch,
                loom_amdgpu_emit_vector_float_classification_dispatch, NULL, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FRAGMENT_LOAD)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_FRAGMENT_LOAD,
                loom_amdgpu_fragment_memory_plan_t,
                loom_amdgpu_select_vector_fragment_load_dispatch,
                loom_amdgpu_emit_vector_fragment_load_dispatch,
                loom_amdgpu_low_legality_verify_fragment_memory,
                LOOM_AMDGPU_STORAGE_FRAGMENT_MEMORY,
                LOOM_AMDGPU_REPORT_FRAGMENT_MEMORY_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FRAGMENT_STORE)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_FRAGMENT_STORE,
                loom_amdgpu_fragment_memory_plan_t,
                loom_amdgpu_select_vector_fragment_store_dispatch,
                loom_amdgpu_emit_vector_fragment_store_dispatch,
                loom_amdgpu_low_legality_verify_fragment_memory,
                LOOM_AMDGPU_STORAGE_FRAGMENT_MEMORY,
                LOOM_AMDGPU_REPORT_FRAGMENT_MEMORY_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FRAGMENT_REPACK)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_REPORT_ROW(
                LOOM_OP_VECTOR_FRAGMENT_REPACK,
                loom_amdgpu_fragment_repack_plan_t,
                loom_amdgpu_select_vector_fragment_repack_dispatch,
                loom_amdgpu_emit_vector_fragment_repack_dispatch, NULL, 1,
                LOOM_AMDGPU_REPORT_FRAGMENT_REPACK_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_ATOMIC_REDUCE)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_ATOMIC_REDUCE, loom_amdgpu_atomic_plan_t,
                loom_amdgpu_select_atomic_dispatch,
                loom_amdgpu_emit_atomic_dispatch,
                loom_amdgpu_low_legality_verify_atomic,
                LOOM_AMDGPU_STORAGE_ATOMIC,
                LOOM_AMDGPU_REPORT_ATOMIC_MEMORY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_ATOMIC_RMW)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_ATOMIC_RMW, loom_amdgpu_atomic_plan_t,
                loom_amdgpu_select_atomic_dispatch,
                loom_amdgpu_emit_atomic_dispatch,
                loom_amdgpu_low_legality_verify_atomic,
                LOOM_AMDGPU_STORAGE_ATOMIC,
                LOOM_AMDGPU_REPORT_ATOMIC_MEMORY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SELECT)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_SELECT, loom_amdgpu_vector_select_plan_t,
                loom_amdgpu_select_vector_select_dispatch,
                loom_amdgpu_emit_vector_select_dispatch,
                loom_amdgpu_low_legality_verify_vector_select, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_CLAMPF)] =
            LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW(
                LOOM_OP_VECTOR_CLAMPF, loom_amdgpu_clampf_plan_t,
                loom_amdgpu_select_vector_clampf_dispatch,
                loom_amdgpu_emit_vector_clampf_dispatch,
                loom_amdgpu_low_legality_verify_clampf, 3,
                LOOM_AMDGPU_PRESELECT_TARGET_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_TABLE_LOOKUP)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_TABLE_LOOKUP, loom_amdgpu_table_lookup_plan_t,
                loom_amdgpu_select_vector_table_lookup_dispatch,
                loom_amdgpu_emit_vector_table_lookup_dispatch,
                loom_amdgpu_low_legality_verify_vector_table,
                LOOM_AMDGPU_STORAGE_TABLE_LOOKUP,
                LOOM_AMDGPU_REPORT_TABLE_LOOKUP_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_BITPACK)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_BITPACK, loom_amdgpu_bitpack_plan_t,
                loom_amdgpu_select_vector_bitpack_dispatch,
                loom_amdgpu_emit_vector_bitpack_dispatch, NULL, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_BITUNPACKS)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_BITUNPACKS, loom_amdgpu_bitunpack_plan_t,
                loom_amdgpu_select_vector_bitunpack_dispatch,
                loom_amdgpu_emit_vector_bitunpack_dispatch, NULL, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_BITUNPACKU)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_BITUNPACKU, loom_amdgpu_bitunpack_plan_t,
                loom_amdgpu_select_vector_bitunpack_dispatch,
                loom_amdgpu_emit_vector_bitunpack_dispatch, NULL, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_BITCAST)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_BITCAST, loom_amdgpu_vector_bitcast_plan_t,
                loom_amdgpu_select_vector_bitcast_dispatch,
                loom_amdgpu_emit_vector_bitcast_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_CONCAT)] =
            LOOM_AMDGPU_RECIPE_DATA_ROW(
                LOOM_OP_VECTOR_CONCAT, loom_amdgpu_vector_concat_plan_t,
                loom_amdgpu_select_vector_concat_dispatch,
                loom_amdgpu_emit_vector_concat_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_DEINTERLEAVE)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_DEINTERLEAVE,
                loom_amdgpu_vector_deinterleave_plan_t,
                loom_amdgpu_select_vector_deinterleave_dispatch,
                loom_amdgpu_emit_vector_deinterleave_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_INTERLEAVE)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_INTERLEAVE, loom_amdgpu_vector_interleave_plan_t,
                loom_amdgpu_select_vector_interleave_dispatch,
                loom_amdgpu_emit_vector_interleave_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural, 2),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SHUFFLE)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_SHUFFLE, loom_amdgpu_vector_shuffle_plan_t,
                loom_amdgpu_select_vector_shuffle_dispatch,
                loom_amdgpu_emit_vector_shuffle_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_TRANSPOSE)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_VECTOR_TRANSPOSE,
                loom_amdgpu_vector_register_map_plan_t,
                loom_amdgpu_select_vector_transpose_dispatch,
                loom_amdgpu_emit_vector_register_map_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural,
                LOOM_AMDGPU_STORAGE_VECTOR_REGISTER_MAP_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_TRANSFORM)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_REPORT_ROW(
                LOOM_OP_VECTOR_TRANSFORM, loom_amdgpu_vector_transform_plan_t,
                loom_amdgpu_select_vector_transform_dispatch,
                loom_amdgpu_emit_vector_transform_dispatch, NULL, 1,
                LOOM_AMDGPU_REPORT_VECTOR_TRANSFORM_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_SLICE)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_VECTOR_SLICE, loom_amdgpu_vector_slice_plan_t,
                loom_amdgpu_select_vector_slice_dispatch,
                loom_amdgpu_emit_vector_slice_dispatch,
                loom_amdgpu_low_legality_verify_vector_structural, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_EXTRACT)] =
            LOOM_AMDGPU_VALUE_STRUCTURAL_DATA_STORAGE_ROW(
                LOOM_OP_VECTOR_EXTRACT, loom_amdgpu_vector_extract_plan_t,
                loom_amdgpu_select_vector_extract_dispatch,
                loom_amdgpu_emit_vector_extract_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_VALUE_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FROM_ELEMENTS)] =
            LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_POLICY_ROW(
                LOOM_OP_VECTOR_FROM_ELEMENTS,
                loom_amdgpu_select_vector_construct_dispatch,
                loom_amdgpu_emit_vector_construct_dispatch,
                loom_amdgpu_low_legality_verify_vector_from_elements,
                LOOM_AMDGPU_STORAGE_VECTOR_CONSTRUCT_PLAN,
                LOOM_AMDGPU_PRESELECT_VECTOR_CONSTRUCT_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_INSERT)] =
            LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_POLICY_ROW(
                LOOM_OP_VECTOR_INSERT,
                loom_amdgpu_select_vector_construct_dispatch,
                loom_amdgpu_emit_vector_construct_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_VECTOR_CONSTRUCT_PLAN,
                LOOM_AMDGPU_PRESELECT_VECTOR_CONSTRUCT_PLAN),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_EXTF)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_EXTF,
                loom_amdgpu_vector_16bit_float_conversion_plan_t,
                loom_amdgpu_select_vector_16bit_float_conversion_dispatch,
                loom_amdgpu_emit_vector_16bit_float_conversion_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_VALUE_PLAN,
                LOOM_AMDGPU_REPORT_VECTOR_16BIT_FLOAT_CONVERSION_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_FPTRUNC)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_FPTRUNC,
                loom_amdgpu_vector_16bit_float_conversion_plan_t,
                loom_amdgpu_select_vector_16bit_float_conversion_dispatch,
                loom_amdgpu_emit_vector_16bit_float_conversion_dispatch, NULL,
                LOOM_AMDGPU_STORAGE_VALUE_PLAN,
                LOOM_AMDGPU_REPORT_VECTOR_16BIT_FLOAT_CONVERSION_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_DECODE)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_DECODE,
                loom_amdgpu_vector_16bit_float_conversion_plan_t,
                loom_amdgpu_select_vector_16bit_float_conversion_dispatch,
                loom_amdgpu_emit_vector_16bit_float_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_decode,
                LOOM_AMDGPU_STORAGE_VALUE_PLAN,
                LOOM_AMDGPU_REPORT_VECTOR_16BIT_FLOAT_CONVERSION_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_ENCODE)] =
            LOOM_AMDGPU_VALUE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_ENCODE,
                loom_amdgpu_vector_16bit_float_conversion_plan_t,
                loom_amdgpu_select_vector_16bit_float_conversion_dispatch,
                loom_amdgpu_emit_vector_16bit_float_conversion_dispatch,
                loom_amdgpu_low_legality_verify_vector_encode,
                LOOM_AMDGPU_STORAGE_VALUE_PLAN,
                LOOM_AMDGPU_REPORT_VECTOR_16BIT_FLOAT_CONVERSION_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_LOAD)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_LOAD, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_load_dispatch,
                loom_amdgpu_emit_memory_load_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_STORE)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_STORE, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_store_dispatch,
                loom_amdgpu_emit_memory_store_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_VECTOR_LOAD_MASK)] =
            LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_VECTOR_LOAD_MASK, loom_amdgpu_memory_access_plan_t,
                loom_amdgpu_select_memory_load_dispatch,
                loom_amdgpu_emit_memory_load_dispatch,
                loom_amdgpu_low_legality_verify_memory,
                LOOM_AMDGPU_STORAGE_MEMORY_PLAN,
                LOOM_AMDGPU_REPORT_MEMORY_PACKETS),
};

static const loom_amdgpu_lower_dispatch_row_t
    kAmdgpuKernelDispatchRows[LOOM_OP_KERNEL_COUNT_] = {
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASSERT)] =
            LOOM_AMDGPU_RECIPE_DATA_ROW(
                LOOM_OP_KERNEL_ASSERT, loom_amdgpu_kernel_assert_plan_t,
                loom_amdgpu_select_kernel_assert_dispatch,
                loom_amdgpu_emit_kernel_assert_dispatch,
                loom_amdgpu_low_legality_verify_kernel_assert),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BARRIER)] =
            LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_BARRIER, loom_amdgpu_kernel_barrier_plan_t,
                loom_amdgpu_select_kernel_barrier_dispatch,
                loom_amdgpu_emit_kernel_barrier_dispatch,
                loom_amdgpu_low_legality_verify_kernel_barrier,
                LOOM_AMDGPU_STORAGE_NONE,
                LOOM_AMDGPU_REPORT_KERNEL_BARRIER_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BARRIER_ARRIVE)] =
            LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_BARRIER_ARRIVE,
                loom_amdgpu_kernel_barrier_plan_t,
                loom_amdgpu_select_kernel_split_barrier_dispatch,
                loom_amdgpu_emit_kernel_split_barrier_dispatch,
                loom_amdgpu_low_legality_verify_kernel_split_barrier,
                LOOM_AMDGPU_STORAGE_NONE,
                LOOM_AMDGPU_REPORT_KERNEL_BARRIER_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BARRIER_WAIT)] =
            LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_BARRIER_WAIT, loom_amdgpu_kernel_barrier_plan_t,
                loom_amdgpu_select_kernel_split_barrier_dispatch,
                loom_amdgpu_emit_kernel_split_barrier_dispatch,
                loom_amdgpu_low_legality_verify_kernel_split_barrier,
                LOOM_AMDGPU_STORAGE_NONE,
                LOOM_AMDGPU_REPORT_KERNEL_BARRIER_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKITEM_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_WORKITEM_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_WORKGROUP_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_SIZE)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_WORKGROUP_SIZE,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_COUNT)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_WORKGROUP_COUNT,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_CLUSTER_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_CLUSTER_ID, loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_CLUSTER_WORKGROUP_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_CLUSTER_WORKGROUP_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_CLUSTER_WORKGROUP_FLAT_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_CLUSTER_WORKGROUP_FLAT_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_CLUSTER_SIZE)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_CLUSTER_SIZE,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_CLUSTER_COUNT)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_CLUSTER_COUNT,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKITEM_DISPATCH_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_WORKITEM_DISPATCH_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_COUNT)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_COUNT,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_SIZE)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_SIZE,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_LANE_ID)] =
            LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_LANE_ID,
                loom_amdgpu_select_preamble_dispatch,
                loom_amdgpu_emit_preamble_dispatch,
                loom_amdgpu_low_legality_verify_kernel_preamble,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_SHUFFLE)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_SHUFFLE,
                loom_amdgpu_subgroup_shuffle_plan_t,
                loom_amdgpu_select_kernel_subgroup_shuffle_dispatch,
                loom_amdgpu_emit_kernel_subgroup_shuffle_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_shuffle,
                LOOM_AMDGPU_STORAGE_SUBGROUP_SHUFFLE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_BROADCAST)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_SUBGROUP_BROADCAST,
                loom_amdgpu_subgroup_broadcast_plan_t,
                loom_amdgpu_select_kernel_subgroup_broadcast_dispatch,
                loom_amdgpu_emit_kernel_subgroup_broadcast_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_broadcast,
                LOOM_AMDGPU_STORAGE_SUBGROUP_BROADCAST,
                LOOM_AMDGPU_REPORT_SUBGROUP_BROADCAST_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST,
                loom_amdgpu_subgroup_broadcast_first_plan_t,
                loom_amdgpu_select_kernel_subgroup_broadcast_first_dispatch,
                loom_amdgpu_emit_kernel_subgroup_broadcast_first_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_broadcast_first,
                1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_REDUCE)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_REPORT_ROW(
                LOOM_OP_KERNEL_SUBGROUP_REDUCE,
                loom_amdgpu_subgroup_reduce_plan_t,
                loom_amdgpu_select_kernel_subgroup_reduce_dispatch,
                loom_amdgpu_emit_kernel_subgroup_reduce_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_reduce, 1,
                LOOM_AMDGPU_REPORT_SUBGROUP_REDUCE_STRATEGY),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_SCAN)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_SCAN, loom_amdgpu_subgroup_scan_plan_t,
                loom_amdgpu_select_kernel_subgroup_scan_dispatch,
                loom_amdgpu_emit_kernel_subgroup_scan_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_scan, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_VOTE_ANY)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_VOTE_ANY,
                loom_amdgpu_subgroup_vote_any_plan_t,
                loom_amdgpu_select_kernel_subgroup_vote_any_dispatch,
                loom_amdgpu_emit_kernel_subgroup_vote_any_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_vote_any, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_VOTE_ALL)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_VOTE_ALL,
                loom_amdgpu_subgroup_vote_all_plan_t,
                loom_amdgpu_select_kernel_subgroup_vote_all_dispatch,
                loom_amdgpu_emit_kernel_subgroup_vote_all_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_vote_all, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_VOTE_BALLOT)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_VOTE_BALLOT,
                loom_amdgpu_subgroup_ballot_plan_t,
                loom_amdgpu_select_kernel_subgroup_ballot_dispatch,
                loom_amdgpu_emit_kernel_subgroup_ballot_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_ballot, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_ACTIVE_MASK)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_SUBGROUP_ACTIVE_MASK,
                loom_amdgpu_subgroup_active_mask_plan_t,
                loom_amdgpu_select_kernel_subgroup_active_mask_dispatch,
                loom_amdgpu_emit_kernel_subgroup_active_mask_dispatch,
                loom_amdgpu_low_legality_verify_kernel_subgroup_active_mask,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_MATCH_ANY)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_SUBGROUP_MATCH_ANY,
                loom_amdgpu_low_legality_verify_kernel_subgroup_match),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_SUBGROUP_MATCH_ALL)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_SUBGROUP_MATCH_ALL,
                loom_amdgpu_low_legality_verify_kernel_subgroup_match),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_REDUCE)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_WORKGROUP_REDUCE,
                loom_amdgpu_workgroup_reduce_plan_t,
                loom_amdgpu_select_kernel_workgroup_reduce_dispatch,
                loom_amdgpu_emit_kernel_workgroup_reduce_dispatch,
                loom_amdgpu_low_legality_verify_kernel_workgroup_reduce,
                LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS,
                LOOM_AMDGPU_REPORT_WORKGROUP_REDUCE_PUBLICATION),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_SCAN)] =
            LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW(
                LOOM_OP_KERNEL_WORKGROUP_SCAN,
                loom_amdgpu_workgroup_scan_plan_t,
                loom_amdgpu_select_kernel_workgroup_scan_dispatch,
                loom_amdgpu_emit_kernel_workgroup_scan_dispatch,
                loom_amdgpu_low_legality_verify_kernel_workgroup_scan, 1),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_VOTE_ANY)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_WORKGROUP_VOTE_ANY,
                loom_amdgpu_low_legality_verify_kernel_collective),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_VOTE_ALL)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_WORKGROUP_VOTE_ALL,
                loom_amdgpu_low_legality_verify_kernel_collective),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_WORKGROUP_VOTE_COUNT)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_WORKGROUP_VOTE_COUNT,
                loom_amdgpu_low_legality_verify_kernel_collective),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_TENSOR_LDS_DESCRIPTOR)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_TENSOR_LDS_DESCRIPTOR,
                loom_amdgpu_low_legality_verify_kernel_async),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER)] =
            LOOM_AMDGPU_RECIPE_CAPABILITY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER,
                loom_amdgpu_cluster_gather_plan_t,
                loom_amdgpu_select_kernel_async_cluster_gather_dispatch,
                loom_amdgpu_emit_kernel_async_cluster_gather_dispatch,
                loom_amdgpu_low_legality_verify_kernel_async,
                LOOM_AMDGPU_STORAGE_ASYNC_CLUSTER,
                LOOM_AMDGPU_REPORT_CLUSTER_GATHER,
                LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK,
                loom_amdgpu_low_legality_verify_kernel_async),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_COPY)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_ASYNC_COPY,
                loom_amdgpu_low_legality_verify_kernel_async),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_COPY_MASK)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_ASYNC_COPY_MASK,
                loom_amdgpu_low_legality_verify_kernel_async),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_GATHER)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_ASYNC_GATHER, loom_amdgpu_async_gather_plan_t,
                loom_amdgpu_select_kernel_async_gather_dispatch,
                loom_amdgpu_emit_kernel_async_gather_dispatch,
                loom_amdgpu_low_legality_verify_kernel_async,
                LOOM_AMDGPU_STORAGE_ASYNC_GATHER,
                LOOM_AMDGPU_REPORT_ASYNC_GATHER),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_GATHER_MASK)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_ASYNC_GATHER_MASK,
                loom_amdgpu_async_gather_plan_t,
                loom_amdgpu_select_kernel_async_gather_dispatch,
                loom_amdgpu_emit_kernel_async_gather_dispatch,
                loom_amdgpu_low_legality_verify_kernel_async,
                LOOM_AMDGPU_STORAGE_ASYNC_GATHER,
                LOOM_AMDGPU_REPORT_ASYNC_GATHER),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_GROUP)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_ASYNC_GROUP,
                loom_amdgpu_low_legality_verify_kernel_async),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_TENSOR_LOAD_TO_LDS)] =
            LOOM_AMDGPU_RECIPE_CAPABILITY_DATA_STORAGE_REPORT_ROW(
                LOOM_OP_KERNEL_ASYNC_TENSOR_LOAD_TO_LDS,
                loom_amdgpu_tensor_load_plan_t,
                loom_amdgpu_select_kernel_async_tensor_load_dispatch,
                loom_amdgpu_emit_kernel_async_tensor_load_dispatch,
                loom_amdgpu_low_legality_verify_kernel_async,
                LOOM_AMDGPU_STORAGE_ASYNC_TENSOR,
                LOOM_AMDGPU_REPORT_TENSOR_MEMORY_PACKET,
                LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_TENSOR_STORE_FROM_LDS)] =
            LOOM_AMDGPU_LEGALITY_ROW(
                LOOM_OP_KERNEL_ASYNC_TENSOR_STORE_FROM_LDS,
                loom_amdgpu_low_legality_verify_kernel_async),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_ASYNC_WAIT)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_ASYNC_WAIT, loom_amdgpu_async_wait_plan_t,
                loom_amdgpu_select_kernel_async_wait_dispatch,
                loom_amdgpu_emit_kernel_async_wait_dispatch,
                loom_amdgpu_low_legality_verify_kernel_async,
                LOOM_AMDGPU_STORAGE_NONE),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BVH_INTERSECT_RAY)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_BVH_INTERSECT_RAY,
                loom_amdgpu_bvh_intersect_plan_t,
                loom_amdgpu_select_kernel_bvh_intersect_ray_dispatch,
                loom_amdgpu_emit_kernel_bvh_intersect_ray_dispatch,
                loom_amdgpu_low_legality_verify_kernel_bvh,
                LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BVH8_INTERSECT_RAY)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_BVH8_INTERSECT_RAY,
                loom_amdgpu_bvh_intersect_plan_t,
                loom_amdgpu_select_kernel_bvh8_intersect_ray_dispatch,
                loom_amdgpu_emit_kernel_bvh8_intersect_ray_dispatch,
                loom_amdgpu_low_legality_verify_kernel_bvh,
                LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BVH_DUAL_INTERSECT_RAY)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_BVH_DUAL_INTERSECT_RAY,
                loom_amdgpu_bvh_intersect_plan_t,
                loom_amdgpu_select_kernel_bvh_dual_intersect_ray_dispatch,
                loom_amdgpu_emit_kernel_bvh_dual_intersect_ray_dispatch,
                loom_amdgpu_low_legality_verify_kernel_bvh,
                LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS),
        [LOOM_AMDGPU_OP_INDEX(LOOM_OP_KERNEL_BVH_STACK_PUSH_POP)] =
            LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW(
                LOOM_OP_KERNEL_BVH_STACK_PUSH_POP,
                loom_amdgpu_bvh_stack_plan_t,
                loom_amdgpu_select_kernel_bvh_stack_push_pop_dispatch,
                loom_amdgpu_emit_kernel_bvh_stack_push_pop_dispatch,
                loom_amdgpu_low_legality_verify_kernel_bvh,
                LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS),
};
