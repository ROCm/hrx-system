# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""TARGET domain — shared target contract and legality diagnostics."""

from loom.errors import ErrorDef, ErrorDomain, ErrorParam, ParamKind, Severity

_TARGET_CONTEXT_PARAMS = (
    ErrorParam("target_key", ParamKind.STRING),
    ErrorParam("export_name", ParamKind.STRING),
    ErrorParam("config_key", ParamKind.STRING),
    ErrorParam("function_name", ParamKind.STRING),
    ErrorParam("op_name", ParamKind.STRING),
)

# ERR_TARGET_001: Target has no lowering contract for an operation.
ERR_TARGET_001 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=1,
    severity=Severity.ERROR,
    summary="Target has no lowering contract for an operation.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "has no target-low contract for '{op_name}' in '@{function_name}'"
    ),
    params=_TARGET_CONTEXT_PARAMS,
    fix_hint=(
        "Select a target contract that handles '{op_name}' or refine the "
        "operation before target-low lowering"
    ),
)

# ERR_TARGET_002: Target contract rejected a value type constraint.
ERR_TARGET_002 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=2,
    severity=Severity.ERROR,
    summary="Target contract rejected a value type constraint.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' field '{field_name}' in '@{function_name}': "
        "type {actual_type} does not match {expected_type}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("expected_type", ParamKind.STRING),
    ),
    fix_hint=(
        "Refine '{field_name}' to a type accepted by the selected target contract"
    ),
)

# ERR_TARGET_003: Target contract guard constraint is not satisfied.
ERR_TARGET_003 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=3,
    severity=Severity.ERROR,
    summary="Target contract guard constraint is not satisfied.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' {subject_role} '{subject_name}' in "
        "'@{function_name}': constraint '{constraint_key}' is not satisfied"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("subject_role", ParamKind.STRING),
        ErrorParam("subject_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
    ),
)

# ERR_TARGET_004: Target contract rejected a count constraint.
ERR_TARGET_004 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=4,
    severity=Severity.ERROR,
    summary="Target contract rejected a count constraint.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' {subject_role} '{subject_name}' in "
        "'@{function_name}': constraint '{constraint_key}' requires count "
        "{expected_count}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("subject_role", ParamKind.STRING),
        ErrorParam("subject_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_TARGET_005: Target contract rejected a range constraint.
ERR_TARGET_005 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=5,
    severity=Severity.ERROR,
    summary="Target contract rejected a range constraint.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' {subject_role} '{subject_name}' in "
        "'@{function_name}': constraint '{constraint_key}' requires range "
        "[{minimum}, {maximum}]"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("subject_role", ParamKind.STRING),
        ErrorParam("subject_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("minimum", ParamKind.I64),
        ErrorParam("maximum", ParamKind.I64),
    ),
)

# ERR_TARGET_006: Target contract rejected an element range constraint.
ERR_TARGET_006 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=6,
    severity=Severity.ERROR,
    summary="Target contract rejected an element range constraint.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' {subject_role} '{subject_name}' element "
        "{element} in '@{function_name}': constraint '{constraint_key}' "
        "requires range [{minimum}, {maximum}]"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("subject_role", ParamKind.STRING),
        ErrorParam("subject_name", ParamKind.STRING),
        ErrorParam("element", ParamKind.U32),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("minimum", ParamKind.I64),
        ErrorParam("maximum", ParamKind.I64),
    ),
)

# ERR_TARGET_007: Target contract rejected a relation constraint.
ERR_TARGET_007 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=7,
    severity=Severity.ERROR,
    summary="Target contract rejected a relation constraint.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' {subject_role} '{subject_name}' and "
        "'{other_subject_name}' in '@{function_name}': constraint "
        "'{constraint_key}' was not satisfied"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("subject_role", ParamKind.STRING),
        ErrorParam("subject_name", ParamKind.STRING),
        ErrorParam("other_subject_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
    ),
)

# ERR_TARGET_008: Target contract rejected a source memory access.
ERR_TARGET_008 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=8,
    severity=Severity.ERROR,
    summary="Target contract rejected a source memory access.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' source memory access in '@{function_name}': "
        "operation '{operation_kind}' does not match the selected contract"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("operation_kind", ParamKind.STRING),
    ),
)

# ERR_TARGET_009: Target pipeline entry has no target record.
ERR_TARGET_009 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=9,
    severity=Severity.ERROR,
    summary="Target pipeline entry has no target record.",
    message=(
        "target pipeline '{pipeline_name}' entry '@{function_name}' must "
        "declare a target record"
    ),
    params=(
        ErrorParam("pipeline_name", ParamKind.STRING),
        ErrorParam("function_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Attach a target record compatible with pipeline '{pipeline_name}' "
        "to '@{function_name}'"
    ),
)

# ERR_TARGET_010: Target pipeline rejected the selected target bundle.
ERR_TARGET_010 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=10,
    severity=Severity.ERROR,
    summary="Target pipeline rejected the selected target bundle.",
    message=(
        "target pipeline '{pipeline_name}' cannot compile '@{function_name}' "
        "with target '{target_key}' export '{export_name}' config "
        "'{config_key}' ({codegen_format}/{artifact_format}/{abi_kind})"
    ),
    params=(
        ErrorParam("pipeline_name", ParamKind.STRING),
        ErrorParam("target_key", ParamKind.STRING),
        ErrorParam("export_name", ParamKind.STRING),
        ErrorParam("config_key", ParamKind.STRING),
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("codegen_format", ParamKind.STRING),
        ErrorParam("artifact_format", ParamKind.STRING),
        ErrorParam("abi_kind", ParamKind.STRING),
    ),
    fix_hint=(
        "Select a target record/export whose artifact kind is consumed by "
        "pipeline '{pipeline_name}'"
    ),
)

# ERR_TARGET_011: Target pipeline found no compatible entry.
ERR_TARGET_011 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=11,
    severity=Severity.ERROR,
    summary="Target pipeline found no compatible entry.",
    message=(
        "module contains no function with a target record compatible with "
        "target pipeline '{pipeline_name}'"
    ),
    params=(ErrorParam("pipeline_name", ParamKind.STRING),),
    fix_hint=(
        "Select an entry symbol explicitly or add a target record compatible "
        "with pipeline '{pipeline_name}'"
    ),
)

# ERR_TARGET_012: Target pipeline found multiple compatible entries.
ERR_TARGET_012 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=12,
    severity=Severity.ERROR,
    summary="Target pipeline found multiple compatible entries.",
    message=(
        "module contains {candidate_count} functions compatible with target "
        "pipeline '{pipeline_name}'"
    ),
    params=(
        ErrorParam("pipeline_name", ParamKind.STRING),
        ErrorParam("candidate_count", ParamKind.U32),
    ),
    fix_hint="Select one entry symbol explicitly for pipeline '{pipeline_name}'",
)

# ERR_TARGET_021: Function ABI override field is unsupported.
ERR_TARGET_021 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=21,
    severity=Severity.ERROR,
    summary="Function ABI override field is unsupported.",
    message=(
        "function '@{function_name}' ABI override field '{field_name}' is not supported"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
    ),
)

# ERR_TARGET_022: Function target contract constraint is not satisfied.
ERR_TARGET_022 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=22,
    severity=Severity.ERROR,
    summary="Function target contract constraint is not satisfied.",
    message=(
        "function '@{function_name}' target record '@{target_name}' does not "
        "satisfy target contract constraint '{constraint_key}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
    ),
)

# ERR_TARGET_023: HAL kernel flat workgroup range constraint is not satisfied.
ERR_TARGET_023 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=23,
    severity=Severity.ERROR,
    summary="HAL kernel flat workgroup range constraint is not satisfied.",
    message=(
        "kernel entry '@{function_name}' target record '@{target_name}' flat "
        "workgroup range [{minimum}, {maximum}] does not satisfy "
        "'{constraint_key}' with target limit {limit}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("minimum", ParamKind.U32),
        ErrorParam("maximum", ParamKind.U32),
        ErrorParam("limit", ParamKind.U32),
    ),
)

# ERR_TARGET_024: HAL kernel required workgroup dimension exceeds target limit.
ERR_TARGET_024 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=24,
    severity=Severity.ERROR,
    summary="HAL kernel required workgroup dimension exceeds target limit.",
    message=(
        "kernel entry '@{function_name}' target record '@{target_name}' "
        "required workgroup {axis} size {size} exceeds target limit {limit}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("axis", ParamKind.STRING),
        ErrorParam("size", ParamKind.U32),
        ErrorParam("limit", ParamKind.U32),
    ),
)

# ERR_TARGET_025: HAL kernel required flat workgroup size constraint is not satisfied.
ERR_TARGET_025 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=25,
    severity=Severity.ERROR,
    summary="HAL kernel required flat workgroup size constraint is not satisfied.",
    message=(
        "kernel entry '@{function_name}' target record '@{target_name}' "
        "required flat workgroup size {size} does not satisfy "
        "'{constraint_key}' with range [{minimum}, {maximum}] and target "
        "limit {limit}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("size", ParamKind.U64),
        ErrorParam("minimum", ParamKind.U32),
        ErrorParam("maximum", ParamKind.U32),
        ErrorParam("limit", ParamKind.U32),
    ),
)

# ERR_TARGET_026: Function has no target record.
ERR_TARGET_026 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=26,
    severity=Severity.ERROR,
    summary="Function has no target record.",
    message="function '@{function_name}' must declare a target record",
    params=(ErrorParam("function_name", ParamKind.STRING),),
)

# ERR_TARGET_027: Target-low ABI policy did not map a value.
ERR_TARGET_027 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=27,
    severity=Severity.ERROR,
    summary="Target-low ABI policy did not map a value.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' {value_kind} value {value_id} in "
        "'@{function_name}': target-low ABI policy did not produce a "
        "register type"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("value_id", ParamKind.U64),
    ),
)

# ERR_TARGET_029: Tied function results reached target-low lowering.
ERR_TARGET_029 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=29,
    severity=Severity.ERROR,
    summary="Tied function results reached target-low lowering.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': {tied_result_count} "
        "tied result(s) require explicit ABI ownership lowering"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("tied_result_count", ParamKind.U32),
    ),
)

# ERR_TARGET_030: Operation with regions reached target-low source lowering.
ERR_TARGET_030 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=30,
    severity=Severity.ERROR,
    summary="Operation with regions reached target-low source lowering.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': {region_count} nested "
        "region(s) must be lowered away before target-low source lowering"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("region_count", ParamKind.U32),
    ),
)

# ERR_TARGET_031: Target-low type constraint is not satisfied.
ERR_TARGET_031 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=31,
    severity=Severity.ERROR,
    summary="Target-low type constraint is not satisfied.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' type {actual_type} in '@{function_name}': "
        "type constraint '{type_constraint}' is not satisfied"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("type_constraint", ParamKind.STRING),
    ),
)

# ERR_TARGET_032: Target-low operation constraint is not satisfied.
ERR_TARGET_032 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=32,
    severity=Severity.ERROR,
    summary="Target-low operation constraint is not satisfied.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': operation constraint "
        "'{op_constraint}' is not satisfied"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("op_constraint", ParamKind.STRING),
    ),
)

# ERR_TARGET_033: Target-low policy has no source value type mapping.
ERR_TARGET_033 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=33,
    severity=Severity.ERROR,
    summary="Target-low policy has no source value type mapping.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' field '{field_name}' in '@{function_name}': "
        "source type {actual_type} has no target-low register mapping in the "
        "selected policy"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
    ),
)

# ERR_TARGET_034: Target branch lowering constraint is not satisfied.
ERR_TARGET_034 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=34,
    severity=Severity.ERROR,
    summary="Target branch lowering constraint is not satisfied.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': branch lowering "
        "constraint '{branch_constraint}' is not satisfied"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("branch_constraint", ParamKind.STRING),
    ),
)

# ERR_TARGET_035: Target branch condition type constraint is not satisfied.
ERR_TARGET_035 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=35,
    severity=Severity.ERROR,
    summary="Target branch condition type constraint is not satisfied.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' field 'condition' in '@{function_name}': "
        "type {actual_type} does not satisfy '{type_constraint}'"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("type_constraint", ParamKind.STRING),
    ),
)

# ERR_TARGET_036: Target has no projection for an emitter.
ERR_TARGET_036 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=36,
    severity=Severity.ERROR,
    summary="Target has no projection for an emitter.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "has no '{emitter_key}' projection for codegen format "
        "'{codegen_format}' and ABI '{abi_kind}'"
    ),
    params=(
        ErrorParam("target_key", ParamKind.STRING),
        ErrorParam("export_name", ParamKind.STRING),
        ErrorParam("config_key", ParamKind.STRING),
        ErrorParam("emitter_key", ParamKind.STRING),
        ErrorParam("codegen_format", ParamKind.STRING),
        ErrorParam("abi_kind", ParamKind.STRING),
    ),
    fix_hint=(
        "Select a target with a '{emitter_key}' projection or link a provider "
        "that projects this target record"
    ),
)

# ERR_TARGET_037: Target emitter preflight constraint failed.
ERR_TARGET_037 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=37,
    severity=Severity.ERROR,
    summary="Target emitter preflight constraint failed.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "cannot run emitter '{emitter_key}': legality code '{legality_code}' "
        "failed constraint '{constraint_key}' for subject '{subject_key}'"
    ),
    params=(
        ErrorParam("target_key", ParamKind.STRING),
        ErrorParam("export_name", ParamKind.STRING),
        ErrorParam("config_key", ParamKind.STRING),
        ErrorParam("emitter_key", ParamKind.STRING),
        ErrorParam("legality_code", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("subject_key", ParamKind.STRING),
    ),
)

# ERR_TARGET_038: Target emitter rejected an operation.
ERR_TARGET_038 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=38,
    severity=Severity.ERROR,
    summary="Target emitter rejected an operation.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "emitter '{emitter_key}' provider '{provider_name}' rejected "
        "'{op_name}': legality code '{legality_code}' failed constraint "
        "'{constraint_key}' for subject '{subject_key}'"
    ),
    params=(
        ErrorParam("target_key", ParamKind.STRING),
        ErrorParam("export_name", ParamKind.STRING),
        ErrorParam("config_key", ParamKind.STRING),
        ErrorParam("emitter_key", ParamKind.STRING),
        ErrorParam("provider_name", ParamKind.STRING),
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("legality_code", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
        ErrorParam("subject_key", ParamKind.STRING),
    ),
)

# ERR_TARGET_039: Matrix source contract did not satisfy target constraints.
ERR_TARGET_039 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=39,
    severity=Severity.ERROR,
    summary="Matrix source contract did not satisfy target constraints.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' matrix contract source '{source_contract}' in "
        "'@{function_name}': constraint '{matrix_constraint}' is not satisfied"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("source_contract", ParamKind.STRING),
        ErrorParam("matrix_constraint", ParamKind.STRING),
    ),
    fix_hint=(
        "Refine matrix fragment roles, shapes, schemas, numeric formats, and "
        "capability facts before target matrix lowering"
    ),
)

# ERR_TARGET_040: Low function call target does not match the caller target.
ERR_TARGET_040 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=40,
    severity=Severity.ERROR,
    summary="Low function call target does not match the caller target.",
    message=(
        "'{op_name}' field '{field_name}' calls a low function targeting "
        "'@{callee_target_name}' from an entry targeting '@{caller_target_name}'"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("callee_target_name", ParamKind.STRING),
        ErrorParam("caller_target_name", ParamKind.STRING),
    ),
    fix_hint="Call a low function owned by the same target as the enclosing entry.",
)

# ERR_TARGET_041: Low resource import kind conflicts with function ABI.
ERR_TARGET_041 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=41,
    severity=Severity.ERROR,
    summary="Low resource import kind conflicts with function ABI.",
    message=(
        "'{op_name}' field '{field_name}' imports {import_kind}, requiring "
        "ABI '{expected_abi}', but the enclosing function ABI is '{actual_abi}'"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("import_kind", ParamKind.STRING),
        ErrorParam("expected_abi", ParamKind.STRING),
        ErrorParam("actual_abi", ParamKind.STRING),
    ),
    fix_hint="Use a resource import kind accepted by the enclosing function ABI.",
)

# ERR_TARGET_042: Low register type has no target descriptor register class.
ERR_TARGET_042 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=42,
    severity=Severity.ERROR,
    summary="Low register type has no target descriptor register class.",
    message=(
        "low function '@{function_name}' {value_kind} '{value_name}' has "
        "type {actual_type}, whose register class is not defined by descriptor "
        "set '{descriptor_set}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("value_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("descriptor_set", ParamKind.STRING),
    ),
    fix_hint=(
        "Use a register class declared by descriptor set '{descriptor_set}' "
        "or select a target config whose descriptor set owns this ABI type"
    ),
)

# ERR_TARGET_043: Low ABI register unit count exceeds target descriptor class.
ERR_TARGET_043 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=43,
    severity=Severity.ERROR,
    summary="Low ABI register unit count exceeds target descriptor class.",
    message=(
        "low function '@{function_name}' {value_kind} '{value_name}' has "
        "type {actual_type}, requiring {unit_count} allocatable unit(s), but "
        "descriptor set '{descriptor_set}' provides only {allocatable_count}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("value_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("unit_count", ParamKind.U32),
        ErrorParam("descriptor_set", ParamKind.STRING),
        ErrorParam("allocatable_count", ParamKind.U32),
    ),
    fix_hint=(
        "Use a smaller ABI register value or select a descriptor set whose "
        "register class has enough allocatable units."
    ),
)

# ERR_TARGET_044: Low descriptor set is not available.
ERR_TARGET_044 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=44,
    severity=Severity.ERROR,
    summary="Low descriptor set is not available.",
    message=(
        "low function '@{function_name}' representation contract "
        "'{descriptor_set_key}' is not available in the descriptor registry"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("descriptor_set_key", ParamKind.STRING),
    ),
    fix_hint=(
        "Link the descriptor package named by '{descriptor_set_key}' before "
        "compiling this Low function"
    ),
)

# ERR_TARGET_045: Low descriptor is not available.
ERR_TARGET_045 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=45,
    severity=Severity.ERROR,
    summary="Low descriptor is not available.",
    message=(
        "low function '@{function_name}' uses descriptor '{opcode}', but "
        "descriptor set '{descriptor_set_key}' does not define it"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("opcode", ParamKind.STRING),
        ErrorParam("descriptor_set_key", ParamKind.STRING),
    ),
    fix_hint="Choose an opcode from descriptor set '{descriptor_set_key}' or "
    "select a target config with a descriptor set that defines '{opcode}'",
)

# ERR_TARGET_046: Low descriptor feature is not enabled.
ERR_TARGET_046 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=46,
    severity=Severity.ERROR,
    summary="Low descriptor feature is not enabled.",
    message=(
        "low function '@{function_name}' uses descriptor '{opcode}' from set "
        "'{descriptor_set_key}', but feature word {feature_word_index} is "
        "missing bits {missing_feature_bits}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("opcode", ParamKind.STRING),
        ErrorParam("descriptor_set_key", ParamKind.STRING),
        ErrorParam("feature_word_index", ParamKind.U32),
        ErrorParam("missing_feature_bits", ParamKind.U64),
    ),
    fix_hint="Enable the missing target feature bits or choose a descriptor "
    "legal for the selected target config",
)

# ERR_TARGET_047: Low descriptor immediate attribute is missing.
ERR_TARGET_047 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=47,
    severity=Severity.ERROR,
    summary="Low descriptor immediate attribute is missing.",
    message=(
        "low function '@{function_name}' descriptor '{opcode}' requires "
        "immediate attribute '{immediate_name}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("opcode", ParamKind.STRING),
        ErrorParam("immediate_name", ParamKind.STRING),
    ),
    fix_hint="Provide attribute '{immediate_name}' in the low packet attrs "
    "for descriptor '{opcode}'",
)

# ERR_TARGET_048: Low descriptor immediate attribute is not declared.
ERR_TARGET_048 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=48,
    severity=Severity.ERROR,
    summary="Low descriptor immediate attribute is not declared.",
    message=(
        "low function '@{function_name}' descriptor '{opcode}' has "
        "attribute '{attr_name}', but the descriptor declares no such "
        "immediate"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("opcode", ParamKind.STRING),
        ErrorParam("attr_name", ParamKind.STRING),
    ),
    fix_hint="Remove attribute '{attr_name}' or add a descriptor immediate "
    "row that owns it",
)

# ERR_TARGET_049: Low descriptor immediate attribute kind is invalid.
ERR_TARGET_049 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=49,
    severity=Severity.ERROR,
    summary="Low descriptor immediate attribute kind is invalid.",
    message=(
        "low function '@{function_name}' descriptor '{opcode}' immediate "
        "'{immediate_name}' has attribute kind {actual_kind}, expected "
        "{expected_kind}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("opcode", ParamKind.STRING),
        ErrorParam("immediate_name", ParamKind.STRING),
        ErrorParam("actual_kind", ParamKind.U32),
        ErrorParam("expected_kind", ParamKind.STRING),
    ),
    fix_hint="Encode immediate '{immediate_name}' using {expected_kind}",
)

# ERR_TARGET_050: Target contract requires stronger source memory alignment.
ERR_TARGET_050 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=50,
    severity=Severity.ERROR,
    summary="Target contract requires stronger source memory alignment.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' source memory access in '@{function_name}': "
        "access to {value_type} requires {required_alignment}-byte alignment, "
        "but source facts prove {known_alignment}-byte alignment"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("value_type", ParamKind.TYPE),
        ErrorParam("required_alignment", ParamKind.U32),
        ErrorParam("known_alignment", ParamKind.U32),
    ),
)

# ERR_TARGET_051: Function workgroup storage use exceeds target limit.
ERR_TARGET_051 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=51,
    severity=Severity.ERROR,
    summary="Function workgroup storage use exceeds target limit.",
    message=(
        "function '@{function_name}' target '@{target_name}' reserves "
        "{reserved_bytes} byte(s) of workgroup storage, exceeding target limit "
        "{limit_bytes}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("reserved_bytes", ParamKind.U64),
        ErrorParam("limit_bytes", ParamKind.U64),
    ),
    fix_hint=(
        "Reduce workgroup storage reservations or select a target profile with "
        "a larger workgroup storage limit."
    ),
)

# ERR_TARGET_052: Function target conflicts with specialization target.
ERR_TARGET_052 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=52,
    severity=Severity.ERROR,
    summary="Function target conflicts with specialization target.",
    message=(
        "function '@{function_name}' target record '@{authored_target_name}' "
        "is incompatible with specialization target '{specialization_target_name}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("authored_target_name", ParamKind.STRING),
        ErrorParam("specialization_target_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Specialize this function to a compatible target or revise its authored "
        "target requirement."
    ),
)

# ERR_TARGET_053: Target emitter has no low descriptor mapping.
ERR_TARGET_053 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=53,
    severity=Severity.ERROR,
    summary="Target emitter has no low descriptor mapping.",
    message=(
        "low function '@{function_name}' descriptor '{opcode}' from set "
        "'{descriptor_set_key}' has no emitter mapping for '{emitter_key}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("opcode", ParamKind.STRING),
        ErrorParam("descriptor_set_key", ParamKind.STRING),
        ErrorParam("emitter_key", ParamKind.STRING),
    ),
    fix_hint=(
        "Select a descriptor supported by '{emitter_key}' or add an emitter "
        "mapping for '{opcode}'"
    ),
)

# ERR_TARGET_054: Target emitter cannot represent a low function shape.
ERR_TARGET_054 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=54,
    severity=Severity.ERROR,
    summary="Target emitter cannot represent a low function shape.",
    message=(
        "low function '@{function_name}' cannot be emitted by "
        "'{emitter_key}': {subject_kind} count is {actual_count}, expected "
        "{expected_count}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("emitter_key", ParamKind.STRING),
        ErrorParam("subject_kind", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
)

# ERR_TARGET_055: Target emitter cannot represent a low descriptor set.
ERR_TARGET_055 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=55,
    severity=Severity.ERROR,
    summary="Target emitter cannot represent a low descriptor set.",
    message=(
        "low function '@{function_name}' descriptor set "
        "'{descriptor_set_key}' cannot be emitted by '{emitter_key}', "
        "expected '{expected_descriptor_set_key}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("descriptor_set_key", ParamKind.STRING),
        ErrorParam("emitter_key", ParamKind.STRING),
        ErrorParam("expected_descriptor_set_key", ParamKind.STRING),
    ),
)

# ERR_TARGET_056: Target emitter cannot represent a low value type.
ERR_TARGET_056 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=56,
    severity=Severity.ERROR,
    summary="Target emitter cannot represent a low value type.",
    message=(
        "low function '@{function_name}' cannot emit {value_kind} "
        "'{value_name}' with type {actual_type} through '{emitter_key}', "
        "expected '{expected_constraint}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("value_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("emitter_key", ParamKind.STRING),
        ErrorParam("expected_constraint", ParamKind.STRING),
    ),
)

# ERR_TARGET_057: Low type-changing tied result requires materialization.
ERR_TARGET_057 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=57,
    severity=Severity.ERROR,
    summary="Low type-changing tied result requires materialization.",
    message=(
        "low function '@{function_name}' op '{op_name}' ties result "
        "{result_index} with type {result_type} to operand {operand_index} "
        "with type {operand_type}, requiring explicit materialization before "
        "target-low allocation"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("result_index", ParamKind.U32),
        ErrorParam("result_type", ParamKind.TYPE),
        ErrorParam("operand_index", ParamKind.U32),
        ErrorParam("operand_type", ParamKind.TYPE),
    ),
    fix_hint=(
        "Insert explicit low operations that materialize the representation "
        "change instead of relying on tied-result storage reuse."
    ),
)

# ERR_TARGET_058: Kernel topology range assume excludes live invocations.
ERR_TARGET_058 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=58,
    severity=Severity.ERROR,
    summary="Kernel topology range assume excludes live invocations.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': {value_kind} {axis} "
        "has selected topology range [{required_min}, {required_max}] but "
        "the range assume requires [{assumed_min}, {assumed_max}]"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("axis", ParamKind.STRING),
        ErrorParam("required_min", ParamKind.I64),
        ErrorParam("required_max", ParamKind.I64),
        ErrorParam("assumed_min", ParamKind.I64),
        ErrorParam("assumed_max", ParamKind.I64),
    ),
    fix_hint=(
        "Guard the use before narrowing the topology value, widen the range, "
        "select a matching workgroup or subgroup size, or use the topology op "
        "matching the intended lane domain."
    ),
)

# ERR_TARGET_059: Assume predicate contradicts known value range.
ERR_TARGET_059 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=59,
    severity=Severity.ERROR,
    summary="Assume predicate contradicts known value range.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': predicate "
        "'{predicate_name}' on '{value_name}' requires range "
        "[{required_min}, {required_max}] but known facts prove range "
        "[{known_min}, {known_max}]"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("predicate_name", ParamKind.STRING),
        ErrorParam("value_name", ParamKind.STRING),
        ErrorParam("required_min", ParamKind.I64),
        ErrorParam("required_max", ParamKind.I64),
        ErrorParam("known_min", ParamKind.I64),
        ErrorParam("known_max", ParamKind.I64),
    ),
    fix_hint=(
        "Remove the impossible assume, widen the predicate, or guard the "
        "assume so only values satisfying the predicate can reach it."
    ),
)

# ERR_TARGET_060: Assume predicate contradicts exact integer facts.
ERR_TARGET_060 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=60,
    severity=Severity.ERROR,
    summary="Assume predicate contradicts exact integer facts.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': predicate "
        "'{predicate_name}' on '{value_name}' cannot be satisfied by exact "
        "integer value {known_value}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("predicate_name", ParamKind.STRING),
        ErrorParam("value_name", ParamKind.STRING),
        ErrorParam("known_value", ParamKind.I64),
    ),
    fix_hint=(
        "Remove the impossible assume, change the exact value, or guard the "
        "assume so only values satisfying the predicate can reach it."
    ),
)

# ERR_TARGET_061: Assume predicate contradicts exact floating-point facts.
ERR_TARGET_061 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=61,
    severity=Severity.ERROR,
    summary="Assume predicate contradicts exact floating-point facts.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': predicate "
        "'{predicate_name}' on '{value_name}' cannot be satisfied by exact "
        "floating-point class '{value_class}'"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("predicate_name", ParamKind.STRING),
        ErrorParam("value_name", ParamKind.STRING),
        ErrorParam("value_class", ParamKind.STRING),
    ),
    fix_hint=(
        "Remove the impossible assume, change the exact value, or guard the "
        "assume so only values satisfying the predicate can reach it."
    ),
)

# ERR_TARGET_062: Workgroup-cluster size is not statically resolved.
ERR_TARGET_062 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=62,
    severity=Severity.ERROR,
    summary="Workgroup-cluster size is not statically resolved.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': every cluster_size "
        "dimension must resolve to an exact positive u32 after configuration "
        "specialization"
    ),
    params=_TARGET_CONTEXT_PARAMS,
    fix_hint=(
        "Select each cluster_size dimension from target-specific exact values; "
        "use 1x1x1 for an ordinary non-clustered launch"
    ),
)

# ERR_TARGET_063: Workgroup-cluster size product exceeds the launch contract.
ERR_TARGET_063 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=63,
    severity=Severity.ERROR,
    summary="Workgroup-cluster size product exceeds the launch contract.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': cluster_size "
        "{cluster_size_x}x{cluster_size_y}x{cluster_size_z} has a flat size "
        "that does not fit u32"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("cluster_size_x", ParamKind.U32),
        ErrorParam("cluster_size_y", ParamKind.U32),
        ErrorParam("cluster_size_z", ParamKind.U32),
    ),
    fix_hint="Reduce the cluster dimensions so their product fits u32",
)

# ERR_TARGET_064: Static workgroup grid is not divisible by its cluster shape.
ERR_TARGET_064 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=64,
    severity=Severity.ERROR,
    summary="Static workgroup grid is not divisible by its cluster shape.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': workgroup_count "
        "{workgroup_count} along {axis} is not divisible by cluster_size "
        "{cluster_size}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("axis", ParamKind.STRING),
        ErrorParam("workgroup_count", ParamKind.U32),
        ErrorParam("cluster_size", ParamKind.U32),
    ),
    fix_hint=(
        "Choose a cluster dimension that exactly divides the corresponding "
        "static workgroup count"
    ),
)

# ERR_TARGET_065: Low representation contract is not supported by target.
ERR_TARGET_065 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=65,
    severity=Severity.ERROR,
    summary="Low representation contract is not supported by target.",
    message=(
        "low function '@{function_name}' representation contract "
        "'{representation_contract}' cannot represent target "
        "'{target_name}' native contract '{target_contract}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("representation_contract", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("target_contract", ParamKind.STRING),
    ),
    fix_hint=(
        "Use a representation contract generated for '{target_contract}' or "
        "a portable contract that includes it"
    ),
)

# ERR_TARGET_066: Typed register carrier transform has no semantic relation.
ERR_TARGET_066 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=66,
    severity=Severity.ERROR,
    summary="Typed register carrier transform has no semantic relation.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': generic lowering cannot "
        "change typed register {actual_type} from {source_unit_count} to "
        "{result_unit_count} carrier units without a target-defined value "
        "relation"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("source_unit_count", ParamKind.U32),
        ErrorParam("result_unit_count", ParamKind.U32),
    ),
    fix_hint=(
        "Select a target-specific lowering operation that explicitly produces "
        "the desired semantic type"
    ),
)

# ERR_TARGET_067: Provider target condition contains a non-identity field.
ERR_TARGET_067 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=67,
    severity=Severity.ERROR,
    summary="Provider target condition contains a non-identity field.",
    message=(
        "function provider '@{provider_name}' uses target '@{target_name}' as "
        "an identity condition, but that target authors non-identity field "
        "'{field_name}'"
    ),
    params=(
        ErrorParam("provider_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("field_name", ParamKind.STRING),
    ),
)

# ERR_TARGET_068: Function has an invalid target condition.
ERR_TARGET_068 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=68,
    severity=Severity.ERROR,
    summary="Function has an invalid target condition.",
    message=(
        "function '@{function_name}' has invalid target condition "
        "{condition_index}: {reason}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("condition_index", ParamKind.U32),
        ErrorParam("reason", ParamKind.STRING),
    ),
)

# ERR_TARGET_069: Externally reachable function needs multiple target versions.
ERR_TARGET_069 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=69,
    severity=Severity.ERROR,
    summary="Externally reachable function needs multiple target versions.",
    message=(
        "function '@{function_name}' is reachable under more than one "
        "invocation target context and cannot be implicitly cloned because "
        "it is externally reachable"
    ),
    params=(ErrorParam("function_name", ParamKind.STRING),),
    fix_hint=(
        "Request an explicit exported version for each target context or make "
        "the callable module-internal."
    ),
)

# ERR_TARGET_070: Compile-time query remains unresolved.
ERR_TARGET_070 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=70,
    severity=Severity.ERROR,
    summary="Compile-time query remains unresolved.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "cannot lower unresolved compile-time query '{op_name}' in "
        "'@{function_name}'"
    ),
    params=_TARGET_CONTEXT_PARAMS,
    fix_hint=(
        "Provide static, configuration, or target facts that resolve "
        "'{op_name}' and canonicalize the result before target-low lowering"
    ),
)

# ERR_TARGET_071: Partitioning operation cannot carry a reference register.
ERR_TARGET_071 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=71,
    severity=Severity.ERROR,
    summary="Partitioning operation cannot carry a reference register.",
    message=(
        "low function '@{function_name}' uses partitioning operation "
        "'{op_name}' with reference register type {actual_type}"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
    ),
    fix_hint=(
        "Use low.move to transfer the complete handle or low.copy to duplicate "
        "it; managed handles cannot be sliced or concatenated"
    ),
)

# ERR_TARGET_072: Low invocation violates the target call policy.
ERR_TARGET_072 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=72,
    severity=Severity.ERROR,
    summary="Low invocation violates the target call policy.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': low helper "
        "'@{callee_name}' does not satisfy the call policy because {reason}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("reason", ParamKind.STRING),
    ),
    fix_hint=(
        "Use a compatible module-local low.func.def and inline it before "
        "target emission when the selected target has no direct Low call ABI"
    ),
)

# ERR_TARGET_073: Low invocation signature count does not match the helper.
ERR_TARGET_073 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=73,
    severity=Severity.ERROR,
    summary="Low invocation signature count does not match the helper.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': low helper "
        "'@{callee_name}' expects {expected_count} {value_kind}(s), but the "
        "invocation has {actual_count}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("actual_count", ParamKind.U32),
        ErrorParam("expected_count", ParamKind.U32),
    ),
    fix_hint=(
        "Match the low.invoke operand and result counts to the low helper signature"
    ),
)

# ERR_TARGET_074: Low invocation value does not match the helper register ABI.
ERR_TARGET_074 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=74,
    severity=Severity.ERROR,
    summary="Low invocation value does not match the helper register ABI.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': mapped {value_kind} "
        "type {actual_type} does not match low helper '@{callee_name}' "
        "register type {expected_type}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("value_kind", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("expected_type", ParamKind.TYPE),
    ),
    fix_hint=(
        "Match the helper register signature; argument carrier conversions "
        "require source facts proving a supported lossless conversion"
    ),
)

# ERR_TARGET_075: Low invocation representation cannot encode caller target.
ERR_TARGET_075 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=75,
    severity=Severity.ERROR,
    summary="Low invocation representation cannot encode caller target.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': low helper "
        "'@{callee_name}' uses representation contract "
        "'{callee_contract}', which cannot represent caller target contract "
        "'{caller_target_contract}'"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("callee_contract", ParamKind.STRING),
        ErrorParam("caller_target_contract", ParamKind.STRING),
    ),
    fix_hint=(
        "Use a portable representation contract that includes the caller "
        "target, or select a compatible helper"
    ),
)

# ERR_TARGET_076: Low invocation target requirement is not satisfied.
ERR_TARGET_076 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=76,
    severity=Severity.ERROR,
    summary="Low invocation target requirement is not satisfied.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': low helper "
        "'@{callee_name}' requires target '{callee_target}', which caller "
        "target '{caller_target}' does not satisfy"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("callee_target", ParamKind.STRING),
        ErrorParam("caller_target", ParamKind.STRING),
    ),
    fix_hint=(
        "Select a low helper authored for the caller target or for a generic "
        "target satisfied by the caller"
    ),
)

# ERR_TARGET_078: Low invocation helper precondition is not proven.
ERR_TARGET_078 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=78,
    severity=Severity.ERROR,
    summary="Low invocation helper precondition is not proven.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': low helper "
        "'@{callee_name}' precondition {predicate_index} '{predicate_kind}' "
        "is {proof_result} from caller facts"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("predicate_index", ParamKind.U32),
        ErrorParam("predicate_kind", ParamKind.STRING),
        ErrorParam("proof_result", ParamKind.STRING),
    ),
    fix_hint=(
        "Establish the required fact in the maintained source contract or use "
        "a helper whose preconditions follow from the caller facts"
    ),
)

# ERR_TARGET_079: Symbolic descriptor reference uses the wrong representation.
ERR_TARGET_079 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=79,
    severity=Severity.ERROR,
    summary="Symbolic descriptor reference uses the wrong representation.",
    message=(
        "low function '@{function_name}' descriptor '{descriptor_key}' field "
        "'{immediate_name}' must reference a function using representation "
        "'{expected_contract}', but '@{symbol_name}' uses "
        "'{actual_contract}'"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("descriptor_key", ParamKind.STRING),
        ErrorParam("immediate_name", ParamKind.STRING),
        ErrorParam("symbol_name", ParamKind.STRING),
        ErrorParam("actual_contract", ParamKind.STRING),
        ErrorParam("expected_contract", ParamKind.STRING),
    ),
    fix_hint=(
        "Reference a function with the representation required by the descriptor field."
    ),
)

# ERR_TARGET_080: Function storage byte length has no finite non-negative bound.
ERR_TARGET_080 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=80,
    severity=Severity.ERROR,
    summary="Function storage byte length has no finite non-negative bound.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': {storage_space} function "
        "storage byte length '{byte_length_value}' must have a finite non-negative "
        "compile-time maximum"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("storage_space", ParamKind.STRING),
        ErrorParam("byte_length_value", ParamKind.STRING),
    ),
    fix_hint=(
        "Constrain '{byte_length_value}' with a finite non-negative range or "
        "specialize it before target-low lowering."
    ),
)

# ERR_TARGET_081: Target lowering loses volatile memory semantics.
ERR_TARGET_081 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=81,
    severity=Severity.ERROR,
    summary="Target lowering loses volatile memory semantics.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "selected a lowering for volatile memory operation '{op_name}' in "
        "'@{function_name}' that cannot preserve its per-access semantics"
    ),
    params=_TARGET_CONTEXT_PARAMS,
    fix_hint=(
        "The selected lowering must carry the source memory-access flags onto "
        "every physical memory access it emits."
    ),
)

# ERR_TARGET_089: Target representation requires structured control flow.
ERR_TARGET_089 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=89,
    severity=Severity.ERROR,
    summary="Target representation requires structured control flow.",
    message=(
        "target representation '{descriptor_set}' requires structured control "
        "flow in '@{function_name}'; '{op_name}' has an explicit CFG body"
    ),
    params=(
        ErrorParam("descriptor_set", ParamKind.STRING),
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("op_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Express control flow with scf.if, scf.for, or scf.while before "
        "lowering to this target; authored Low uses the corresponding low.scf ops."
    ),
)

# ERR_TARGET_090: Unsupported memory access modifier on a Low packet.
ERR_TARGET_090 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=90,
    severity=Severity.ERROR,
    summary="Unsupported memory access modifier on a Low packet.",
    message=(
        "Low instruction '{descriptor}' in '@{function_name}' does not support "
        "the requested memory access modifiers"
    ),
    params=(
        ErrorParam("descriptor", ParamKind.STRING),
        ErrorParam("function_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Memory access modifiers require a descriptor-backed read or write. "
        "The non_temporal modifier also requires a matching instruction control."
    ),
)

# ERR_TARGET_091: Returning paths have no common native result carrier.
ERR_TARGET_091 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=91,
    severity=Severity.ERROR,
    summary="Returning paths have no common native result carrier.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': "
        "result {result_index} of type {source_type} cannot join native "
        "carriers {previous_type} and {incoming_type}"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("result_index", ParamKind.U32),
        ErrorParam("source_type", ParamKind.TYPE),
        ErrorParam("previous_type", ParamKind.TYPE),
        ErrorParam("incoming_type", ParamKind.TYPE),
    ),
    fix_hint="Convert returning values to a representation supported on every path.",
)

# ERR_TARGET_092: Function storage cannot preserve live allocation instances.
ERR_TARGET_092 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=92,
    severity=Severity.ERROR,
    summary="Function storage cannot preserve live allocation instances.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' in '@{function_name}': cannot prove earlier "
        "instances of allocation '{allocation_value}' are no longer accessible "
        "when it executes again; the selected lowering requires one fixed slot"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("allocation_value", ParamKind.STRING),
    ),
    fix_hint=(
        "Complete every use, including asynchronous transfers, before the "
        "allocation executes again, or use distinct roots for overlapping lifetimes. "
        "Shared storage also requires a workgroup rendezvous before reuse."
    ),
)

# ERR_TARGET_093: Target execution profile cannot transport invocation results.
ERR_TARGET_093 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=93,
    severity=Severity.ERROR,
    summary="Target execution profile cannot transport invocation results.",
    message=(
        "target execution profile '{profile}' cannot transport "
        "{result_count} result(s) from the scenario subject"
    ),
    params=(
        ErrorParam("profile", ParamKind.STRING),
        ErrorParam("result_count", ParamKind.U32),
    ),
    fix_hint=(
        "Use a resultless subject with explicit output storage or implement "
        "result transport for '{profile}'."
    ),
)

# ERR_TARGET_094: Ownership tie conflicts with a physical input/result tie.
ERR_TARGET_094 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=94,
    severity=Severity.ERROR,
    summary="Ownership tie conflicts with a physical input/result tie.",
    message=(
        "'{op_name}' result {result_index} is tied to operand {operand_index}, "
        "but its physical input/result constraint requires operand "
        "{required_operand_index}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("result_index", ParamKind.U32),
        ErrorParam("operand_index", ParamKind.U32),
        ErrorParam("required_operand_index", ParamKind.U32),
    ),
    fix_hint=(
        "Tie the result to its required input or give it an independent result type."
    ),
)

# ERR_TARGET_095: Target representation lacks the requested schedule model.
ERR_TARGET_095 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=95,
    severity=Severity.ERROR,
    summary="Target representation lacks the requested schedule model.",
    message=(
        "target '{target_name}' requests machine schedule model "
        "identity {schedule_model_id} for '@{function_name}', but representation "
        "'{descriptor_set}' does not provide it"
    ),
    params=(
        ErrorParam("target_name", ParamKind.STRING),
        ErrorParam("schedule_model_id", ParamKind.U64),
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("descriptor_set", ParamKind.STRING),
    ),
    fix_hint=(
        "Select a machine schedule model provided by '{descriptor_set}' or "
        "use a representation that provides the requested model identity."
    ),
)

ERR_TARGET_096 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=96,
    severity=Severity.ERROR,
    summary="Function storage layout exceeds its address space.",
    message=(
        "{storage_space} storage layout in '@{function_name}' exceeds the "
        "64-bit byte address space"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("storage_space", ParamKind.STRING),
    ),
)

ERR_TARGET_097 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=97,
    severity=Severity.ERROR,
    summary="Borrowed call range is not representable.",
    message="'{op_name}' cannot pass {actual_type} as a borrowed range: {reason}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("reason", ParamKind.STRING),
    ),
)

ERR_TARGET_098 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=98,
    severity=Severity.ERROR,
    summary="Vector type does not match a bounded target rule.",
    message=(
        "target '{target_key}' export '{export_name}' config '{config_key}' "
        "rejected '{op_name}' field '{field_name}' in '@{function_name}': "
        "received {actual_type}. The candidate rule requires {expected_type} "
        "with {extent} in [{minimum}, {maximum}]"
    ),
    params=(
        *_TARGET_CONTEXT_PARAMS,
        ErrorParam("field_name", ParamKind.STRING),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("expected_type", ParamKind.STRING),
        ErrorParam("extent", ParamKind.STRING),
        ErrorParam("minimum", ParamKind.U64),
        ErrorParam("maximum", ParamKind.U64),
    ),
)

# ERR_TARGET_099: Callable target requirement is unsupported.
ERR_TARGET_099 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=99,
    severity=Severity.ERROR,
    summary="Callable target requirement is unsupported.",
    message=(
        "callable '@{function_name}' requires target condition "
        "'{condition_name}', but target '{target_name}' does not satisfy it"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("condition_name", ParamKind.STRING),
        ErrorParam("target_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Use a requirement satisfied by the effective target or choose an "
        "execution-root target that can select the required mode."
    ),
)

# ERR_TARGET_100: Low descriptor ordinal is not available.
ERR_TARGET_100 = ErrorDef(
    domain=ErrorDomain.TARGET,
    code=100,
    severity=Severity.ERROR,
    summary="Low descriptor ordinal is not available.",
    message=(
        "low function '@{function_name}' uses descriptor ordinal "
        "{descriptor_ordinal}, but descriptor set '{descriptor_set}' does not "
        "define it"
    ),
    params=(
        ErrorParam("function_name", ParamKind.STRING),
        ErrorParam("descriptor_ordinal", ParamKind.U32),
        ErrorParam("descriptor_set", ParamKind.STRING),
    ),
    fix_hint=("Select a descriptor defined by descriptor set '{descriptor_set}'."),
)

ALL_TARGET_ERRORS = (
    ERR_TARGET_001,
    ERR_TARGET_002,
    ERR_TARGET_003,
    ERR_TARGET_004,
    ERR_TARGET_005,
    ERR_TARGET_006,
    ERR_TARGET_007,
    ERR_TARGET_008,
    ERR_TARGET_009,
    ERR_TARGET_010,
    ERR_TARGET_011,
    ERR_TARGET_012,
    ERR_TARGET_021,
    ERR_TARGET_022,
    ERR_TARGET_023,
    ERR_TARGET_024,
    ERR_TARGET_025,
    ERR_TARGET_026,
    ERR_TARGET_027,
    ERR_TARGET_029,
    ERR_TARGET_030,
    ERR_TARGET_031,
    ERR_TARGET_032,
    ERR_TARGET_033,
    ERR_TARGET_034,
    ERR_TARGET_035,
    ERR_TARGET_036,
    ERR_TARGET_037,
    ERR_TARGET_038,
    ERR_TARGET_039,
    ERR_TARGET_040,
    ERR_TARGET_041,
    ERR_TARGET_042,
    ERR_TARGET_043,
    ERR_TARGET_044,
    ERR_TARGET_045,
    ERR_TARGET_046,
    ERR_TARGET_047,
    ERR_TARGET_048,
    ERR_TARGET_049,
    ERR_TARGET_050,
    ERR_TARGET_051,
    ERR_TARGET_052,
    ERR_TARGET_053,
    ERR_TARGET_054,
    ERR_TARGET_055,
    ERR_TARGET_056,
    ERR_TARGET_057,
    ERR_TARGET_058,
    ERR_TARGET_059,
    ERR_TARGET_060,
    ERR_TARGET_061,
    ERR_TARGET_062,
    ERR_TARGET_063,
    ERR_TARGET_064,
    ERR_TARGET_065,
    ERR_TARGET_066,
    ERR_TARGET_067,
    ERR_TARGET_068,
    ERR_TARGET_069,
    ERR_TARGET_070,
    ERR_TARGET_071,
    ERR_TARGET_072,
    ERR_TARGET_073,
    ERR_TARGET_074,
    ERR_TARGET_075,
    ERR_TARGET_076,
    ERR_TARGET_078,
    ERR_TARGET_079,
    ERR_TARGET_080,
    ERR_TARGET_081,
    ERR_TARGET_089,
    ERR_TARGET_090,
    ERR_TARGET_091,
    ERR_TARGET_092,
    ERR_TARGET_093,
    ERR_TARGET_094,
    ERR_TARGET_095,
    ERR_TARGET_096,
    ERR_TARGET_097,
    ERR_TARGET_098,
    ERR_TARGET_099,
    ERR_TARGET_100,
)
