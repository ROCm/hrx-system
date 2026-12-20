// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/pass/builtin_registry.h"

#include <stdint.h>

#include "loom/codegen/low/pipeline/pass_environment.h"
#include "loom/codegen/low/transforms/allocation.h"
#include "loom/codegen/low/transforms/borrow_lifetime.h"
#include "loom/codegen/low/transforms/cfg_tuple_decomposition.h"
#include "loom/codegen/low/transforms/cse.h"
#include "loom/codegen/low/transforms/dce.h"
#include "loom/codegen/low/transforms/operand_forms.h"
#include "loom/codegen/low/transforms/pipeline/source_to_low.h"
#include "loom/codegen/low/transforms/pipeline/target_legalize.h"
#include "loom/codegen/low/transforms/verification.h"
#include "loom/sanitizer/materialize_assertions.h"
#include "loom/sanitizer/pipeline_passes.h"
#include "loom/sanitizer/race_insertion.h"
#include "loom/target/callgraph_specialization.h"
#include "loom/target/pass_environment.h"
#include "loom/target/pass_requirements.h"
#include "loom/transforms/boundary/predicate_lifetimes.h"
#include "loom/transforms/boundary/projection.h"
#include "loom/transforms/buffer/materialize.h"
#include "loom/transforms/cfg/branch_fusion.h"
#include "loom/transforms/cfg/branch_sink.h"
#include "loom/transforms/cfg/cfg_converge.h"
#include "loom/transforms/cfg/cfg_simplify.h"
#include "loom/transforms/cleanup/canonicalize.h"
#include "loom/transforms/cleanup/cse.h"
#include "loom/transforms/cleanup/dce.h"
#include "loom/transforms/cleanup/pass_environment.h"
#include "loom/transforms/cleanup/pass_requirements.h"
#include "loom/transforms/cleanup/strip_hints.h"
#include "loom/transforms/encoding/layout_transport.h"
#include "loom/transforms/func/errors.h"
#include "loom/transforms/func/locations.h"
#include "loom/transforms/kernel/kernel_resources.h"
#include "loom/transforms/kernel/kernel_synchronization_legality.h"
#include "loom/transforms/kernel/promote_private_fragments.h"
#include "loom/transforms/kernel/stage_loop_carried_fragments.h"
#include "loom/transforms/loop/licm.h"
#include "loom/transforms/loop/loop_fusion.h"
#include "loom/transforms/math/legalize.h"
#include "loom/transforms/math/source_functions.h"
#include "loom/transforms/ownership/ownership_lifetime.h"
#include "loom/transforms/pipeline/outline.h"
#include "loom/transforms/pipeline/workgroup.h"
#include "loom/transforms/scf/scf_pipeline.h"
#include "loom/transforms/scf/scf_to_cfg.h"
#include "loom/transforms/scf/scf_unroll.h"
#include "loom/transforms/symbol/inline_callables.h"
#include "loom/transforms/symbol/refine_boundaries.h"
#include "loom/transforms/symbol/symbol_dce.h"
#include "loom/transforms/symbol/template_selection.h"
#include "loom/transforms/vector/bank_sroa.h"
#include "loom/transforms/vector/memory_footprint.h"
#include "loom/transforms/vector/sink_single_use_reads.h"
#include "loom/transforms/vector/to_scalar.h"
#include "loom/transforms/view/boundary_transport.h"
#include "loom/transforms/view/linearize_view_accesses.h"
#include "loom/transforms/view/transport.h"

static const loom_pass_option_schema_t kCanonicalizeOptionSchema[] = {
    {
        .name = IREE_SVL("max-iterations"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 1,
        .maximum_uint32 = UINT32_MAX,
    },
};

static const loom_pass_option_schema_t kMathLegalizeOptionSchema[] = {
    {
        .name = IREE_SVL("max-iterations"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 1,
        .maximum_uint32 = UINT32_MAX,
    },
};

static const loom_pass_option_enum_value_t kInlineCallablesPolicyValues[] = {
    {.value = IREE_SVL("authored")},
    {.value = IREE_SVL("target")},
};

static const loom_pass_option_enum_value_t kInlineCallablesStageValues[] = {
    {.value = IREE_SVL("complete")},
    {.value = IREE_SVL("prepare")},
    {.value = IREE_SVL("resume")},
};

static const loom_pass_option_schema_t kInlineCallablesOptionSchema[] = {
    {
        .name = IREE_SVL("budget"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 0,
        .maximum_uint32 = UINT32_MAX,
    },
    {
        .name = IREE_SVL("hot-budget"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 0,
        .maximum_uint32 = UINT32_MAX,
    },
    {
        .name = IREE_SVL("policy"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kInlineCallablesPolicyValues,
        .enum_value_count = IREE_ARRAYSIZE(kInlineCallablesPolicyValues),
    },
    {
        .name = IREE_SVL("stage"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kInlineCallablesStageValues,
        .enum_value_count = IREE_ARRAYSIZE(kInlineCallablesStageValues),
    },
};

static const loom_pass_option_enum_value_t
    kLowMaterializeAllocationDiagnosticsValues[] = {
        {.value = IREE_SVL("none")},
        {.value = IREE_SVL("spills")},
};

static const loom_pass_option_schema_t kLowMaterializeAllocationOptionSchema[] =
    {
        {
            .name = IREE_SVL("budgets"),
            .kind = LOOM_PASS_OPTION_SCHEMA_STRING,
        },
        {
            .name = IREE_SVL("diagnostics"),
            .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
            .enum_values = kLowMaterializeAllocationDiagnosticsValues,
            .enum_value_count =
                IREE_ARRAYSIZE(kLowMaterializeAllocationDiagnosticsValues),
        },
        {
            .name = IREE_SVL("spill-storage-spaces"),
            .kind = LOOM_PASS_OPTION_SCHEMA_STRING,
        },
};

static const loom_pass_requirement_def_t kLowDescriptorRegistryRequirements[] =
    {
        {
            .capability_type = &loom_low_pass_capability_type,
            .key = IREE_SVL(
                LOOM_LOW_PASS_REQUIREMENT_TARGET_LOW_DESCRIPTOR_REGISTRY),
            .description =
                IREE_SVL("Requires a pass environment target-low descriptor "
                         "registry."),
        },
};

static const loom_pass_option_enum_value_t
    kLowSelectOperandFormsDiagnosticsValues[] = {
        {.value = IREE_SVL("none")},
        {.value = IREE_SVL("operand-forms")},
};

static const loom_pass_option_schema_t kLowSelectOperandFormsOptionSchema[] = {
    {
        .name = IREE_SVL("diagnostics"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowSelectOperandFormsDiagnosticsValues,
        .enum_value_count =
            IREE_ARRAYSIZE(kLowSelectOperandFormsDiagnosticsValues),
    },
};

static const loom_pass_option_enum_value_t kLowSourceToLowDiagnosticsValues[] =
    {
        {.value = IREE_SVL("all")},
        {.value = IREE_SVL("memory")},
        {.value = IREE_SVL("none")},
        {.value = IREE_SVL("operand-forms")},
};

static const loom_pass_option_enum_value_t kLowSourceToLowControlFlowValues[] =
    {
        {.value = IREE_SVL("cfg")},
        {.value = IREE_SVL("structured-low")},
};

static const loom_pass_option_enum_value_t
    kLowSourceToLowSanitizerReportingValues[] = {
        {.value = IREE_SVL("default")},
        {.value = IREE_SVL("report-only")},
        {.value = IREE_SVL("trap")},
};

static const loom_pass_option_schema_t kLowSourceToLowOptionSchema[] = {
    {
        .name = IREE_SVL("control-flow"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowSourceToLowControlFlowValues,
        .enum_value_count = IREE_ARRAYSIZE(kLowSourceToLowControlFlowValues),
    },
    {
        .name = IREE_SVL("diagnostics"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowSourceToLowDiagnosticsValues,
        .enum_value_count = IREE_ARRAYSIZE(kLowSourceToLowDiagnosticsValues),
    },
    {
        .name = IREE_SVL("max-errors"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 0,
        .maximum_uint32 = UINT32_MAX,
    },
    {
        .name = IREE_SVL("sanitizer-reporting"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowSourceToLowSanitizerReportingValues,
        .enum_value_count =
            IREE_ARRAYSIZE(kLowSourceToLowSanitizerReportingValues),
    },
};

static const loom_pass_requirement_def_t kLowSourceToLowRequirements[] = {
    {
        .capability_type = &loom_low_pass_capability_type,
        .key =
            IREE_SVL(LOOM_LOW_PASS_REQUIREMENT_TARGET_LOW_DESCRIPTOR_REGISTRY),
        .description =
            IREE_SVL("Requires a pass environment target-low descriptor "
                     "registry."),
    },
    {
        .capability_type = &loom_low_pass_capability_type,
        .key = IREE_SVL(
            LOOM_LOW_PASS_REQUIREMENT_TARGET_LOW_LOWER_POLICY_REGISTRY),
        .description =
            IREE_SVL("Requires a pass environment source-to-target-low "
                     "lowering policy registry."),
    },
};

static const loom_pass_option_enum_value_t kLowTargetLegalizeModeValues[] = {
    {.value = IREE_SVL("complete")},
    {.value = IREE_SVL("eager")},
    {.value = IREE_SVL("final")},
};

static const loom_pass_option_enum_value_t kLowTargetLegalizeBoundaryValues[] =
    {
        {.value = IREE_SVL("logical")},
        {.value = IREE_SVL("projected")},
};

static const loom_pass_option_enum_value_t kLowTargetLegalizePolicyValues[] = {
    {.value = IREE_SVL("prefer-native")},
    {.value = IREE_SVL("reference-only")},
    {.value = IREE_SVL("require-native")},
};

static const loom_pass_option_schema_t kLowTargetLegalizeOptionSchema[] = {
    {
        .name = IREE_SVL("boundaries"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowTargetLegalizeBoundaryValues,
        .enum_value_count = IREE_ARRAYSIZE(kLowTargetLegalizeBoundaryValues),
    },
    {
        .name = IREE_SVL("max-errors"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 0,
        .maximum_uint32 = UINT32_MAX,
    },
    {
        .name = IREE_SVL("max-iterations"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 1,
        .maximum_uint32 = UINT32_MAX,
    },
    {
        .name = IREE_SVL("mode"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowTargetLegalizeModeValues,
        .enum_value_count = IREE_ARRAYSIZE(kLowTargetLegalizeModeValues),
    },
    {
        .name = IREE_SVL("policy"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kLowTargetLegalizePolicyValues,
        .enum_value_count = IREE_ARRAYSIZE(kLowTargetLegalizePolicyValues),
    },
};

static const loom_pass_requirement_def_t kLowTargetLegalizeRequirements[] = {
    {
        .capability_type = &loom_low_pass_capability_type,
        .key = IREE_SVL(LOOM_LOW_PASS_REQUIREMENT_TARGET_LEGALIZER_REGISTRY),
        .description =
            IREE_SVL("Requires a pass environment source legalizer registry."),
    },
    {
        .capability_type = &loom_low_pass_capability_type,
        .key =
            IREE_SVL(LOOM_LOW_PASS_REQUIREMENT_TARGET_LOW_DESCRIPTOR_REGISTRY),
        .description =
            IREE_SVL("Requires a pass environment target-low descriptor "
                     "registry."),
    },
    {
        .capability_type = &loom_low_pass_capability_type,
        .key = IREE_SVL(
            LOOM_LOW_PASS_REQUIREMENT_TARGET_LOW_LOWER_POLICY_REGISTRY),
        .description =
            IREE_SVL("Requires a pass environment source-to-target-low "
                     "lowering policy registry."),
    },
};

static const loom_pass_option_enum_value_t kRefineBoundariesModeValues[] = {
    {.value = IREE_SVL("encodings")},
    {.value = IREE_SVL("whole")},
};

static const loom_pass_option_schema_t kRefineBoundariesOptionSchema[] = {
    {
        .name = IREE_SVL("max-iterations"),
        .kind = LOOM_PASS_OPTION_SCHEMA_UINT32,
        .minimum_uint32 = 1,
        .maximum_uint32 = UINT32_MAX,
    },
    {
        .name = IREE_SVL("mode"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kRefineBoundariesModeValues,
        .enum_value_count = IREE_ARRAYSIZE(kRefineBoundariesModeValues),
    },
};

static const loom_pass_option_schema_t
    kSanitizerInsertAssertionsOptionSchema[] = {
        {
            .name = IREE_SVL("checks"),
            .kind = LOOM_PASS_OPTION_SCHEMA_STRING,
        },
};

static const loom_pass_option_schema_t
    kSanitizerInsertRaceObservationsOptionSchema[] = {
        {
            .name = IREE_SVL("checks"),
            .kind = LOOM_PASS_OPTION_SCHEMA_STRING,
        },
};

static const loom_pass_option_enum_value_t kTemplateSelectionModeValues[] = {
    {.value = IREE_SVL("early")},
    {.value = IREE_SVL("final")},
};

static const loom_pass_option_enum_value_t kTemplateSelectionRewriteValues[] = {
    {.value = IREE_SVL("call")},
    {.value = IREE_SVL("inline")},
};

static const loom_pass_option_schema_t kTemplateSelectionOptionSchema[] = {
    {
        .name = IREE_SVL("mode"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kTemplateSelectionModeValues,
        .enum_value_count = IREE_ARRAYSIZE(kTemplateSelectionModeValues),
    },
    {
        .name = IREE_SVL("rewrite"),
        .kind = LOOM_PASS_OPTION_SCHEMA_ENUM,
        .enum_values = kTemplateSelectionRewriteValues,
        .enum_value_count = IREE_ARRAYSIZE(kTemplateSelectionRewriteValues),
    },
};

static const loom_pass_requirement_def_t kMutableFunctionVersionRequirements[] =
    {
        {
            .capability_type = &loom_target_pass_capability_type,
            .key = IREE_SVL(
                LOOM_TARGET_PASS_REQUIREMENT_MUTABLE_FUNCTION_VERSIONS),
            .description =
                IREE_SVL("Requires mutable invocation-local concrete "
                         "function versions."),
        },
};

static const loom_pass_requirement_def_t kLowVerificationRequirements[] = {
    {
        .capability_type = &loom_low_pass_capability_type,
        .key =
            IREE_SVL(LOOM_LOW_PASS_REQUIREMENT_TARGET_LOW_DESCRIPTOR_REGISTRY),
        .description =
            IREE_SVL("Requires a pass environment target-low descriptor "
                     "registry."),
    },
    {
        .capability_type = &loom_target_pass_capability_type,
        .key = IREE_SVL(LOOM_TARGET_PASS_REQUIREMENT_PROVIDER_ENVIRONMENT),
        .description =
            IREE_SVL("Requires the linked target provider environment."),
    },
};

static const loom_pass_requirement_def_t kSourceCombineRequirements[] = {
    {
        .capability_type = &loom_cleanup_pass_capability_type,
        .key = IREE_SVL(LOOM_CLEANUP_PASS_REQUIREMENT_SOURCE_COMBINE_PATTERNS),
        .description = IREE_SVL(
            "Requires explicitly composed source-combine rewrite patterns."),
    },
};

static const loom_pass_descriptor_t kBuiltinPassDescriptors[] = {
    {
        .key = IREE_SVL("branch-fusion"),
        .info = loom_branch_fusion_pass_info,
        .function_run = loom_branch_fusion_run,
    },
    {
        .key = IREE_SVL("branch-sink"),
        .info = loom_branch_sink_pass_info,
        .function_run = loom_branch_sink_run,
    },
    {
        .key = IREE_SVL("canonicalize"),
        .info = loom_canonicalize_pass_info,
        .function_run = loom_canonicalize_run,
        .create = loom_canonicalizer_pass_create,
        .option_schema = kCanonicalizeOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kCanonicalizeOptionSchema),
    },
    {
        .key = IREE_SVL("cfg-converge"),
        .info = loom_cfg_converge_pass_info,
        .function_run = loom_cfg_converge_run,
    },
    {
        .key = IREE_SVL("cfg-simplify"),
        .info = loom_cfg_simplify_pass_info,
        .function_run = loom_cfg_simplify_run,
    },
    {
        .key = IREE_SVL("combine"),
        .info = loom_combine_pass_info,
        .function_run = loom_combine_run,
        .create = loom_canonicalizer_pass_create,
        .option_schema = kCanonicalizeOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kCanonicalizeOptionSchema),
        .requirement_defs = kSourceCombineRequirements,
        .requirement_count = IREE_ARRAYSIZE(kSourceCombineRequirements),
    },
    {
        .key = IREE_SVL("cse"),
        .info = loom_cse_pass_info,
        .function_run = loom_cse_run,
    },
    {
        .key = IREE_SVL("dce"),
        .info = loom_dce_pass_info,
        .function_run = loom_dce_run,
    },
    {
        .key = IREE_SVL("decompose-cfg-layout-transports"),
        .info = loom_decompose_cfg_layout_transports_pass_info,
        .module_run = loom_decompose_cfg_layout_transports_run,
    },
    {
        .key = IREE_SVL("decompose-scf-layout-transports"),
        .info = loom_decompose_scf_layout_transports_pass_info,
        .function_run = loom_decompose_scf_layout_transports_run,
    },
    {
        .key = IREE_SVL("decompose-view-boundaries"),
        .info = loom_decompose_view_boundaries_pass_info,
        .module_run = loom_decompose_view_boundaries_run,
        .requirement_defs = kMutableFunctionVersionRequirements,
        .requirement_count =
            IREE_ARRAYSIZE(kMutableFunctionVersionRequirements),
    },
    {
        .key = IREE_SVL("decompose-view-root-selections"),
        .info = loom_decompose_view_root_selections_pass_info,
        .function_run = loom_decompose_view_root_selections_run,
    },
    {
        .key = IREE_SVL("decompose-view-transports"),
        .info = loom_decompose_view_transports_pass_info,
        .function_run = loom_decompose_view_transports_run,
    },
    {
        .key = IREE_SVL("expand-raises"),
        .info = loom_expand_raises_pass_info,
        .module_run = loom_expand_raises_run,
    },
    {
        .key = IREE_SVL("inline-callables"),
        .info = loom_inline_callables_pass_info,
        .module_run = loom_inline_callables_run,
        .create = loom_inline_callables_create,
        .option_schema = kInlineCallablesOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kInlineCallablesOptionSchema),
    },
    {
        .key = IREE_SVL("kernel-synchronization-legality"),
        .info = loom_kernel_synchronization_legality_pass_info,
        .function_run = loom_kernel_synchronization_legality_run,
    },
    {
        .key = IREE_SVL("legalize-math"),
        .info = loom_math_legalize_pass_info,
        .function_run = loom_math_legalize_run,
        .create = loom_math_legalize_create,
        .option_schema = kMathLegalizeOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kMathLegalizeOptionSchema),
    },
    {
        .key = IREE_SVL("licm"),
        .info = loom_licm_pass_info,
        .function_run = loom_licm_run,
    },
    {
        .key = IREE_SVL("linearize-view-accesses"),
        .info = loom_linearize_view_accesses_pass_info,
        .function_run = loom_linearize_view_accesses_run,
    },
    {
        .key = IREE_SVL("location-dce"),
        .info = loom_location_dce_pass_info,
        .module_run = loom_location_dce_run,
    },
    {
        .key = IREE_SVL("loop-fusion"),
        .info = loom_loop_fusion_pass_info,
        .function_run = loom_loop_fusion_run,
    },
    {
        .key = IREE_SVL("low-borrow-lifetime"),
        .info = loom_low_borrow_lifetime_pass_info,
        .module_run = loom_low_borrow_lifetime_run,
    },
    {
        .key = IREE_SVL("low-cse"),
        .info = loom_low_cse_pass_info,
        .function_run = loom_low_cse_run,
        .requirement_defs = kLowDescriptorRegistryRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowDescriptorRegistryRequirements),
    },
    {
        .key = IREE_SVL("low-dce"),
        .info = loom_low_dce_pass_info,
        .function_run = loom_low_dce_run,
        .requirement_defs = kLowDescriptorRegistryRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowDescriptorRegistryRequirements),
    },
    {
        .key = IREE_SVL("low-decompose-cfg-tuples"),
        .info = loom_low_decompose_cfg_tuples_pass_info,
        .module_run = loom_low_decompose_cfg_tuples_run,
    },
    {
        .key = IREE_SVL("low-materialize-allocation"),
        .info = loom_low_materialize_allocation_pass_info,
        .function_run = loom_low_materialize_allocation_run,
        .create = loom_low_materialize_allocation_create,
        .option_schema = kLowMaterializeAllocationOptionSchema,
        .option_schema_count =
            IREE_ARRAYSIZE(kLowMaterializeAllocationOptionSchema),
        .requirement_defs = kLowDescriptorRegistryRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowDescriptorRegistryRequirements),
    },
    {
        .key = IREE_SVL("low-select-operand-forms"),
        .info = loom_low_select_operand_forms_pass_info,
        .function_run = loom_low_select_operand_forms_run,
        .create = loom_low_select_operand_forms_create,
        .option_schema = kLowSelectOperandFormsOptionSchema,
        .option_schema_count =
            IREE_ARRAYSIZE(kLowSelectOperandFormsOptionSchema),
        .requirement_defs = kLowDescriptorRegistryRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowDescriptorRegistryRequirements),
    },
    {
        .key = IREE_SVL("lower-error-codes"),
        .info = loom_lower_error_codes_pass_info,
        .module_run = loom_lower_error_codes_run,
    },
    {
        .key = IREE_SVL("materialize-buffer-constants"),
        .info = loom_materialize_buffer_constants_pass_info,
        .module_run = loom_materialize_buffer_constants_run,
    },
    {
        .key = IREE_SVL("materialize-locations"),
        .info = loom_materialize_locations_pass_info,
        .module_run = loom_materialize_locations_run,
    },
    {
        .key = IREE_SVL("materialize-math-functions"),
        .info = loom_materialize_math_functions_pass_info,
        .module_run = loom_materialize_math_functions_run,
    },
    {
        .key = IREE_SVL("normalize-kernel-resources"),
        .info = loom_normalize_kernel_resources_pass_info,
        .function_run = loom_normalize_kernel_resources_run,
    },
    {
        .key = IREE_SVL("outline-pipeline-strands"),
        .info = loom_pipeline_outline_pass_info,
        .module_run = loom_pipeline_outline_run,
    },
    {
        .key = IREE_SVL("ownership-lifetime"),
        .info = loom_ownership_lifetime_pass_info,
        .module_run = loom_ownership_lifetime_run,
    },
    {
        .key = IREE_SVL("pipeline-scf-for"),
        .info = loom_scf_pipeline_pass_info,
        .function_run = loom_scf_pipeline_run,
    },
    {
        .key = IREE_SVL("project-boundary-representations"),
        .info = loom_project_boundary_representations_pass_info,
        .module_run = loom_project_boundary_representations_run,
        .requirement_defs = kMutableFunctionVersionRequirements,
        .requirement_count =
            IREE_ARRAYSIZE(kMutableFunctionVersionRequirements),
    },
    {
        .key = IREE_SVL("project-errors"),
        .info = loom_project_errors_pass_info,
        .module_run = loom_project_errors_run,
        .requirement_defs = kMutableFunctionVersionRequirements,
        .requirement_count =
            IREE_ARRAYSIZE(kMutableFunctionVersionRequirements),
    },
    {
        .key = IREE_SVL("project-loop-boundary-representations"),
        .info = loom_project_loop_boundary_representations_pass_info,
        .module_run = loom_project_loop_boundary_representations_run,
        .requirement_defs = kMutableFunctionVersionRequirements,
        .requirement_count =
            IREE_ARRAYSIZE(kMutableFunctionVersionRequirements),
    },
    {
        .key = IREE_SVL("project-loop-predicate-lifetimes"),
        .info = loom_project_loop_predicate_lifetimes_pass_info,
        .function_run = loom_project_loop_predicate_lifetimes_run,
    },
    {
        .key = IREE_SVL("promote-private-fragments"),
        .info = loom_promote_private_fragments_pass_info,
        .function_run = loom_promote_private_fragments_run,
    },
    {
        .key = IREE_SVL("realize-pipeline-workgroup"),
        .info = loom_pipeline_workgroup_pass_info,
        .function_run = loom_pipeline_workgroup_run,
    },
    {
        .key = IREE_SVL("refine-boundaries"),
        .info = loom_refine_boundaries_pass_info,
        .module_run = loom_refine_boundaries_run,
        .create = loom_refine_boundaries_create,
        .option_schema = kRefineBoundariesOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kRefineBoundariesOptionSchema),
    },
    {
        .key = IREE_SVL("sanitizer-insert-assertions"),
        .info = loom_sanitizer_insert_assertions_pass_info,
        .function_run = loom_sanitizer_insert_assertions_run,
        .create = loom_sanitizer_insert_assertions_create,
        .option_schema = kSanitizerInsertAssertionsOptionSchema,
        .option_schema_count =
            IREE_ARRAYSIZE(kSanitizerInsertAssertionsOptionSchema),
    },
    {
        .key = IREE_SVL("sanitizer-insert-race-observations"),
        .info = loom_sanitizer_insert_race_observations_pass_info,
        .function_run = loom_sanitizer_insert_race_observations_run,
        .create = loom_sanitizer_insert_race_observations_create,
        .option_schema = kSanitizerInsertRaceObservationsOptionSchema,
        .option_schema_count =
            IREE_ARRAYSIZE(kSanitizerInsertRaceObservationsOptionSchema),
    },
    {
        .key = IREE_SVL("sanitizer-materialize-assertions"),
        .info = loom_sanitizer_materialize_assertions_pass_info,
        .function_run = loom_sanitizer_materialize_assertions_run,
    },
    {
        .key = IREE_SVL("scf-to-cfg"),
        .info = loom_scf_to_cfg_pass_info,
        .function_run = loom_scf_to_cfg_run,
    },
    {
        .key = IREE_SVL("select-templates"),
        .info = loom_template_selection_pass_info,
        .module_run = loom_template_selection_run,
        .create = loom_template_selection_create,
        .option_schema = kTemplateSelectionOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kTemplateSelectionOptionSchema),
    },
    {
        .key = IREE_SVL("simplify-errors"),
        .info = loom_simplify_errors_pass_info,
        .module_run = loom_simplify_errors_run,
    },
    {
        .key = IREE_SVL("sink-single-use-reads"),
        .info = loom_sink_single_use_reads_pass_info,
        .function_run = loom_sink_single_use_reads_run,
    },
    {
        .key = IREE_SVL("source-to-low"),
        .info = loom_low_source_to_low_pass_info,
        .module_run = loom_low_source_to_low_run,
        .create = loom_low_source_to_low_create,
        .option_schema = kLowSourceToLowOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kLowSourceToLowOptionSchema),
        .requirement_defs = kLowSourceToLowRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowSourceToLowRequirements),
    },
    {
        .key = IREE_SVL("specialize-target-callgraph"),
        .info = loom_target_callgraph_specialization_pass_info,
        .module_run = loom_target_callgraph_specialization_run,
        .requirement_defs = kMutableFunctionVersionRequirements,
        .requirement_count =
            IREE_ARRAYSIZE(kMutableFunctionVersionRequirements),
    },
    {
        .key = IREE_SVL("sroa-vector-banks"),
        .info = loom_vector_bank_sroa_pass_info,
        .module_run = loom_vector_bank_sroa_run,
    },
    {
        .key = IREE_SVL("stage-loop-carried-fragments"),
        .info = loom_stage_loop_carried_fragments_pass_info,
        .function_run = loom_stage_loop_carried_fragments_run,
    },
    {
        .key = IREE_SVL("strip-hints"),
        .info = loom_strip_hints_pass_info,
        .function_run = loom_strip_hints_run,
    },
    {
        .key = IREE_SVL("symbol-dce"),
        .info = loom_symbol_dce_pass_info,
        .module_run = loom_symbol_dce_run,
    },
    {
        .key = IREE_SVL("target-legalize"),
        .info = loom_low_target_legalize_pass_info,
        .module_run = loom_low_target_legalize_run,
        .create = loom_low_target_legalize_create,
        .option_schema = kLowTargetLegalizeOptionSchema,
        .option_schema_count = IREE_ARRAYSIZE(kLowTargetLegalizeOptionSchema),
        .requirement_defs = kLowTargetLegalizeRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowTargetLegalizeRequirements),
    },
    {
        .key = IREE_SVL("unroll-scf-for"),
        .info = loom_scf_unroll_pass_info,
        .function_run = loom_scf_unroll_run,
        .create = loom_scf_unroll_create,
    },
    {
        .key = IREE_SVL("vector-memory-footprint"),
        .info = loom_vector_memory_footprint_pass_info,
        .function_run = loom_vector_memory_footprint_run,
    },
    {
        .key = IREE_SVL("vector-memory-to-scalar"),
        .info = loom_vector_memory_to_scalar_pass_info,
        .function_run = loom_vector_memory_to_scalar_run,
    },
    {
        .key = IREE_SVL("vector-reduce-axes-to-scalar"),
        .info = loom_vector_reduce_axes_to_scalar_pass_info,
        .function_run = loom_vector_reduce_axes_to_scalar_run,
    },
    {
        .key = IREE_SVL("vector-to-scalar"),
        .info = loom_vector_to_scalar_pass_info,
        .function_run = loom_vector_to_scalar_run,
    },
    {
        .key = IREE_SVL("verify-low"),
        .info = loom_low_verification_pass_info,
        .module_run = loom_low_verification_run,
        .requirement_defs = kLowVerificationRequirements,
        .requirement_count = IREE_ARRAYSIZE(kLowVerificationRequirements),
    },
};

static const loom_pass_registry_t kBuiltinPassRegistry = {
    .descriptors = kBuiltinPassDescriptors,
    .descriptor_count = IREE_ARRAYSIZE(kBuiltinPassDescriptors),
};

const loom_pass_registry_t* loom_pass_builtin_registry(void) {
  return &kBuiltinPassRegistry;
}

iree_status_t loom_pass_registry_storage_initialize_with_builtins(
    const loom_pass_registry_t* extension_registry,
    loom_pass_registry_storage_t* out_storage) {
  const loom_pass_registry_t* registries[] = {
      loom_pass_builtin_registry(),
      extension_registry,
  };
  return loom_pass_registry_storage_initialize_from_registries(
      registries, IREE_ARRAYSIZE(registries), out_storage);
}
