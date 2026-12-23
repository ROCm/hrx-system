# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Authored target witnesses and contextual target-query definitions.

Target records preserve only the constraints written in the program.
Compilation projects immutable facts for each function version without
expanding or rewriting those records; contextual query ops read that active
fact scope and remain dynamic when no value is established.
"""

from loom.assembly import (
    COLON,
    Attr,
    AttrDict,
    OptionalGroup,
    ResultType,
    SymbolRef,
    TemplateParam,
    kw,
)
from loom.dsl import (
    ATTR_TYPE_ENUM,
    ATTR_TYPE_I64,
    ATTR_TYPE_PARAMETERIZED_ARRAY,
    ATTR_TYPE_STRING,
    CONTEXTUAL,
    INDEX,
    PURE,
    SYMBOL_DEFINE,
    AttrDef,
    Dialect,
    EnumCase,
    EnumDef,
    Op,
    OpPhase,
    ParameterizedAttrDef,
    Result,
    SymbolDefinition,
    SymbolDefinitionFlag,
    TargetFactSpecialization,
    TargetLikeInterface,
)

# ============================================================================
# Dialect
# ============================================================================

target_ops = Dialect(
    "target",
    dialect_id=0x13,
    doc="Authored target witnesses and contextual target queries.",
    default_phase=OpPhase.MODULE_METADATA,
)

# ============================================================================
# Static target fact clauses
# ============================================================================

target_subgroup_size_attr = ParameterizedAttrDef(
    "target.subgroup.size",
    group=target_ops,
    parameters=[
        AttrDef("size", ATTR_TYPE_I64, doc="Required fixed subgroup size."),
    ],
    primary_parameter="size",
    target_condition="loom_target_subgroup_size_condition",
    doc="Requires the active function-version facts to establish this subgroup size.",
)


def target_requirements_attr() -> AttrDef:
    """Returns the shared optional func-like target-requirements attribute."""
    return AttrDef(
        "requires",
        ATTR_TYPE_PARAMETERIZED_ARRAY,
        optional=True,
        elide_empty=True,
        doc=(
            "Typed requirements over effective target facts. Independently "
            "specialized execution roots may select a satisfying mode before "
            "target defaults; invocation and template applicability prove the "
            "requirements without changing facts."
        ),
    )


TARGET_REQUIREMENTS_FORMAT = [
    OptionalGroup(
        [kw("requires"), Attr("requires")],
        anchor="requires",
    ),
]

# ============================================================================
# Shared enums
# ============================================================================

SnapshotCodegenFormat = EnumDef(
    "SnapshotCodegenFormat",
    [
        EnumCase("unknown", 0, doc="No codegen format selected."),
        EnumCase("spirv", 2, doc="SPIR-V emission target."),
        EnumCase("low_native", 4, doc="Native low dialect code emission target."),
        EnumCase("wasm", 5, doc="WebAssembly module emission target."),
        EnumCase("vm", 6, doc="Portable VM bytecode emission target."),
    ],
    doc="Primary codegen representation emitted for a target snapshot.",
    c_type="loom_target_codegen_format_t",
    c_const_prefix="LOOM_TARGET_CODEGEN_FORMAT",
    c_include="loom/target/types.h",
)

_ARTIFACT_FORMAT_CASES = [
    EnumCase("unknown", 0, doc="No artifact format selected."),
    EnumCase("elf", 1, doc="ELF object or shared object artifact."),
    EnumCase("coff", 2, doc="COFF object artifact."),
    EnumCase("macho", 3, doc="Mach-O object artifact."),
    EnumCase("spirv_binary", 4, doc="SPIR-V binary artifact."),
    EnumCase("wasm_binary", 6, doc="WebAssembly binary module artifact."),
    EnumCase("vm_binary", 9, doc="Portable VM bytecode module artifact."),
    EnumCase(
        "xdna_transaction",
        10,
        doc="AMD XDNA non-ELF transaction program artifact.",
    ),
]

ArtifactFormatAttr = EnumDef(
    "ArtifactFormatAttr",
    _ARTIFACT_FORMAT_CASES,
    doc="Linkable or loadable artifact format produced for a snapshot.",
    c_type="loom_target_artifact_format_t",
    c_const_prefix="LOOM_TARGET_ARTIFACT_FORMAT",
    c_include="loom/target/types.h",
)

ExportAbiKind = EnumDef(
    "ExportAbiKind",
    [
        EnumCase("unknown", 0, doc="No ABI selected."),
        EnumCase("object_function", 1, doc="Native object function ABI."),
        EnumCase("hal_kernel", 2, doc="IREE HAL dispatch kernel ABI."),
        EnumCase("shader_entry_point", 4, doc="Graphics shader entry point ABI."),
        EnumCase("wasm_function", 5, doc="WebAssembly module function ABI."),
        EnumCase(
            "command_program",
            6,
            doc="Reusable command-program materialization ABI.",
        ),
        EnumCase("vm_function", 7, doc="Portable VM host function ABI."),
        EnumCase(
            "array_program",
            8,
            doc="Spatial-array program materialization ABI.",
        ),
    ],
    doc="Callable or package ABI used by an export plan.",
    c_type="loom_target_abi_kind_t",
    c_const_prefix="LOOM_TARGET_ABI",
    c_include="loom/target/types.h",
)

ExportLinkage = EnumDef(
    "ExportLinkage",
    [
        EnumCase("default", 0, doc="Default target linkage."),
        EnumCase("dso_local", 1, doc="DSO-local object linkage."),
    ],
    doc="ABI-required linkage for exported object functions or entry points.",
    c_type="loom_target_linkage_t",
    c_const_prefix="LOOM_TARGET_LINKAGE",
    c_include="loom/target/types.h",
)

GenericTargetKind = EnumDef(
    "GenericTargetKind",
    [
        EnumCase("reference", 1, doc="Target-independent reference execution."),
    ],
    doc="Generic target-family row selected by target.generic.",
)

# Shared target attrs that override fields from a selected target row. These
# are presence-based attrs: absent means use the selected row, while a present
# zero is an explicit override when the field permits zero.
TARGET_COMMON_OVERRIDE_ATTRS = [
    AttrDef(
        "codegen_format",
        ATTR_TYPE_ENUM,
        enum_def=SnapshotCodegenFormat,
        open_enum=True,
        optional=True,
    ),
    AttrDef(
        "artifact_format",
        ATTR_TYPE_ENUM,
        enum_def=ArtifactFormatAttr,
        open_enum=True,
        optional=True,
    ),
    AttrDef("default_pointer_bitwidth", ATTR_TYPE_I64, optional=True),
    AttrDef("index_bitwidth", ATTR_TYPE_I64, optional=True),
    AttrDef("offset_bitwidth", ATTR_TYPE_I64, optional=True),
    AttrDef("max_workgroup_size_x", ATTR_TYPE_I64, optional=True),
    AttrDef("max_workgroup_size_y", ATTR_TYPE_I64, optional=True),
    AttrDef("max_workgroup_size_z", ATTR_TYPE_I64, optional=True),
    AttrDef("max_flat_workgroup_size", ATTR_TYPE_I64, optional=True),
    AttrDef(
        "max_workgroup_storage_bytes",
        ATTR_TYPE_I64,
        optional=True,
        doc="Maximum function-local workgroup storage in bytes.",
    ),
    AttrDef("subgroup_size", ATTR_TYPE_I64, optional=True),
    AttrDef(
        "execution_unit_count",
        ATTR_TYPE_I64,
        optional=True,
        doc="Execution units available to the deployment; zero means unknown.",
    ),
    AttrDef("max_grid_size_x", ATTR_TYPE_I64, optional=True),
    AttrDef("max_grid_size_y", ATTR_TYPE_I64, optional=True),
    AttrDef("max_grid_size_z", ATTR_TYPE_I64, optional=True),
    AttrDef("max_flat_grid_size", ATTR_TYPE_I64, optional=True),
    AttrDef("max_workgroup_count_x", ATTR_TYPE_I64, optional=True),
    AttrDef("max_workgroup_count_y", ATTR_TYPE_I64, optional=True),
    AttrDef("max_workgroup_count_z", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_generic", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_global", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_workgroup", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_constant", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_private", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_host", ATTR_TYPE_I64, optional=True),
    AttrDef("memory_space_descriptor", ATTR_TYPE_I64, optional=True),
    AttrDef(
        "abi",
        ATTR_TYPE_ENUM,
        enum_def=ExportAbiKind,
        open_enum=True,
        optional=True,
    ),
    AttrDef("export_symbol", ATTR_TYPE_STRING, optional=True),
    AttrDef(
        "linkage",
        ATTR_TYPE_ENUM,
        enum_def=ExportLinkage,
        open_enum=True,
        optional=True,
    ),
    AttrDef("contract_set_key", ATTR_TYPE_STRING, optional=True),
    AttrDef("contract_feature_bits", ATTR_TYPE_I64, optional=True),
]


def target_record_attrs(kind_enum: EnumDef) -> list[AttrDef]:
    return [
        AttrDef("symbol", "symbol"),
        AttrDef("kind", ATTR_TYPE_ENUM, enum_def=kind_enum),
        *TARGET_COMMON_OVERRIDE_ATTRS,
    ]


# ============================================================================
# Contextual target queries
# ============================================================================

target_subgroup_size = Op(
    "target.subgroup.size",
    group=target_ops,
    builder_name="subgroup_size",
    phase=OpPhase.EXECUTABLE,
    doc=("Read the selected subgroup size of the current execution target. The query remains in its source context until target facts resolve it."),
    results=[Result("result", INDEX, doc="Selected subgroup size.")],
    traits=[PURE, CONTEXTUAL],
    facts="loom_target_subgroup_size_facts",
    format=[COLON, ResultType("result")],
    examples=["%size = target.subgroup.size : index"],
)

target_execution_unit_count = Op(
    "target.execution.unit.count",
    group=target_ops,
    builder_name="execution_unit_count",
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Read the available execution-unit count of the current deployment scope, such as a queue's selected CUs, SMs, or CPU workers. This is a capacity fact, not loaded-kernel occupancy or a throughput guarantee. The query remains unresolved until the deployment supplies a known count; unknown capacity never folds to zero or one."
    ),
    results=[Result("result", INDEX, doc="Available execution-unit count.")],
    traits=[PURE, CONTEXTUAL],
    facts="loom_target_execution_unit_count_facts",
    format=[COLON, ResultType("result")],
    examples=["%units = target.execution.unit.count : index"],
)


# ============================================================================
# target.generic
# ============================================================================

target_generic = Op(
    "target.generic",
    group=target_ops,
    doc=("Generic target-family record for target-independent or host-neutral compilation. The typed selector chooses a generated row; optional attrs structurally override only the authored fields."),
    traits=[SYMBOL_DEFINE],
    interfaces=[
        TargetLikeInterface(
            symbol="symbol",
            selector="kind",
            bundle_table="loom_target_generic_target_bundles",
            fact_specialization=TargetFactSpecialization.STRUCTURAL,
        )
    ],
    symbol_def=SymbolDefinition(
        field="symbol",
        name="target",
        interfaces=["target", "record"],
        bytecode_kind="LOOM_SYMBOL_RECORD",
        fact_domain="loom_target_symbol_fact_domain",
    ),
    attrs=target_record_attrs(GenericTargetKind),
    verify="loom_target_record_verify",
    format=[
        TemplateParam("kind"),
        SymbolRef("symbol"),
        AttrDict(),
    ],
    examples=[
        "target.generic<reference> @oracle",
    ],
)

# ============================================================================
# target.decl
# ============================================================================

target_decl = Op(
    "target.decl",
    group=target_ops,
    doc=("Declares a target-record contract whose definition may be provided by linking. The declaration remains valid in partially specialized IR and a linked definition must satisfy its contract."),
    traits=[SYMBOL_DEFINE],
    symbol_def=SymbolDefinition(
        field="symbol",
        name="target",
        interfaces=["target", "record"],
        bytecode_kind="LOOM_SYMBOL_RECORD",
        flags=[SymbolDefinitionFlag.DECLARATION],
    ),
    attrs=[AttrDef("symbol", "symbol")],
    format=[SymbolRef("symbol")],
    examples=["target.decl @external_target"],
)

# ============================================================================
# All ops
# ============================================================================

ALL_TARGET_OPS: tuple[Op, ...] = (
    target_generic,
    target_decl,
    target_subgroup_size,
    target_execution_unit_count,
)

ALL_TARGET_PARAMETERIZED_ATTRS = (target_subgroup_size_attr,)
