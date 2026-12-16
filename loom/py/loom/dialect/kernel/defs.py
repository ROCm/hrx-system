# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Kernel dialect type and op definitions."""

from dataclasses import replace

from loom.assembly import (
    ARROW,
    COLON,
    COMMA,
    GLUE,
    LBRACKET,
    LPAREN,
    RBRACKET,
    RPAREN,
    Attr,
    AttrDict,
    BlockArgs,
    Clause,
    FormatElement,
    FuncArgs,
    OptionalGroup,
    PredicateList,
    Ref,
    Refs,
    Region,
    ResultType,
    ResultTypeList,
    Scope,
    SymbolRef,
    TemplateParam,
    TemplateParamFlags,
    TypeOf,
    TypesOf,
    kw,
)
from loom.dialect.atomic import AtomicOrdering, AtomicScope
from loom.dialect.cache import CacheScope, CacheTemporal
from loom.dialect.combining import CombiningKind
from loom.dialect.memory import MemorySpace
from loom.dialect.symbol import Linkage, Retain
from loom.dialect.target.defs import (
    TARGET_REQUIREMENTS_FORMAT,
    ExportLinkage,
    target_requirements_attr,
)
from loom.dsl import (
    ANY,
    ATTR_TYPE_BOOL,
    ATTR_TYPE_ENUM,
    ATTR_TYPE_FLAGS,
    ATTR_TYPE_I64,
    ATTR_TYPE_STRING,
    BUFFER,
    COMMAND_EFFECT,
    CONVERGENT,
    FLOAT,
    I1,
    INDEX,
    INTEGER,
    ISOLATED_FROM_ABOVE,
    MEMORY_FENCE,
    OBSERVABLE_EFFECT,
    PURE,
    SCALAR,
    SYMBOL_DEFINE,
    TERMINATOR,
    UNKNOWN_EFFECTS,
    VECTOR,
    VIEW,
    AttrDef,
    CachePolicyInterface,
    CallLikeInterface,
    CallLikeKind,
    ContractFamily,
    Dialect,
    EnumCase,
    EnumDef,
    FuncLikeInterface,
    HasAnyAncestor,
    HasParent,
    ImplicitTerminator,
    NoAncestor,
    Op,
    Operand,
    OperandRole,
    OpPhase,
    Reads,
    RegionDef,
    RegionExecution,
    Result,
    SameType,
    SymbolDefinition,
    SymbolDefinitionFlag,
    SymbolKernelContract,
    SymbolReference,
    TypeDef,
    TypeSemantic,
    VariadicValuesMatch,
    Writes,
)

# Execution queries and collectives retain their worker context while strands
# are outlined and materialized into kernels. Construction has no such context.
_KERNEL_EXECUTION_CONTEXT = HasAnyAncestor("kernel.def", "pipeline.strand")
_KERNEL_CONVERGENT_TRAITS = [CONVERGENT, _KERNEL_EXECUTION_CONTEXT]

# ============================================================================
# Dialect
# ============================================================================

kernel_ops = Dialect(
    "kernel",
    dialect_id=0x10,
    doc="Kernel execution and synchronization operations.",
)

# ============================================================================
# Types
# ============================================================================

kernel_async_token_type = TypeDef(
    name="kernel.async.token",
    doc=("Opaque token for one initiated asynchronous memory transfer. A token must be committed to exactly one kernel.async.group."),
    semantic=TypeSemantic.CONTROL_TOKEN,
    contracts=[ContractFamily.KERNEL_ASYNC],
)

kernel_async_group_type = TypeDef(
    name="kernel.async.group",
    doc=("Opaque handle for one ordered asynchronous copy group. A group must be waited before leaving the kernel async-copy stream."),
    semantic=TypeSemantic.CONTROL_TOKEN,
    contracts=[ContractFamily.KERNEL_ASYNC],
)

kernel_barrier_phase_type = TypeDef(
    name="kernel.barrier.phase",
    doc=("Opaque identity for one arrived split-barrier lifetime. The value is consumed exactly once by kernel.barrier.wait and has no runtime representation."),
    semantic=TypeSemantic.CONTROL_TOKEN,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
)

kernel_tensor_lds_descriptor_type = TypeDef(
    name="kernel.tensor.lds.descriptor",
    semantic=TypeSemantic.TARGET_CONTRACT_VALUE,
    contracts=[ContractFamily.TENSOR_MEMORY],
    doc=(
        "Opaque descriptor grouping AMDGPU tensor-memory dgroups for one "
        "global/LDS tensor transfer. The descriptor contains the low-level "
        "dgroup values; the consuming async op still carries the source and "
        "destination views so layout, extent, and memory-space facts remain "
        "visible to Loom analyses."
    ),
)

# ============================================================================
# Shared attrs
# ============================================================================

KernelScope = replace(
    AtomicScope,
    name="KernelScope",
    cases=tuple(AtomicScope.case(case) for case in ("subgroup", "workgroup")),
    doc="Execution scope participating in a kernel barrier.",
)
KernelMemorySpace = MemorySpace
KernelOrdering = AtomicOrdering

KernelDimension = EnumDef(
    "KernelDimension",
    [
        EnumCase("x", 0, doc="X dimension."),
        EnumCase("y", 1, doc="Y dimension."),
        EnumCase("z", 2, doc="Z dimension."),
    ],
    doc="Three-dimensional kernel coordinate axis.",
)

KernelAsyncDirection = EnumDef(
    "KernelAsyncDirection",
    [
        EnumCase(
            "global_to_workgroup",
            0,
            doc="Copy from global-like memory into workgroup/shared memory.",
        ),
        EnumCase(
            "workgroup_to_global",
            1,
            doc="Copy from workgroup/shared memory back to global-like memory.",
        ),
    ],
    doc="Required async copy direction.",
)

KernelSubgroupShuffleMode = EnumDef(
    "KernelSubgroupShuffleMode",
    [
        EnumCase("xor", 0, doc="Exchange with lane id xor offset."),
        EnumCase("up", 1, doc="Read from a lower-numbered lane by offset."),
        EnumCase("down", 2, doc="Read from a higher-numbered lane by offset."),
        EnumCase("index", 3, doc="Read from the lane named by offset."),
    ],
    doc="Subgroup lane shuffle addressing mode.",
)

KernelScanMode = EnumDef(
    "KernelScanMode",
    [
        EnumCase("inclusive", 0, doc="Include the current invocation value."),
        EnumCase("exclusive", 1, doc="Exclude the current invocation value."),
    ],
    doc="Subgroup scan inclusivity.",
)

KernelScanDirection = EnumDef(
    "KernelScanDirection",
    [
        EnumCase("forward", 0, doc="Scan from lower lane ids toward higher lane ids."),
        EnumCase("reverse", 1, doc="Scan from higher lane ids toward lower lane ids."),
    ],
    doc="Subgroup scan lane order.",
)

KernelWorkgroupScanMode = EnumDef(
    "KernelWorkgroupScanMode",
    [
        EnumCase("inclusive", 0, doc="Include the current invocation value."),
        EnumCase("exclusive", 1, doc="Exclude the current invocation value."),
    ],
    doc="Workgroup scan inclusivity.",
)

KernelWorkgroupScanDirection = EnumDef(
    "KernelWorkgroupScanDirection",
    [
        EnumCase(
            "forward",
            0,
            doc="Scan from lower flattened workitem ids toward higher flattened workitem ids.",
        ),
        EnumCase(
            "reverse",
            1,
            doc="Scan from higher flattened workitem ids toward lower flattened workitem ids.",
        ),
    ],
    doc="Workgroup scan workitem order.",
)

# ============================================================================
# Shared format fragments
# ============================================================================

_ENTRY_RETAIN_FORMAT: list[FormatElement] = [
    OptionalGroup([Attr("retain")], anchor="retain"),
]

_ENTRY_LINKAGE_FORMAT: list[FormatElement] = [
    OptionalGroup([Attr("linkage")], anchor="linkage"),
]

_ENTRY_TARGET_FORMAT: list[FormatElement] = [
    OptionalGroup(
        [kw("target"), GLUE, LPAREN, SymbolRef("target"), GLUE, RPAREN],
        anchor="target",
    ),
]

_ENTRY_EXPORT_FORMAT: list[FormatElement] = [
    OptionalGroup(
        [kw("export"), GLUE, LPAREN, Attr("export_symbol"), GLUE, RPAREN],
        anchor="export_symbol",
    ),
    OptionalGroup(
        [kw("linkage"), GLUE, LPAREN, Attr("export_linkage"), GLUE, RPAREN],
        anchor="export_linkage",
    ),
]

_ENTRY_CONFIG_FORMAT: list[FormatElement] = [
    SymbolRef("callee"),
    BlockArgs("config"),
    *TARGET_REQUIREMENTS_FORMAT,
]

_ENTRY_LAUNCH_FORMAT: list[FormatElement] = [
    kw("launch"),
    Scope(
        [
            FuncArgs("args"),
            OptionalGroup(
                [kw("where"), PredicateList("predicates")],
                anchor="predicates",
            ),
        ]
    ),
]

_ENTRY_ATTRS = [
    AttrDef("callee", "symbol"),
    AttrDef(
        "target",
        "symbol",
        optional=True,
        symbol_ref=SymbolReference("target", ["target"]),
    ),
    AttrDef("export_symbol", "string", optional=True, doc="Artifact export name override; omission exports the kernel's symbol name."),
    AttrDef("export_linkage", "enum", enum_def=ExportLinkage, optional=True),
    AttrDef("predicates", "predicate_list", optional=True),
    AttrDef("retain", "enum", enum_def=Retain, optional=True),
    target_requirements_attr(),
]


kernel_def = Op(
    "kernel.def",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=("Dispatchable source-level kernel entry. Kernel entries own launch and export contracts; ordinary func.def bodies remain helper/callable code."),
    traits=[SYMBOL_DEFINE, ISOLATED_FROM_ABOVE],
    attrs=[
        _ENTRY_ATTRS[0],
        AttrDef("linkage", "enum", enum_def=Linkage, optional=True),
        *_ENTRY_ATTRS[1:],
    ],
    symbol_def=SymbolDefinition(
        field="callee",
        name="kernel",
        interfaces=["func_like", "kernel", "kernel_entry"],
        bytecode_kind="LOOM_SYMBOL_FUNC_DEF",
        fact_domain="loom_func_symbol_fact_domain",
        linkage="linkage",
        retain="retain",
        kernel_contract=SymbolKernelContract(workload_region="config"),
    ),
    regions=[
        RegionDef(
            "config",
            doc=(
                "Deterministic launch configuration region. The region "
                "computes launch parameters from its workload arguments and "
                "immutable compilation inputs and must terminate with "
                "kernel.launch.config. Workgroup counts may use deterministic "
                "loads from explicit buffer or view workload arguments. "
                "Workgroup and cluster sizes remain independent of loaded "
                "workload data."
            ),
            single_block=True,
            terminator="kernel.launch.config",
            buffer_arg_memory_space="global",
        ),
        RegionDef(
            "body",
            doc="Kernel body.",
            terminator="kernel.return",
            buffer_arg_memory_space="global",
            arg_uniform_scope="cluster",
        ),
    ],
    interfaces=[
        FuncLikeInterface(
            callee="callee",
            target="target",
            requires="requires",
            export_symbol="export_symbol",
            export_linkage="export_linkage",
            predicates="predicates",
            body="body",
            unreachable="func.unreachable",
        )
    ],
    verify="loom_kernel_def_verify",
    format=[
        *_ENTRY_LINKAGE_FORMAT,
        *_ENTRY_RETAIN_FORMAT,
        *_ENTRY_TARGET_FORMAT,
        *_ENTRY_EXPORT_FORMAT,
        *_ENTRY_CONFIG_FORMAT,
        Region("config"),
        *_ENTRY_LAUNCH_FORMAT,
        Region("body"),
    ],
    examples=[
        "kernel.def @entry() {\n  %one = index.constant 1 : index\n  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index\n} launch(%buffer: buffer) {\n  kernel.return\n}",
        'kernel.def target(@gfx11_generic) export("matmul") @matmul(%m: index, %n: index) requires [#target.subgroup.size<32>] {\n  %one = index.constant 1 : index\n  %threads = index.constant 256 : index\n  kernel.launch.config workgroups(%m, %n, %one) workgroup_size(%threads, %one, %one) : index\n} launch(%lhs: buffer, %rhs: buffer, %out: buffer) {\n  kernel.return\n}',
    ],
)


kernel_launch_config = Op(
    "kernel.launch.config",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=("Terminate a kernel launch configuration region with the computed workgroup grid, required workgroup size, and optional static workgroup-cluster size."),
    operands=[
        Operand(
            "workgroup_count_x",
            INDEX,
            doc="Number of workgroups to launch in the x dimension.",
        ),
        Operand(
            "workgroup_count_y",
            INDEX,
            doc="Number of workgroups to launch in the y dimension.",
        ),
        Operand(
            "workgroup_count_z",
            INDEX,
            doc="Number of workgroups to launch in the z dimension.",
        ),
        Operand(
            "workgroup_size_x",
            INDEX,
            doc="Required workgroup size in the x dimension.",
        ),
        Operand(
            "workgroup_size_y",
            INDEX,
            doc="Required workgroup size in the y dimension.",
        ),
        Operand(
            "workgroup_size_z",
            INDEX,
            doc="Required workgroup size in the z dimension.",
        ),
        Operand(
            "workgroup_cluster_size_x",
            INDEX,
            optional=True,
            doc="Static workgroup-cluster size in the x dimension.",
        ),
        Operand(
            "workgroup_cluster_size_y",
            INDEX,
            optional=True,
            doc="Static workgroup-cluster size in the y dimension.",
        ),
        Operand(
            "workgroup_cluster_size_z",
            INDEX,
            optional=True,
            doc="Static workgroup-cluster size in the z dimension.",
        ),
    ],
    traits=[TERMINATOR, HasParent("kernel.def")],
    verify="loom_kernel_launch_config_verify",
    format=[
        kw("workgroups"),
        GLUE,
        LPAREN,
        Ref("workgroup_count_x"),
        COMMA,
        Ref("workgroup_count_y"),
        COMMA,
        Ref("workgroup_count_z"),
        GLUE,
        RPAREN,
        kw("workgroup_size"),
        GLUE,
        LPAREN,
        Ref("workgroup_size_x"),
        COMMA,
        Ref("workgroup_size_y"),
        COMMA,
        Ref("workgroup_size_z"),
        GLUE,
        RPAREN,
        OptionalGroup(
            [
                kw("cluster_size"),
                GLUE,
                LPAREN,
                Ref("workgroup_cluster_size_x"),
                COMMA,
                Ref("workgroup_cluster_size_y"),
                COMMA,
                Ref("workgroup_cluster_size_z"),
                GLUE,
                RPAREN,
            ],
            anchor="workgroup_cluster_size_x",
        ),
        COLON,
        TypeOf("workgroup_count_x"),
    ],
    examples=[
        "kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%sx, %sy, %sz) : index",
        "kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%sx, %sy, %sz) cluster_size(%cx, %cy, %cz) : index",
    ],
)


kernel_return = Op(
    "kernel.return",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc="Return from a dispatchable kernel entry.",
    traits=[TERMINATOR, CONVERGENT],
    examples=["kernel.return"],
)


kernel_exit = Op(
    "kernel.exit",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=("Conditionally leaves the current kernel before executing the following top-level kernel-body operations."),
    operands=[Operand("condition", I1)],
    regions=[
        RegionDef(
            "body",
            doc="Optional work to run before leaving the kernel.",
            single_block=True,
            execution=RegionExecution.EXIT,
            optional=True,
            terminator="kernel.return",
        ),
    ],
    traits=[
        UNKNOWN_EFFECTS,
        HasParent("kernel.def"),
        ImplicitTerminator("kernel.return"),
    ],
    canonicalize="loom_kernel_exit_canonicalize",
    format=[
        Ref("condition"),
        COLON,
        TypeOf("condition"),
        OptionalGroup(
            [Region("body")],
            anchor="body",
        ),
    ],
    examples=[
        "kernel.exit %done : i1",
        "kernel.exit %done : i1 {\n  kernel.return\n}",
    ],
)


kernel_assert = Op(
    "kernel.assert",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Runtime assertion inside a dispatchable kernel. The condition is "
        "expected to be true; if it is false, target lowering must preserve "
        "runtime failure semantics through a trap/assert path or reject the "
        "kernel when assertions cannot be represented. This is not an "
        "optimization assume."
    ),
    operands=[
        Operand(
            "condition",
            I1,
            role=OperandRole.CONTROL_CONDITION,
            doc="Predicate that must hold.",
        )
    ],
    attrs=[
        AttrDef(
            "message",
            ATTR_TYPE_STRING,
            optional=True,
            doc="Optional human-readable assertion message.",
        ),
    ],
    traits=[OBSERVABLE_EFFECT, _KERNEL_EXECUTION_CONTEXT],
    format=[
        Ref("condition"),
        OptionalGroup(
            [Attr("message")],
            anchor="message",
        ),
        COLON,
        TypeOf("condition"),
    ],
    examples=[
        "kernel.assert %ok : i1",
        'kernel.assert %ok "finite input required" : i1',
    ],
)


def _async_cache_attrs() -> list[AttrDef]:
    return [
        AttrDef(
            "cache_scope",
            ATTR_TYPE_ENUM,
            enum_def=CacheScope,
            doc="Required scope for the locality preference of the transfer. It adds no synchronization.",
        ),
        AttrDef(
            "cache_temporal",
            ATTR_TYPE_ENUM,
            enum_def=CacheTemporal,
            doc="Required reuse preference for the transfer. The target chooses how to implement it.",
        ),
    ]


# ============================================================================
# kernel.workitem.id — current invocation coordinate within the workgroup
# ============================================================================

kernel_workitem_id = Op(
    name="kernel.workitem.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=(
        "Read one coordinate of the current invocation within its workgroup. "
        "The result is a logical index value, not a byte offset; target "
        "lowering decides whether the coordinate is carried in scalar, vector, "
        "or dedicated target registers."
    ),
    results=[
        Result("result", INDEX, doc="Current workitem coordinate in the selected dimension."),
    ],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_workitem_id_facts",
    format=[
        TemplateParam("dimension"),
        COLON,
        ResultType("result"),
    ],
    examples=[
        "%tid = kernel.workitem.id<x> : index",
    ],
)


# ============================================================================
# kernel.workgroup.id — current workgroup coordinate within the dispatch grid
# ============================================================================

kernel_workgroup_id = Op(
    name="kernel.workgroup.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=(
        "Read one coordinate of the current workgroup within the dispatch "
        "grid. The result is a logical index value; target lowering decides "
        "whether the coordinate is carried in scalar registers, ABI state, or "
        "target-specific builtin values."
    ),
    results=[
        Result("result", INDEX, doc="Current workgroup coordinate in the selected dimension."),
    ],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_workgroup_id_facts",
    format=[
        TemplateParam("dimension"),
        COLON,
        ResultType("result"),
    ],
    examples=[
        "%bid = kernel.workgroup.id<x> : index",
    ],
)


# ============================================================================
# Kernel launch query ops
# ============================================================================

kernel_workgroup_size = Op(
    name="kernel.workgroup.size",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read the selected workgroup size dimension. A launch configuration contract can make this an exact fact; otherwise target facts bound the dynamic launch value."),
    results=[Result("result", INDEX, doc="Workgroup size in the selected dimension.")],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_workgroup_size_facts",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%size = kernel.workgroup.size<x> : index"],
)

kernel_workgroup_count = Op(
    name="kernel.workgroup.count",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc="Read the dispatched workgroup count in one grid dimension.",
    results=[Result("result", INDEX, doc="Dispatched workgroup count in the selected dimension.")],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_workgroup_count_facts",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%count = kernel.workgroup.count<x> : index"],
)


# ============================================================================
# Kernel workgroup-cluster query ops
# ============================================================================

kernel_cluster_id = Op(
    name="kernel.cluster.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read one coordinate of the current workgroup cluster within the dispatch cluster grid. The global workgroup coordinate in a dimension is cluster.id * cluster.size + cluster.workgroup.id."),
    results=[
        Result(
            "result",
            INDEX,
            doc="Current workgroup-cluster coordinate in the selected dimension.",
        ),
    ],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_cluster_id_facts",
    canonicalize="loom_kernel_cluster_id_canonicalize",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%cluster = kernel.cluster.id<x> : index"],
)

kernel_cluster_workgroup_id = Op(
    name="kernel.cluster.workgroup.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read one coordinate of the current workgroup within its workgroup cluster. The coordinate is zero for an ordinary non-clustered launch."),
    results=[
        Result(
            "result",
            INDEX,
            doc="Current workgroup coordinate within its cluster.",
        ),
    ],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_cluster_workgroup_id_facts",
    canonicalize="loom_kernel_cluster_workgroup_id_canonicalize",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%local_cluster_id = kernel.cluster.workgroup.id<y> : index"],
)

kernel_cluster_workgroup_flat_id = Op(
    name="kernel.cluster.workgroup.flat_id",
    group=kernel_ops,
    builder_name="cluster_workgroup_flat_id",
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read the row-major flat coordinate of the current workgroup within its workgroup cluster, with x as the minor dimension."),
    results=[
        Result(
            "result",
            INDEX,
            doc="Flat current-workgroup coordinate within its cluster.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_cluster_workgroup_flat_id_facts",
    canonicalize="loom_kernel_cluster_workgroup_flat_id_canonicalize",
    format=[COLON, ResultType("result")],
    examples=["%local_cluster_rank = kernel.cluster.workgroup.flat_id : index"],
)

kernel_cluster_size = Op(
    name="kernel.cluster.size",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read the selected workgroup-cluster extent. An ordinary non-clustered launch has extent one in every dimension."),
    results=[
        Result(
            "result",
            INDEX,
            doc="Workgroup-cluster extent in the selected dimension.",
        ),
    ],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_cluster_size_facts",
    canonicalize="loom_kernel_cluster_size_canonicalize",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%cluster_size = kernel.cluster.size<y> : index"],
)

kernel_cluster_count = Op(
    name="kernel.cluster.count",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read the number of workgroup clusters in one dispatch dimension. This is the exact quotient of workgroup.count by cluster.size."),
    results=[
        Result(
            "result",
            INDEX,
            doc="Dispatched workgroup-cluster count in the selected dimension.",
        ),
    ],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_cluster_count_facts",
    canonicalize="loom_kernel_cluster_count_canonicalize",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%cluster_count = kernel.cluster.count<y> : index"],
)

kernel_workitem_dispatch_id = Op(
    name="kernel.workitem.dispatch.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=(
        "Read one coordinate of the current invocation in the whole dispatch. "
        "This is the logical coordinate formed from workgroup id, workgroup "
        "size, and workitem id; target lowering may materialize it directly or "
        "derive it from lower-level launch registers."
    ),
    results=[Result("result", INDEX, doc="Current workitem coordinate in the selected dispatch dimension.")],
    attrs=[
        AttrDef(
            "dimension",
            ATTR_TYPE_ENUM,
            enum_def=KernelDimension,
            doc="Coordinate axis to read.",
        ),
    ],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_workitem_dispatch_id_facts",
    canonicalize="loom_kernel_workitem_dispatch_id_canonicalize",
    format=[TemplateParam("dimension"), COLON, ResultType("result")],
    examples=["%gid = kernel.workitem.dispatch.id<x> : index"],
)


# ============================================================================
# Kernel subgroup query ops
# ============================================================================

kernel_subgroup_id = Op(
    name="kernel.subgroup.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc="Read the current subgroup coordinate within the workgroup.",
    results=[Result("result", INDEX, doc="Current subgroup id within the workgroup.")],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_subgroup_id_facts",
    format=[COLON, ResultType("result")],
    examples=["%sg = kernel.subgroup.id : index"],
)

kernel_subgroup_count = Op(
    name="kernel.subgroup.count",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc="Read the number of subgroups in the current workgroup.",
    results=[Result("result", INDEX, doc="Subgroup count in the workgroup.")],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_subgroup_count_facts",
    format=[COLON, ResultType("result")],
    examples=["%count = kernel.subgroup.count : index"],
)

kernel_subgroup_size = Op(
    name="kernel.subgroup.size",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc=("Read the execution width of the current subgroup. The width includes inactive lanes and may exceed the workgroup's invocation count."),
    results=[Result("result", INDEX, doc="Current subgroup size.")],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_subgroup_size_facts",
    format=[COLON, ResultType("result")],
    examples=["%size = kernel.subgroup.size : index"],
)

kernel_subgroup_lane_id = Op(
    name="kernel.subgroup.lane.id",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    invocation_input=True,
    doc="Read the current invocation coordinate within its subgroup.",
    results=[Result("result", INDEX, doc="Current subgroup lane id.")],
    traits=[PURE, _KERNEL_EXECUTION_CONTEXT],
    facts="loom_kernel_subgroup_lane_id_facts",
    format=[COLON, ResultType("result")],
    examples=["%lane = kernel.subgroup.lane.id : index"],
)


# ============================================================================
# Kernel subgroup collectives
# ============================================================================

kernel_subgroup_shuffle = Op(
    name="kernel.subgroup.shuffle",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Move a scalar or rank-1 vector value across lanes of the current "
        "subgroup. The result value has the same type as the input value, and "
        "the valid result reports whether the named source lane participated."
    ),
    operands=[
        Operand("value", ANY, doc="Per-invocation value to move."),
        Operand("offset", INTEGER, doc="i32 lane offset or lane index interpreted by mode."),
        Operand("width", INTEGER, doc="i32 active subgroup width."),
    ],
    results=[
        Result("result", ANY, doc="Value read from the selected source lane."),
        Result("valid", I1, doc="True when the selected source lane is valid."),
    ],
    attrs=[
        AttrDef("mode", ATTR_TYPE_ENUM, enum_def=KernelSubgroupShuffleMode, doc="Lane addressing mode."),
    ],
    constraints=[SameType("value", "result")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_shuffle_verify",
    format=[
        TemplateParam("mode"),
        Ref("value"),
        COMMA,
        Ref("offset"),
        COMMA,
        Ref("width"),
        COLON,
        TypeOf("value"),
        COMMA,
        TypeOf("offset"),
        COMMA,
        TypeOf("width"),
    ],
    examples=["%r, %valid = kernel.subgroup.shuffle<xor> %v, %offset, %width : f32, i32, i32"],
)

kernel_subgroup_broadcast = Op(
    name="kernel.subgroup.broadcast",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Broadcast a scalar or rank-1 vector value from one named subgroup lane.",
    operands=[
        Operand("value", ANY, doc="Per-invocation source value."),
        Operand("lane", INTEGER, doc="i32 lane id to broadcast from."),
    ],
    results=[Result("result", ANY, doc="Broadcast value.")],
    constraints=[SameType("value", "result")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_broadcast_verify",
    facts="loom_kernel_subgroup_broadcast_facts",
    format=[
        Ref("value"),
        kw("from"),
        Ref("lane"),
        COLON,
        TypeOf("value"),
        COMMA,
        TypeOf("lane"),
    ],
    examples=["%r = kernel.subgroup.broadcast %v from %lane : f32, i32"],
)

kernel_subgroup_broadcast_first = Op(
    name="kernel.subgroup.broadcast.first",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Broadcast a scalar or rank-1 vector value from the first active subgroup lane.",
    operands=[Operand("value", ANY, doc="Per-invocation source value.")],
    results=[Result("result", ANY, doc="Broadcast value.")],
    constraints=[SameType("value", "result")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_value_result_verify",
    facts="loom_kernel_subgroup_broadcast_first_facts",
    format=[Ref("value"), COLON, TypeOf("value")],
    examples=["%r = kernel.subgroup.broadcast.first %v : f32"],
)


CollectiveMathFlags = EnumDef(
    "CollectiveMathFlags",
    [
        EnumCase(
            "preserve",
            1,
            doc=(
                "Require a parallel tree of source-format combining operations, "
                "preserving their rounding, subnormal, signed-zero, and nonfinite "
                "semantics. This does not prescribe a tree or serial evaluation order."
            ),
        ),
    ],
    doc=(
        "Floating-point collective requirements. Without preserve, sums and "
        "products use the target's native collective arithmetic, including its "
        "intermediate precision and exceptional-value behavior. Extrema always "
        "retain the selected combining kind's NaN and signed-zero semantics. "
        "Unsupported requirements fail compilation rather than weakening semantics."
    ),
)

_COLLECTIVE_MATH_DOC = (
    " Each active contribution participates once per component; association is "
    "unspecified. Floating sums and products default to native target arithmetic, "
    "which may change signed zeros, flush subnormals, or relax nonfinite handling. "
    "The optional preserve requirement instead evaluates each combine with the "
    "source format's arithmetic semantics. Neither mode promises serial-reference "
    "bits, reproducibility, or a correctly rounded real-number sum. Integer "
    "arithmetic and the selected floating-extremum kind keep their exact semantics."
)


def _collective_combining_attrs() -> list[AttrDef]:
    return [
        AttrDef("kind", ATTR_TYPE_ENUM, enum_def=CombiningKind, doc="Combining operation."),
        AttrDef(
            "math",
            ATTR_TYPE_FLAGS,
            optional=True,
            enum_def=CollectiveMathFlags,
            doc="Optional floating-point preservation requirement; omission selects native arithmetic.",
        ),
    ]


def _clustered_combining_attrs() -> list[AttrDef]:
    return [
        *_collective_combining_attrs(),
        AttrDef("cluster_size", ATTR_TYPE_I64, optional=True, doc="Optional clustered subgroup size."),
        AttrDef("cluster_stride", ATTR_TYPE_I64, optional=True, doc="Optional clustered subgroup stride."),
    ]


kernel_subgroup_reduce = Op(
    name="kernel.subgroup.reduce",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Reduce a scalar or rank-1 vector value across the current subgroup." + _COLLECTIVE_MATH_DOC,
    operands=[Operand("value", ANY, doc="Per-invocation value to reduce.")],
    results=[Result("result", ANY, doc="Reduced value.")],
    attrs=_clustered_combining_attrs(),
    constraints=[SameType("value", "result")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_reduce_verify",
    facts="loom_kernel_subgroup_reduce_facts",
    format=[
        TemplateParamFlags("kind", "math"),
        Ref("value"),
        AttrDict(),
        COLON,
        TypeOf("value"),
    ],
    examples=["%sum = kernel.subgroup.reduce<addf> %v : f32"],
)

kernel_subgroup_scan = Op(
    name="kernel.subgroup.scan",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Prefix-scan a scalar or rank-1 vector value across the current subgroup." + _COLLECTIVE_MATH_DOC,
    operands=[Operand("value", ANY, doc="Per-invocation value to scan.")],
    results=[Result("result", ANY, doc="Scanned value.")],
    attrs=[
        *_clustered_combining_attrs(),
        AttrDef("mode", ATTR_TYPE_ENUM, enum_def=KernelScanMode, doc="Inclusive or exclusive scan."),
        AttrDef("direction", ATTR_TYPE_ENUM, enum_def=KernelScanDirection, doc="Lane order to scan."),
    ],
    constraints=[SameType("value", "result")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_scan_verify",
    facts="loom_kernel_scan_facts",
    format=[
        TemplateParamFlags("kind", "math"),
        Ref("value"),
        AttrDict(),
        COLON,
        TypeOf("value"),
    ],
    examples=["%prefix = kernel.subgroup.scan<addf> %v {mode = inclusive, direction = forward} : f32"],
)

kernel_subgroup_vote_any = Op(
    name="kernel.subgroup.vote.any",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return true when any active subgroup lane has a true predicate.",
    operands=[Operand("predicate", I1, doc="Per-invocation predicate.")],
    results=[Result("result", I1, doc="Subgroup-uniform vote result.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    facts="loom_kernel_subgroup_vote_any_facts",
    format=[Ref("predicate"), COLON, TypeOf("predicate")],
    examples=["%any = kernel.subgroup.vote.any %p : i1"],
)

kernel_subgroup_vote_all = Op(
    name="kernel.subgroup.vote.all",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return true when all active subgroup lanes have a true predicate.",
    operands=[Operand("predicate", I1, doc="Per-invocation predicate.")],
    results=[Result("result", I1, doc="Subgroup-uniform vote result.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    facts="loom_kernel_subgroup_vote_all_facts",
    format=[Ref("predicate"), COLON, TypeOf("predicate")],
    examples=["%all = kernel.subgroup.vote.all %p : i1"],
)

kernel_subgroup_vote_ballot = Op(
    name="kernel.subgroup.vote.ballot",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return an integer mask of active subgroup lanes whose predicate is true.",
    operands=[Operand("predicate", I1, doc="Per-invocation predicate.")],
    results=[Result("mask", INTEGER, doc="Integer subgroup lane mask.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_mask_result_verify",
    facts="loom_kernel_subgroup_vote_ballot_facts",
    format=[Ref("predicate"), COLON, TypeOf("predicate"), ARROW, ResultType("mask")],
    examples=["%mask = kernel.subgroup.vote.ballot %p : i1 -> i64"],
)

kernel_subgroup_active_mask = Op(
    name="kernel.subgroup.active.mask",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return an integer mask of the currently active subgroup lanes.",
    results=[Result("mask", INTEGER, doc="Integer active-lane mask.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_mask_result_verify",
    facts="loom_kernel_subgroup_active_mask_facts",
    format=[COLON, ResultType("mask")],
    examples=["%mask = kernel.subgroup.active.mask : i64"],
)

kernel_subgroup_match_any = Op(
    name="kernel.subgroup.match.any",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return a lane mask of active subgroup invocations with the same scalar value.",
    operands=[Operand("value", SCALAR, doc="Value to compare across active subgroup lanes.")],
    results=[Result("mask", INTEGER, doc="Integer lane-equality mask.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_mask_result_verify",
    facts="loom_kernel_subgroup_match_any_facts",
    format=[Ref("value"), COLON, TypeOf("value"), ARROW, ResultType("mask")],
    examples=["%mask = kernel.subgroup.match.any %v : i32 -> i64"],
)

kernel_subgroup_match_all = Op(
    name="kernel.subgroup.match.all",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return a lane mask and predicate describing whether all active subgroup lanes hold the same scalar value.",
    operands=[Operand("value", SCALAR, doc="Value to compare across active subgroup lanes.")],
    results=[
        Result("mask", INTEGER, doc="Integer lane-equality mask."),
        Result("all_equal", I1, doc="True when all active lanes match."),
    ],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_subgroup_match_all_verify",
    facts="loom_kernel_subgroup_match_all_facts",
    format=[
        Ref("value"),
        COLON,
        TypeOf("value"),
        ARROW,
        ResultTypeList("mask", parens=False),
    ],
    examples=["%mask, %all = kernel.subgroup.match.all %v : i32 -> i64, i1"],
)


# ============================================================================
# Kernel workgroup collectives
# ============================================================================

kernel_workgroup_reduce = Op(
    name="kernel.workgroup.reduce",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Reduce one or more independent scalar or rank-1 vector payloads at one workgroup convergence point. Each result has the type of the operand in the same position. All payloads share the combining kind and math requirement; no combination occurs between payloads."
    + _COLLECTIVE_MATH_DOC,
    operands=[Operand("values", ANY, variadic=True, doc="Nonempty independent per-invocation payloads to reduce.")],
    results=[Result("results", ANY, variadic=True, doc="Workgroup-uniform results corresponding positionally to the payloads.")],
    attrs=_collective_combining_attrs(),
    constraints=[VariadicValuesMatch("values", "results")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_workgroup_reduce_verify",
    facts="loom_kernel_workgroup_reduce_facts",
    format=[TemplateParamFlags("kind", "math"), Refs("values"), COLON, TypesOf("results")],
    examples=[
        "%sum = kernel.workgroup.reduce<addf> %v : f32",
        "%sum, %moment = kernel.workgroup.reduce<addf> %value, %squared : f32, vector<4xf32>",
    ],
)

kernel_workgroup_scan = Op(
    name="kernel.workgroup.scan",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Prefix-scan a scalar or rank-1 vector value across the current workgroup. "
        "Workitems are ordered by x + size_x * (y + size_y * z), independently of "
        "their physical subgroup or lane assignment. Forward scans use increasing "
        "order; reverse scans use decreasing order. Vector components scan "
        "independently. An exclusive scan's empty prefix has the combining kind's "
        "empty value, such as zero for addition or one for multiplication; that "
        "value is not an additional contribution to nonempty prefixes."
    )
    + _COLLECTIVE_MATH_DOC,
    operands=[Operand("value", ANY, doc="Per-invocation value to scan.")],
    results=[Result("result", ANY, doc="Scanned value.")],
    attrs=[
        *_collective_combining_attrs(),
        AttrDef("mode", ATTR_TYPE_ENUM, enum_def=KernelWorkgroupScanMode, doc="Inclusive or exclusive scan."),
        AttrDef("direction", ATTR_TYPE_ENUM, enum_def=KernelWorkgroupScanDirection, doc="Workitem order to scan."),
    ],
    constraints=[SameType("value", "result")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_workgroup_scan_verify",
    facts="loom_kernel_scan_facts",
    format=[
        TemplateParamFlags("kind", "math"),
        Ref("value"),
        AttrDict(),
        COLON,
        TypeOf("value"),
    ],
    examples=[
        "%prefix = kernel.workgroup.scan<addf> %v {direction = forward, mode = inclusive} : f32",
        "%offset = kernel.workgroup.scan<addi> %count {direction = forward, mode = exclusive} : i32",
    ],
)

kernel_workgroup_vote_any = Op(
    name="kernel.workgroup.vote.any",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return true when any workgroup invocation has a true predicate.",
    operands=[Operand("predicate", I1, doc="Per-invocation predicate.")],
    results=[Result("result", I1, doc="Workgroup-uniform vote result.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    facts="loom_kernel_workgroup_vote_facts",
    format=[Ref("predicate"), COLON, TypeOf("predicate")],
    examples=["%any = kernel.workgroup.vote.any %p : i1"],
)

kernel_workgroup_vote_all = Op(
    name="kernel.workgroup.vote.all",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Return true when all workgroup invocations have a true predicate.",
    operands=[Operand("predicate", I1, doc="Per-invocation predicate.")],
    results=[Result("result", I1, doc="Workgroup-uniform vote result.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    facts="loom_kernel_workgroup_vote_facts",
    format=[Ref("predicate"), COLON, TypeOf("predicate")],
    examples=["%all = kernel.workgroup.vote.all %p : i1"],
)

kernel_workgroup_vote_count = Op(
    name="kernel.workgroup.vote.count",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    phase=OpPhase.EXECUTABLE,
    doc="Count workgroup invocations with a true predicate.",
    operands=[Operand("predicate", I1, doc="Per-invocation predicate.")],
    results=[Result("result", INTEGER, doc="Integer true-predicate count.")],
    traits=_KERNEL_CONVERGENT_TRAITS,
    verify="loom_kernel_workgroup_vote_count_verify",
    facts="loom_kernel_workgroup_vote_facts",
    format=[Ref("predicate"), COLON, TypeOf("predicate"), ARROW, ResultType("result")],
    examples=["%count = kernel.workgroup.vote.count %p : i1 -> i32"],
)


# ============================================================================
# kernel.tensor.lds.descriptor — AMDGPU tensor-memory dgroup bundle
# ============================================================================

kernel_tensor_lds_descriptor = Op(
    name="kernel.tensor.lds.descriptor",
    group=kernel_ops,
    contracts=[ContractFamily.TENSOR_MEMORY],
    doc=(
        "Bundle AMDGPU tensor-memory descriptor groups into one typed SSA "
        "value. The dgroups are the exact operands lowered to "
        "llvm.amdgcn.tensor.load.to.lds or "
        "llvm.amdgcn.tensor.store.from.lds: D0 is vector<4xi32>, D1 is "
        "vector<8xi32>, and optional D2/D3 are vector<4xi32>. Gfx1250 uses "
        "two-group and four-group descriptor forms; the LLVM intrinsic's fifth "
        "D4 operand is lowered as zero because gfx1250 ignores it. The op is "
        "pure and contains no memory endpoints; endpoint views are operands of "
        "the async tensor ops so fact propagation and alias analysis do not "
        "need to decode hardware bitfields."
    ),
    operands=[
        Operand("dgroups", VECTOR, variadic=True, doc="AMDGPU tensor-memory descriptor groups D0..D3."),
    ],
    results=[
        Result("descriptor", ANY, doc="Typed tensor LDS descriptor value."),
    ],
    verify="loom_kernel_tensor_lds_descriptor_verify",
    format=[
        kw("dgroups"),
        GLUE,
        LPAREN,
        Refs("dgroups"),
        RPAREN,
        COLON,
        TypesOf("dgroups"),
        ARROW,
        ResultType("descriptor"),
    ],
    examples=[
        "%desc = kernel.tensor.lds.descriptor dgroups(%d0, %d1) : vector<4xi32>, vector<8xi32> -> kernel.tensor.lds.descriptor",
        "%desc = kernel.tensor.lds.descriptor dgroups(%d0, %d1, %d2, %d3) : vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32> -> kernel.tensor.lds.descriptor",
    ],
)

# ============================================================================
# kernel.barrier — scoped execution barrier with an explicit memory fence
# ============================================================================

kernel_barrier = Op(
    name="kernel.barrier",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    doc=(
        "Synchronize invocations in the current subgroup or workgroup and "
        "fence only the named memory space. Workgroup memory requires "
        "acquire-release ordering. Global memory supports acquire, release, "
        "or acquire-release ordering. To exchange data through both spaces, "
        "use an acquire-release barrier for each space at the same execution "
        "scope. Use kernel.async.wait for async-copy completion and add a "
        "barrier when invocations must also rendezvous."
    ),
    attrs=[
        AttrDef(
            "memory_space",
            ATTR_TYPE_ENUM,
            enum_def=KernelMemorySpace,
            doc="Memory space whose accesses are fenced by the barrier.",
        ),
        AttrDef(
            "ordering",
            ATTR_TYPE_ENUM,
            enum_def=KernelOrdering,
            doc="Memory ordering applied to fenced accesses.",
        ),
        AttrDef(
            "scope",
            ATTR_TYPE_ENUM,
            enum_def=KernelScope,
            doc="Execution scope synchronized by the barrier.",
        ),
    ],
    traits=[MEMORY_FENCE, CONVERGENT],
    verify="loom_kernel_barrier_verify",
    format=[
        TemplateParam("memory_space"),
        Clause("scope", Attr("scope")),
        Clause("ordering", Attr("ordering")),
    ],
    examples=[
        "kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)",
        "kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)",
        "kernel.barrier<global> scope(subgroup) ordering(acq_rel)",
        "kernel.barrier<global> scope(workgroup) ordering(acq_rel)",
        "kernel.barrier<global> scope(workgroup) ordering(release)",
        "kernel.barrier<global> scope(workgroup) ordering(acquire)",
    ],
)

# ============================================================================
# kernel.barrier.arrive/wait — split scoped execution barrier
# ============================================================================

kernel_barrier_arrive = Op(
    name="kernel.barrier.arrive",
    group=kernel_ops,
    builder_name="barrier_arrive",
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    doc=(
        "Arrive at a split execution barrier and begin its memory-ordering "
        "lifetime. Release ordering is applied at arrival; acquire ordering "
        "is completed by the unique kernel.barrier.wait consuming the returned "
        "phase. Every participant in the execution scope must execute matching "
        "dynamic arrive and wait instances. The interval may contain ordinary "
        "per-invocation work and pure calls. Other convergent operations, "
        "barriers, and impure calls must remain outside the interval."
    ),
    results=[
        Result(
            "phase",
            ANY,
            doc="Opaque identity consumed by the matching barrier wait.",
        ),
    ],
    attrs=[
        AttrDef(
            "memory_space",
            ATTR_TYPE_ENUM,
            enum_def=KernelMemorySpace,
            doc="Memory space ordered by the split barrier.",
        ),
        AttrDef(
            "ordering",
            ATTR_TYPE_ENUM,
            enum_def=KernelOrdering,
            doc="Whole-pair memory ordering split across arrival and wait.",
        ),
        AttrDef(
            "scope",
            ATTR_TYPE_ENUM,
            enum_def=KernelScope,
            doc="Execution scope participating in the split barrier.",
        ),
    ],
    traits=[MEMORY_FENCE, CONVERGENT],
    verify="loom_kernel_barrier_arrive_verify",
    format=[
        TemplateParam("memory_space"),
        Clause("scope", Attr("scope")),
        Clause("ordering", Attr("ordering")),
        ARROW,
        ResultType("phase"),
    ],
    examples=[
        "%phase = kernel.barrier.arrive<workgroup> scope(workgroup) ordering(acq_rel) -> kernel.barrier.phase",
    ],
)

kernel_barrier_wait = Op(
    name="kernel.barrier.wait",
    group=kernel_ops,
    builder_name="barrier_wait",
    contracts=[ContractFamily.KERNEL_SYNCHRONIZATION],
    doc=(
        "Wait for every participant in a split-barrier phase to arrive and "
        "complete the acquire portion of that phase's memory ordering. The "
        "operand must be the unique use of a kernel.barrier.arrive result."
    ),
    operands=[
        Operand(
            "phase",
            ANY,
            doc="Phase identity defined by the matching barrier arrival.",
        ),
    ],
    traits=[MEMORY_FENCE, CONVERGENT],
    verify="loom_kernel_barrier_wait_verify",
    format=[Ref("phase"), COLON, TypeOf("phase")],
    examples=[
        "kernel.barrier.wait %phase : kernel.barrier.phase",
    ],
)

# ============================================================================
# kernel.async.copy — initiate a view-to-view asynchronous copy
# ============================================================================


def _async_copy_attrs() -> list[AttrDef]:
    return [
        *_async_cache_attrs(),
        AttrDef(
            "direction",
            ATTR_TYPE_ENUM,
            enum_def=KernelAsyncDirection,
            doc="Required memory-space direction for the transfer.",
        ),
    ]


kernel_async_copy = Op(
    name="kernel.async.copy",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Initiate an asynchronous byte-for-byte transfer between two already "
        "originated views. The source and destination view types may use "
        "different logical element types or shapes, but they must describe the "
        "same logical payload byte count. Each view's layout determines the "
        "addresses visited in logical element order; padding is not copied. "
        "Dimensions may remain symbolic in source; specialization and value "
        "facts must establish equal concrete payload sizes before target "
        "transfer selection. The direction attribute makes the "
        "required memory-space flow explicit. The returned token must be "
        "committed to exactly one kernel.async.group before the copied bytes "
        "are waited or consumed."
    ),
    operands=[
        Operand("source", VIEW, doc="Typed source view whose base is copied from."),
        Operand("dest", VIEW, doc="Typed destination view whose base is copied to."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the initiated copy."),
    ],
    attrs=_async_copy_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_copy_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.copy %src to %dst {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<16xi8> to view<16xi8> -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.copy.mask — predicated view-to-view asynchronous copy
# ============================================================================

kernel_async_copy_mask = Op(
    name="kernel.async.copy.mask",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Predicated form of kernel.async.copy. When predicate is true, the op "
        "initiates the same transfer as kernel.async.copy. When predicate is "
        "false, the op performs no memory access and produces an already "
        "complete token so grouping and waiting remain structurally uniform."
    ),
    operands=[
        Operand("source", VIEW, doc="Typed source view whose base is copied from."),
        Operand("dest", VIEW, doc="Typed destination view whose base is copied to."),
        Operand("predicate", I1, doc="Scalar predicate controlling this invocation's copy."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the predicated copy."),
    ],
    attrs=_async_copy_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_copy_mask_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        COMMA,
        Ref("predicate"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        COMMA,
        TypeOf("predicate"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.copy.mask %src to %dst, %in_bounds {cache_scope = workgroup, cache_temporal = non_temporal, direction = global_to_workgroup} : view<16xi8> to view<16xi8>, i1 -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.gather — subgroup gather into a workgroup destination tile
# ============================================================================

kernel_async_gather = Op(
    name="kernel.async.gather",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Initiate a subgroup-collective asynchronous gather from each "
        "invocation's source view into a lane-contiguous workgroup destination "
        "view. The destination view has one leading subgroup-lane axis and "
        "a trailing lane slot with enough static bytes to hold one source "
        "payload. If the lane slot is larger than the source footprint, the "
        "extra destination bytes are padding bytes with unspecified contents. "
        "The destination denotes the subgroup-uniform base tile; the current "
        "subgroup lane is applied by the op semantics and must not be "
        "pre-applied by forming a lane subview. This directly represents AMDGPU "
        "global_load_lds-style staging, including padded narrow loads, without "
        "requiring a later pass to rediscover that a set of per-lane copies was "
        "really one subgroup LDS DMA operation."
    ),
    operands=[
        Operand("source", VIEW, doc="Per-invocation global-like source fragment."),
        Operand("dest", VIEW, doc="Subgroup-uniform workgroup destination tile with a leading subgroup-lane axis."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the subgroup gather."),
    ],
    attrs=_async_cache_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_gather_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.gather %src_lane to %lds_tile {cache_scope = workgroup, cache_temporal = regular} : view<4xi8> to view<[%wave]x4xi8> -> kernel.async.token",
        "%copy = kernel.async.gather %src_lane to %lds_tile {cache_scope = workgroup, cache_temporal = regular} : view<12xi8> to view<64x16xi8> -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.gather.mask — predicated subgroup gather
# ============================================================================

kernel_async_gather_mask = Op(
    name="kernel.async.gather.mask",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Predicated form of kernel.async.gather. False predicates perform no "
        "source or destination access for the current invocation but still "
        "produce a completed token, preserving a uniform async group shape for "
        "tails and guarded tiles."
    ),
    operands=[
        Operand("source", VIEW, doc="Per-invocation global-like source fragment."),
        Operand("dest", VIEW, doc="Subgroup-uniform workgroup destination tile with a leading subgroup-lane axis."),
        Operand("predicate", I1, doc="Scalar predicate controlling this invocation's gather."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the predicated gather."),
    ],
    attrs=_async_cache_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_gather_mask_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        COMMA,
        Ref("predicate"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        COMMA,
        TypeOf("predicate"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.gather.mask %src_lane to %lds_tile, %in_bounds {cache_scope = workgroup, cache_temporal = regular} : view<4xi8> to view<[%wave]x4xi8>, i1 -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.cluster.gather — workgroup-cluster gather into shared memory
# ============================================================================

kernel_async_cluster_gather = Op(
    name="kernel.async.cluster.gather",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Initiate a workgroup-cluster asynchronous load from a global-like "
        "source view into a workgroup/shared-memory destination view. The "
        "required i32 cluster_mask is a semantic participant set: bit N names "
        "flat cluster rank N, with x as the minor dimension. Source and "
        "destination must have the same static "
        "byte footprint, and that footprint must be exactly 1, 4, 8, or 16 "
        "bytes. Every named participant must execute the operation in the same "
        "dynamic order with corresponding lane-local source and destination "
        "addresses. Target lowering maps the participant set, addresses, and "
        "cache policy to the selected machine protocol. The returned token "
        "must be committed to exactly one kernel.async.group."
    ),
    operands=[
        Operand("source", VIEW, doc="Global-like source fragment broadcast across the cluster."),
        Operand("dest", VIEW, doc="Workgroup/LDS destination fragment for this workgroup."),
        Operand("cluster_mask", INTEGER, doc="i32 set of participating flat workgroup-cluster ranks."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the cluster gather."),
    ],
    attrs=_async_cache_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_cluster_gather_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        kw("using"),
        Ref("cluster_mask"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        COMMA,
        TypeOf("cluster_mask"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.cluster.gather %src to %lds using %mask {cache_scope = cluster, cache_temporal = high_temporal} : view<16xi8> to view<16xi8>, i32 -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.cluster.gather.mask — predicated workgroup-cluster gather
# ============================================================================

kernel_async_cluster_gather_mask = Op(
    name="kernel.async.cluster.gather.mask",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Predicated form of kernel.async.cluster.gather. False predicates "
        "perform no source or destination access for the current invocation "
        "but still produce a completed token, preserving a uniform async group "
        "shape for tails and guarded tiles. The cluster_mask remains the "
        "semantic participant set and is distinct from the scalar i1 "
        "predicate."
    ),
    operands=[
        Operand("source", VIEW, doc="Global-like source fragment broadcast across the cluster."),
        Operand("dest", VIEW, doc="Workgroup/LDS destination fragment for this workgroup."),
        Operand("cluster_mask", INTEGER, doc="i32 set of participating flat workgroup-cluster ranks."),
        Operand("predicate", I1, doc="Scalar predicate controlling this invocation's cluster gather."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the predicated cluster gather."),
    ],
    attrs=_async_cache_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_cluster_gather_mask_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        kw("using"),
        Ref("cluster_mask"),
        COMMA,
        Ref("predicate"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        COMMA,
        TypeOf("cluster_mask"),
        COMMA,
        TypeOf("predicate"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.cluster.gather.mask %src to %lds using %mask, %in_bounds {cache_scope = workgroup, cache_temporal = regular} : view<4xi8> to view<4xi8>, i32, i1 -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.tensor.load.to.lds — AMDGPU tensor-memory global-to-LDS transfer
# ============================================================================

kernel_async_tensor_load_to_lds = Op(
    name="kernel.async.tensor.load.to.lds",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC, ContractFamily.TENSOR_MEMORY],
    doc=(
        "Initiate an AMDGPU gfx1250+ tensor-memory load from a global-like "
        "source view into a workgroup/LDS destination view using an explicit "
        "kernel.tensor.lds.descriptor. The descriptor supplies the exact "
        "hardware dgroups, while the source and destination views keep the "
        "logical rank, element type, layout, and memory-space facts visible. "
        "The endpoints must have the same rank in [1, 5], the same 1/2/4/8 "
        "byte element type, and memory spaces global/constant/descriptor to "
        "workgroup. "
        "The returned token must be committed to exactly one kernel.async.group."
    ),
    operands=[
        Operand("source", VIEW, doc="Global-like tensor-memory source view."),
        Operand("dest", VIEW, doc="Workgroup/LDS tensor-memory destination view."),
        Operand("descriptor", ANY, doc="Tensor LDS descriptor supplying AMDGPU dgroups."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the tensor load."),
    ],
    attrs=_async_cache_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_tensor_load_to_lds_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        kw("using"),
        Ref("descriptor"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        COMMA,
        TypeOf("descriptor"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.tensor.load.to.lds %global_tile to %lds_tile using %desc {cache_scope = workgroup, cache_temporal = regular} : view<64x64xf32> to view<64x64xf32>, kernel.tensor.lds.descriptor -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.tensor.store.from.lds — AMDGPU tensor-memory LDS-to-global transfer
# ============================================================================

kernel_async_tensor_store_from_lds = Op(
    name="kernel.async.tensor.store.from.lds",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC, ContractFamily.TENSOR_MEMORY],
    doc=(
        "Initiate an AMDGPU gfx1250+ tensor-memory store from a workgroup/LDS "
        "source view into a global-like destination view using an explicit "
        "kernel.tensor.lds.descriptor. The descriptor supplies the exact "
        "hardware dgroups, while the source and destination views keep the "
        "logical rank, element type, layout, and memory-space facts visible. "
        "The endpoints must have the same rank in [1, 5], the same 1/2/4/8 "
        "byte element type, and memory spaces workgroup to global/descriptor. "
        "The "
        "returned token must be committed to exactly one kernel.async.group."
    ),
    operands=[
        Operand("source", VIEW, doc="Workgroup/LDS tensor-memory source view."),
        Operand("dest", VIEW, doc="Global-like tensor-memory destination view."),
        Operand("descriptor", ANY, doc="Tensor LDS descriptor supplying AMDGPU dgroups."),
    ],
    results=[
        Result("token", ANY, doc="Opaque async-copy token for the tensor store."),
    ],
    attrs=_async_cache_attrs(),
    interfaces=[CachePolicyInterface()],
    effects=[Reads("source"), Writes("dest")],
    verify="loom_kernel_async_tensor_store_from_lds_verify",
    format=[
        Ref("source"),
        kw("to"),
        Ref("dest"),
        kw("using"),
        Ref("descriptor"),
        AttrDict(),
        COLON,
        TypeOf("source"),
        kw("to"),
        TypeOf("dest"),
        COMMA,
        TypeOf("descriptor"),
        ARROW,
        ResultType("token"),
    ],
    examples=[
        "%copy = kernel.async.tensor.store.from.lds %lds_tile to %global_tile using %desc {cache_scope = device, cache_temporal = non_temporal_writeback} : view<64x64xf32> to view<64x64xf32>, kernel.tensor.lds.descriptor -> kernel.async.token",
    ],
)

# ============================================================================
# kernel.async.group — commit async-copy tokens into one ordered group
# ============================================================================

kernel_async_group = Op(
    name="kernel.async.group",
    group=kernel_ops,
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Commit zero or more async copy/gather/cluster/tensor tokens into the "
        "ordered async stream. Empty groups are valid pipeline markers. The "
        "resulting group completes after all committed transfers complete. "
        "Groups are ordered by program order; waiting a group also completes "
        "older groups in the same stream."
    ),
    operands=[
        Operand(
            "tokens",
            ANY,
            variadic=True,
            doc="Async copy, gather, cluster-gather, or tensor-memory tokens to commit into this group.",
        ),
    ],
    results=[
        Result("group", ANY, doc="Opaque async group token to wait."),
    ],
    traits=[UNKNOWN_EFFECTS],
    verify="loom_kernel_async_group_verify",
    format=[
        OptionalGroup(
            [Refs("tokens"), COLON, TypesOf("tokens")],
            anchor="tokens",
        ),
        ARROW,
        ResultType("group"),
    ],
    examples=[
        "%empty = kernel.async.group -> kernel.async.group",
        "%group = kernel.async.group %copy0, %copy1 : kernel.async.token, kernel.async.token -> kernel.async.group",
    ],
)

# ============================================================================
# kernel.async.wait — wait for an ordered async-copy group
# ============================================================================

kernel_async_wait = Op(
    name="kernel.async.wait",
    group=kernel_ops,
    builder_name="wait",
    contracts=[ContractFamily.KERNEL_ASYNC],
    doc=(
        "Wait until a committed async-copy group has completed. This completes "
        "the named group and all older groups in the same ordered async stream. "
        "The required newer_groups value states how many younger groups are "
        "allowed to remain outstanding after the wait, matching AMDGPU "
        "wait.asyncmark and NVVM wait_group count semantics without making "
        "lowering rediscover the software-pipeline distance from scratch. "
        "It is not a workgroup barrier; use kernel.barrier separately when "
        "other invocations must observe the copied destination data."
    ),
    operands=[
        Operand("group", ANY, doc="Async group token to wait."),
    ],
    attrs=[
        AttrDef(
            "newer_groups",
            ATTR_TYPE_I64,
            doc="Maximum number of younger async groups allowed to remain outstanding.",
        ),
    ],
    traits=[UNKNOWN_EFFECTS],
    verify="loom_kernel_async_wait_verify",
    format=[
        Ref("group"),
        AttrDict(),
        COLON,
        TypeOf("group"),
    ],
    examples=[
        "kernel.async.wait %group {newer_groups = 0} : kernel.async.group",
    ],
)

# ============================================================================
# Host launch programs
# ============================================================================

kernel_decl = Op(
    "kernel.decl",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=("Bodyless declaration of a dispatchable kernel. The first signature declares workload values consumed by launch configuration and the launch signature declares the device ABI."),
    traits=[SYMBOL_DEFINE],
    operands=[
        Operand("workloads", ANY, variadic=True),
        Operand("args", ANY, variadic=True),
    ],
    attrs=list(_ENTRY_ATTRS),
    symbol_def=SymbolDefinition(
        field="callee",
        name="kernel",
        interfaces=["func_like", "kernel", "kernel_entry"],
        bytecode_kind="LOOM_SYMBOL_FUNC_DECL",
        fact_domain="loom_func_symbol_fact_domain",
        retain="retain",
        flags=[SymbolDefinitionFlag.DECLARATION],
        kernel_contract=SymbolKernelContract(workload_operands="workloads"),
    ),
    interfaces=[
        FuncLikeInterface(
            callee="callee",
            target="target",
            requires="requires",
            export_symbol="export_symbol",
            export_linkage="export_linkage",
            predicates="predicates",
            args="args",
        )
    ],
    verify="loom_kernel_decl_verify",
    format=[
        *_ENTRY_RETAIN_FORMAT,
        *_ENTRY_TARGET_FORMAT,
        *_ENTRY_EXPORT_FORMAT,
        SymbolRef("callee"),
        Scope([FuncArgs("workloads"), *TARGET_REQUIREMENTS_FORMAT]),
        kw("launch"),
        Scope(
            [
                FuncArgs("args"),
                OptionalGroup(
                    [kw("where"), PredicateList("predicates")],
                    anchor="predicates",
                ),
            ]
        ),
    ],
    examples=[
        "kernel.decl @scale_i32_buffer(%element_count: index) launch(%element_count: index, %input: buffer, %output: buffer)",
        "kernel.decl @no_workload() launch(%output: buffer)",
    ],
)

kernel_entry_decl = Op(
    "kernel.entry.decl",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Bodyless declaration of an executable kernel entry. The declaration owns the device ABI but has no workload-to-workgroup configuration contract, execution geometry, or implementation body."
    ),
    traits=[SYMBOL_DEFINE],
    operands=[
        Operand("args", ANY, variadic=True),
    ],
    attrs=[
        AttrDef("callee", "symbol"),
        AttrDef(
            "target",
            "symbol",
            optional=True,
            symbol_ref=SymbolReference("target", ["target"]),
        ),
        AttrDef("retain", "enum", enum_def=Retain, optional=True),
        target_requirements_attr(),
    ],
    symbol_def=SymbolDefinition(
        field="callee",
        name="kernel entry",
        interfaces=["func_like", "kernel_entry"],
        bytecode_kind="LOOM_SYMBOL_FUNC_DECL",
        fact_domain="loom_func_symbol_fact_domain",
        retain="retain",
        flags=[SymbolDefinitionFlag.DECLARATION],
    ),
    interfaces=[
        FuncLikeInterface(
            callee="callee",
            target="target",
            requires="requires",
            args="args",
        )
    ],
    verify="loom_kernel_entry_decl_verify",
    format=[
        *_ENTRY_RETAIN_FORMAT,
        *_ENTRY_TARGET_FORMAT,
        SymbolRef("callee"),
        Scope([FuncArgs("args"), *TARGET_REQUIREMENTS_FORMAT]),
    ],
    examples=[
        "kernel.entry.decl @fill(%count: index, %output: buffer)",
        "kernel.entry.decl target(@gfx1250) @clustered(%output: buffer)",
    ],
)

kernel_launch = Op(
    "kernel.launch",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Launch a kernel or issue a kernel-scoped pipeline with explicit "
        "configuration and device-ABI operands. Workloads configure a kernel "
        "launch; for a pipeline they supply the leading specialization "
        "arguments."
    ),
    operands=[
        Operand("workloads", ANY, variadic=True),
        Operand("arguments", ANY, variadic=True),
    ],
    attrs=[
        AttrDef(
            "callee",
            "symbol",
            symbol_ref=SymbolReference("kernel or kernel-scoped pipeline", ["kernel", "pipeline"]),
        ),
    ],
    traits=[UNKNOWN_EFFECTS, COMMAND_EFFECT, NoAncestor("kernel.def")],
    interfaces=[
        CallLikeInterface(
            callee="callee",
            operands="arguments",
            results=None,
            kind=CallLikeKind.SEMANTIC,
        )
    ],
    verify="loom_kernel_launch_verify",
    format=[
        SymbolRef("callee"),
        OptionalGroup(
            [GLUE, LBRACKET, Refs("workloads"), RBRACKET],
            anchor="workloads",
        ),
        GLUE,
        LPAREN,
        Refs("arguments"),
        RPAREN,
        COLON,
        OptionalGroup(
            [LBRACKET, TypesOf("workloads"), RBRACKET, GLUE],
            anchor="workloads",
        ),
        LPAREN,
        TypesOf("arguments"),
        RPAREN,
    ],
    examples=[
        "kernel.launch @fill[%count](%count, %output) : [index](index, buffer)",
        "kernel.launch @no_workload(%output) : (buffer)",
        "kernel.launch @no_arguments[%count]() : [index]()",
    ],
)

kernel_dispatch = Op(
    "kernel.dispatch",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Dispatch a resolved kernel.entry.decl with exact workgroup counts "
        "and device-ABI operands. Configured kernel.def and kernel.decl "
        "symbols are invoked with kernel.launch instead. Counts are one to "
        "three index values or one dense view<3xi32> for indirect dispatch. "
        "An optional XYZ workgroup size overrides the executable entry "
        "default for targets supporting dispatch-time workgroup sizes."
    ),
    operands=[
        Operand("workgroup_counts", ANY, variadic=True),
        Operand("arguments", ANY, variadic=True),
        Operand("workgroup_size", INDEX, variadic=True),
    ],
    attrs=[
        AttrDef(
            "callee",
            "symbol",
            symbol_ref=SymbolReference("kernel entry", ["kernel_entry"]),
        ),
    ],
    traits=[UNKNOWN_EFFECTS, COMMAND_EFFECT, NoAncestor("kernel.def")],
    interfaces=[
        CallLikeInterface(
            callee="callee",
            operands="arguments",
            results=None,
            kind=CallLikeKind.SEMANTIC,
        )
    ],
    verify="loom_kernel_dispatch_verify",
    format=[
        SymbolRef("callee"),
        GLUE,
        LBRACKET,
        Refs("workgroup_counts"),
        RBRACKET,
        GLUE,
        LPAREN,
        Refs("arguments"),
        RPAREN,
        OptionalGroup(
            [Clause("workgroup_size", Refs("workgroup_size"))],
            anchor="workgroup_size",
        ),
        COLON,
        LBRACKET,
        TypesOf("workgroup_counts"),
        RBRACKET,
        GLUE,
        LPAREN,
        TypesOf("arguments"),
        RPAREN,
    ],
    examples=[
        "kernel.dispatch @fill[%count](%count, %output) : [index](index, buffer)",
        "kernel.dispatch @fill[%x, %y, %z](%count, %output) : [index, index, index](index, buffer)",
        "kernel.dispatch @fill[%counts](%count, %output) : [view<3xi32>](index, buffer)",
        "kernel.dispatch @fill[%count](%count, %output) workgroup_size(%x, %y, %z) : [index](index, buffer)",
    ],
)

kernel_launch_yield = Op(
    "kernel.launch.yield",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc="Terminate a structured kernel launch schedule region.",
    traits=[TERMINATOR],
    verify="loom_kernel_launch_yield_verify",
    format=[],
    examples=["kernel.launch.yield"],
)


def _launch_schedule(name: str, doc: str) -> Op:
    return Op(
        name,
        group=kernel_ops,
        phase=OpPhase.EXECUTABLE,
        doc=doc,
        regions=[
            RegionDef(
                "body",
                doc=("Nested kernel launches, launch schedules, and pure or deterministic read-only launch preparation."),
                single_block=True,
                terminator="kernel.launch.yield",
            ),
        ],
        # Composition owns ordering; nested operations carry memory effects.
        traits=[
            COMMAND_EFFECT,
            ImplicitTerminator("kernel.launch.yield"),
            NoAncestor("kernel.def"),
        ],
        verify="loom_kernel_launch_schedule_verify",
        canonicalize="loom_command_schedule_canonicalize",
        canonicalize_without_facts=True,
        format=[Region("body")],
        examples=[f"{name} {{\n  kernel.launch.yield\n}}"],
    )


kernel_launch_serial = _launch_schedule(
    "kernel.launch.serial",
    "Order each child launch schedule after the preceding child completes.",
)

kernel_launch_concurrent = _launch_schedule(
    "kernel.launch.concurrent",
    "Run child launch schedules without dependency edges between siblings and join them on exit.",
)

# ============================================================================
# Hardware BVH Ray-Tracing Operations
# ============================================================================

KernelBvhBoxSort = EnumDef(
    "KernelBvhBoxSort",
    [
        EnumCase("closest", 0, doc="Sort intersected boxes by closest hit distance."),
        EnumCase("largest", 1, doc="Sort intersected boxes by largest span (any-hit)."),
        EnumCase("midpoint", 2, doc="Sort intersected boxes by midpoint distance."),
        EnumCase("disabled", 3, doc="Disable hardware box sorting."),
    ],
    doc="Hardware BVH box-intersection sorting heuristic.",
)

kernel_bvh_intersect_ray = Op(
    name="kernel.bvh.intersect.ray",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Intersect a ray with a single BVH4 box or triangle node in global "
        "memory using hardware ray-tracing acceleration (e.g., AMDGPU RDNA 3, "
        "RDNA 3.5, and RDNA 4 image_bvh[64]_intersect_ray). Both 32-bit (i32) "
        "and 64-bit (i64) node_ptr values are buffer-relative encoded node "
        "pointers ((byte_offset >> 3) | node_type) anchored to the "
        "256-byte-aligned bvh buffer base; i64 selects 64-bit node addressing "
        "(supporting >32 GiB BVHs and optional high-bit pointer flags). "
        "Returns four i32 lanes containing sorted child pointers for box nodes "
        "or intersection parameters for triangle nodes."
    ),
    operands=[
        Operand("bvh", BUFFER, doc="Global BVH acceleration-structure buffer."),
        Operand("node_ptr", INTEGER, doc="32-bit or 64-bit BVH node pointer."),
        Operand("ray_extent", FLOAT, doc="Maximum ray travel distance (f32 tmax)."),
        Operand("ray_origin", VECTOR, doc="Ray origin as vector<3xf32>."),
        Operand("ray_dir", VECTOR, doc="Ray direction as vector<3xf32>."),
        Operand("ray_inv_dir", VECTOR, doc="Inverse ray direction (1/dir) as vector<3xf32>."),
    ],
    results=[
        Result("result", VECTOR, doc="Intersection result as vector<4xi32>."),
    ],
    attrs=[
        AttrDef(
            "box_sort",
            ATTR_TYPE_ENUM,
            enum_def=KernelBvhBoxSort,
            optional=True,
            doc="Box-sorting heuristic (defaults to closest).",
        ),
        AttrDef(
            "pointer_flags",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Enable pointer flags in high bits of 64-bit node pointers (defaults to false).",
        ),
        AttrDef(
            "triangle_return_mode",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Return [t_num, t_den, u, v] for triangle hits (defaults to true).",
        ),
    ],
    traits=[_KERNEL_EXECUTION_CONTEXT],
    effects=[Reads("bvh")],
    verify="loom_kernel_bvh_intersect_ray_verify",
    format=[
        Ref("bvh"),
        COMMA,
        Ref("node_ptr"),
        COMMA,
        Ref("ray_extent"),
        COMMA,
        Ref("ray_origin"),
        COMMA,
        Ref("ray_dir"),
        COMMA,
        Ref("ray_inv_dir"),
        AttrDict(),
        COLON,
        TypeOf("bvh"),
        COMMA,
        TypeOf("node_ptr"),
        COMMA,
        TypeOf("ray_extent"),
        COMMA,
        TypeOf("ray_origin"),
        COMMA,
        TypeOf("ray_dir"),
        COMMA,
        TypeOf("ray_inv_dir"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%hit = kernel.bvh.intersect.ray %bvh, %node, %tmax, %orig, %dir, %inv_dir : buffer, i64, f32, vector<3xf32>, vector<3xf32>, vector<3xf32> -> vector<4xi32>",
        "%hit = kernel.bvh.intersect.ray %bvh, %node32, %tmax, %orig, %dir, %inv_dir {box_sort = largest} : buffer, i32, f32, vector<3xf32>, vector<3xf32>, vector<3xf32> -> vector<4xi32>",
    ],
)

kernel_bvh8_intersect_ray = Op(
    name="kernel.bvh8.intersect.ray",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Intersect a ray with a single 8-wide BVH8 node in global memory using "
        "RDNA 4 dual-engine hardware ray-tracing acceleration "
        "(image_bvh8_intersect_ray). Returns ten i32 lanes of hardware "
        "intersection output."
    ),
    operands=[
        Operand("bvh", BUFFER, doc="Global BVH8 acceleration-structure buffer."),
        Operand("node_ptr", INTEGER, doc="32-bit BVH8 node pointer (i32)."),
        Operand("ray_extent", FLOAT, doc="Maximum ray travel distance (f32 tmax)."),
        Operand("instance_mask", INTEGER, doc="8-bit instance cull mask in i32."),
        Operand("ray_origin", VECTOR, doc="Ray origin as vector<3xf32>."),
        Operand("ray_dir", VECTOR, doc="Ray direction as vector<3xf32>."),
    ],
    results=[
        Result("result", VECTOR, doc="Intersection result as vector<10xi32>."),
    ],
    attrs=[
        AttrDef(
            "box_sort",
            ATTR_TYPE_ENUM,
            enum_def=KernelBvhBoxSort,
            optional=True,
            doc="Box-sorting heuristic (defaults to closest).",
        ),
        AttrDef(
            "sort_triangles_first",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Sort triangle hits ahead of box hits (defaults to true).",
        ),
        AttrDef(
            "wide_sort",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Enable 8-wide box sorting (defaults to true).",
        ),
        AttrDef(
            "compressed_format",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Use RDNA 4 compressed BVH8 node format (defaults to true).",
        ),
    ],
    traits=[_KERNEL_EXECUTION_CONTEXT],
    effects=[Reads("bvh")],
    verify="loom_kernel_bvh8_intersect_ray_verify",
    format=[
        Ref("bvh"),
        COMMA,
        Ref("node_ptr"),
        COMMA,
        Ref("ray_extent"),
        COMMA,
        Ref("instance_mask"),
        COMMA,
        Ref("ray_origin"),
        COMMA,
        Ref("ray_dir"),
        AttrDict(),
        COLON,
        TypeOf("bvh"),
        COMMA,
        TypeOf("node_ptr"),
        COMMA,
        TypeOf("ray_extent"),
        COMMA,
        TypeOf("instance_mask"),
        COMMA,
        TypeOf("ray_origin"),
        COMMA,
        TypeOf("ray_dir"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%hit = kernel.bvh8.intersect.ray %bvh, %node, %tmax, %mask, %orig, %dir : buffer, i32, f32, i32, vector<3xf32>, vector<3xf32> -> vector<10xi32>",
    ],
)

kernel_bvh_dual_intersect_ray = Op(
    name="kernel.bvh.dual.intersect.ray",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Intersect a ray simultaneously with two QBVH (BVH4) nodes in global "
        "memory using RDNA 4 dual-engine hardware ray-tracing acceleration "
        "(image_bvh_dual_intersect_ray). Returns ten i32 lanes of hardware "
        "intersection output."
    ),
    operands=[
        Operand("bvh", BUFFER, doc="Global BVH acceleration-structure buffer."),
        Operand("node_ptrs", VECTOR, doc="Two 32-bit QBVH node pointers as vector<2xi32>."),
        Operand("ray_extent", FLOAT, doc="Maximum ray travel distance (f32 tmax)."),
        Operand("instance_mask", INTEGER, doc="8-bit instance cull mask in i32."),
        Operand("ray_origin", VECTOR, doc="Ray origin as vector<3xf32>."),
        Operand("ray_dir", VECTOR, doc="Ray direction as vector<3xf32>."),
    ],
    results=[
        Result("result", VECTOR, doc="Intersection result as vector<10xi32>."),
    ],
    attrs=[
        AttrDef(
            "box_sort",
            ATTR_TYPE_ENUM,
            enum_def=KernelBvhBoxSort,
            optional=True,
            doc="Box-sorting heuristic (defaults to closest).",
        ),
        AttrDef(
            "sort_triangles_first",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Sort triangle hits ahead of box hits (defaults to false).",
        ),
        AttrDef(
            "wide_sort",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Enable wide box sorting (defaults to false).",
        ),
        AttrDef(
            "compressed_format",
            ATTR_TYPE_BOOL,
            optional=True,
            doc="Use compressed node format (defaults to false).",
        ),
    ],
    traits=[_KERNEL_EXECUTION_CONTEXT],
    effects=[Reads("bvh")],
    verify="loom_kernel_bvh_dual_intersect_ray_verify",
    format=[
        Ref("bvh"),
        COMMA,
        Ref("node_ptrs"),
        COMMA,
        Ref("ray_extent"),
        COMMA,
        Ref("instance_mask"),
        COMMA,
        Ref("ray_origin"),
        COMMA,
        Ref("ray_dir"),
        AttrDict(),
        COLON,
        TypeOf("bvh"),
        COMMA,
        TypeOf("node_ptrs"),
        COMMA,
        TypeOf("ray_extent"),
        COMMA,
        TypeOf("instance_mask"),
        COMMA,
        TypeOf("ray_origin"),
        COMMA,
        TypeOf("ray_dir"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%hit = kernel.bvh.dual.intersect.ray %bvh, %nodes, %tmax, %mask, %orig, %dir : buffer, vector<2xi32>, f32, i32, vector<3xf32>, vector<3xf32> -> vector<10xi32>",
    ],
)

kernel_bvh_stack_push_pop = Op(
    name="kernel.bvh.stack.push.pop",
    group=kernel_ops,
    phase=OpPhase.EXECUTABLE,
    doc=(
        "Push up to 4 or 8 BVH child nodes onto a per-lane LDS traversal stack "
        "and pop the next 1 or 2 nodes to visit in a single hardware DS "
        "instruction (RDNA 3/3.5 ds_bvh_stack_rtn_b32; RDNA 4 "
        "ds_bvh_stack_push4_pop1_rtn_b32, ds_bvh_stack_push8_pop1_rtn_b32, "
        "ds_bvh_stack_push8_pop2_rtn_b64). Returns (popped, next_stack_ptr)."
    ),
    operands=[
        Operand("stack", BUFFER, doc="Workgroup/LDS backing buffer for the traversal stack."),
        Operand("stack_ptr", INTEGER, doc="Current per-lane LDS stack pointer (i32)."),
        Operand("node_offset", INTEGER, doc="Node offset / last visited node (i32 data0)."),
        Operand("children", VECTOR, doc="Candidate child nodes as vector<4xi32> or vector<8xi32>."),
    ],
    results=[
        Result("popped", ANY, doc="Popped node (i32) or pair of nodes (vector<2xi32>)."),
        Result("next_stack_ptr", INTEGER, doc="Updated per-lane LDS stack pointer (i32)."),
    ],
    attrs=[
        AttrDef(
            "stack_limit",
            ATTR_TYPE_I64,
            doc="Hardware stack limit / entry count encoded in the DS 16-bit offset (0..65535).",
        ),
    ],
    traits=[_KERNEL_EXECUTION_CONTEXT],
    effects=[Reads("stack"), Writes("stack")],
    verify="loom_kernel_bvh_stack_push_pop_verify",
    format=[
        Ref("stack"),
        COMMA,
        Ref("stack_ptr"),
        COMMA,
        Ref("node_offset"),
        COMMA,
        Ref("children"),
        AttrDict(),
        COLON,
        TypeOf("stack"),
        COMMA,
        TypeOf("stack_ptr"),
        COMMA,
        TypeOf("node_offset"),
        COMMA,
        TypeOf("children"),
        ARROW,
        ResultType("popped"),
        COMMA,
        ResultType("next_stack_ptr"),
    ],
    examples=[
        "%node, %sp1 = kernel.bvh.stack.push.pop %stack, %sp0, %off, %children {stack_limit = 64} : buffer, i32, i32, vector<4xi32> -> i32, i32",
        "%nodes, %sp1 = kernel.bvh.stack.push.pop %stack, %sp0, %off, %children8 {stack_limit = 64} : buffer, i32, i32, vector<8xi32> -> vector<2xi32>, i32",
    ],
)

# ============================================================================
# Registry
# ============================================================================

ALL_KERNEL_TYPES: tuple[TypeDef, ...] = (
    kernel_async_group_type,
    kernel_async_token_type,
    kernel_tensor_lds_descriptor_type,
    kernel_barrier_phase_type,
)

ALL_KERNEL_OPS: tuple[Op, ...] = (
    kernel_def,
    kernel_launch_config,
    kernel_return,
    kernel_exit,
    kernel_barrier,
    kernel_async_copy,
    kernel_async_copy_mask,
    kernel_async_gather,
    kernel_async_gather_mask,
    kernel_async_group,
    kernel_async_wait,
    kernel_tensor_lds_descriptor,
    kernel_async_tensor_load_to_lds,
    kernel_async_tensor_store_from_lds,
    kernel_async_cluster_gather,
    kernel_async_cluster_gather_mask,
    kernel_workitem_id,
    kernel_workgroup_id,
    kernel_workgroup_size,
    kernel_workgroup_count,
    kernel_workitem_dispatch_id,
    kernel_subgroup_id,
    kernel_subgroup_count,
    kernel_subgroup_size,
    kernel_subgroup_lane_id,
    kernel_subgroup_shuffle,
    kernel_subgroup_broadcast,
    kernel_subgroup_broadcast_first,
    kernel_subgroup_reduce,
    kernel_subgroup_scan,
    kernel_subgroup_vote_any,
    kernel_subgroup_vote_all,
    kernel_subgroup_vote_ballot,
    kernel_subgroup_active_mask,
    kernel_subgroup_match_any,
    kernel_subgroup_match_all,
    kernel_workgroup_reduce,
    kernel_workgroup_scan,
    kernel_workgroup_vote_any,
    kernel_workgroup_vote_all,
    kernel_workgroup_vote_count,
    kernel_assert,
    kernel_cluster_id,
    kernel_cluster_workgroup_id,
    kernel_cluster_workgroup_flat_id,
    kernel_cluster_size,
    kernel_cluster_count,
    kernel_decl,
    kernel_entry_decl,
    kernel_launch,
    kernel_dispatch,
    kernel_launch_yield,
    kernel_launch_serial,
    kernel_launch_concurrent,
    kernel_barrier_arrive,
    kernel_barrier_wait,
    kernel_bvh_intersect_ray,
    kernel_bvh8_intersect_ray,
    kernel_bvh_dual_intersect_ray,
    kernel_bvh_stack_push_pop,
)
