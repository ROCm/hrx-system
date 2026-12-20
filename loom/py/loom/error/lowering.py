# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""LOWERING domain — pass legality and unsupported mappings."""

from loom.errors import ErrorDef, ErrorDomain, ErrorParam, ParamKind, Severity

# ERR_LOWERING_022: Kernel async group has no wait in the current stream.
ERR_LOWERING_022 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=22,
    severity=Severity.ERROR,
    summary="Kernel async group has no wait in the current stream.",
    message=(
        "{phase_name} requires {op_name} to be waited in the current "
        "straight-line async stream"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Wait the async group in the same straight-line stream or lower it "
        "with a pipeline-aware async strategy"
    ),
)

# ERR_LOWERING_023: Kernel async group is carried outside the stream.
ERR_LOWERING_023 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=23,
    severity=Severity.ERROR,
    summary="Kernel async group is carried outside the stream.",
    message=(
        "{phase_name} cannot lower {op_name} whose group value has a non-wait use"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Keep async groups in a straight-line group/wait stream or run a "
        "pipeline-aware legality path before lowering"
    ),
)

# ERR_LOWERING_024: Kernel async movement cannot be described.
ERR_LOWERING_024 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=24,
    severity=Severity.ERROR,
    summary="Kernel async movement cannot be described.",
    message=(
        "{phase_name} cannot describe the movement endpoints for {op_name}; "
        "movement rejection bits are {rejection_bits}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("rejection_bits", ParamKind.U64),
    ),
    fix_hint=(
        "Refine async transfer operands so their source and destination view "
        "regions can be described by movement analysis"
    ),
)

# ERR_LOWERING_025: Kernel async token producer is not an async view movement.
ERR_LOWERING_025 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=25,
    severity=Severity.ERROR,
    summary="Kernel async token producer is not an async view movement.",
    message=(
        "{phase_name} requires the token producer for {op_name} to be an async "
        "view movement"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Group only tokens produced by kernel async transfer operations whose "
        "destination is a view"
    ),
)

# ERR_LOWERING_026: Kernel async destination overlaps a pending destination.
ERR_LOWERING_026 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=26,
    severity=Severity.ERROR,
    summary="Kernel async destination overlaps a pending destination.",
    message=(
        "{phase_name} found {op_name} whose destination may overlap an earlier "
        "uncompleted async destination"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Wait the earlier async group before issuing an overlapping async "
        "destination or prove the destination views are disjoint"
    ),
)

# ERR_LOWERING_027: Synchronous write overlaps a pending async destination.
ERR_LOWERING_027 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=27,
    severity=Severity.ERROR,
    summary="Synchronous write overlaps a pending async destination.",
    message=(
        "{phase_name} found {op_name} writing a view that may overlap a "
        "pending async destination before wait"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Wait the pending async group before the synchronous write or prove the "
        "written view is disjoint"
    ),
)

# ERR_LOWERING_028: Synchronous read overlaps a pending async destination.
ERR_LOWERING_028 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=28,
    severity=Severity.ERROR,
    summary="Synchronous read overlaps a pending async destination.",
    message=(
        "{phase_name} found {op_name} reading a view that may observe a "
        "pending async destination before wait"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Wait the pending async group before the synchronous read or prove the "
        "read view is disjoint"
    ),
)

# ERR_LOWERING_029: Kernel async wait references an uncommitted group.
ERR_LOWERING_029 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=29,
    severity=Severity.ERROR,
    summary="Kernel async wait references an uncommitted group.",
    message=(
        "{phase_name} requires {op_name} to wait a group committed in the "
        "current straight-line async stream"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Move the wait after the matching kernel.async.group in the same block "
        "or use a pipeline-aware async lowering path"
    ),
)

# ERR_LOWERING_030: Kernel async wait references an already completed group.
ERR_LOWERING_030 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=30,
    severity=Severity.ERROR,
    summary="Kernel async wait references an already completed group.",
    message=(
        "{phase_name} found {op_name} waiting an async group already completed "
        "by an earlier wait"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Remove the duplicate wait or wait a younger group that is still outstanding"
    ),
)

# ERR_LOWERING_031: Kernel async wait count does not match stream depth.
ERR_LOWERING_031 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=31,
    severity=Severity.ERROR,
    summary="Kernel async wait count does not match stream depth.",
    message=(
        "{phase_name} found {op_name} with newer_groups {actual_newer_groups}, "
        "but {expected_newer_groups} younger async groups remain outstanding"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("actual_newer_groups", ParamKind.I64),
        ErrorParam("expected_newer_groups", ParamKind.U64),
    ),
    fix_hint=(
        "Set newer_groups to the number of younger uncompleted groups that "
        "remain after this wait"
    ),
)

# ERR_LOWERING_032: Kernel async group leaves a block before wait.
ERR_LOWERING_032 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=32,
    severity=Severity.ERROR,
    summary="Kernel async group leaves a block before wait.",
    message=("{phase_name} requires {op_name} to be waited before leaving its block"),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Wait the async group along every control-flow path before leaving the "
        "block or move the async stream into a pipeline-aware region"
    ),
)

# ERR_LOWERING_033: Kernel async group token has no producer op.
ERR_LOWERING_033 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=33,
    severity=Severity.ERROR,
    summary="Kernel async group token has no producer op.",
    message=(
        "{phase_name} requires every token operand of {op_name} to be produced "
        "by a local async transfer op"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Commit only tokens produced in the current function by kernel async "
        "transfer operations"
    ),
)

# ERR_LOWERING_034: Math legalization policy is unavailable.
ERR_LOWERING_034 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=34,
    severity=Severity.ERROR,
    summary="Math legalization policy is unavailable.",
    message=(
        "{phase_name} requires a target math policy for {contract_key} before "
        "legalizing {op_name}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("contract_key", ParamKind.STRING),
    ),
    fix_hint=(
        "Attach a target with a linked math policy or run legalize-math only "
        "after target selection"
    ),
)

# ERR_LOWERING_035: Math legalization recipe is unavailable.
ERR_LOWERING_035 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=35,
    severity=Severity.ERROR,
    summary="Math legalization recipe is unavailable.",
    message=(
        "{phase_name} selected recipe {recipe_name} for {op_name} through "
        "{policy_name}, but no recipe row handles {math_op} in {lane_domain} "
        "lanes of {element_type} under {constraint_key}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("policy_name", ParamKind.STRING),
        ErrorParam("recipe_name", ParamKind.STRING),
        ErrorParam("math_op", ParamKind.STRING),
        ErrorParam("lane_domain", ParamKind.STRING),
        ErrorParam("element_type", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
    ),
    fix_hint=(
        "Link the selected math recipe shard or change the target policy to "
        "keep or reject the operation"
    ),
)

# ERR_LOWERING_036: Math legalization policy rejected an operation.
ERR_LOWERING_036 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=36,
    severity=Severity.ERROR,
    summary="Math legalization policy rejected an operation.",
    message=(
        "{phase_name} policy {policy_name} rejected {op_name} for {math_op} "
        "in {lane_domain} lanes of {element_type} under {constraint_key}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("policy_name", ParamKind.STRING),
        ErrorParam("math_op", ParamKind.STRING),
        ErrorParam("lane_domain", ParamKind.STRING),
        ErrorParam("element_type", ParamKind.STRING),
        ErrorParam("constraint_key", ParamKind.STRING),
    ),
    fix_hint=(
        "Select a supported variant, add the required fast-math permission, or "
        "implement a stricter target recipe for the reported constraint"
    ),
)

# ERR_LOWERING_037: Write overlaps a pending async source.
ERR_LOWERING_037 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=37,
    severity=Severity.ERROR,
    summary="Write overlaps a pending async source.",
    message=(
        "{phase_name} found {op_name} writing a view that may overlap a "
        "pending async source before wait"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Wait the pending async group before the write or prove the written "
        "view is disjoint from every pending source"
    ),
)

# ERR_LOWERING_038: Kernel async group does not commit the current transfers.
ERR_LOWERING_038 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=38,
    severity=Severity.ERROR,
    summary="Kernel async group does not commit the current transfers.",
    message=(
        "{phase_name} requires {op_name} to commit the exact uncommitted "
        "transfer token sequence in program order"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Commit every transfer token since the previous group exactly once "
        "and in source program order"
    ),
)

# ERR_LOWERING_039: Kernel async transfer leaves a block before group commit.
ERR_LOWERING_039 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=39,
    severity=Severity.ERROR,
    summary="Kernel async transfer leaves a block before group commit.",
    message=(
        "{phase_name} requires {op_name} to be committed to a local async "
        "group before leaving its block"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Commit the transfer token to the next kernel.async.group in the same "
        "straight-line block"
    ),
)

# ERR_LOWERING_040: Kernel async transfer token escapes the local stream.
ERR_LOWERING_040 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=40,
    severity=Severity.ERROR,
    summary="Kernel async transfer token escapes the local stream.",
    message=(
        "{phase_name} requires the token produced by {op_name} to have exactly "
        "one local kernel.async.group use"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Use the transfer token exactly once in the next local kernel.async.group"
    ),
)

# ERR_LOWERING_043: Boundary fact refinement did not converge.
ERR_LOWERING_043 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=43,
    severity=Severity.ERROR,
    summary="Boundary fact refinement did not converge.",
    message=(
        "{pass_name} did not converge boundary facts in {max_iterations} iteration(s)"
    ),
    params=(
        ErrorParam("pass_name", ParamKind.STRING),
        ErrorParam("max_iterations", ParamKind.U32),
    ),
    fix_hint=(
        "Specialize recursive/SCC summaries or raise the pass iteration limit "
        "only after proving additional iterations are bounded"
    ),
)

# ERR_LOWERING_044: Required callable inline failed.
ERR_LOWERING_044 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=44,
    severity=Severity.ERROR,
    summary="Required callable inline failed.",
    message=("{phase_name} cannot inline {op_name} to @{callee_name}: {failure_code}"),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("callee_name", ParamKind.STRING),
        ErrorParam("failure_code", ParamKind.STRING),
    ),
    fix_hint=(
        "Remove the required inline policy, provide an inlineable same-module "
        "body, or resolve the reported policy conflict"
    ),
)

# ERR_LOWERING_045: Template application resolution failed.
ERR_LOWERING_045 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=45,
    severity=Severity.ERROR,
    summary="Template application resolution failed.",
    message=(
        "{phase_name} cannot resolve {op_name} against template family "
        "<{contract_key}>: {failure_code}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("contract_key", ParamKind.STRING),
        ErrorParam("failure_code", ParamKind.STRING),
    ),
    fix_hint=(
        "Add a matching template.def provider, make target, caller context, "
        "and value predicates resolvable before final selection, or correct "
        "the constraints on an exact template.call"
    ),
)

# ERR_LOWERING_046: Sanitizer observation cannot represent memory operation.
ERR_LOWERING_046 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=46,
    severity=Severity.ERROR,
    summary="Sanitizer observation cannot represent memory operation.",
    message=("{phase_name} cannot observe {op_name}: {reason}"),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("reason", ParamKind.STRING),
    ),
    fix_hint=(
        "Lower the memory operation to sanitizer-observable scalar accesses "
        "before observation insertion or add a sanitizer observation form that "
        "preserves the operation's lane activity"
    ),
)

# ERR_LOWERING_048: Template application target condition is unresolved.
ERR_LOWERING_048 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=48,
    severity=Severity.ERROR,
    summary="Template application target condition is unresolved.",
    message=(
        "{phase_name} cannot select an implementation for {op_name}"
        "<{contract_key}> because @{constraint_owner_name} has unresolved condition "
        "#{condition_name}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("contract_key", ParamKind.STRING),
        ErrorParam("constraint_owner_name", ParamKind.STRING),
        ErrorParam("condition_name", ParamKind.STRING),
    ),
    fix_hint=(
        "Supply target facts that decide the condition, add a provider whose "
        "applicability is proven, or correct the constraints on an exact "
        "template.call"
    ),
)

# ERR_LOWERING_050: Command program launch has no launch configuration.
ERR_LOWERING_050 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=50,
    severity=Severity.ERROR,
    summary="Command program launch has no launch configuration.",
    message=(
        "command-program preparation cannot configure the kernel declaration "
        "@{kernel_name}"
    ),
    params=(ErrorParam("kernel_name", ParamKind.STRING),),
    fix_hint=(
        "Link the kernel configuration facet for this declaration before "
        "preparing the command program"
    ),
)

# ERR_LOWERING_051: Command dispatch count is not statically representable.
ERR_LOWERING_051 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=51,
    severity=Severity.ERROR,
    summary="Command dispatch workgroup count is not statically representable.",
    message=(
        "command-program preparation requires workgroup-count dimension "
        "{dimension} of @{kernel_name} to be {requirement}"
    ),
    params=(
        ErrorParam("kernel_name", ParamKind.STRING),
        ErrorParam("dimension", ParamKind.U32),
        ErrorParam("requirement", ParamKind.STRING),
    ),
    fix_hint=(
        "Specialize each direct count to an exact unsigned 32-bit value or "
        "provide a dense view<3xi32> for indirect dispatch"
    ),
)

# ERR_LOWERING_052: Command dispatch argument is not statically representable.
ERR_LOWERING_052 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=52,
    severity=Severity.ERROR,
    summary="Command dispatch argument is not statically representable.",
    message=(
        "command-program preparation cannot encode argument {argument_index} "
        "of @{kernel_name} with type {actual_type}; it requires {requirement}"
    ),
    params=(
        ErrorParam("kernel_name", ParamKind.STRING),
        ErrorParam("argument_index", ParamKind.U32),
        ErrorParam("actual_type", ParamKind.TYPE),
        ErrorParam("requirement", ParamKind.STRING),
    ),
    fix_hint=(
        "Pass buffer or view ranges, or specialize scalar ABI arguments to "
        "exact values before preparing the command program"
    ),
)

# ERR_LOWERING_053: Command-produced dispatch counts have no preceding wave.
ERR_LOWERING_053 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=53,
    severity=Severity.ERROR,
    summary="Command-produced dispatch workgroup counts need an earlier wave.",
    message=(
        "command-program preparation cannot dispatch @{kernel_name} from "
        "transient workgroup counts without a preceding execution wave"
    ),
    params=(ErrorParam("kernel_name", ParamKind.STRING),),
    fix_hint=(
        "Place the count-producing command in an earlier serial execution "
        "wave so an execution barrier precedes the indirect dispatch"
    ),
)

# ERR_LOWERING_054: Indirect dispatch count storage cannot be placed.
ERR_LOWERING_054 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=54,
    severity=Severity.ERROR,
    summary="Indirect dispatch workgroup-count storage cannot be placed.",
    message=(
        "command-program preparation cannot place the workgroup-count view "
        "for @{kernel_name}; it requires {requirement}"
    ),
    params=(
        ErrorParam("kernel_name", ParamKind.STRING),
        ErrorParam("requirement", ParamKind.STRING),
    ),
    fix_hint=(
        "Use an exactly placed dense view<3xi32> rooted in a program buffer "
        "binding, immutable parameter root, or command buffer.alloca"
    ),
)

# ERR_LOWERING_055: Command dispatch workgroup-size override is unsupported.
ERR_LOWERING_055 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=55,
    severity=Severity.ERROR,
    summary="Command dispatch workgroup-size override is unsupported.",
    message=(
        "portable command-program lowering cannot carry the dispatch-time "
        "workgroup size for @{kernel_name}"
    ),
    params=(ErrorParam("kernel_name", ParamKind.STRING),),
    fix_hint=(
        "Use the executable entry default or a command target that supports "
        "dispatch-time workgroup sizes"
    ),
)

# ERR_LOWERING_059: Source construct has no supported IR projection.
ERR_LOWERING_059 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=59,
    severity=Severity.ERROR,
    summary="Unsupported source-language construct.",
    message="cannot import source construct: {detail}",
    params=(ErrorParam("detail", ParamKind.STRING),),
)

# ERR_LOWERING_064: Sanitizer assertion cannot be materialized.
ERR_LOWERING_064 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=64,
    severity=Severity.ERROR,
    summary="Sanitizer assertion cannot be materialized.",
    message="{phase_name} cannot materialize {op_name}: {reason}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
        ErrorParam("reason", ParamKind.STRING),
    ),
    fix_hint=(
        "Use runtime-observable value or shape predicates inside a dispatchable "
        "kernel, or express the required property through an executable query"
    ),
)

# ERR_LOWERING_065: Command transient storage cannot be placed.
ERR_LOWERING_065 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=65,
    severity=Severity.ERROR,
    summary="Command transient storage cannot be placed.",
    message="command-program transient storage requires {requirement}",
    params=(ErrorParam("requirement", ParamKind.STRING),),
)

# ERR_LOWERING_066: Pipeline storage cannot be placed.
ERR_LOWERING_066 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=66,
    severity=Severity.ERROR,
    summary="Pipeline storage cannot be placed.",
    message="pipeline storage placement requires {requirement}",
    params=(ErrorParam("requirement", ParamKind.STRING),),
)

# ERR_LOWERING_067: Pipeline backing storage is exhausted.
ERR_LOWERING_067 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=67,
    severity=Severity.ERROR,
    summary="Pipeline backing storage is exhausted.",
    message=(
        "pipeline pool {pool} requires {required_bytes} bytes; "
        "capacity is {capacity_bytes} bytes"
    ),
    params=(
        ErrorParam("pool", ParamKind.U64),
        ErrorParam("required_bytes", ParamKind.U64),
        ErrorParam("capacity_bytes", ParamKind.U64),
    ),
)

# ERR_LOWERING_068: A device count producer cannot preserve a source observation.
ERR_LOWERING_068 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=68,
    severity=Severity.ERROR,
    summary="Launch-count realization requires incompatible memory observations.",
    message=(
        "launch-count realization for @{kernel_name} cannot evaluate its "
        "captured reads at one memory observation"
    ),
    params=(ErrorParam("kernel_name", ParamKind.STRING),),
    fix_hint=(
        "Capture the earlier value in explicit device storage before the "
        "boundary, or read the current value in the kernel launch configuration"
    ),
)

# ERR_LOWERING_069: Parameter base has no named parameter root.
ERR_LOWERING_069 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=69,
    severity=Severity.ERROR,
    summary="Parameter base has no named parameter root.",
    message="command.parameter.base requires a view rooted in one named parameter",
    params=(),
)

# ERR_LOWERING_070: A call's memory accesses cannot be bounded before async wait.
ERR_LOWERING_070 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=70,
    severity=Severity.ERROR,
    summary="Unbounded callable memory access while an async transfer is pending.",
    message=(
        "{op_name} may access memory outside its described arguments before "
        "pending async transfers complete during {phase_name}"
    ),
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
    fix_hint="Wait for pending transfers before invoking an unbounded memory effect",
)

ERR_LOWERING_071 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=71,
    severity=Severity.ERROR,
    summary="Command timestamp storage cannot be placed.",
    message="command.timestamp requires {requirement}",
    params=(ErrorParam("requirement", ParamKind.STRING),),
)

ERR_LOWERING_072 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=72,
    severity=Severity.ERROR,
    summary="Pipeline cannot be realized as one workgroup.",
    message="pipeline workgroup realization requires {requirement}",
    params=(ErrorParam("requirement", ParamKind.STRING),),
)


ERR_LOWERING_073 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=73,
    severity=Severity.ERROR,
    summary="Pointer subtraction requires a proven common buffer root.",
    message=(
        "pointer subtraction requires both positions to derive from the same "
        "buffer root; their common byte origin could not be proven"
    ),
    params=(),
    fix_hint=(
        "Derive both positions from one buffer and preserve their root-relative "
        "offsets through subviews and helper calls"
    ),
)


ERR_LOWERING_074 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=74,
    severity=Severity.ERROR,
    summary="Callable invocation input is unavailable.",
    message="cannot supply {query}: {reason}",
    params=(
        ErrorParam("query", ParamKind.STRING),
        ErrorParam("reason", ParamKind.STRING),
    ),
    fix_hint=(
        "Call the helper from a kernel or worker, or pass the required value explicitly"
    ),
)


ERR_LOWERING_075 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=75,
    severity=Severity.ERROR,
    summary="A helper declares its own workgroup storage.",
    message="a helper cannot declare workgroup storage '{variable_name}'",
    params=(ErrorParam("variable_name", ParamKind.STRING),),
    fix_hint=(
        "Declare '{variable_name}' in the kernel and pass it to the helper by pointer"
    ),
)


ERR_LOWERING_076 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=76,
    severity=Severity.ERROR,
    summary="Exceptional control flow requires a lowering that supports raises.",
    message="{phase_name} cannot lower exceptional control flow in {op_name}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("phase_name", ParamKind.STRING),
    ),
)

ERR_LOWERING_077 = ErrorDef(
    domain=ErrorDomain.LOWERING,
    code=77,
    severity=Severity.ERROR,
    summary="The source exit needs a capability absent from raise expansion.",
    message="cannot expand {op_name}: {reason}",
    params=(
        ErrorParam("op_name", ParamKind.STRING),
        ErrorParam("reason", ParamKind.STRING),
    ),
)

ALL_LOWERING_ERRORS: tuple[ErrorDef, ...] = (
    ERR_LOWERING_022,
    ERR_LOWERING_023,
    ERR_LOWERING_024,
    ERR_LOWERING_025,
    ERR_LOWERING_026,
    ERR_LOWERING_027,
    ERR_LOWERING_028,
    ERR_LOWERING_029,
    ERR_LOWERING_030,
    ERR_LOWERING_031,
    ERR_LOWERING_032,
    ERR_LOWERING_033,
    ERR_LOWERING_034,
    ERR_LOWERING_035,
    ERR_LOWERING_036,
    ERR_LOWERING_037,
    ERR_LOWERING_038,
    ERR_LOWERING_039,
    ERR_LOWERING_040,
    ERR_LOWERING_043,
    ERR_LOWERING_044,
    ERR_LOWERING_045,
    ERR_LOWERING_046,
    ERR_LOWERING_048,
    ERR_LOWERING_050,
    ERR_LOWERING_051,
    ERR_LOWERING_052,
    ERR_LOWERING_053,
    ERR_LOWERING_054,
    ERR_LOWERING_055,
    ERR_LOWERING_059,
    ERR_LOWERING_064,
    ERR_LOWERING_065,
    ERR_LOWERING_066,
    ERR_LOWERING_067,
    ERR_LOWERING_068,
    ERR_LOWERING_069,
    ERR_LOWERING_070,
    ERR_LOWERING_071,
    ERR_LOWERING_072,
    ERR_LOWERING_073,
    ERR_LOWERING_074,
    ERR_LOWERING_075,
    ERR_LOWERING_076,
    ERR_LOWERING_077,
)
