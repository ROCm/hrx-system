# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Public rules for final Loom deployment products."""

load(
    ":loom_linking.bzl",
    "LoomLibraryInfo",
    "loom_linking",
)
load(
    ":loom_target_profile.bzl",
    "LoomTargetProfileInfo",
)

_LOOM_COMPILE_TOOLCHAIN_TYPE = Label("//loom/build_tools/bazel:compile_toolchain_type")
_LOOM_LINK_TOOLCHAIN_TYPE = Label("//loom/build_tools/bazel:link_toolchain_type")

# An embedded kernel can be part of a library that ships no compiler. All
# images in that library name the same host profiles so they share one pair
# of build tools, independent of the compiler configured for the product.
_HOST_TOOLS = {
    str(Label("//loom/config/execute:enable")): [],
    str(Label("//loom/config/import:enable")): [],
    str(Label("//loom/config:shared_tools")): False,
}
_ARCHITECTURES = str(Label("//loom/config/arch:enable"))
_ARTIFACTS = str(Label("//loom/config/emit:enable"))
_AMDGPU_TARGETS = str(Label("//loom/config/arch/amdgpu:targets"))

def _kernel_tool_transition_impl(_settings, attr):
    if not attr.host_amdgpu_targets and not attr.host_spirv:
        return {}
    architectures = []
    artifacts = []
    if attr.host_amdgpu_targets:
        architectures.append("amdgpu")
        artifacts.append("elf")
    if attr.host_spirv:
        architectures.append("spirv")
        artifacts.append("spirv")
    return _HOST_TOOLS | {
        _ARCHITECTURES: architectures,
        _ARTIFACTS: artifacts,
        _AMDGPU_TARGETS: attr.host_amdgpu_targets,
    }

_kernel_tool_transition = transition(
    implementation = _kernel_tool_transition_impl,
    inputs = [],
    outputs = _HOST_TOOLS.keys() + [_ARCHITECTURES, _ARTIFACTS, _AMDGPU_TARGETS],
)

LoomBinaryInfo = provider(
    doc = "One closed Loom kernel binary and its evidence artifacts.",
    fields = {
        "artifacts": "Depset of runtime artifacts produced by this binary.",
        "linked_module": "Closed Loom bytecode module used for emission.",
        "primary_artifact": "Primary runtime artifact produced by this binary.",
        "reports": "Depset of compile reports for emitted artifacts.",
        "target_profiles": "Ordered configured target-profile targets used for compilation.",
    },
)

def _require_binary_inputs(ctx):
    if not ctx.files.srcs and not ctx.attr.deps:
        fail("%s requires at least one source across srcs and deps" % ctx.label)

def _declare_binary_linked_module(ctx, target_profile):
    dependency_infos = [dep[LoomLibraryInfo] for dep in ctx.attr.deps]
    dependencies = loom_linking.collect_dependency_modules(dependency_infos)
    direct_modules = list(dependencies.direct)
    dependency_reports = []
    if ctx.files.srcs:
        source_library = loom_linking.declare_relocatable_module(
            ctx = ctx,
            sources = ctx.files.srcs,
            dependency_infos = dependency_infos,
            output_stem = ctx.label.name + ".sources",
            mnemonic = "LoomBinarySources",
            progress_message = "Assembling direct sources for %s" % ctx.label,
            tool = ctx.toolchains[_LOOM_LINK_TOOLCHAIN_TYPE].tool,
        )
        direct_modules.append(source_library.module)
        dependency_reports.append(source_library.dependency_report)

    linked_module = loom_linking.declare_linked_module(
        ctx = ctx,
        direct_modules = direct_modules,
        transitive_modules = dependencies.transitive,
        roots = ctx.attr.roots,
        configs = ctx.attr.configs,
        target_profile = target_profile,
        output_stem = ctx.label.name + ".linked",
        mnemonic = "LoomBinaryLink",
        progress_message = "Linking kernel binary %s" % ctx.label,
    )
    return struct(
        dependency_reports = dependency_reports,
        linked_module = linked_module,
    )

def _declare_kernel_artifact(
        ctx,
        linked_module,
        target_profile,
        artifact):
    compile_report = ctx.actions.declare_file(ctx.label.name + ".compile.json")
    args = ctx.actions.args()
    args.add(linked_module)
    args.add("--target=%s:%s" % (
        target_profile.family,
        target_profile.selector,
    ))
    args.add("--output=%s" % artifact.path)
    args.add("--compile-report=details")
    args.add("--compile-report-output=%s" % compile_report.path)

    tool = ctx.toolchains[_LOOM_COMPILE_TOOLCHAIN_TYPE].tool
    ctx.actions.run(
        arguments = [args],
        executable = tool.files_to_run,
        inputs = depset(direct = [linked_module]),
        mnemonic = "LoomKernelBinary",
        outputs = [artifact, compile_report],
        progress_message = "Compiling kernel binary %s for %s" % (
            ctx.label,
            ctx.attr.target.label,
        ),
    )
    return struct(
        artifact = artifact,
        compile_report = compile_report,
    )

def _loom_kernel_binary_impl(ctx):
    _require_binary_inputs(ctx)
    target_profile = ctx.attr.target[LoomTargetProfileInfo]
    linked = _declare_binary_linked_module(
        ctx,
        target_profile = target_profile,
    )
    artifact = ctx.outputs.out
    if artifact == None:
        artifact = ctx.actions.declare_file(ctx.label.name)
    compiled = _declare_kernel_artifact(
        ctx = ctx,
        linked_module = linked.linked_module,
        target_profile = target_profile,
        artifact = artifact,
    )

    return [
        DefaultInfo(files = depset([compiled.artifact])),
        OutputGroupInfo(
            compile_reports = depset([compiled.compile_report]),
            dependency_reports = depset(linked.dependency_reports),
            linked_modules = depset([linked.linked_module]),
        ),
        LoomBinaryInfo(
            artifacts = depset([compiled.artifact]),
            linked_module = linked.linked_module,
            primary_artifact = compiled.artifact,
            reports = depset([compiled.compile_report]),
            target_profiles = [ctx.attr.target],
        ),
    ]

def _binary_link_attrs():
    return {
        "configs": attr.string_dict(
            doc = "Compile-time config symbol values keyed by declaration name.",
        ),
        "deps": attr.label_list(
            providers = [LoomLibraryInfo],
            doc = "Direct Loom libraries contributing exported roots and closure.",
        ),
        "roots": attr.string_list(
            doc = "Optional explicit roots replacing exports from direct inputs.",
        ),
        "srcs": attr.label_list(
            allow_files = [".loom", ".loombc"],
            doc = "Direct sources assembled as an implicit relocatable library.",
        ),
    }

def _target_binary_attrs():
    attrs = _binary_link_attrs()
    attrs["target"] = attr.label(
        mandatory = True,
        providers = [LoomTargetProfileInfo],
        doc = "Immutable target profile used for every emitted kernel.",
    )
    return attrs

def _kernel_binary_attrs():
    attrs = _target_binary_attrs()
    attrs["host_amdgpu_targets"] = attr.string_list(
        doc = "AMDGPU processors required by static build-host tools for embedded kernels.",
    )
    attrs["host_spirv"] = attr.bool(
        doc = "Enable SPIR-V in static build-host tools independently of the product compiler.",
    )
    attrs["_allowlist_function_transition"] = attr.label(
        default = "@bazel_tools//tools/allowlists/function_transition_allowlist",
    )
    attrs["out"] = attr.output(
        doc = "Optional kernel artifact path. Defaults to the extensionless rule name.",
    )
    return attrs

loom_kernel_binary = rule(
    implementation = _loom_kernel_binary_impl,
    attrs = _kernel_binary_attrs(),
    cfg = _kernel_tool_transition,
    doc = "Links and emits one closed loader-ready kernel artifact.",
    toolchains = [
        _LOOM_COMPILE_TOOLCHAIN_TYPE,
        _LOOM_LINK_TOOLCHAIN_TYPE,
    ],
)
