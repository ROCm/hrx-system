# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Analysis tests for final Loom deployment product rules."""

load("@rules_testing//lib:analysis_test.bzl", "analysis_test", "test_suite")
load("@rules_testing//lib:util.bzl", "TestingAspectInfo", "util")
load(
    "//loom/build_tools/bazel:defs.bzl",
    "LoomBinaryInfo",
    "LoomTargetProfileInfo",
    "loom_kernel_binary",
)

def _find_action(env, actions, mnemonic):
    for action in actions:
        if action.mnemonic == mnemonic:
            return action
    env.fail("expected action with mnemonic %r in %r" % (mnemonic, actions))
    return None

def _expect_basename(env, files, expected_basename):
    for file in files:
        if file.basename == expected_basename:
            return
    env.fail("expected basename %r in %r" % (expected_basename, files))

def _expect_arg_with_suffix(env, args, prefix, suffix):
    for arg in args:
        if arg.startswith(prefix) and arg.endswith(suffix):
            return
    env.fail(
        "expected argument with prefix %r and suffix %r in %r" %
        (prefix, suffix, args),
    )

def _expect_no_arg_with_suffix(env, args, prefix, suffix):
    for arg in args:
        if arg.startswith(prefix) and arg.endswith(suffix):
            env.fail(
                "unexpected argument with prefix %r and suffix %r in %r" %
                (prefix, suffix, args),
            )

def _expect_no_arg_with_prefix(env, args, prefix):
    for arg in args:
        if arg.startswith(prefix):
            env.fail("unexpected argument with prefix %r in %r" % (prefix, args))

def _test_kernel_binary_roots_direct_library_exports(name, **kwargs):
    analysis_test(
        name = name,
        impl = _test_kernel_binary_roots_direct_library_exports_impl,
        target = ":kernel_binary_deps",
        **kwargs
    )

def _test_kernel_binary_roots_direct_library_exports_impl(env, target):
    binary = target[LoomBinaryInfo]
    env.expect.that_str(binary.primary_artifact.basename).equals(
        "kernel_binary_deps.hsaco",
    )
    env.expect.that_str(binary.linked_module.basename).equals(
        "kernel_binary_deps.linked.loombc",
    )
    if len(binary.target_profiles) != 1:
        env.fail("expected one kernel target profile, got %r" % binary.target_profiles)
    env.expect.that_str(
        binary.target_profiles[0][LoomTargetProfileInfo].family,
    ).equals("amdgpu")
    env.expect.that_str(
        binary.target_profiles[0][LoomTargetProfileInfo].selector,
    ).equals("gfx11-generic")

    default_files = target[DefaultInfo].files.to_list()
    if len(default_files) != 1:
        env.fail("expected one default kernel artifact, got %r" % default_files)
    _expect_basename(env, default_files, "kernel_binary_deps.hsaco")

    actions = target[TestingAspectInfo].actions
    link_action = _find_action(env, actions, "LoomBinaryLink")
    for expected_arg in [
        "--mode=link",
        "--strip-check",
        "--require-resolved-config",
        "--target=amdgpu:gfx11-generic",
        "--to=bc",
    ]:
        if expected_arg not in link_action.argv:
            env.fail("expected %r in link arguments %r" % (expected_arg, link_action.argv))
    _expect_arg_with_suffix(
        env,
        link_action.argv,
        "--root-library=",
        "public_kernel_library.loombc",
    )

    compile_action = _find_action(env, actions, "LoomKernelBinary")
    for expected_arg in [
        "--target=amdgpu:gfx11-generic",
        "--compile-report=details",
    ]:
        if expected_arg not in compile_action.argv:
            env.fail(
                "expected %r in compile arguments %r" %
                (expected_arg, compile_action.argv),
            )
    _expect_no_arg_with_prefix(env, compile_action.argv, "--product=")
    _expect_no_arg_with_prefix(env, compile_action.argv, "--format=")

    _expect_basename(
        env,
        target[OutputGroupInfo].compile_reports.to_list(),
        "kernel_binary_deps.compile.json",
    )
    _expect_basename(
        env,
        target[OutputGroupInfo].linked_modules.to_list(),
        "kernel_binary_deps.linked.loombc",
    )

def _test_kernel_binary_sources_are_an_implicit_library(name, **kwargs):
    analysis_test(
        name = name,
        impl = _test_kernel_binary_sources_are_an_implicit_library_impl,
        target = ":kernel_binary_mixed",
        **kwargs
    )

def _test_kernel_binary_sources_are_an_implicit_library_impl(env, target):
    actions = target[TestingAspectInfo].actions
    source_action = _find_action(env, actions, "LoomBinarySources")
    _expect_arg_with_suffix(
        env,
        source_action.argv,
        "",
        "link_checks.loom",
    )
    _expect_arg_with_suffix(
        env,
        source_action.argv,
        "--library=",
        "library_dependency.loombc",
    )

    link_action = _find_action(env, actions, "LoomBinaryLink")
    if "--target=amdgpu:gfx11-generic" not in link_action.argv:
        env.fail(
            "expected target profile in link arguments %r" %
            link_action.argv,
        )
    _expect_arg_with_suffix(
        env,
        link_action.argv,
        "--root-library=",
        "library_dependency.loombc",
    )
    _expect_arg_with_suffix(
        env,
        link_action.argv,
        "--root-library=",
        "kernel_binary_mixed.sources.loombc",
    )
    first_config_index = link_action.argv.index("--config=a.value=1")
    second_config_index = link_action.argv.index("--config=z.value=2")
    if first_config_index >= second_config_index:
        env.fail("expected config arguments in key order: %r" % link_action.argv)

    _expect_basename(
        env,
        target[OutputGroupInfo].dependency_reports.to_list(),
        "kernel_binary_mixed.sources.dependencies.json",
    )

def _test_explicit_roots_replace_direct_exports(name, **kwargs):
    analysis_test(
        name = name,
        impl = _test_explicit_roots_replace_direct_exports_impl,
        target = ":kernel_binary_explicit_root",
        **kwargs
    )

def _test_explicit_roots_replace_direct_exports_impl(env, target):
    link_action = _find_action(
        env,
        target[TestingAspectInfo].actions,
        "LoomBinaryLink",
    )
    if "--root=@scale" not in link_action.argv:
        env.fail("expected explicit root in %r" % link_action.argv)
    _expect_arg_with_suffix(
        env,
        link_action.argv,
        "--library=",
        "public_kernel_library.loombc",
    )
    _expect_no_arg_with_suffix(
        env,
        link_action.argv,
        "--root-library=",
        "public_kernel_library.loombc",
    )

def _test_kernel_binary_accepts_generic_profile(name, **kwargs):
    subject = name + "_subject"
    util.helper_target(
        loom_kernel_binary,
        name = subject,
        deps = [":public_kernel_library"],
        out = "ExecutableArtifact123.bin",
        tags = ["manual"],
        target = ":test_fake_profile",
    )
    analysis_test(
        name = name,
        impl = _test_kernel_binary_accepts_generic_profile_impl,
        target = subject,
        **kwargs
    )

def _test_kernel_binary_accepts_generic_profile_impl(env, target):
    binary = target[LoomBinaryInfo]
    env.expect.that_str(binary.primary_artifact.basename).equals(
        "ExecutableArtifact123.bin",
    )
    env.expect.that_str(
        binary.target_profiles[0][LoomTargetProfileInfo].family,
    ).equals("FakeTargetFamily123")
    env.expect.that_str(
        binary.target_profiles[0][LoomTargetProfileInfo].selector,
    ).equals("FakeTargetSelector123")

    actions = target[TestingAspectInfo].actions
    for action_name in ["LoomBinaryLink", "LoomKernelBinary"]:
        action = _find_action(env, actions, action_name)
        if "--target=FakeTargetFamily123:FakeTargetSelector123" not in action.argv:
            env.fail("expected generic target in %s arguments %r" % (action_name, action.argv))
    compile_action = _find_action(env, actions, "LoomKernelBinary")
    _expect_no_arg_with_prefix(env, compile_action.argv, "--product=")
    _expect_no_arg_with_prefix(env, compile_action.argv, "--format=")
    _expect_arg_with_suffix(
        env,
        compile_action.argv,
        "--output=",
        "ExecutableArtifact123.bin",
    )

def _test_embedded_binary_without_product_compiler(name, **kwargs):
    analysis_test(
        name = name,
        impl = _test_embedded_binary_without_product_compiler_impl,
        targets = {
            "amdgpu": ":kernel_binary_srcs",
            "spirv": ":kernel_binary_spirv",
        },
        config_settings = {
            str(Label("//loom/config/arch:enable")): [],
            str(Label("//loom/config/arch/amdgpu:targets")): [],
            str(Label("//loom/config/emit:enable")): [],
        },
        **kwargs
    )

def _test_embedded_binary_without_product_compiler_impl(env, targets):
    for target, profile in [
        (targets.amdgpu, "amdgpu:gfx11-generic"),
        (targets.spirv, "spirv:vulkan1.3+bda"),
    ]:
        action = _find_action(env, target[TestingAspectInfo].actions, "LoomKernelBinary")
        env.expect.that_collection(action.argv).contains("--target=" + profile)

def loom_binary_rules_test_suite(name):
    test_suite(
        name = name,
        tests = [
            _test_embedded_binary_without_product_compiler,
            _test_explicit_roots_replace_direct_exports,
            _test_kernel_binary_accepts_generic_profile,
            _test_kernel_binary_roots_direct_library_exports,
            _test_kernel_binary_sources_are_an_implicit_library,
        ],
    )
