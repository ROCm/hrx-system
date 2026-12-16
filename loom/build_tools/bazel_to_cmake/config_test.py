# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests for Loom-owned Bazel-to-CMake configuration and rule projections."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "build_tools/bazel_to_cmake"))

import bazel_to_cmake_config
import bazel_to_cmake_converter
import bazel_to_cmake_requirements
import bazel_to_cmake_targets
from loom_binary import LoomBinaryBuildFileFunctions


class _LoomBinaryBuildFileFunctions(
    LoomBinaryBuildFileFunctions, bazel_to_cmake_converter.BuildFileFunctions
):
    pass


class ConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = bazel_to_cmake_config.include_project(
            REPO_ROOT / ".bazel_to_cmake.cfg.py", "loom/.bazel_to_cmake.cfg.py"
        )

    def test_check_helpers_retain_cmake_dependencies_and_environment(self):
        for rule, source in (
            ("loom_check_test", 'src="fixture.loom-test"'),
            ("loom_check_test_suite", 'srcs=["fixture.loom-test"]'),
        ):
            with self.subTest(rule=rule):
                output = bazel_to_cmake_converter.convert_build_file(
                    f"""{rule}(
    name="check", {source},
    data=["input.txt"],
    tools=["//third_party:spirv_val"],
    env={{"LOOM_SPIRV_VAL": "$(rootpath //third_party:spirv_val)"}},
)""",
                    SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
                    str(REPO_ROOT / "loom/src/loom/target/emit/spirv/test"),
                    repo_root=str(REPO_ROOT),
                )
                self.assertIn("iree::third_party::spirv_val", output)
                self.assertIn("input.txt", output)
                self.assertIn("LOOM_SPIRV_VAL=", output)

    def test_library_group_preserves_dependencies_and_package_policy(self):
        output = bazel_to_cmake_converter.convert_build_file(
            'loom_cc_library_group(name="aggregate", deps=[":first", ":second"])',
            SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
            str(REPO_ROOT / "loom/src/loom/target/arch/wasm"),
            repo_root=str(REPO_ROOT),
        )
        self.assertIn("if(LOOM_ARCH_WASM)", output)
        self.assertIn("iree_cc_library(\n", output)
        self.assertIn("DEPS\n    ::first\n    ::second\n", output)
        self.assertNotIn("SRCS", output)

    def test_loom_conditions_reach_non_loom_build_files(self):
        repo_cfg = SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""})
        for label, condition in (
            ("//loom/config/import:cxx", "LOOM_IMPORT_CXX"),
            (
                "//loom/config/emit:aie2p_elf",
                "LOOM_ARTIFACT_AIE2P_ELF",
            ),
            (
                "//loom/config/emit:native_object",
                "LOOM_ARTIFACT_XDNA_ELF OR LOOM_ARTIFACT_X86_ELF",
            ),
            (
                "//loom/config/arch/amdgpu:descriptor_set_gfx11_generic_core",
                "LOOM_ARCH_AMDGPU_DESCRIPTOR_SET_GFX11_GENERIC_CORE",
            ),
        ):
            with self.subTest(label=label):
                output = bazel_to_cmake_converter.convert_build_file(
                    f"""
cc_library(
    name = "consumer",
    srcs = ["consumer.c"],
    target_compatible_with = select({{
        "{label}": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }}),
)
""",
                    repo_cfg,
                    "/repo/consumer",
                    repo_root="/repo",
                )
                self.assertIn(f"if({condition})", output)

    def test_generated_sources_lower_to_cmake_file_rules(self):
        repo_cfg = SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""})
        output = bazel_to_cmake_converter.convert_build_file(
            """
load("//loom/build_tools/bazel:build_defs.bzl", "loom_generated_source", "loom_generated_source_family")
loom_generated_source(
    name = "table_gen",
    generator = ":generate",
    output = "table.inl",
    output_flag = "--output=",
)
loom_generated_source_family(
    name = "records_gen",
    generator = ":generate",
    outputs = ["records.c", "records.h"],
    output_flags = ["--source", "--header"],
)
            """,
            repo_cfg,
            str(REPO_ROOT / "loom/consumer"),
            repo_root=str(REPO_ROOT),
        )
        self.assertEqual(output.count("iree_generated_files(\n"), 2)
        self.assertIn('"${IREE_BINARY_DIR}/loom/consumer/table.inl"', output)
        self.assertIn('"--output=${IREE_BINARY_DIR}/loom/consumer/table.inl"', output)
        self.assertIn('"${IREE_BINARY_DIR}/loom/consumer/records.c"', output)
        self.assertIn('"${IREE_BINARY_DIR}/loom/consumer/records.h"', output)

    def test_generated_inputs_preserve_producer_output_identity(self):
        producer = """
loom_generated_file(
    name = "intermediate_gen",
    generator = ":importer",
    output = "intermediate.loom",
    output_flag = "--output=",
)
"""
        for label in (":intermediate_gen", ":intermediate.loom"):
            for producer_first in (False, True):
                with self.subTest(label=label, producer_first=producer_first):
                    consumer = f"""
loom_generated_file(
    name = "binary_gen",
    generator = ":compiler",
    inputs = ["{label}"],
    args = ["--input=$(location {label})"],
    output = "binary.vm",
    output_flag = "--output=",
)
"""
                    output = bazel_to_cmake_converter.convert_build_file(
                        'load("//loom/build_tools/bazel:build_defs.bzl", "loom_generated_file")\n'
                        + (
                            producer + consumer
                            if producer_first
                            else consumer + producer
                        ),
                        SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
                        str(REPO_ROOT / "loom/consumer"),
                        repo_root=str(REPO_ROOT),
                    )
                    path = "${IREE_BINARY_DIR}/loom/consumer/intermediate.loom"
                    self.assertIn(f'"--input={path}"', output)
                    self.assertIn(f'INPUTS\n    "{path}"\n', output)

    def test_generated_external_inputs_share_argument_resolution(self):
        for declaration, label, path in (
            (
                'loom_low_descriptor_data_archive(name="schema", repo_name="schema_data", '
                'urls=["https://example.invalid/schema.tar.gz"], sha256="'
                + "0" * 64
                + '")',
                "@schema_data//tables:instructions.json",
                "${IREE_BINARY_DIR}/_deps/schema_data-src/tables/instructions.json",
            ),
            (
                'loom_spirv_registry_sources(name="registry")',
                "@spirv_headers//:spirv_core_grammar_unified1",
                "${_LOOM_SPIRV_CORE_GRAMMAR}",
            ),
        ):
            with self.subTest(label=label):
                output = bazel_to_cmake_converter.convert_build_file(
                    'load("//loom/build_tools/bazel:build_defs.bzl", "loom_generated_file")\n'
                    + declaration
                    + f"""
loom_generated_file(
    name = "table_gen",
    generator = ":generator",
    inputs = ["{label}"],
    args = ["--input=$(location {label})"],
    output = "table.inl",
    output_flag = "--output=",
)
""",
                    SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
                    str(REPO_ROOT / "loom/consumer"),
                    repo_root=str(REPO_ROOT),
                )
                self.assertIn(f'"--input={path}"', output)
                self.assertIn(f'INPUTS\n    "{path}"\n', output)

    def test_loom_image_input_depends_on_the_configured_runtime_table(self):
        converter = SimpleNamespace(body="")
        functions = bazel_to_cmake_converter.BuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_targets.TargetConverter(repo_map={"@hrx": ""}),
            build_dir="/repo/loom/src/loom/service/media",
            repo_root="/repo",
            condition_mappings=self.project.condition_mappings,
        )
        functions.cc_library(
            name="image_codecs",
            srcs=["image_codecs.c"],
            implementation_deps=functions.select(
                {
                    "//loom/config/media:image_input_enabled": [
                        "//runtime/src/iree/codec/image:configured"
                    ],
                    "//conditions:default": [],
                }
            ),
        )
        self.assertIn("LOOM_MEDIA_IMAGE_INPUT", converter.body)
        self.assertIn("iree::codec::image::configured", converter.body)

    def test_runtime_audio_decoder_selection_survives_conversion(self):
        runtime_project = bazel_to_cmake_config.include_project(
            REPO_ROOT / ".bazel_to_cmake.cfg.py", "runtime/.bazel_to_cmake.cfg.py"
        )
        converter = SimpleNamespace(body="")
        functions = bazel_to_cmake_converter.BuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_targets.TargetConverter(repo_map={"@hrx": ""}),
            build_dir="/repo/runtime/src/iree/codec/audio",
            repo_root="/repo",
            condition_mappings=runtime_project.condition_mappings,
        )
        functions.cc_library(
            name="decoder",
            srcs=functions.select(
                {
                    "//runtime/config/codec:audio_decoding": ["decoder.c"],
                    "//conditions:default": ["decoder_disabled.c"],
                }
            ),
            implementation_deps=functions.select(
                {
                    "//runtime/config/codec:audio_decoding": [
                        "//third_party:miniaudio"
                    ],
                    "//conditions:default": [],
                }
            ),
        )
        self.assertIn("if(IREE_CODEC_AUDIO_DECODING)", converter.body)
        self.assertIn("IMPLEMENTATION_DEPS", converter.body)
        self.assertIn("iree::third_party::miniaudio", converter.body)
        self.assertIn('"decoder.c"', converter.body)
        self.assertIn('"decoder_disabled.c"', converter.body)
        for codec in ("wav", "mp3", "flac"):
            converter.body = ""
            functions.cc_library(
                name="selection",
                defines=functions.select(
                    {
                        "//runtime/config/codec:" + codec: ["ENABLED=1"],
                        "//conditions:default": ["ENABLED=0"],
                    }
                ),
            )
            self.assertIn(
                "if(IREE_CODEC_AUDIO_CODEC_" + codec.upper() + ")", converter.body
            )

    def test_amdgpu_descriptor_requirements_reach_consumer_profiles(self):
        converter = SimpleNamespace(body="")
        functions = _LoomBinaryBuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_targets.TargetConverter(repo_map={}),
            build_dir="/repo/programs",
            repo_root="/repo",
            condition_mappings=self.project.condition_mappings,
        )
        compatibility = functions.loom_config_compatible_with(
            [
                "//loom/config/emit:amdgpu_elf",
                "//loom/config/arch/amdgpu:descriptor_set_rdna3_5_core",
            ]
        )
        functions.loom_target_profile(
            name="gfx1151",
            family="amdgpu",
            selector="gfx1151",
            target_compatible_with=compatibility,
        )
        self.assertIn("REQUIRES", converter.body)
        self.assertIn("LOOM_ARTIFACT_AMDGPU_ELF", converter.body)
        self.assertIn(
            "AND LOOM_ARCH_AMDGPU_DESCRIPTOR_SET_RDNA3_5_CORE", converter.body
        )

    def test_loom_kernel_projects_profile_roots_configs_and_library_edges(self):
        converter = SimpleNamespace(body="")
        functions = _LoomBinaryBuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_targets.TargetConverter(repo_map={"@hrx": ""}),
            build_dir="/repo/programs",
            repo_root="/repo",
            condition_mappings=self.project.condition_mappings,
        )
        compatibility = functions.select(
            {
                "//loom/config/emit:aie2p_elf": [],
                "//conditions:default": ["@platforms//:incompatible"],
            }
        )
        functions.loom_target_profile(
            name="npu4",
            family="amd.xdna.aie2p",
            selector="amd.xdna.strix.17f0_10",
            target_compatible_with=compatibility,
        )
        functions.loom_kernel_binary(
            name="mul",
            srcs=["z.loom", "a.loom"],
            deps=[":z_library", ":a_library"],
            roots=["@second", "@first"],
            configs={"z.limit": "16", "a.value": "3"},
            target=":npu4",
            out="mul.xdna",
            testonly=True,
            target_compatible_with=compatibility,
        )
        self.assertIn('FAMILY\n    "amd.xdna.aie2p"', converter.body)
        self.assertIn('SELECTOR\n    "amd.xdna.strix.17f0_10"', converter.body)
        self.assertIn(
            "REQUIRES\n    LOOM_ARTIFACT_AIE2P_ELF",
            converter.body,
        )
        self.assertIn("if(LOOM_ARTIFACT_AIE2P_ELF)", converter.body)
        self.assertIn('COMPONENT\n    "//programs:mul"', converter.body)
        self.assertIn('SRCS\n    "z.loom"\n    "a.loom"', converter.body)
        self.assertIn("LIBRARIES\n    ::z_library\n    ::a_library", converter.body)
        self.assertIn('ROOTS\n    "@second"\n    "@first"', converter.body)
        self.assertIn('CONFIGS\n    "a.value=3"\n    "z.limit=16"', converter.body)
        self.assertIn("  TESTONLY\n", converter.body)

    def test_loom_kernel_outputs_reach_embedding_by_rule_or_output_label(self):
        converter = SimpleNamespace(body="")
        functions = _LoomBinaryBuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_targets.TargetConverter(repo_map={"@hrx": ""}),
            build_dir="/repo/programs",
            repo_root="/repo",
            condition_mappings=self.project.condition_mappings,
        )
        functions.loom_kernel_binary(
            name="mul", srcs=["mul.loom"], target=":npu4", out="mul.xdna"
        )
        functions.loom_kernel_binary(
            name="deps_only", deps=[":library"], target=":npu4"
        )
        self.assertNotIn("  ROOTS\n", converter.body)
        self.assertNotIn("  CONFIGS\n", converter.body)
        self.assertIn('OUTPUT\n    "deps_only"', converter.body)
        for source in (":mul", ":mul.xdna"):
            with self.subTest(source=source):
                converter.body = ""
                functions.iree_c_embed_data(
                    name="embedded",
                    srcs=[source],
                    c_file_output="embedded.c",
                    h_file_output="embedded.h",
                    testonly=True,
                )
                self.assertIn('"${IREE_BINARY_DIR}/programs/mul.xdna"', converter.body)
                self.assertNotIn("$<TARGET_FILE:", converter.body)

    def test_host_spirv_kernel_compiles_a_generated_source(self):
        converter = SimpleNamespace(body="")
        functions = _LoomBinaryBuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_targets.TargetConverter(repo_map={"@hrx": ""}),
            build_dir="/repo/programs",
            repo_root="/repo",
        )
        functions._expand_template(
            name="source",
            out="atomic_32.loom",
            template="atomic.loom.in",
            substitutions={"@BITS@": "32", "@SUFFIX@": ""},
        )
        self.assertIn(
            'configure_file("${PROJECT_SOURCE_DIR}/programs/atomic.loom.in" '
            '"${IREE_BINARY_DIR}/programs/atomic_32.loom" @ONLY)',
            converter.body,
        )
        functions.loom_kernel_binary(
            name="atomic_32",
            srcs=[":atomic_32.loom"],
            target=":profile",
            host_spirv=True,
        )
        self.assertIn("  HOST_SPIRV\n", converter.body)
        self.assertIn(
            'SRCS\n    "${IREE_BINARY_DIR}/programs/atomic_32.loom"', converter.body
        )

    def test_loom_rules_are_available_to_other_project_converters(self):
        repo_cfg = SimpleNamespace(
            PROJECTS=[self.project],
            REPO_MAP={"@hrx": ""},
            CustomBuildFileFunctions=_LoomBinaryBuildFileFunctions,
        )
        output = bazel_to_cmake_converter.convert_build_file(
            """
load("//loom/build_tools/bazel:defs.bzl", "loom_kernel_binary", "loom_target_profile")
load("//loom/build_tools/bazel:loom_cxx_library.bzl", "loom_cxx_library")
loom_cxx_library(name="support", srcs=["support.cxx", "private.h"],
    hdrs=["public.h"], includes=["include"], defines=["WIDTH=32"],
    local_defines=["LOCAL=1"], copts=["fp-model=fast"])
loom_target_profile(name="profile", family="amd.xdna.aie2p", selector="exact")
loom_kernel_binary(name="program", srcs=["program.loom"], deps=[":support"], target=":profile")
""",
            repo_cfg,
            "/repo/consumer",
            repo_root="/repo",
        )
        self.assertIn("loom_cxx_library(", output)
        self.assertIn('  NAME\n    "support"', output)
        self.assertIn('  COMPONENT\n    "//consumer:support"', output)
        self.assertIn('  HDRS\n    "public.h"', output)
        self.assertIn('  COPTS\n    "fp-model=fast"', output)
        self.assertIn('  INCLUDES\n    "include"', output)
        self.assertIn('  DEFINES\n    "WIDTH=32"', output)
        self.assertIn('  LOCAL_DEFINES\n    "LOCAL=1"', output)
        self.assertIn("loom_target_profile(", output)
        self.assertIn("loom_kernel_binary(", output)
        self.assertIn("  LIBRARIES\n    ::support", output)
        self.assertIn('OUTPUT\n    "program"', output)

    def test_cxx_test_keeps_configurable_source_ownership(self):
        output = bazel_to_cmake_converter.convert_build_file(
            """
load("//loom/build_tools/bazel:defs.bzl", "loom_cxx_library", "loom_cxx_test", "loom_execution_profile")
profile = loom_execution_profile(name="reference", target_family="test", target_class="cpu", executor="reference")
filegroup(name="translation_units", srcs=["checks.cxx", "other.cxx", "private.h"])
loom_cxx_test(name="checks", srcs=select({
    "//loom/config/import:cxx": [":translation_units"],
    "//conditions:default": [],
}), deps=select({"//loom/config/import:cxx": [":headers"], "//conditions:default": []}),
   copts=["std=c++23"], local_defines=["COUNT=4"],
   execution_profiles=[profile], workloads={"all": {}, "selected": {"case": "bias"}})
loom_cxx_library(name="headers", hdrs=["shared.h"])
""",
            SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
            str(REPO_ROOT / "loom/build_tools/bazel_to_cmake/testdata"),
            repo_root=str(REPO_ROOT),
        )
        self.assertIn("if(LOOM_IMPORT_CXX)", output)
        for source in ("checks.cxx", "other.cxx", "private.h"):
            self.assertIn(source, output)
        self.assertIn('  COPTS\n    "std=c++23"', output)
        self.assertIn('  LOCAL_DEFINES\n    "COUNT=4"', output)
        self.assertIn('    "::checks_library"', output)
        self.assertIn("${_checks_module_platform_libraries}", output)
        self.assertEqual(output.count("loom_cxx_library("), 2)
        self.assertEqual(output.count("loom_test_module("), 1)
        self.assertIn("checks_all_execute_reference_test", output)
        self.assertIn("checks_selected_execute_reference_test", output)

    def test_corpus_catalog_preserves_per_source_configs(self):
        output = bazel_to_cmake_converter.convert_build_file(
            """
load(
    "//loom/build_tools/bazel_to_cmake/testdata:configured_corpus.bzl",
    "CONFIGURED_CORPUS",
    "CONFIGURED_MANIFEST",
)
load("//loom/build_tools/bazel:loom_corpus_catalog.bzl", "loom_corpus_sources")
load("//loom/build_tools/bazel:loom_corpus_execution.bzl", "loom_corpus_test")
load(
    "//loom/build_tools/bazel:loom_library.bzl",
    "loom_execution_profile",
    "loom_library",
)
profile = loom_execution_profile(
    name = "test-profile",
    target_family = "amdgpu",
    target_class = "gpu",
    executor = "hardware",
)
loom_corpus_test(
    name = "selected_workloads",
    catalog = CONFIGURED_CORPUS,
    execution_profiles = [profile],
    profile_sources = {
        profile.name: [
            "configured/second.loom",
            "configured/first.loom",
        ],
    },
)
loom_corpus_sources(
    name = "corpus",
    manifest = CONFIGURED_MANIFEST,
)
loom_library(
    name = "consumer",
    srcs = [":corpus"],
)
""",
            SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
            str(REPO_ROOT / "loom/build_tools/bazel_to_cmake/testdata/configured"),
            repo_root=str(REPO_ROOT),
        )
        self.assertEqual(output.count("add_test("), 2)
        self.assertIn("configured_first_test_execute_test_profile_test", output)
        self.assertIn("configured_second_test_execute_test_profile_test", output)
        self.assertIn(
            """loom_module(
  NAME
    consumer
  COMPONENT
    "//loom/build_tools/bazel_to_cmake/testdata/configured:consumer"
  SRCS
    "${PROJECT_SOURCE_DIR}/loom/build_tools/bazel_to_cmake/testdata/configured/first.loom"
    "${PROJECT_SOURCE_DIR}/loom/build_tools/bazel_to_cmake/testdata/configured/second.loom"
""",
            output,
        )
        for configuration in (
            "first.columns=4",
            "first.rows=5",
            "second.capacity=65",
            "second.empty=",
        ):
            self.assertIn('"--config=' + configuration + '"', output)

    def test_loom_test_named_workloads_match_bazel_expansion(self):
        output = bazel_to_cmake_converter.convert_build_file(
            """
load(
    "//loom/build_tools/bazel:loom_library.bzl",
    "loom_execution_profile",
    "loom_test",
)
profile = loom_execution_profile(
    name = "reference",
    target_family = "vm",
    target_class = "cpu",
    executor = "reference",
)
loom_test(
    name = "subject",
    srcs = ["subject.loom"] + select({
        "//loom/config/import:cxx": ["imported_checks.loom"],
        "//conditions:default": [],
    }),
    config = {"common.value": "base"},
    case = "@base",
    workloads = {
        "base": {},
        "selected": {
            "case": "@selected",
            "config": {
                "common.value": "override",
                "selected.width": "8",
            },
        },
    },
    execution_profiles = [profile],
    benchmark_smoke = False,
)
""",
            SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
            str(REPO_ROOT / "loom/build_tools/bazel_to_cmake/testdata"),
            repo_root=str(REPO_ROOT),
        )
        self.assertEqual(output.count("loom_execution_test("), 2)
        self.assertIn("${_subject_module_platform_srcs}", output)
        self.assertIn('"imported_checks.loom"', output)
        self.assertIn("subject_base_execute_reference_test", output)
        self.assertIn("subject_selected_execute_reference_test", output)
        self.assertIn('"--config=common.value=base"', output)
        self.assertIn('"--config=common.value=override"', output)
        self.assertIn('"--config=selected.width=8"', output)
        self.assertIn('"--case=@base"', output)
        self.assertIn('"--case=@selected"', output)

    def test_loom_test_rejects_legacy_keywords(self):
        with self.assertRaisesRegex(
            NotImplementedError, "loom_test attributes: configs, variants"
        ):
            bazel_to_cmake_converter.convert_build_file(
                """
load(
    "//loom/build_tools/bazel:loom_library.bzl",
    "loom_execution_profile",
    "loom_test",
)
profile = loom_execution_profile(
    name = "reference",
    target_family = "vm",
    target_class = "cpu",
    executor = "reference",
)
loom_test(
    name = "subject",
    srcs = ["subject.loom"],
    configs = {"legacy": "value"},
    variants = {"legacy": {}},
    execution_profiles = [profile],
)
""",
                SimpleNamespace(PROJECTS=[self.project], REPO_MAP={"@hrx": ""}),
                str(REPO_ROOT / "loom/build_tools/bazel_to_cmake/testdata"),
                repo_root=str(REPO_ROOT),
            )

    def test_runtime_amdgpu_cts_uses_architecture_selector_variables(self):
        runtime_project = bazel_to_cmake_config.include_project(
            REPO_ROOT / ".bazel_to_cmake.cfg.py", "runtime/.bazel_to_cmake.cfg.py"
        )
        converter = SimpleNamespace(body="")
        empty_policy = bazel_to_cmake_requirements.ProjectRequirementPolicy(
            package_policies=[]
        )
        with mock.patch.object(
            bazel_to_cmake_requirements,
            "load_project_policy",
            return_value=empty_policy,
        ):
            functions = runtime_project.build_file_functions(
                converter=converter,
                targets=bazel_to_cmake_targets.TargetConverter(repo_map={"@hrx": ""}),
                build_dir=str(REPO_ROOT / "runtime/src/iree/hal/driver/amd/gpu/cts"),
                repo_root=str(REPO_ROOT),
                condition_mappings=self.project.condition_mappings,
            )
        functions._loaded_modules = SimpleNamespace(
            symbol=lambda *_args: {
                "gfx1151": "descriptor_set_rdna3_5_core",
            }
        )
        functions.iree_hal_amd_gpu_cts_testdata(
            name="testdata",
            srcs=["program.loom"],
            backend_names=["amd_gpu"],
        )
        self.assertIn(
            '"gfx1151=LOOM_ARCH_AMDGPU_DESCRIPTOR_SET_RDNA3_5_CORE"', converter.body
        )
        self.assertNotIn("LOOM_TARGET_AMDGPU_DESCRIPTOR_SET_", converter.body)

    def test_amdgpu_cts_projection_reaches_non_runtime_consumers(self):
        runtime_project = bazel_to_cmake_config.include_project(
            REPO_ROOT / ".bazel_to_cmake.cfg.py", "runtime/.bazel_to_cmake.cfg.py"
        )
        repo_cfg = SimpleNamespace(
            PROJECTS=[runtime_project, self.project],
            REPO_MAP={"@hrx": ""},
            CustomBuildFileFunctions=_LoomBinaryBuildFileFunctions,
        )
        output = bazel_to_cmake_converter.convert_build_file(
            """
load("//loom/build_tools/bazel:build_defs.bzl", "loom_config_compatible_with")
load("//runtime/src/iree/hal/driver/amd/gpu/cts:testdata.bzl", "iree_hal_amd_gpu_cts_testdata")
iree_hal_amd_gpu_cts_testdata(
    name="event_images",
    srcs=["event_queue.loom"],
    backend_names=["hip_event"],
    target_compatible_with=loom_config_compatible_with([
        "//loom/config/arch/amdgpu:descriptor_set_rdna3_5_core",
    ]),
)
""",
            repo_cfg,
            str(REPO_ROOT / "consumer"),
            repo_root=str(REPO_ROOT),
        )
        self.assertIn("iree_hal_amd_gpu_cts_testdata(\n", output)
        self.assertIn('"event_images"', output)
        self.assertIn('"event_queue.loom"', output)
        self.assertIn('"hip_event"', output)
        self.assertIn("LOOM_ARTIFACT_AMDGPU_ELF", output)
        self.assertIn("IREE_HAL_DRIVER_AMD_GPU", output)
        self.assertIn("LOOM_ARCH_AMDGPU_DESCRIPTOR_SET_RDNA3_5_CORE", output)
        self.assertIn('"gfx1151=LOOM_ARCH_AMDGPU_DESCRIPTOR_SET_RDNA3_5_CORE"', output)

    def test_shared_tools_preserve_runtime_only_ownership(self):
        runtime_project = bazel_to_cmake_config.include_project(
            REPO_ROOT / ".bazel_to_cmake.cfg.py", "runtime/.bazel_to_cmake.cfg.py"
        )
        repo_cfg = SimpleNamespace(
            PROJECTS=[runtime_project, self.project], REPO_MAP={"@hrx": ""}
        )
        for runtime_only in (False, True):
            with self.subTest(runtime_only=runtime_only):
                output = bazel_to_cmake_converter.convert_build_file(
                    f"loomc_cc_binary(name='tool', srcs=['main.c'], runtime_only={runtime_only})",
                    repo_cfg,
                    str(REPO_ROOT / "loom/tools"),
                    repo_root=str(REPO_ROOT),
                )
                self.assertIn("loomc_cc_binary(\n", output)
                self.assertEqual("  RUNTIME_ONLY\n" in output, runtime_only)

    def test_shared_bindings_preserve_configuration_and_helper_ownership(self):
        runtime_project = bazel_to_cmake_config.include_project(
            REPO_ROOT / ".bazel_to_cmake.cfg.py", "runtime/.bazel_to_cmake.cfg.py"
        )
        repo_cfg = SimpleNamespace(
            PROJECTS=[runtime_project, self.project], REPO_MAP={"@hrx": ""}
        )
        output = bazel_to_cmake_converter.convert_build_file(
            """
load("//loom/build_tools/bazel:build_defs.bzl", "loom_generated_cc_library")
loomc_shared_libraries(
    name="loomc_shared",
    components=[":base"] + select({
        "//loom/config/emit:amdgpu_elf": ["//loom/binding/c/target/amdgpu"],
        "//conditions:default": [],
    }),
    runtime_deps=["//runtime/src/iree/base"],
)
loom_cc_instance_library(name="helper", srcs=["helper.c"], deps=[":owner"])
loom_generated_cc_library(name="catalog", generator=":generate", instance_owned=True)
""",
            repo_cfg,
            str(REPO_ROOT / "loom/binding/c"),
            repo_root=str(REPO_ROOT),
        )
        self.assertIn("if(LOOM_ARTIFACT_AMDGPU_ELF)", output)
        self.assertIn("loom::binding::c::target::amdgpu", output)
        self.assertIn("  RUNTIME_DEPS\n    iree::base", output)
        self.assertEqual(output.count("  LINKABLE_MORE_THAN_ONCE\n"), 2)

    def test_loom_artifact_condition_reaches_external_cli_test(self):
        converter = SimpleNamespace(body="")
        functions = bazel_to_cmake_converter.BuildFileFunctions(
            converter=converter,
            targets=bazel_to_cmake_config.ProjectTargetConverter(
                repo_map={"@hrx": ""},
                projects=[],
                target_mappings={
                    "//loom/src/loom/tools/loom-compile": ["loom::tools::loom-compile"],
                },
            ),
            build_dir="/repo/consumer",
            repo_root="/repo",
            condition_mappings=self.project.condition_mappings,
        )

        functions.iree_cli_test(
            name="integer_shifts_test",
            manifests=["integer_shifts.test.json"],
            tools={"loom-compile": "//loom/src/loom/tools/loom-compile"},
            target_compatible_with=functions.select(
                {
                    "//loom/config/emit:aie2p_elf": [],
                    "//conditions:default": ["@platforms//:incompatible"],
                }
            ),
        )

        self.assertIn("if(LOOM_ARTIFACT_AIE2P_ELF)", converter.body)
        self.assertIn("loom-compile=", converter.body)


if __name__ == "__main__":
    unittest.main()
