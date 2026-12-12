# Copyright 2026 The HRX Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from build_tools.ci import ci_core_linux

REPO_ROOT = Path(__file__).resolve().parents[2]


class CiCoreLinuxTest(unittest.TestCase):
    def build_core_commands(self, env: dict[str, str] | None = None) -> list[list[str]]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rocm_root = root / "rocm"
            llvm_bin = rocm_root / "lib" / "llvm" / "bin"
            llvm_bin.mkdir(parents=True)
            for tool in ["clang", "clang++", "llvm-ar", "llvm-ranlib"]:
                (llvm_bin / tool).touch()

            parser = argparse.ArgumentParser()
            with mock.patch.dict(os.environ, env or {}, clear=True):
                ci_core_linux.add_shared_args(parser)
                args = parser.parse_args([])
                args.rocm_root = rocm_root
                args.build_dir = root / "build"
                args.public_install_dir = root / "public"

                commands = []
                with mock.patch.object(
                    ci_core_linux,
                    "run",
                    side_effect=lambda cmd, **_kwargs: commands.append(
                        [os.fspath(arg) for arg in cmd]
                    ),
                ):
                    ci_core_linux.build_core(args)

        return commands

    def test_script_runs_by_path_without_pythonpath(self):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, "build_tools/ci/ci_core_linux.py", "--help"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        self.assertIn("fetch-rocm", result.stdout)

    def test_s3_cache_path_preserves_artifact_identity(self):
        cache_root = Path("/tmp/cache")

        self.assertEqual(
            ci_core_linux.s3_cache_path(
                cache_root,
                "therock-nightly-artifacts",
                "123-linux/core-runtime_lib_generic.tar.zst",
            ),
            cache_root
            / "therock-nightly-artifacts"
            / "123-linux"
            / "core-runtime_lib_generic.tar.zst",
        )
        self.assertNotEqual(
            ci_core_linux.s3_cache_path(
                cache_root,
                "therock-nightly-artifacts",
                "123-linux/core-runtime_lib_generic.tar.zst",
            ),
            ci_core_linux.s3_cache_path(
                cache_root,
                "therock-nightly-artifacts",
                "456-linux/core-runtime_lib_generic.tar.zst",
            ),
        )

    def test_s3_cache_path_rejects_unsafe_keys(self):
        with self.assertRaisesRegex(RuntimeError, "Unsafe S3 key"):
            ci_core_linux.s3_cache_path(Path("/tmp/cache"), "bucket", "../evil")

    def test_rocm_manifest_carries_immutable_artifact_identity(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            manifest_path = Path(temporary_dir) / "manifest.json"
            ci_core_linux.common.write_rocm_manifest(
                manifest_path,
                release_type="nightly",
                run_id="123456",
                platform_name="linux",
                bucket="therock-nightly-artifacts",
                artifact_variant="release",
                artifact_set="core-with-llvm-dev",
                artifacts=[],
            )

            manifest = json.loads(manifest_path.read_text())

        self.assertEqual(
            manifest["artifact_identity"],
            "nightly-123456-linux-release-core-with-llvm-dev",
        )

    def test_rocm_artifact_identity_rejects_path_components(self):
        with self.assertRaisesRegex(RuntimeError, "Unsafe ROCm artifact identity"):
            ci_core_linux.common.rocm_artifact_identity(
                release_type="nightly",
                run_id="../123456",
                platform_name="linux",
                artifact_variant="release",
                artifact_set="core",
            )

    def test_upstream_hip_artifact_set_includes_llvm_development_files(self):
        self.assertIn(
            "amd-llvm_dev_generic",
            ci_core_linux.common.wanted_artifacts(
                "core-with-upstream-hip",
                artifact_sets=ci_core_linux.ARTIFACT_SETS,
            ),
        )

    def test_amdgpu_device_toolchain_options_pin_rocm_root(self):
        self.assertEqual(
            ci_core_linux.amdgpu_device_toolchain_options(Path("/tmp/rocm-root")),
            [
                "IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=rocm",
                "IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN_ROCM_PATH=/tmp/rocm-root",
            ],
        )

    def test_package_build_precedes_component_installation(self):
        component = "requested-public-component"
        commands = self.build_core_commands({"HRX_PUBLIC_COMPONENT": component})
        self.assertIn("-S", commands[0])
        self.assertIn("-B", commands[0])
        self.assertEqual(commands[1][0:2], ["cmake", "--build"])
        installs = commands[2:]
        self.assertTrue(installs)
        for command in installs:
            self.assertEqual(command[0:2], ["cmake", "--install"])
        self.assertIn(
            component,
            [command[command.index("--component") + 1] for command in installs],
        )

    def test_package_core_requires_public_headers(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            public_install_dir = root / "public"
            (public_install_dir / "lib" / "cmake" / "hrx").mkdir(parents=True)
            (public_install_dir / "bin").mkdir()
            (public_install_dir / "include" / "hrx").mkdir(parents=True)
            (public_install_dir / "lib" / "libhrx.so").touch()
            (public_install_dir / "bin" / "hrx-info").touch()
            (public_install_dir / "lib" / "cmake" / "hrx" / "hrx-config.cmake").touch()
            args = argparse.Namespace(
                rocm_root=root / "rocm",
                package_output_dir=root / "packages",
                public_install_dir=public_install_dir,
                public_deps_dir=root / "public-deps",
                package_suffix="test",
                build_loom=False,
            )
            with (
                mock.patch.object(ci_core_linux, "prepare_public_deps_root"),
                mock.patch.object(ci_core_linux, "package_tree"),
            ):
                headers = [
                    "hrx_atomic.h",
                    "hrx_runtime.h",
                    "hrx_runtime_cxx.h",
                ]
                for header in headers:
                    (public_install_dir / "include" / "hrx" / header).touch()
                for header in headers:
                    with self.subTest(header=header):
                        header_path = public_install_dir / "include" / "hrx" / header
                        header_path.unlink()
                        with self.assertRaises(FileNotFoundError):
                            ci_core_linux.package_core(args)
                        header_path.touch()
                ci_core_linux.package_core(args)

    def test_sanitizer_build_only_configures_the_source_test_tree(self):
        commands = self.build_core_commands({"HRX_SANITIZER": "asan"})

        self.assertEqual(len(commands), 1)
        self.assertIn("-DIREE_ENABLE_ASAN=ON", commands[0])
        self.assertIn("-DIREE_BUILD_TESTS=ON", commands[0])

    def test_gpu_build_without_packaging_only_configures(self):
        commands = self.build_core_commands(
            {
                "HRX_PACKAGE": "false",
                "HRX_PACKAGE_SMOKE": "false",
                "HRX_TEST_GPU": "true",
            }
        )
        self.assertEqual(len(commands), 1)
        self.assertIn("-DIREE_HAL_DRIVER_AMD_GPU=ON", commands[0])
        self.assertIn("-DLIBHRX_BUILD_CTS=ON", commands[0])

    def test_build_core_can_exclude_loom_from_the_product(self):
        commands = self.build_core_commands({"HRX_BUILD_LOOM": "false"})

        self.assertIn("-DLOOM_BUILD=OFF", commands[0])

    def check_selected_source_ctest_closure(self, sanitizer):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            rocm_root = root / "rocm"
            rocm_root.mkdir()
            build_dir = root / "build"
            build_dir.mkdir()
            (build_dir / "CTestTestfile.cmake").touch()

            parser = argparse.ArgumentParser()
            with mock.patch.dict(
                os.environ,
                {
                    "HRX_SANITIZER": sanitizer,
                    "HRX_PACKAGE_SMOKE": "false",
                    "HRX_CTS_DEVICE": "gpu:0",
                    "HRX_CTEST_REGEX": "^iree/",
                    "HRX_CTEST_EXCLUDE_REGEX": "excluded",
                    "HRX_CTEST_LABEL_EXCLUDE_REGEX": "runtime-resource=|manual",
                    "HRX_CTEST_PARALLELISM": "3",
                },
                clear=True,
            ):
                ci_core_linux.add_shared_args(parser)
                args = parser.parse_args([])
                args.rocm_root = rocm_root
                args.build_dir = build_dir

                selected_test_step = mock.Mock()
                selected_test_step.run.return_value = 0
                with mock.patch.object(
                    ci_core_linux.common.ctest_dev,
                    "CTestBuildAndRunStep",
                    return_value=selected_test_step,
                ) as step_type:
                    ci_core_linux.test_core(args)

        step_type.assert_called_once()
        step_args = step_type.call_args.kwargs
        self.assertEqual(step_args["build_dir"], build_dir)
        arguments = step_args["arguments"].copy()
        label_index = arguments.index("-LE")
        label_exclude_regex = arguments.pop(label_index + 1)
        arguments.pop(label_index)
        self.assertRegex("manual", label_exclude_regex)
        self.assertRegex("runtime-resource=amd-gpu", label_exclude_regex)
        self.assertEqual(
            arguments,
            [
                "--parallel",
                "3",
                "-R",
                "^iree/",
                "-E",
                "(^build_tools/cmake/)|(excluded)",
                "--no-tests=error",
            ],
        )
        if sanitizer == "asan":
            self.assertIn("ASAN_OPTIONS", step_args["env"])
        self.assertIn(str(rocm_root / "lib"), step_args["env"]["LD_LIBRARY_PATH"])
        self.assertEqual(step_args["env"]["HRX_CTS_DEVICE"], "gpu:0")
        selected_test_step.run.assert_called_once_with(verbose=True)

    def test_tests_build_the_selected_source_ctest_closure(self):
        for sanitizer in ("none", "asan"):
            with self.subTest(sanitizer=sanitizer):
                self.check_selected_source_ctest_closure(sanitizer)

    def test_build_core_preserves_standard_compiler_launcher_options(self):
        commands = self.build_core_commands(
            {
                "HRX_CMAKE_OPTIONS": "\n".join(
                    [
                        "-DCMAKE_C_COMPILER_LAUNCHER=ccache",
                        "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                    ]
                )
            }
        )

        configure_cmd = commands[0]
        self.assertIn("-DCMAKE_C_COMPILER_LAUNCHER=ccache", configure_cmd)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", configure_cmd)


if __name__ == "__main__":
    unittest.main()
