# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Original checkpoint loading through native scenario consumers."""

import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ARGS = None


def gguf(path, tensors):
    """Writes tiny synthetic original inputs, never a model derivative."""
    entries = bytearray()
    payload = bytearray()
    for name, values in tensors:
        payload.extend(bytes((-len(payload)) % 32))
        key = name.encode()
        entries.extend(struct.pack("<Q", len(key)) + key)
        entries.extend(struct.pack("<I Q I Q", 1, len(values), 0, len(payload)))
        payload.extend(struct.pack("<" + "i" * len(values), *values))
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 0) + entries
    path.write_bytes(header + bytes((-len(header)) % 32) + payload)


class ParameterBankTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = Path(ARGS.fixture).read_text()
        self.weights = self.root / "weights.gguf"
        gguf(self.weights, [("beta", [7, 9]), ("alpha", [3, 5, 7])])
        self.identity = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        (self.root / "policy.loom").write_text(
            "func.def public @prepare_weight(%key: buffer) -> (i64) {\n"
            "  %zero = scalar.constant 0 : i64\n"
            "  func.return %zero : i64\n}\n"
        )

    def run_tool(self, tool, *args, success=True):
        result = subprocess.run(
            [tool, *map(str, args)],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def run_forms(self, source=None):
        (self.root / "case.loom").write_text(source or self.source)
        self.run_tool(ARGS.link, "case.loom", "--to=bc", "--output=case.loombc")
        for form in ("case.loom", "case.loombc"):
            with self.subTest(form=form):
                output = self.run_tool(ARGS.test, form, "--device=task")
                self.assertNotIn("SKIP", output)
        self.assertEqual(
            hashlib.sha256(self.weights.read_bytes()).hexdigest(), self.identity
        )
        self.assertFalse(list(self.root.glob("*.npy")))

    def test_raw_original_checkpoint_and_independent_padding(self):
        self.run_forms()

    def test_sharded_original_checkpoint(self):
        gguf(self.root / "alpha.gguf", [("alpha", [3, 5, 7])])
        gguf(self.root / "beta.gguf", [("beta", [7, 9])])
        self.run_forms(
            self.source.replace('["weights.gguf"]', '["alpha.gguf", "beta.gguf"]')
        )

    def test_successful_native_preparation(self):
        (self.root / "policy.loom").write_text(Path(ARGS.policy).read_text())
        # Only the first element of each tensor is incremented by the policy.
        source = self.source.replace("scalar.constant 10", "scalar.constant 12")
        source = source.replace(
            "offset(3) step(2) : tensor<3xi32>", "offset(4) step(1) : tensor<3xi32>"
        )
        # alpha needs [4,5,7], so assert its changed prefix independently below.
        source = source.replace(
            "tensor<3xi32>\n    %expected_beta", "tensor<1xi32>\n    %expected_beta"
        )
        source = source.replace(
            "%expected_alpha) : tensor<3xi32>", "%expected_alpha) : tensor<1xi32>"
        )
        source = source.replace("%alpha) expected", "%alpha_prefix) expected")
        source = source.replace(
            "    %beta =",
            "    %alpha_prefix = check.tensor.view %weights offset(0) : tensor<264xi8> -> tensor<1xi32>\n    %beta =",
        )
        source = source.replace("offset(7) step(2)", "offset(8) step(1)")
        self.run_forms(source)

    def test_rejects_inexact_extent(self):
        (self.root / "case.loom").write_text(self.source.replace("264xi8", "265xi8"))
        text = self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)
        self.assertIn("exact reflected extent", text)

    def test_rejects_wrong_parameter_root(self):
        (self.root / "case.loom").write_text(self.source.replace("root(0)", "root(1)"))
        text = self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)
        self.assertIn("parameter root ordinal", text)

    def test_rejects_missing_checkpoint(self):
        self.weights.unlink()
        (self.root / "case.loom").write_text(self.source)
        self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)

    def test_rejects_missing_tensor(self):
        gguf(self.weights, [("beta", [7, 9])])
        (self.root / "case.loom").write_text(self.source)
        text = self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)
        self.assertIn("alpha", text)

    def test_rejects_truncated_checkpoint(self):
        self.weights.write_bytes(self.weights.read_bytes()[:-3])
        (self.root / "case.loom").write_text(self.source)
        self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)

    def test_rejects_missing_preparation(self):
        (self.root / "policy.loom").unlink()
        (self.root / "case.loom").write_text(self.source)
        self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)

    def test_rejects_target_without_parameter_layout(self):
        source = self.source.replace(
            "check.compare<@target, @oracle>", "check.compare<@oracle, @oracle>"
        )
        (self.root / "case.loom").write_text(source)
        text = self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)
        self.assertIn("requires a prepared command scenario target", text)

    def test_rejects_policy_that_cannot_preserve_the_tensor(self):
        policy = self.root / "policy.loom"
        policy.write_text(
            policy.read_text().replace("scalar.constant 0", "scalar.constant 1")
        )
        (self.root / "case.loom").write_text(self.source)
        text = self.run_tool(ARGS.test, "case.loom", "--device=task", success=False)
        self.assertIn("canonical weight policy", text)

    def test_benchmark_setup_uses_original_checkpoint(self):
        (self.root / "case.loom").write_text(self.source)
        for form in ("source", "bc"):
            path = "case.loom"
            if form == "bc":
                self.run_tool(ARGS.link, path, "--to=bc", "--output=case.loombc")
                path = "case.loombc"
            self.run_tool(
                ARGS.benchmark,
                path,
                "--device=task",
                "--benchmark=@checkpoint_setup",
                "--batch-size=1",
                "--input-ring-count=1",
                "--iterations=1",
                "--warmup-iterations=0",
                "--min-time-ms=0",
                "--warmup-time-ms=0",
                "--max-batches=1",
            )
        self.assertEqual(
            hashlib.sha256(self.weights.read_bytes()).hexdigest(), self.identity
        )
        self.assertFalse(list(self.root.glob("*.npy")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("test", "benchmark", "link", "fixture", "policy"):
        parser.add_argument(
            "--" + name, required=True, type=lambda p: str(Path(p).resolve())
        )
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[__file__, *rest])
