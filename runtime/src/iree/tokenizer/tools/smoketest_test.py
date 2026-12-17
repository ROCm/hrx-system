# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import base64
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import huggingface_smoketest
import tiktoken_smoketest


class SmokeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.corpus = self.directory / "corpus.json"
        self.args = [
            f"--iree-tokenize={BINARY}",
            f"--tokenizer-cache={self.directory}",
            f"--corpus={self.corpus}",
        ]

    def write_corpus(self, model, tests, **options):
        self.corpus.write_text(
            json.dumps({"models": {model: {"tests": tests, **options}}})
        )

    def write_hf_model(self, vocab):
        model = {
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "decoder": {"type": "ByteFallback"},
        }
        (self.directory / "test.json").write_text(json.dumps(model))

    def test_hf_encode_and_decode(self):
        long_token = "x" * 2049 + '"\\\r\n\x00\u2029🦜'
        self.write_hf_model({"a": 0, long_token: 1, "<0xC3>": 2})
        self.write_corpus(
            "test",
            [
                {"name": "drain", "input": "a" * 257, "golden_ids": [0] * 257},
                {"name": "empty", "input": "", "golden_ids": []},
                {
                    "name": "grow_and_finalize",
                    "decode_ids": [1, 2],
                    "golden_text": long_token + "�",
                },
            ],
        )
        self.assertEqual(huggingface_smoketest.main(self.args + ["--mode=ci"]), 0)

    def test_tiktoken_special_matching_and_record_boundaries(self):
        # Byte ranks equal their byte values. Only the reserved ID can match
        # the entire special spelling.
        (self.directory / "r50k_base.tiktoken").write_text(
            "".join(
                f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)
            )
        )
        marker = "<|endoftext|>"
        text = '--flag="\\\n\r\x00\u2029🦜'
        tests = [
            {"name": "special", "input": marker, "golden_ids": [50256]},
            {
                "name": "ordinary",
                "input": marker,
                "add_special_tokens": False,
                "golden_ids": list(marker.encode()),
            },
            {"name": "controls", "input": text, "golden_ids": list(text.encode())},
            {"name": "empty", "input": "", "golden_ids": []},
            {"name": "hidden", "decode_ids": [195, 50256, 169], "golden_text": "é"},
            {
                "name": "visible",
                "decode_ids": [50256],
                "skip_special_tokens": False,
                "golden_text": marker,
            },
        ]
        args = self.args + ["--mode=ci", "--encoding=r50k_base"]
        self.write_corpus("tiktoken/r50k_base", tests)
        self.assertEqual(tiktoken_smoketest.main(args), 0)
        # A requested second loader is required, even when the first matched.
        self.assertEqual(tiktoken_smoketest.main(args + ["--cross-validate"]), 1)
        del tests[0]["golden_ids"]
        self.write_corpus("tiktoken/r50k_base", tests)
        self.assertEqual(tiktoken_smoketest.main(args), 1)

    def test_no_comparisons_and_failed_fuzz_setup(self):
        self.write_corpus("test", [{"name": "empty", "input": ""}], xfail=True)
        self.assertEqual(huggingface_smoketest.main(self.args + ["--mode=ci"]), 1)
        self.write_corpus("test", [])
        with patch.object(
            huggingface_smoketest,
            "load_reference",
            side_effect=OSError("missing model"),
        ):
            self.assertEqual(huggingface_smoketest.main(self.args + ["--fuzz"]), 1)

    def test_benchmark_rejects_partial_decode(self):
        token = "x" * 65
        model = self.directory / "words.json"
        model.write_text(
            json.dumps(
                {
                    "model": {
                        "type": "WordLevel",
                        "vocab": {"a": 0, token: 1, "?": 2},
                        "unk_token": "?",
                    },
                    "pre_tokenizer": {"type": "WhitespaceSplit"},
                    "decoder": {"type": "ByteFallback"},
                }
            )
        )
        text = self.directory / "text"
        text.write_text("a " + token)
        process = subprocess.run(
            [
                BENCHMARK,
                f"--tokenizer_json={model}",
                f"--ascii_text={text}",
                "--benchmark_dry_run",
                "--benchmark_filter=^BM_ASCII_DecodeBufferSweep/(64|256)$",
                "--benchmark_format=json",
            ],
            capture_output=True,
        )
        self.assertEqual(process.returncode, 1, process.stderr)
        short, complete = json.loads(process.stdout)["benchmarks"]
        self.assertFalse(complete.get("error_occurred"), complete)
        self.assertTrue(short["error_occurred"])
        self.assertNotIn("tokens", short)
        self.assertEqual(complete["tokens"], 2)
        self.assertEqual(complete["output_bytes"], 66)

    def test_short_reference_cannot_pass_or_rewrite_goldens(self):
        self.write_hf_model({"a": 0})
        self.write_corpus("test", [{"name": "letter", "input": "a", "golden_ids": [0]}])
        before = self.corpus.read_bytes()
        with patch.object(huggingface_smoketest, "load_reference") as reference:
            reference.return_value.encode_batch.return_value = []
            self.assertEqual(
                huggingface_smoketest.main(self.args + ["--update-goldens"]), 1
            )
        self.assertEqual(self.corpus.read_bytes(), before)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve()
    BENCHMARK = Path(sys.argv.pop(1)).resolve()
    unittest.main()
