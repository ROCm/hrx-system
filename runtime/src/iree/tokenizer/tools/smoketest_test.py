# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fuzz_cases
import huggingface_smoketest
import minimize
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
                {
                    "name": "drain",
                    "input": "a" * 257,
                    "golden_ids": [0] * 257,
                    "golden_offsets": [[i, i + 1] for i in range(257)],
                },
                {"name": "empty", "input": "", "golden_ids": []},
                {
                    "name": "grow_and_finalize",
                    "decode_ids": [1, 2],
                    "golden_text": long_token + "�",
                },
            ],
        )
        self.assertEqual(huggingface_smoketest.main(self.args + ["--mode=ci"]), 0)

    def test_pair_metadata(self):
        (self.directory / "test.json").write_bytes(PAIR.read_bytes())
        # Two sequences can have the same type ID. Sequence B starts at
        # byte 0, and all pieces of its first character share a source span.
        entry = SimpleNamespace(
            sequence_ids=[0, None, 1, 1], offsets=[(1, 2), (0, 0), (0, 1), (0, 1)]
        )
        self.assertEqual(
            huggingface_smoketest.byte_offsets(entry, ("éa", "🌹")),
            [[2, 3], [0, 0], [0, 4], [0, 4]],
        )
        pair = {
            "name": "restart",
            "input": "world",
            "text_pair": "🌹",
            "golden_ids": [101, 2088, 102, 100, 102],
            "golden_type_ids": [0, 0, 0, 1, 1],
            "golden_offsets": [[0, 0], [0, 5], [0, 0], [0, 4], [0, 0]],
        }
        # This pair must grow its output and emit the suffix for an empty B.
        grow = {
            "name": "empty_second",
            "input": "a " * 256,
            "text_pair": "",
            "golden_ids": [101] + [1037] * 256 + [102, 102],
        }
        self.write_corpus("test", [pair, grow])
        args = self.args + ["--mode=ci"]
        self.assertEqual(huggingface_smoketest.main(args), 0)
        pair["golden_offsets"][3] = [0, 1]
        self.write_corpus("test", [pair])
        self.assertEqual(huggingface_smoketest.main(args), 1)

    def test_different_ids_with_identical_decoded_bytes_fail(self):
        self.write_hf_model({"a": 0, "b": 1, "ab": 2})
        self.write_corpus(
            "test",
            [
                {"name": "missing_merge", "input": "ab", "golden_ids": [2]},
                {"name": "split", "decode_ids": [0, 1], "golden_text": "ab"},
                {"name": "merged", "decode_ids": [2], "golden_text": "ab"},
            ],
        )
        report = self.directory / "report.json"
        args = self.args + ["--mode=ci", f"--json-output={report}"]
        self.assertEqual(huggingface_smoketest.main(args), 1)
        output = json.loads(report.read_bytes())
        self.assertEqual(output["summary"]["mismatches_by_output"], {"ids": 1})
        (result,) = output["models"]
        self.assertEqual(result["passed"], 2)
        (failure,) = result["failures"]
        self.assertEqual(failure["actual"], {"ids": [0, 1]})
        self.assertEqual(failure["expected"], {"ids": [2]})

    def test_minimize_missing_merge_in_upgrade_and_replay_offline(self):
        model = {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]}
        original = self.directory / "test.json"
        original.write_text(json.dumps({"model": model}))
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        corpus = {
            "references": {"tokenizers": "0.0"},
            "assets": {"test": {"revision": "1" * 40, "sha256": digest}},
            "models": {"test": {"tests": [{"name": "merge", "input": "baaba"}]}},
        }
        self.corpus.write_text(json.dumps(corpus))
        report = self.directory / "report.json"
        replay = self.directory / "replay.json"
        saved = self.directory / "saved"

        # Only the converted file is missing the merge. An independent
        # mismatch on empty input must never replace the split as the cause.
        def encode_batch(texts, **_):
            return [
                SimpleNamespace(
                    ids=["abX".index(c) for c in s.replace("ab", "X")] or [1]
                )
                for s in texts
            ]

        reference = SimpleNamespace(encode_batch=encode_batch)

        def load(path, upgraded=None):
            if upgraded:
                model.update(merges=[], byte_level=False)
                upgraded.write_text(json.dumps({"version": "2.0", "model": model}))
            return reference

        package = SimpleNamespace(__version__=huggingface_smoketest.UPGRADE_REFERENCE)
        with (
            patch.dict(sys.modules, tokenizers=package),
            patch.object(huggingface_smoketest, "load_reference", load),
        ):
            args = self.args + [
                "--pinned",
                "--upgrade",
                f"--json-output={report}",
                f"--save-tokenizers={saved}",
            ]
            self.assertEqual(huggingface_smoketest.main(args), 1)
            self.assertEqual(json.loads(self.corpus.read_bytes()), corpus)
            # Removing the successful file proves that reduction needs only
            # the failing loader and its pin.
            (saved / "test.json").unlink()
            native = [f"--iree-tokenize={BINARY}", f"--tokenizer-cache={saved}"]
            reduce_args = native + [str(report), str(replay)]
            minimize.main(reduce_args)
            reference.encode_batch = lambda texts, **_: [
                SimpleNamespace(ids=[]) for _ in texts
            ]
            with self.assertRaisesRegex(ValueError, "did not reproduce"):
                minimize.main(reduce_args)
        reduced = json.loads(replay.read_bytes())
        (case,) = reduced["models"]["test@2.0"]["tests"]
        self.assertEqual(case, {"name": "merge", "input": "ab", "golden_ids": [2]})
        self.assertEqual(reduced["assets"]["test@2.0"]["source_sha256"], digest)
        args = native + [
            "--pinned",
            "--mode=ci",
            f"--corpus={replay}",
            f"--json-output={report}",
        ]
        self.assertEqual(huggingface_smoketest.main(args), 1)
        (result,) = json.loads(report.read_bytes())["models"]
        (failure,) = result["failures"]
        self.assertEqual(failure["actual"], {"ids": [0, 1]})

    def test_generated_decodes_replay_reference_ids_and_visibility(self):
        # The reference inserts and hides a BOS marker. The native vocabulary
        # has the same token, but neither the template nor its special flag.
        self.write_hf_model({"<s>": 0})
        self.write_corpus("test", [])
        args = self.args + [
            "--decode-outputs",
            "--fuzz",
            "--fuzz-generators=custom_text",
            "--fuzz-limit=1",
            "--fuzz-add-failures",
        ]
        with patch.object(huggingface_smoketest, "load_reference") as reference:
            reference.return_value.encode_batch.return_value = [
                SimpleNamespace(ids=[0])
            ]
            reference.return_value.decode_batch.side_effect = (
                lambda ids, skip_special_tokens: ["" if skip_special_tokens else "<s>"]
            )
            self.assertEqual(huggingface_smoketest.main(args), 1)
        encode, decode = json.loads(self.corpus.read_bytes())["models"]["test"]["tests"]
        self.assertEqual(encode["golden_ids"], [0])
        self.assertEqual(decode["decode_ids"], [0])
        self.assertTrue(decode["skip_special_tokens"])
        self.assertEqual(decode["golden_text"], "")

    def test_generated_pairs_follow_template_availability(self):
        for specials, policies in ((None, set()), (0, {False}), (3, {False, True})):
            cases = fuzz_cases.mixed_text(42, 8, ["[CLS]"], specials)
            self.assertEqual(
                {c["add_special_tokens"] for c in cases if "text_pair" in c}, policies
            )

    def test_pinned_file_and_reference(self):
        self.write_hf_model({"a": 0})
        path = self.directory / "test.json"
        data = path.read_bytes()
        asset = {"revision": "1" * 40, "sha256": hashlib.sha256(data).hexdigest()}
        case = {"name": "letter", "input": "a", "golden_ids": [0]}
        self.corpus.write_text(
            json.dumps(
                {
                    "references": {"tokenizers": "1.2.3"},
                    "assets": {"test": asset},
                    "models": {
                        "test": {"tests": [case]},
                        "unpinned": {"tests": []},
                    },
                }
            )
        )
        report = self.directory / "report.json"
        args = self.args + ["--pinned", f"--json-output={report}"]
        self.assertEqual(huggingface_smoketest.main(args + ["--mode=ci"]), 0)
        # Equivalent JSON is still a different asset.
        path.write_bytes(data + b"\n")
        self.assertEqual(huggingface_smoketest.main(args + ["--mode=ci"]), 1)
        path.write_bytes(data)
        before = self.corpus.read_bytes()
        with patch.dict(sys.modules, tokenizers=SimpleNamespace(__version__="0.9")):
            self.assertEqual(huggingface_smoketest.main(args + ["--update-goldens"]), 1)
        self.assertIn(
            "expected tokenizers==1.2.3",
            json.loads(report.read_bytes())["models"][0]["error"],
        )
        self.assertEqual(self.corpus.read_bytes(), before)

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
        # Restrict sampling to two ordinary IDs and a distant reserved ID.
        # A hole in the vocabulary has no spelling and cannot be a valid
        # decode request. Exercise both policies through the actual loader.
        letters = {b"a": 97, b"z": 122}
        samples = list(fuzz_cases.decode_ids(42, 3, {marker: 50256}, letters.items))
        self.assertEqual(
            {c["skip_special_tokens"] for c in samples if 50256 in c["decode_ids"]},
            {False, True},
        )
        for i, case in enumerate(samples):
            text = {
                97: "a",
                122: "z",
                50256: "" if case["skip_special_tokens"] else marker,
            }
            tests.append(
                {
                    "name": f"sample_{i}",
                    **case,
                    "golden_text": "".join(text[k] for k in case["decode_ids"]),
                }
            )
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
        report = self.directory / "report.json"
        with patch.object(huggingface_smoketest, "load_reference") as reference:
            reference.return_value.encode_batch.return_value = []
            self.assertEqual(
                huggingface_smoketest.main(
                    self.args + ["--update-goldens", f"--json-output={report}"]
                ),
                1,
            )
        self.assertEqual(self.corpus.read_bytes(), before)
        summary = json.loads(report.read_bytes())["summary"]
        self.assertEqual(summary["total_missing"], 1)
        self.assertEqual(summary["total_failed"], 0)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve()
    BENCHMARK = Path(sys.argv.pop(1)).resolve()
    PAIR = Path(sys.argv.pop(1)).resolve()
    unittest.main()
