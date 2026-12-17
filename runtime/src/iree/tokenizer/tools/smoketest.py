# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Process, corpus, and result handling shared by the tokenizer smoke tests."""

import argparse
import json
import re
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_CORPUS = Path(__file__).parent / "testdata" / "tokenizer_corpus.json"


def argument_parser(description, cache=None):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--iree-tokenize",
        type=Path,
        required=True,
        help="Path to the built //runtime/src/iree/tokenizer/tools:iree-tokenize",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS,
        help="Input cases and reference outputs (default testdata/tokenizer_corpus.json)",
    )
    parser.add_argument(
        "--tokenizer-cache",
        type=Path,
        default=cache,
        help="Directory of model files" + (" (default %(default)s)" if cache else ""),
    )
    parser.add_argument(
        "--mode",
        choices=("dev", "verify", "ci"),
        default="dev",
        help="Select live comparisons (dev, default), saved goldens (verify) or offline replay (ci)",
    )
    parser.add_argument(
        "--update-goldens",
        action="store_true",
        help="Write live reference outputs into --corpus, including cases where IREE differs",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Write comparison counts, errors and exact mismatch inputs and outputs",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Also print passing cases and error tracebacks",
    )
    return parser


def load_corpus(parser, args):
    if args.mode == "ci" and not args.tokenizer_cache:
        parser.error("--mode=ci requires --tokenizer-cache")
    if args.mode != "dev" and args.update_goldens:
        parser.error("updating goldens requires --mode=dev")
    if args.json_output and args.json_output.resolve() == args.corpus.resolve():
        parser.error("the report would overwrite the corpus")
    return json.loads(args.corpus.read_bytes())


def save_corpus(corpus, path):
    # Preserve model and case order. Keep each list of IDs on a single line.
    text = json.dumps(corpus, indent=2, ensure_ascii=False)
    text = re.sub(
        r"\[ *\n *-?\d+(?: *, *\n *-?\d+)* *\n *\]",
        lambda m: "[" + ", ".join(re.findall(r"-?\d+", m[0])) + "]",
        text,
    )
    path.write_text(text + "\n", encoding="utf-8")


def cached_json(directory, model):
    """Keep one JSON file per model, including its repository owner if present."""
    return directory / (model.replace("/", "_") + ".json")


def tokenize(
    binary, path, inputs, *, special=True, match_special=True, decode_special=False
):
    """Load the native tokenizer once for a batch with identical flags.

    Each input line is a JSON string or ID array. Escaping within the string
    preserves embedded line breaks, NULs and the distinction between an empty
    last case and a missing result.
    """
    command = [str(binary.resolve()), f"--tokenizer={path}"]
    if not special:
        command.append("--special=false")
    if not match_special:
        command.append("--match_special=false")
    if decode_special:
        command.append("--decode_special")
    result = subprocess.run(
        command,
        input="".join(json.dumps(value) + "\n" for value in inputs),
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f"iree-tokenize exited {result.returncode}\n{result.stderr}")
    # splitlines() would interpret Unicode separators inside quoted text.
    lines = result.stdout.removesuffix("\n").split("\n") if result.stdout else []
    if len(lines) != len(inputs):
        raise ValueError(
            f"iree-tokenize returned {len(lines)} results for {len(inputs)} inputs"
        )
    return [json.loads(line) for line in lines]


def is_id_list(value):
    return isinstance(value, list) and all(type(i) is int for i in value)


def batches(tests):
    """Group by operation and special token policy without losing case identity."""
    groups = {}
    for test in tests:
        if ("input" in test) == ("decode_ids" in test):
            raise ValueError(f"{test['name']} must specify either input or decode_ids")
        if "decode_ids" in test:
            if not is_id_list(test["decode_ids"]):
                raise ValueError(f"{test['name']} requires integer decode_ids")
            key = "decode_ids", test.get("skip_special_tokens", True)
        else:
            if not isinstance(test["input"], str):
                raise ValueError(f"{test['name']} requires a text input")
            key = "input", test.get("add_special_tokens", True)
        if not isinstance(key[1], bool):
            raise ValueError(f"{test['name']} requires a boolean special token setting")
        groups.setdefault(key, []).append(test)
    for (field_name, special), group in groups.items():
        yield field_name, special, group, [test[field_name] for test in group]


def goldens(tests):
    """Read every expected result for a single-operation batch in corpus order."""
    key = "golden_ids" if "input" in tests[0] else "golden_text"
    for test in tests:
        if key not in test:
            raise ValueError(f"{test['name']} is missing {key}")
    return [test[key] for test in tests]


@dataclass
class ModelResult:
    """Accumulate one model's comparisons across batches and optional loaders."""

    # Corpus key, including the tiktoken/ prefix for ranked vocabularies.
    model: str
    # Comparisons requested, including a second loader when cross-validating.
    required: int = 0
    # Completed comparisons with identical IDs or decoded text.
    passed: int = 0
    # Corpus cases explicitly excluded by the model's xfail marker.
    skipped: int = 0
    # Mismatches with the case, policy flags and both results for replay.
    failures: list = field(default_factory=list)
    # A diagnostic if setup or comparison could not finish.
    error: str = ""

    def compare(self, tests, expected, actual, verbose, update=False, source=""):
        for side, values in (("reference", expected), ("iree-tokenize", actual)):
            if len(values) != len(tests):
                raise ValueError(
                    f"{side} returned {len(values)} results for {len(tests)} inputs"
                )
        for test, want, got in zip(tests, expected, actual, strict=True):
            name = source + test["name"]
            key = "ids" if "input" in test else "text"
            for side, value in (("reference", want), ("iree-tokenize", got)):
                valid = is_id_list(value) if key == "ids" else isinstance(value, str)
                if not valid:
                    raise ValueError(f"{name} received invalid {side} {key}: {value!r}")
            if update:
                test[f"golden_{key}"] = want
            if want == got:
                self.passed += 1
                if verbose:
                    print(f"  PASS {name}")
                continue
            # Only retain mismatches. Keep the exact input and both results.
            failure = {
                **test,
                "name": name,
                "expected": {key: want},
                "actual": {key: got},
            }
            failure.pop(f"golden_{key}", None)
            self.failures.append(failure)
            print(f"  FAIL {json.dumps(failure)}")


def run(args, corpus, names, check, *, fuzz=False, save_failures=False):
    """Run all requested models, report their results and return an exit code."""
    results = []
    for name in names:
        result = ModelResult(name)
        results.append(result)
        print(f"\n{name}", flush=True)
        try:
            config = corpus["models"][name]
            if config.get("xfail"):
                result.skipped = len(config["tests"])
                print(f"  SKIP (xfail, {result.skipped} corpus cases)")
                continue
            if not fuzz:
                result.required = len(config["tests"])
                if not result.required:
                    raise ValueError("empty model test list")
            check(args, config, result)
            compared = result.passed + len(result.failures)
            if not compared or compared != result.required:
                raise ValueError(
                    f"compared {compared} of {result.required} required cases"
                )
            print(f"  {result.passed}/{result.required} matched")
        except Exception as error:
            # A broken model or reference must not hide results from other models.
            result.error = f"{type(error).__name__}: {error}"
            print(f"  ERROR {name}: {result.error}", file=sys.stderr)
            if args.verbose:
                traceback.print_exc()

    passed = sum(r.passed for r in results)
    failed = sum(len(r.failures) for r in results)
    required = sum(r.required for r in results)
    skipped = sum(r.skipped for r in results)
    errors = sum(bool(r.error) for r in results)
    if not required and not errors:
        print("No comparisons selected.", file=sys.stderr)
        errors += 1
    success = not (errors or failed)
    # A mismatch still has a reference result worth saving. A setup or
    # protocol error can leave missing results, so never save partial goldens.
    if not errors and (args.update_goldens or (save_failures and failed)):
        save_corpus(corpus, args.corpus)
    if args.json_output:
        summary = dict(
            mode=args.mode,
            success=success,
            total_models=len(results),
            total_required=required,
            total_passed=passed,
            total_failed=failed,
            total_skipped=skipped,
            total_errors=errors,
        )
        report = {"summary": summary, "models": [asdict(r) for r in results]}
        args.json_output.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"\n{'PASS' if success else 'FAIL'} {passed}/{required} matched, "
        f"{failed} mismatched, {skipped} skipped, {errors} errors"
    )
    return int(not success)
