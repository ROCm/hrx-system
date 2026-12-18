# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Process, corpus, and result handling shared by the tokenizer smoke tests."""

import argparse
import hashlib
import importlib
import json
import re
import subprocess
import sys
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import fuzz_cases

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
        "--pinned",
        action="store_true",
        help="Select only models with pinned files and require every selected comparison",
    )
    parser.add_argument(
        "--update-goldens",
        action="store_true",
        help="Write live reference outputs into --corpus, including cases where IREE differs",
    )
    parser.add_argument(
        "--offsets",
        action="store_true",
        help="Compare source byte spans on every encode (otherwise only golden_offsets cases)",
    )
    parser.add_argument(
        "--decode-outputs",
        action="store_true",
        help="Also decode every live reference encoding with special tokens hidden and visible",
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
    fuzz_cases.add_arguments(parser)
    return parser


def load_corpus(parser, args):
    if args.fuzz and (args.mode != "dev" or args.update_goldens):
        parser.error("--fuzz requires --mode=dev and cannot update existing goldens")
    if args.fuzz_limit <= 0:
        parser.error("--fuzz-limit must be positive")
    if args.mode == "ci" and not args.tokenizer_cache:
        parser.error("--mode=ci requires --tokenizer-cache")
    if args.mode != "dev" and args.update_goldens:
        parser.error("updating goldens requires --mode=dev")
    if args.mode != "dev" and args.decode_outputs:
        parser.error("--decode-outputs requires --mode=dev")
    if args.json_output and args.json_output.resolve() == args.corpus.resolve():
        parser.error("the report would overwrite the corpus")
    return json.loads(args.corpus.read_bytes())


def save_corpus(corpus, path):
    # Preserve model and case order. Keep integer arrays and spans compact.
    text = json.dumps(corpus, indent=2, ensure_ascii=False)
    text = re.sub(
        r"\[ *\n *-?\d+(?: *, *\n *-?\d+)* *\n *\]",
        lambda m: "[" + ", ".join(re.findall(r"-?\d+", m[0])) + "]",
        text,
    )
    text = re.sub(
        r"\[\n *\[\d+, \d+\](?:,\n *\[\d+, \d+\])*\n *\]",
        lambda m: json.dumps(json.loads(m[0])),
        text,
    )
    path.write_text(text + "\n", encoding="utf-8")


def cached_json(directory, model):
    """Keep one JSON file per model, including its repository owner if present."""
    return directory / (model.replace("/", "_") + ".json")


def download_json(model, asset):
    """Fetch the original tokenizer file, including files in subdirectories."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=model,
            filename=asset.get("filename", "tokenizer.json"),
            revision=asset.get("revision"),
        )
    )


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_asset(path, asset):
    """Check the actual bytes before loading or installing a pinned file."""
    if asset is None:
        return
    actual = file_digest(path)
    if actual != asset["sha256"]:
        raise ValueError(f"{path.name} SHA-256 is {actual}, expected {asset['sha256']}")


def check_version(package, expected):
    actual = importlib.import_module(package).__version__
    if actual != expected:
        raise ValueError(f"expected {package}=={expected}, found {actual}")


@dataclass(frozen=True)
class Options:
    """A batch uses one operation and one set of native flags."""

    # Insert the single or pair template when encoding.
    special: bool = True
    # Recognize added token spellings independently of the template.
    match_special: bool = True
    # None for encoding. Otherwise controls marker visibility during decode.
    decode_special: bool | None = None
    # Request per-sequence source byte spans.
    offsets: bool = False
    # Request per-token segment IDs from the post-processor.
    type_ids: bool = False

    def columns(self):
        if self.decode_special is not None:
            return ["text"]
        return ["ids"] + [k for k in ("offsets", "type_ids") if getattr(self, k)]


def tokenize(binary, path, inputs, options):
    """Load the native tokenizer once for a batch with identical flags.

    Each input line is a JSON string, string pair or ID array. JSON escaping
    preserves embedded line breaks, NULs and the distinction between an empty
    last case and a missing result.
    """
    command = [str(binary.resolve()), f"--tokenizer={path}"]
    for flag, value in asdict(options).items():
        if value is not None:
            command.append(f"--{flag}={str(value).lower()}")
    result = subprocess.run(
        command,
        input="".join(json.dumps(value) + "\n" for value in inputs),
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    if result.returncode < 0:
        raise RuntimeError(
            f"iree-tokenize terminated by signal {-result.returncode}\n{result.stderr}"
        )
    if result.returncode:
        raise RuntimeError(f"iree-tokenize exited {result.returncode}\n{result.stderr}")
    # splitlines() would interpret Unicode separators inside quoted text.
    lines = result.stdout.removesuffix("\n").split("\n") if result.stdout else []
    if len(lines) != len(inputs):
        raise ValueError(
            f"iree-tokenize returned {len(lines)} results for {len(inputs)} inputs"
        )
    outputs = [json.loads(line) for line in lines]
    columns = options.columns()
    if len(columns) == 1:
        return [{columns[0]: value} for value in outputs]
    return outputs


def is_id_list(value):
    return isinstance(value, list) and all(type(i) is int for i in value)


def batches(tests, *, ranked=False, offsets=False):
    """Group by operation and special token policy without losing case identity."""
    groups = {}
    for test in tests:
        if ("input" in test) == ("decode_ids" in test):
            raise ValueError(f"{test['name']} must specify either input or decode_ids")
        for key in (
            "skip_special_tokens",
            "add_special_tokens",
            "match_special_tokens",
        ):
            if key in test and not isinstance(test[key], bool):
                raise ValueError(f"{test['name']} requires a boolean {key}")
        if "decode_ids" in test:
            if {"text_pair", "golden_offsets", "golden_type_ids"} & test.keys():
                raise ValueError(f"{test['name']} requests encode metadata on decode")
            if not is_id_list(test["decode_ids"]):
                raise ValueError(f"{test['name']} requires integer decode_ids")
            options = Options(decode_special=not test.get("skip_special_tokens", True))
            value = test["decode_ids"]
        else:
            value = test["input"]
            if not isinstance(value, str):
                raise ValueError(f"{test['name']} requires a text input")
            if "text_pair" in test:
                if ranked or not isinstance(test["text_pair"], str):
                    raise ValueError(
                        f"{test['name']} requires a Hugging Face text pair"
                    )
                value = (value, test["text_pair"])
            special = test.get("add_special_tokens", True)
            # The ranked corpus has no templates. Its original add_special_tokens
            # option therefore selects literal matching.
            options = Options(
                special=special and not ranked,
                match_special=test.get(
                    "match_special_tokens", special if ranked else True
                ),
                offsets=offsets or "golden_offsets" in test,
                type_ids="golden_type_ids" in test,
            )
            if options.type_ids and not options.special:
                raise ValueError(f"{test['name']} requires a template for type IDs")
        group, inputs = groups.setdefault(options, ([], []))
        group.append(test)
        inputs.append(value)
    for options, (group, inputs) in groups.items():
        yield options, group, inputs


def goldens(tests, options):
    """Read every expected result for a single-operation batch in corpus order."""
    outputs = []
    for test in tests:
        try:
            outputs.append({k: test[f"golden_{k}"] for k in options.columns()})
        except KeyError as error:
            raise ValueError(f"{test['name']} is missing {error}") from error
    return outputs


def valid_output(value, columns, *, native):
    if not isinstance(value, dict) or value.keys() != set(columns):
        return False
    if "text" in value:
        return isinstance(value["text"], str)
    if not is_id_list(value["ids"]):
        return False
    count = len(value["ids"])
    if "type_ids" in value:
        if not is_id_list(value["type_ids"]) or len(value["type_ids"]) != count:
            return False
    if "offsets" in value:
        spans = value["offsets"]
        if not isinstance(spans, list) or len(spans) != count:
            return False
        for span in spans:
            if native and span is None:
                continue  # An unwritten slot always differs from the reference.
            if not is_id_list(span) or len(span) != 2 or not 0 <= span[0] <= span[1]:
                return False
    return True


def comparisons(options, tests, expected, actual):
    """Yield complete results only. A missing answer is never a mismatch."""
    for side, values in (("reference", expected), ("iree-tokenize", actual)):
        if len(values) != len(tests):
            raise ValueError(
                f"{side} returned {len(values)} results for {len(tests)} inputs"
            )
    columns = options.columns()
    for test, want, got in zip(tests, expected, actual, strict=True):
        for side, value in (("reference", want), ("iree-tokenize", got)):
            if not valid_output(value, columns, native=side == "iree-tokenize"):
                raise ValueError(
                    f"{test['name']} expected {columns} from {side}, got {value!r}"
                )
        yield test, want, got


def replay_case(failure):
    """Restore the comparison policy and reference outputs from a report."""
    case = {k: v for k, v in failure.items() if k not in ("expected", "actual")}
    case.update({f"golden_{k}": v for k, v in failure["expected"].items()})
    return case


@dataclass
class ModelResult:
    """Accumulate one model's comparisons across batches and optional loaders."""

    # Corpus key, including the tiktoken/ prefix for ranked vocabularies.
    model: str
    # Pinned tokenizer files used by this comparison, including a second loader.
    assets: dict = field(default_factory=dict)
    # Package and version used for live outputs or recorded goldens, if pinned.
    reference: str = ""
    # Comparisons requested, including a second loader when cross-validating.
    required: int = 0
    # Completed comparisons identical in every requested column.
    passed: int = 0
    # Reference output IDs compared on encode.
    encoded_tokens: int = 0
    # Input IDs compared on decode, including skipped markers.
    decoded_tokens: int = 0
    # Corpus cases explicitly excluded by the model's xfail marker.
    skipped: int = 0
    # Mismatches with the case, policy flags and both results for replay.
    failures: list = field(default_factory=list)
    # A diagnostic if setup or comparison could not finish.
    error: str = ""

    def asset(self, corpus, name, required):
        pins = corpus.get("assets", {})
        if name not in pins:
            if required:
                raise ValueError(f"no pinned file for {name}")
            return None
        asset = pins[name]
        if not re.fullmatch("[0-9a-f]{64}", asset["sha256"]):
            raise ValueError(f"{name} requires a SHA-256 digest")
        if not name.startswith("tiktoken/") and not re.fullmatch(
            "[0-9a-f]{40}", asset["revision"]
        ):
            raise ValueError(f"{name} requires a repository commit")
        self.assets[name] = asset
        return asset

    def compare(self, args, options, tests, expected, actual, source):
        for test, want, got in comparisons(options, tests, expected, actual):
            name = source + test["name"]
            if "ids" in want:
                self.encoded_tokens += len(want["ids"])
            else:
                self.decoded_tokens += len(test["decode_ids"])
            if args.update_goldens and not source:
                test.update({f"golden_{k}": v for k, v in want.items()})
            if want == got:
                self.passed += 1
                if args.verbose:
                    print(f"  PASS {name}")
                continue
            # Only retain mismatches. Keep the exact input and both results.
            failure = {
                **test,
                "name": name,
                "expected": want,
                "actual": got,
            }
            if source:
                failure["loader"] = source.removesuffix("/")
            for key in want:
                failure.pop(f"golden_{key}", None)
            self.failures.append(failure)
            if not args.json_output or args.verbose or len(self.failures) == 1:
                print(f"  FAIL {json.dumps(failure)}")


def check_cases(args, result, tests, loaders, reference):
    """Compare each native loader to the same saved or live reference."""
    ranked = result.model.startswith("tiktoken/")
    encodes = [t for t in tests if "input" in t]
    decodes = [t for t in tests if "input" not in t]
    if args.fuzz:
        result.required = len(tests) * len(loaders)
    if args.decode_outputs:
        result.required += 2 * len(encodes) * len(loaders)

    # Complete all encodes first. This lets the explicit and generated
    # decodes share a model load for each visibility policy.
    for cases in (encodes, decodes):
        for options, group, inputs in batches(
            cases, ranked=ranked, offsets=args.offsets
        ):
            expected = (
                reference(options, inputs)
                if args.mode == "dev"
                else goldens(group, options)
            )
            for source, path in loaders.items():
                actual = tokenize(args.iree_tokenize, path, inputs, options)
                result.compare(args, options, group, expected, actual, source)
            if args.decode_outputs and options.decode_special is None:
                # Feed both decoders the reference IDs even when an encode
                # differs. A successful round trip can hide a missing merge.
                for test, encoding in zip(group, expected, strict=True):
                    for skip in (True, False):
                        decodes.append(
                            {
                                "name": f"{test['name']}_decode_{'hidden' if skip else 'visible'}",
                                "decode_ids": encoding["ids"],
                                "skip_special_tokens": skip,
                            }
                        )


def run(args, corpus, names, check, *, save_failures=False):
    """Run all requested models, report their results and return an exit code."""
    if args.fuzz:
        print(
            f"Generators {', '.join(args.fuzz_generators)}, "
            f"seed {args.fuzz_seed}, limit {args.fuzz_limit}",
            flush=True,
        )
    results = []
    for name in names:
        result = ModelResult(name)
        results.append(result)
        print(f"\n{name}", flush=True)
        try:
            config = corpus["models"][name]
            if config.get("xfail"):
                if args.pinned:
                    raise ValueError("a required model is marked xfail")
                result.skipped = len(config["tests"])
                print(f"  SKIP (xfail, {result.skipped} corpus cases)")
                continue
            if not args.fuzz:
                result.required = len(config["tests"])
                if not result.required:
                    raise ValueError("empty model test list")
            if result.asset(corpus, name, args.pinned):
                package = "tiktoken" if name.startswith("tiktoken/") else "tokenizers"
                version = corpus["references"][package]
                result.reference = f"{package}=={version}"
                if args.mode == "dev":
                    check_version(package, version)
            check(args, corpus, result)
            compared = result.passed + len(result.failures)
            if not compared or compared != result.required:
                raise ValueError(
                    f"compared {compared} of {result.required} required cases"
                )
            print(
                f"  {result.passed}/{result.required} matched, "
                f"{result.encoded_tokens} encoded and {result.decoded_tokens} decoded IDs",
                flush=True,
            )
        except Exception as error:
            # A broken model or reference must not hide results from other models.
            result.error = f"{type(error).__name__}: {error}"
            print(f"  ERROR {name}: {result.error}", file=sys.stderr)
            if args.verbose:
                traceback.print_exc()

    passed = sum(r.passed for r in results)
    failed = sum(len(r.failures) for r in results)
    required = sum(r.required for r in results)
    missing = required - passed - failed
    skipped = sum(r.skipped for r in results)
    errors = sum(bool(r.error) for r in results)
    # One case can differ in more than one column. In particular an offset
    # difference should not be mistaken for a different token sequence.
    mismatches = Counter(
        key
        for result in results
        for failure in result.failures
        for key, value in failure["expected"].items()
        if value != failure["actual"][key]
    )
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
            encoded_tokens=sum(r.encoded_tokens for r in results),
            decoded_tokens=sum(r.decoded_tokens for r in results),
            total_failed=failed,
            total_missing=missing,
            mismatches_by_output=mismatches,
            total_skipped=skipped,
            total_errors=errors,
        )
        report = {"summary": summary, "models": [asdict(r) for r in results]}
        if args.fuzz:
            report["fuzz"] = dict(
                seed=args.fuzz_seed,
                limit=args.fuzz_limit,
                generators=args.fuzz_generators,
                offsets=args.offsets,
                decode_outputs=args.decode_outputs,
            )
        args.json_output.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Report written to {args.json_output}")
    if mismatches:
        print("Mismatched cases by output", dict(mismatches))
    print(
        f"\n{'PASS' if success else 'FAIL'} {passed}/{required} matched, "
        f"{failed} mismatched, {missing} missing, {skipped} skipped, {errors} errors"
    )
    return int(not success)
