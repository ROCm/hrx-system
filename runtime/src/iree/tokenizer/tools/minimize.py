#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.23.3", "tiktoken==0.12.0"]
# ///
"""Reduce a pinned tokenizer mismatch to one case for offline replay."""

import argparse
import itertools
import json
from functools import partial
from pathlib import Path

import huggingface_smoketest
import smoketest
import tiktoken_smoketest


def first_difference(want, got):
    """Anchor an edit independently of surrounding tokens or characters."""
    start = 0
    while start < min(len(want), len(got)) and want[start] == got[start]:
        start += 1
    end, other_end = len(want), len(got)
    while end > start and other_end > start and want[end - 1] == got[other_end - 1]:
        end -= 1
        other_end -= 1
    if start == end:
        return ("extra", got[start])
    if isinstance(want[start], list) and start < other_end:
        # Deleting text before a span shifts both positions. Keep the relative
        # error or the fact that the native encoder left the slot unwritten.
        if got[start] is None:
            return ("unwritten",)
        return tuple(b - a for a, b in zip(want[start], got[start], strict=True))
    return ("expected", want[start])


def differences(want, got):
    return {k: first_difference(want[k], got[k]) for k in want if want[k] != got[k]}


def deletions(case, width):
    # Text slices end on scalar boundaries. An empty second sequence is still
    # a pair. Decode slices remove whole IDs, even for partial UTF-8 tokens.
    for key in ("input", "text_pair", "decode_ids"):
        value = case.get(key, "")
        for start in range(0, len(value), width):
            yield {**case, key: value[:start] + value[start + width :]}


def reduce_case(failure, probe, budget):
    """Recompute both outputs for each deletion, from large spans down to one."""
    case = smoketest.replay_case(failure)
    case.pop("description", None)
    original = (case, failure["expected"], failure["actual"])
    if probe([case]) != [original]:
        raise ValueError("original mismatch did not reproduce in isolation")
    signature = differences(*original[1:])
    if not signature:
        raise ValueError("the selected case matches")

    best = original
    width = max(len(case.get(k, "")) for k in ("input", "text_pair", "decode_ids"))
    attempts = 0
    while width and attempts < budget:
        candidates = deletions(best[0], width)
        while batch := list(itertools.islice(candidates, min(16, budget - attempts))):
            # A batch shares one model load. Validate every reply, even after
            # finding a smaller input that exhibits the same disagreement.
            answers = probe(batch)
            attempts += len(batch)
            match = next((a for a in answers if differences(*a[1:]) == signature), None)
            if match is not None:
                best = match
                break
        else:
            width //= 2

    case, want, got = best
    if probe([case]) != [best]:
        raise ValueError("reduced mismatch did not reproduce in isolation")
    case.update({f"golden_{k}": v for k, v in want.items()})
    stop = "budget exhausted" if attempts == budget else "no single deletion remains"
    print(f"{case['name']} after {attempts} candidates ({stop})")
    print(json.dumps({"case": case, "actual": got}))
    return case


def minimize(args, result, failure):
    model = result["model"]
    ranked = model.startswith("tiktoken/")
    package = "tiktoken" if ranked else "tokenizers"
    prefix = package + "=="
    if not result["reference"].startswith(prefix):
        raise ValueError("reduction requires a pinned reference")
    version = result["reference"][len(prefix) :]
    smoketest.check_version(package, version)
    # Each HF file is self-contained. Reduce and replay the exact schema
    # that failed, even if the other loader passed on the same input.
    if not ranked and "loader" in failure:
        upgraded = huggingface_smoketest.upgraded_name(model)
        if failure["loader"] != upgraded:
            raise ValueError(f"expected {upgraded} as the second loader")
        model = upgraded
    pins = smoketest.ModelResult(model)
    asset = pins.asset(result, model, required=True)
    config = {}

    if ranked:
        encoding = model.removeprefix("tiktoken/")
        repo = tiktoken_smoketest.CROSS_VALIDATION_HF_REPOS[encoding]
        path = args.tokenizer_cache / f"{encoding}.tiktoken"
        smoketest.check_asset(path, asset)
        if "loader" in failure:
            if failure["loader"] != repo:
                raise ValueError(f"expected {repo} as the second loader")
            path = smoketest.cached_json(args.tokenizer_cache, repo)
            smoketest.check_asset(path, pins.asset(result, repo, required=True))
            config["cross_validate"] = True
        reference = partial(tiktoken_smoketest.reference_outputs, encoding)
    else:
        path = smoketest.cached_json(args.tokenizer_cache, model)
        smoketest.check_asset(path, asset)
        reference = partial(
            huggingface_smoketest.reference_outputs,
            huggingface_smoketest.load_reference(path),
        )

    def probe(cases):
        ((options, group, inputs),) = smoketest.batches(cases, ranked=ranked)
        want = reference(options, inputs)
        got = smoketest.tokenize(args.iree_tokenize, path, inputs, options)
        return list(smoketest.comparisons(options, group, want, got))

    case = reduce_case(failure, probe, args.budget)
    if "loader" in case:
        case["name"] = case["name"].removeprefix(case.pop("loader") + "/")
    config["tests"] = [case]
    return {
        "references": {package: version},
        "assets": pins.assets,
        "models": {model: config},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Report from --pinned --json-output")
    parser.add_argument("output", type=Path, help="New one-case corpus for --mode=ci")
    parser.add_argument("--iree-tokenize", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--model", help="Exact model key in the report")
    parser.add_argument("--case", help="Exact failure name in the report")
    parser.add_argument("--budget", type=int, default=256, help="Max deletion trials")
    args = parser.parse_args(argv)
    if args.budget < 1:
        parser.error("--budget must be positive")
    report = json.loads(args.report.read_bytes())
    matches = [
        (result, failure)
        for result in report["models"]
        if args.model is None or args.model == result["model"]
        for failure in result["failures"]
        if args.case is None or args.case == failure["name"]
    ]
    if len(matches) != 1:
        parser.error(
            f"selected {len(matches)} failures, choose one with --model and --case"
        )
    corpus = minimize(args, *matches[0])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(corpus, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
