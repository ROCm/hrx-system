#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.23.3", "huggingface-hub>=1"]
# ///
r"""Compare token IDs, source spans, type IDs and text with Hugging Face tokenizers.

Both libraries load the same tokenizer.json. In dev mode the reference
calculates each expected result. In verify mode the corpus supplies it.
Both modes download models unless --tokenizer-cache is set. CI mode uses
only cached models, saved goldens and the Python standard library.

Set $tool to the path of the built iree-tokenize. These commands save
and replay the T5 cases from this directory.

  uv run huggingface_smoketest.py --iree-tokenize="$tool" \
    --model=google-t5/t5-small --save-tokenizers=/tmp/tokenizers
  python3 huggingface_smoketest.py --iree-tokenize="$tool" \
    --model=google-t5/t5-small --mode=ci --tokenizer-cache=/tmp/tokenizers

To compare a pinned file and its official 2.0 conversion, select the
reference release that writes 2.0. This release does not report offsets.

  uv run --no-project --with tokenizers==1.0.0 python huggingface_smoketest.py \
    --iree-tokenize="$tool" --pinned --upgrade --decode-outputs

Add --fuzz to a dev run to generate text, pairs and decode IDs.
Use --pinned --json-output=PATH to save failures for minimize.py.
--fuzz-add-failures appends unfiltered mismatches to a working copy.
--update-goldens writes to the selected corpus.

For repositories with only a legacy vocabulary, add --with transformers
to uv run. Some conversions also need sentencepiece or a language-specific
package such as fugashi.
"""

import itertools
import shutil
import tempfile
from functools import partial
from pathlib import Path

import fuzz_cases
import smoketest

UPGRADE_REFERENCE = "1.0.0"


def upgraded_name(model):
    return f"{model}@2.0"


def tokenizer_file(model, asset, directory):
    """Retrieve the original JSON or convert a legacy vocabulary in directory."""
    if asset:
        # Converting another vocabulary cannot reproduce a pinned file.
        return smoketest.download_json(model, asset)
    from huggingface_hub.errors import RemoteEntryNotFoundError

    try:
        return smoketest.download_json(model, {})
    except RemoteEntryNotFoundError:
        # Older repositories provide vocabulary files instead of tokenizer.json.
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise ImportError(
                f"{model} has no tokenizer.json. Run with uv run --with transformers "
                f"and the model's conversion dependencies. {error}"
            ) from error

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
        tokenizer.save_pretrained(directory)
        path = Path(directory) / "tokenizer.json"
        if not path.is_file():
            raise ValueError(f"could not convert {model} to tokenizer.json")
        return path


def load_reference(path, upgraded=None):
    """Preserve the file's pipeline, including its added tokens and template."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    if upgraded is not None:
        tokenizer.save(str(upgraded), pretty=False)
    if hasattr(tokenizer, "compile"):
        return tokenizer.compile()
    # The native API processes complete, independent inputs.
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def byte_offsets(entry, text):
    """Translate HF's character spans in each sequence to source UTF-8 bytes."""
    sequences = (text,) if isinstance(text, str) else text
    positions = [
        list(itertools.accumulate((len(c.encode()) for c in s), initial=0))
        for s in sequences
    ]
    spans = []
    # Use sequence_ids. A template can assign type ID 0 to *both* sequences.
    for sequence, (start, end) in zip(entry.sequence_ids, entry.offsets, strict=True):
        if sequence is None:
            if start or end:
                raise ValueError("reference span without a source sequence")
            spans.append([0, 0])
        else:
            spans.append([positions[sequence][start], positions[sequence][end]])
    return spans


def reference_outputs(reference, options, inputs):
    # Version 1 exposes an immutable compiled tokenizer and per-call policies.
    compiled = not hasattr(reference, "decode_batch")
    if options.decode_special is not None:
        skip = not options.decode_special
        texts = (
            (reference.decode(ids, skip_special_tokens=skip) for ids in inputs)
            if compiled
            else reference.decode_batch(inputs, skip_special_tokens=skip)
        )
        return [{"text": text} for text in texts]
    # HF can suppress special spellings only. IREE also suppresses ordinary
    # added tokens. Report differences under that policy without changing IDs.
    if compiled:
        entries = reference.encode_batch(
            inputs,
            add_special_tokens=options.special,
            encode_special_tokens=not options.match_special,
            padding=None,
            truncation=None,
        )
    else:
        reference.encode_special_tokens = not options.match_special
        entries = reference.encode_batch(inputs, add_special_tokens=options.special)
    if len(entries) != len(inputs):
        raise ValueError(
            f"reference returned {len(entries)} encodings for {len(inputs)} inputs"
        )
    outputs = []
    for text, entry in zip(inputs, entries, strict=True):
        output = {"ids": entry.ids}
        if options.offsets:
            output["offsets"] = byte_offsets(entry, text)
        if options.type_ids:
            output["type_ids"] = entry.type_ids
        outputs.append(output)
    return outputs


def save_failures(tests, failures):
    """Append replayable cases, deduplicating by request and comparison policy."""

    def requests(cases):
        for options, group, inputs in smoketest.batches(cases):
            for test, value in zip(group, inputs, strict=True):
                key = tuple(value) if isinstance(value, list) else value
                yield (options, key), test

    existing = dict(requests(tests))
    for key, test in requests(map(smoketest.replay_case, failures)):
        if key not in existing:
            tests.append(test)
            existing[key] = test
        elif any(
            existing[key].get(k) != v
            for k, v in test.items()
            if k.startswith("golden_")
        ):
            raise ValueError(
                f"{existing[key]['name']} has a conflicting golden for {test['name']}"
            )


def check_model(args, corpus, result):
    """Check saved or generated cases, keeping the exact mismatch for replay."""
    name = result.model
    config = corpus["models"][name]
    asset = result.assets.get(name)
    with tempfile.TemporaryDirectory() as directory:
        if args.tokenizer_cache:
            path = smoketest.cached_json(args.tokenizer_cache, name)
        else:
            path = tokenizer_file(name, asset, directory)
        smoketest.check_asset(path, asset)
        if args.save_tokenizers:
            args.save_tokenizers.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, smoketest.cached_json(args.save_tokenizers, name))
        loaders = {"": path}
        if args.upgrade:
            result.required *= 2
            key = upgraded_name(name)
            upgraded = smoketest.cached_json(
                args.save_tokenizers or Path(directory), key
            )
            reference = load_reference(path, upgraded)
            result.assets[key] = {
                "revision": asset["revision"],
                "source_sha256": asset["sha256"],
                "sha256": smoketest.file_digest(upgraded),
            }
            loaders[key + "/"] = upgraded
        else:
            reference = load_reference(path) if args.mode == "dev" else None
        if args.fuzz:
            if args.upgrade:
                added = reference.added_tokens
                pair = reference.encode(("", ""), padding=None, truncation=None)
                pair_specials = len(pair.ids)
            else:
                added = reference.get_added_tokens_decoder()
                pair_specials = reference.num_special_tokens_to_add(True)
            tests = fuzz_cases.generate(
                args,
                {token.content: i for i, token in added.items()},
                lambda: reference.get_vocab().items(),
                pair_specials=pair_specials,
            )
        else:
            tests = config["tests"]
            if args.upgrade:
                tests = [
                    {k: v for k, v in test.items() if k != "golden_offsets"}
                    for test in tests
                ]

        smoketest.check_cases(
            args, result, tests, loaders, partial(reference_outputs, reference)
        )
        if args.fuzz_add_failures and result.failures:
            save_failures(config["tests"], result.failures)


def main(argv=None):
    parser = smoketest.argument_parser(__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", help="Model name substring")
    selection.add_argument("--update-model", help="Update goldens for this exact model")
    parser.add_argument(
        "--limit", type=int, default=0, help="Maximum models to check (0 for all)"
    )
    parser.add_argument(
        "--save-tokenizers", type=Path, help="Save files as owner_model.json for replay"
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help=f"Compare --pinned original and 2.0 files to tokenizers=={UPGRADE_REFERENCE} "
        "(IDs, type IDs and text only)",
    )
    parser.add_argument(
        "--fuzz-add-failures",
        action="store_true",
        help="Save mismatching inputs and reference outputs in the corpus",
    )
    args = parser.parse_args(argv)
    if args.update_model is not None:
        args.update_goldens = True
    if args.fuzz_add_failures and not args.fuzz:
        parser.error("--fuzz-add-failures requires --fuzz")
    if (
        args.fuzz_add_failures
        and args.corpus.resolve() == smoketest.DEFAULT_CORPUS.resolve()
    ):
        parser.error(
            "--fuzz-add-failures requires a working copy supplied with --corpus"
        )
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if (
        args.save_tokenizers
        and args.tokenizer_cache
        and (
            not args.upgrade
            or args.save_tokenizers.resolve() == args.tokenizer_cache.resolve()
        )
    ):
        parser.error(
            "--save-tokenizers with --tokenizer-cache requires --upgrade and a separate directory"
        )
    corpus = smoketest.load_corpus(parser, args)
    if args.upgrade:
        if args.mode != "dev" or not args.pinned:
            parser.error("--upgrade requires --mode=dev and --pinned")
        if args.offsets or args.update_goldens or args.fuzz_add_failures:
            parser.error("--upgrade cannot compare offsets or write to the corpus")
        corpus["references"]["tokenizers"] = UPGRADE_REFERENCE
        print(
            "Comparing both schemas on IDs, type IDs and text. Source offsets are excluded."
        )
    models = [
        name
        for name in (corpus.get("assets", {}) if args.pinned else corpus["models"])
        if not name.startswith("tiktoken/")
        and (args.model is None or args.model.lower() in name.lower())
        and (args.update_model is None or args.update_model == name)
    ]
    if args.limit:
        models = models[: args.limit]
    return smoketest.run(
        args,
        corpus,
        models,
        check_model,
        save_failures=args.fuzz_add_failures,
    )


if __name__ == "__main__":
    raise SystemExit(main())
