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

Add --fuzz to a dev run to generate inputs. Keep the model, seed, limit
and generator selection together to repeat the run. --fuzz-add-failures
and --update-goldens write to the selected corpus.

For repositories with only a legacy vocabulary, add --with transformers
to uv run. Some conversions also need sentencepiece or a language-specific
package such as fugashi.
"""

import itertools
import math
import random
import shutil
import tempfile
import unicodedata
from collections.abc import Iterator
from functools import cache, partial
from pathlib import Path

import smoketest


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


def load_reference(path):
    """Preserve the file's pipeline, including its added tokens and template."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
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
    if options.decode_special is not None:
        return [
            {"text": text}
            for text in reference.decode_batch(
                inputs, skip_special_tokens=not options.decode_special
            )
        ]
    # HF can suppress special spellings only. IREE also suppresses ordinary
    # added tokens. Report differences under that policy without changing IDs.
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


def generator_custom_text() -> Iterator[str]:
    """Basic sanity tests covering common tokenization scenarios."""
    yield from [
        "",
        " ",
        "  ",
        "   ",
        "\t",
        "\n",
        "\n\n",
        "\n\n\n",
        "\t\n",
        "Hello world",
        " Hello world",
        "Hello World",
        " Hello World",
        " Hello World!",
        "Hello, world!",
        " Hello, world!",
        " this is 🦙.cpp",
        "w048 7tuijk dsdfhu",
        "нещо на Български",
        "កាន់តែពិសេសអាចខលចេញ",
        "🚀 (normal) 😶‍🌫️ (multiple emojis) ✅ (emoji)",
        "Hello",
        " Hello",
        "  Hello",
        "   Hello",
        "    Hello",
        "    Hello\n    Hello",
        " (",
        "\n =",
        "' era",
        "Hello, y'all! How are you 😁 ?我想在apple工作1314151天～",
        "3",
        "33",
        "333",
        "3333",
        "33333",
        "333333",
        "3333333",
        "33333333",
        "333333333",
        "a" * 100,
        " " * 50,
        "🎉" * 10,
        "Test\x00String",
        "Line1\r\nLine2",
        "Tab\there",
    ]


def generator_edge_cases() -> Iterator[str]:
    """Known edge cases from llama.cpp that have caused tokenizer bugs."""
    yield from [
        "\x1f-a",
        "¼-a",
        "½-a",
        "¾-a",
        "a 〇b",
        "Ⅵ-a",
        "\ufeff//",
        "Cửa Việt",
        "<s>a",
        "<unk><|endoftext|><s>",
        "a\na",
        '"`',
        " \u2e4e",
        "\n\x0b  ",
        "a\xa0\xa0\x00b",
        "one <mask>",
        "a </s> b",
        "a <mask> b",
        "\xa0aC",
        "\u2029 \ua3e4",
        "a ?",
        "å",
        "\U000ac517",
        "\U000522f4",
        "<s><s><unk><s>a<s>b<s>c<unk>d<unk></s>",
        "<s> <s> <unk><s>a<s>b<s>c<unk>d<unk></s>",
        "café",
        "cafe\u0301",
        "\u200b",
        "\u200c",
        "\u200d",
        "👨‍👩‍👧‍👦",
        "🏳️‍🌈",
        "\ufeff",
        "test\uffffreplace",
        "𝕳𝖊𝖑𝖑𝖔",
        "ﬁ",
        "①②③",
        "™®©",
    ]


def sample_combinations(seed, limit, *choices):
    """Sample indices in the Cartesian product without constructing every string."""
    count = math.prod(map(len, choices))
    for index in random.Random(seed).sample(range(count), min(count, limit)):
        values = []
        for choice in choices:
            index, offset = divmod(index, len(choice))
            values.append(choice[offset])
        yield values


@cache
def unicode_sample(seed, limit):
    # Sample assigned code points through plane 2, excluding surrogates and
    # private use. Bias small samples toward both ends of the filtered range.
    # Reuse the same sample across models.
    points = [
        chr(i)
        for i in range(0x30000)
        if unicodedata.category(chr(i)) not in ("Cn", "Cs", "Co")
    ]
    edges = points[:100] + points[-100:]
    randomizer = random.Random(seed)
    if limit <= len(edges):
        return randomizer.sample(edges, limit)
    return edges + randomizer.sample(
        points[100:-100], min(limit, len(points)) - len(edges)
    )


GENERATORS = (
    "custom_text",
    "edge_cases",
    "ascii_lr_strip",
    "apostrophe",
    "unicodes",
    "added_tokens",
)


def generate(name, seed, limit, tokenizer):
    """Yield at most limit inputs for one generator and vocabulary."""
    if name == "custom_text":
        yield from itertools.islice(generator_custom_text(), limit)
    elif name == "edge_cases":
        yield from itertools.islice(generator_edge_cases(), limit)
    elif name == "unicodes":
        yield from unicode_sample(seed, limit)
    elif name == "added_tokens":
        # A spelling next to letters tests single_word. Surrounding whitespace
        # also exercises lstrip, rstrip and the start of the following word.
        tokens = sorted(
            {t.content for t in tokenizer.get_added_tokens_decoder().values()}
        )
        if not tokens:
            print("  SKIP added_tokens (empty added vocabulary)")
        spaces = ("", " ", "  ", "\n", "\r\n", "\n\n", "\t", "\t\t")
        for token, left, right, prefix, suffix in sample_combinations(
            seed, limit, tokens, spaces, spaces, ("", "a"), ("", "z")
        ):
            yield prefix + left + token + right + suffix
    else:
        characters = [""] + [chr(i) for i in range(1, 0x80)]
        spaces = ("", " ", "  ")
        if name == "ascii_lr_strip":
            forms = ("{l}{x}{y}{r}", "{l}{x}{r}{y}", "{x}{l}{y}{r}")
        elif name == "apostrophe":
            forms = ("{x}{l}'{r}{y}", "{x}{y}{l}'{r}z", "a{l}'{r}{x}{y}")
        else:
            raise ValueError(f"unknown generator {name}")
        for x, y, left, right, form in sample_combinations(
            seed, limit, characters, characters, spaces, spaces, forms
        ):
            yield form.format(x=x, y=y, l=left, r=right)


def save_failures(tests, failures):
    """Append replayable cases, deduplicating by request and comparison policy."""

    def requests(cases):
        for options, group, inputs in smoketest.batches(cases):
            for test, value in zip(group, inputs, strict=True):
                key = tuple(value) if isinstance(value, list) else value
                yield (options, key), test

    existing = dict(requests(tests))
    replay = []
    for failure in failures:
        test = {k: v for k, v in failure.items() if k not in ("expected", "actual")}
        test.update({f"golden_{k}": v for k, v in failure["expected"].items()})
        replay.append(test)
    for key, test in requests(replay):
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
        reference = load_reference(path) if args.mode == "dev" else None
        if args.fuzz:
            tests = [
                {"name": f"fuzz_{gen}_{args.fuzz_seed}_{i}", "input": text}
                for gen in args.fuzz_generators
                for i, text in enumerate(
                    generate(gen, args.fuzz_seed, args.fuzz_limit, reference)
                )
            ]
            result.required = len(tests)
        else:
            tests = config["tests"]

        smoketest.check_cases(
            args, result, tests, {"": path}, partial(reference_outputs, reference)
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
        "--fuzz",
        action="store_true",
        help="Compare generated inputs to the live reference",
    )
    parser.add_argument(
        "--fuzz-generators",
        choices=GENERATORS,
        nargs="+",
        default=GENERATORS,
        help="Input families to sample (all by default)",
    )
    parser.add_argument("--fuzz-seed", type=int, default=42, help="Sampling seed (42)")
    parser.add_argument(
        "--fuzz-limit",
        type=int,
        default=1000,
        help="Max inputs per generator and model (1000)",
    )
    parser.add_argument(
        "--fuzz-add-failures",
        action="store_true",
        help="Save mismatching inputs and reference outputs in the corpus",
    )
    args = parser.parse_args(argv)
    if args.update_model is not None:
        args.update_goldens = True
    if args.fuzz and (args.mode != "dev" or args.update_goldens):
        parser.error("--fuzz requires --mode=dev and cannot update existing goldens")
    if args.fuzz_add_failures and not args.fuzz:
        parser.error("--fuzz-add-failures requires --fuzz")
    if args.limit < 0 or args.fuzz_limit <= 0:
        parser.error("--limit must be nonnegative and --fuzz-limit must be positive")
    if args.save_tokenizers and args.tokenizer_cache:
        parser.error(
            "select a tokenizer cache to read or a directory to save downloads"
        )
    corpus = smoketest.load_corpus(parser, args)
    models = [
        name
        for name in (corpus.get("assets", {}) if args.pinned else corpus["models"])
        if not name.startswith("tiktoken/")
        and (args.model is None or args.model.lower() in name.lower())
        and (args.update_model is None or args.update_model == name)
    ]
    if args.limit:
        models = models[: args.limit]
    if args.fuzz:
        print(
            f"Generators {', '.join(args.fuzz_generators)}, seed {args.fuzz_seed}, limit {args.fuzz_limit}"
        )
    return smoketest.run(
        args,
        corpus,
        models,
        check_model,
        fuzz=args.fuzz,
        save_failures=args.fuzz_add_failures,
    )


if __name__ == "__main__":
    raise SystemExit(main())
