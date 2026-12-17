# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Seeded differential test inputs shared by both tokenizer reference runners."""

import itertools
import math
import random
import unicodedata
from collections.abc import Iterator
from functools import lru_cache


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
        *(" " * n + "Hello" for n in range(5)),
        "    Hello\n    Hello",
        " (",
        "\n =",
        "' era",
        "Hello, y'all! How are you 😁 ?我想在apple工作1314151天～",
        *("3" * n for n in range(1, 10)),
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


@lru_cache(maxsize=1)
def unicode_sample(seed, limit):
    # Sample assigned code points through plane 2, excluding surrogates and
    # private use. Reserve at least half of even a short run for the interior
    # so successive seeds can explore more than just the boundary characters.
    points = [
        chr(i)
        for i in range(0x30000)
        if unicodedata.category(chr(i)) not in ("Cn", "Cs", "Co")
    ]
    edges = points[:100] + points[-100:]
    randomizer = random.Random(seed)
    count = min(limit, len(points))
    if count < 2 * len(edges):
        edges = randomizer.sample(edges, count // 2)
    return edges + randomizer.sample(points[100:-100], count - len(edges))


GENERATORS = (
    "custom_text",
    "edge_cases",
    "ascii_lr_strip",
    "apostrophe",
    "unicodes",
    "added_tokens",
    "mixed_text",
    "decode_ids",
)


def text_inputs(name, seed, limit, spellings):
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
        if not spellings:
            print("  SKIP added_tokens (empty added vocabulary)")
        spaces = ("", " ", "  ", "\n", "\r\n", "\n\n", "\t", "\t\t")
        for token, left, right, prefix, suffix in sample_combinations(
            seed, limit, spellings, spaces, spaces, ("", "a"), ("", "z")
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


def mixed_text(seed, limit, spellings, pair_specials):
    """Vary template, literal matching and pair policies independently."""
    rng = random.Random(seed)
    pieces = ["he", "'s", "42", "!", "<", " ", "\r\n", "\u0301", "�", "\u0378"]
    pieces.extend(generator_edge_cases())

    def text():
        return "".join(
            rng.choice(spellings if spellings and rng.randrange(4) == 0 else pieces)
            for _ in range(rng.randrange(9))
        )

    for i in range(limit):
        test = {"input": text(), "match_special_tokens": bool(i & 1)}
        # Ranked vocabularies accept singles only. Native plain pairs work
        # without a post-processor, but template insertion requires a pair
        # template. Request it when the reference has tokens to insert.
        if pair_specials is not None:
            pair = bool(i & 4)
            test["add_special_tokens"] = bool(i & 2) and (not pair or pair_specials > 0)
            if pair:
                test["text_pair"] = text()
        yield test


def decode_ids(seed, limit, added, vocabulary):
    """Sample real IDs, including fragments that can end mid-character."""
    ids = set(added.values())
    fragments = set()
    for token, token_id in vocabulary():
        ids.add(token_id)
        if len(token) == 1 or (isinstance(token, str) and token.startswith("<0x")):
            fragments.add(token_id)
    if not ids:
        raise ValueError("the reference has no token IDs")
    # Ranks and reserved IDs can have holes. Sort every pool so incidental
    # vocabulary iteration order cannot change a seeded request.
    pools = [sorted(ids)]
    if fragments:
        pools.append(sorted(fragments))
    if added:
        pools.append(sorted(added.values()))
    rng = random.Random(seed)
    for _ in range(limit):
        values = [rng.choice(rng.choice(pools)) for _ in range(rng.randint(1, 16))]
        for skip in (True, False):
            yield {"decode_ids": values, "skip_special_tokens": skip}


def generate(args, added, vocabulary, *, pair_specials=None):
    """Build comparable requests. Only decode_ids needs the full vocabulary."""
    seed, limit = args.fuzz_seed, args.fuzz_limit
    spellings = sorted(added)
    tests = []
    for name in args.fuzz_generators:
        if name == "decode_ids":
            cases = decode_ids(seed, limit, added, vocabulary)
        elif name == "mixed_text":
            cases = mixed_text(seed, limit, spellings, pair_specials)
        else:
            cases = ({"input": s} for s in text_inputs(name, seed, limit, spellings))
        tests.extend(
            {"name": f"fuzz_{name}_{seed}_{i}", **case} for i, case in enumerate(cases)
        )
    return tests


def add_arguments(parser):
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
        help="Max inputs per generator and model (1000). ID sequences run both skip policies.",
    )
