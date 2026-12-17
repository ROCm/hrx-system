#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Regenerate tiktoken goldens from the corpus inputs without a native build.

Reads testdata/tokenizer_corpus.json and writes reference IDs for text
inputs and reference text for ID lists. Hugging Face entries are preserved.
Use --dry-run to inspect the generated entries without modifying the corpus.

  uv run --with tiktoken==0.12.0 generate_tiktoken_golden_ids.py --dry-run
  python3 generate_tiktoken_golden_ids.py --encoding cl100k_base

The second command assumes tiktoken is installed in the active environment.
"""

import argparse
import json

import smoketest
from tiktoken_smoketest import CROSS_VALIDATION_HF_REPOS, reference_outputs


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--encoding",
        choices=CROSS_VALIDATION_HF_REPOS,
        help="Encoding to update (all by default)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the new entries without writing"
    )
    args = parser.parse_args()
    corpus = json.loads(smoketest.DEFAULT_CORPUS.read_bytes())
    if "references" in corpus:
        smoketest.check_version("tiktoken", corpus["references"]["tiktoken"])
    updated = {}
    for encoding in [args.encoding] if args.encoding else CROSS_VALIDATION_HF_REPOS:
        name = f"tiktoken/{encoding}"
        config = corpus["models"][name]
        if not config["tests"]:
            raise ValueError(f"no inputs for {name}")
        for options, group, inputs in smoketest.batches(config["tests"], ranked=True):
            outputs = reference_outputs(encoding, options, inputs)
            for test, golden in zip(group, outputs, strict=True):
                test.update({f"golden_{k}": v for k, v in golden.items()})
        updated[name] = config
    if args.dry_run:
        print(json.dumps(updated, indent=2, ensure_ascii=False))
    else:
        smoketest.save_corpus(corpus, smoketest.DEFAULT_CORPUS)


if __name__ == "__main__":
    main()
