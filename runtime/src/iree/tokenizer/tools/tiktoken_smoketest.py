#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# /// script
# requires-python = ">=3.10"
# dependencies = ["tiktoken==0.12.0", "huggingface-hub>=1"]
# ///
r"""Compare the IREE tiktoken loader with OpenAI's tiktoken library.

Dev mode uses the live reference. Verify mode compares with saved goldens.
Both download missing .tiktoken files into the cache. CI mode needs only
local files, saved goldens and the Python standard library.

Set $tool to the path of the built iree-tokenize. These commands check
both loaders and replay the r50k_base goldens from this directory.

  uv run tiktoken_smoketest.py --iree-tokenize="$tool" \
    --encoding=r50k_base --tokenizer-cache=/tmp/tokenizers --cross-validate
  python3 tiktoken_smoketest.py --iree-tokenize="$tool" \
    --encoding=r50k_base --tokenizer-cache=/tmp/tokenizers --mode=ci

Cross-validation also loads the corresponding Hugging Face JSON in IREE.
To use it offline, put that file (gpt2.json for r50k_base) beside the
.tiktoken file. The Hugging Face runner can save it with --save-tokenizers.

Add --fuzz to generate inputs and valid sequences of byte and reserved IDs.
Use --pinned --json-output=PATH to save failures for minimize.py.
"""

import itertools
import os
import tempfile
import urllib.request
from functools import partial
from pathlib import Path

import fuzz_cases
import smoketest

ENCODING_URL = "https://openaipublic.blob.core.windows.net/encodings"
# These repositories supply explicit merges for the corresponding ranked
# vocabularies. A second IREE load checks the reconstructed pairs and the
# split pattern against the JSON pipeline on exactly the same requests.
CROSS_VALIDATION_HF_REPOS = {
    "cl100k_base": "Xenova/gpt-4",
    "o200k_base": "Xenova/gpt-4o",
    "r50k_base": "gpt2",
    "p50k_base": "Xenova/text-davinci-003",
}


def encoding_file(args, encoding, asset):
    """Reuse the cached ranks or install a complete download atomically."""
    path = args.tokenizer_cache / f"{encoding}.tiktoken"
    if args.mode != "ci" and not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            urllib.request.urlretrieve(f"{ENCODING_URL}/{path.name}", temporary)
            smoketest.check_asset(temporary, asset)
            temporary.replace(path)
    else:
        smoketest.check_asset(path, asset)
    return path


def reference_outputs(encoding, options, inputs):
    """Apply the corpus policy for literal matching or decode filtering."""
    import tiktoken

    reference = tiktoken.get_encoding(encoding)
    if options.decode_special is None:
        outputs = []
        for text in inputs:
            ids = (
                reference.encode(text, allowed_special="all")
                if options.match_special
                else reference.encode_ordinary(text)
            )
            output = {"ids": ids}
            if options.offsets:
                # Ranked tokens partition the original bytes, even in the
                # middle of a multi-byte code point.
                pieces = reference.decode_tokens_bytes(ids)
                if b"".join(pieces) != text.encode():
                    raise ValueError(
                        "reference token bytes do not reconstruct the input"
                    )
                positions = itertools.accumulate(map(len, pieces), initial=0)
                output["offsets"] = [
                    list(span) for span in itertools.pairwise(positions)
                ]
            outputs.append(output)
        return outputs

    # Tiktoken decodes every ID, so implement skip_special_tokens by omitting
    # reserved IDs before joining the remaining token bytes.
    if not options.decode_special:
        skip = {reference.encode_single_token(s) for s in reference.special_tokens_set}
        inputs = ([i for i in ids if i not in skip] for ids in inputs)
    return [{"text": reference.decode(ids)} for ids in inputs]


def check_encoding(args, corpus, result):
    """Check the reference and, if requested, compare both IREE loaders."""
    encoding = result.model.removeprefix("tiktoken/")
    if encoding not in CROSS_VALIDATION_HF_REPOS:
        raise ValueError(f"unsupported ranked vocabulary {encoding}")
    loaders = {"": encoding_file(args, encoding, result.assets.get(result.model))}
    # A reproducer for the JSON loader must also replay that loader offline.
    config = corpus["models"][result.model]
    if args.cross_validate or config.get("cross_validate"):
        result.required *= 2
        repo = CROSS_VALIDATION_HF_REPOS[encoding]
        asset = result.asset(corpus, repo, args.pinned)
        hf_path = smoketest.cached_json(args.tokenizer_cache, repo)
        if args.mode != "ci" and not hf_path.is_file():
            hf_path = smoketest.download_json(repo, asset or {})
        smoketest.check_asset(hf_path, asset)
        loaders[f"{repo}/"] = hf_path
    if args.fuzz:
        import tiktoken

        reference = tiktoken.get_encoding(encoding)
        added = {
            s: reference.encode_single_token(s) for s in reference.special_tokens_set
        }

        def vocabulary():
            for token in reference.token_byte_values():
                yield token, reference.encode_single_token(token)

        tests = fuzz_cases.generate(args, added, vocabulary)
    else:
        tests = config["tests"]
    smoketest.check_cases(
        args,
        result,
        tests,
        loaders,
        partial(reference_outputs, encoding),
    )


def main(argv=None):
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "iree-tiktoken"
    )
    parser = smoketest.argument_parser(__doc__, cache=cache)
    parser.add_argument(
        "--encoding",
        choices=CROSS_VALIDATION_HF_REPOS,
        help="Encoding to check (all by default)",
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Compare the same cases through both IREE format loaders",
    )
    args = parser.parse_args(argv)
    corpus = smoketest.load_corpus(parser, args)
    encodings = [args.encoding] if args.encoding else CROSS_VALIDATION_HF_REPOS
    models = [f"tiktoken/{name}" for name in encodings]
    if args.pinned and not args.encoding:
        models = [
            name for name in corpus.get("assets", {}) if name.startswith("tiktoken/")
        ]
    return smoketest.run(args, corpus, models, check_encoding)


if __name__ == "__main__":
    raise SystemExit(main())
