# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Client-visible qualification of installed native speech models."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from urllib.parse import urlsplit

from loom_serve_testing import speech
from loom_serve_testing.http_harness import running_server, wait_counters, wait_status
from loom_serve_testing.model_staging import stage_model


def render(address, request, *, on_take=None, on_chunk=None):
    """Return deterministic evidence, including the final partial PCM block."""
    return speech.request_body(
        address,
        {**request, "response_format": "pcm_native", "stream_format": "sse"},
        on_chunk=on_chunk,
        on_take=on_take,
    )


def check_cohort(address, requests, *, clients, check_blocks=None):
    """Compare complete streams in isolation, while batched, and after reuse.

    Models with adaptive delivery can check their block sizes for every render.
    Otherwise the isolated render also gives the expected block boundaries.
    """

    def comparison(index, result):
        if check_blocks is None:
            return result
        check_blocks(requests[index], result["block_frames"])
        return {
            field: value for field, value in result.items() if field != "block_frames"
        }

    expected = [render(address, request) for request in requests]
    controls = [comparison(index, result) for index, result in enumerate(expected)]
    # Every wave starts together. Reverse order to exercise different packed
    # positions. The final short wave reuses a row from a larger cohort.
    order = list(range(len(requests))) + list(reversed(range(len(requests)))) + [0]

    def replay(index, start):
        start.wait()
        actual = comparison(index, render(address, requests[index]))
        if actual != controls[index]:
            changed = [
                field for field in actual if actual[field] != controls[index][field]
            ]
            raise AssertionError(
                f"request {index} changed {', '.join(changed)} in its cohort"
            )

    with ThreadPoolExecutor(max_workers=clients) as executor:
        for first in range(0, len(order), clients):
            wave = order[first : first + clients]
            start = Barrier(len(wave))
            try:
                futures = [executor.submit(replay, index, start) for index in wave]
            except BaseException:
                # Release waiting peers if the executor failed to start a thread.
                start.abort()
                raise
            for future in futures:
                future.result()
    return expected


def check_cancel(address, request, next_request, expected):
    """Disconnect at first audio, wait for retirement, then reuse the service."""

    class FirstAudio(Exception):
        pass

    def disconnect(_):
        raise FirstAudio()

    model = request["model"]
    before = wait_counters(address, lambda _: True, model=model)["cancelled"]
    try:
        render(address, request, on_chunk=disconnect)
    except FirstAudio:
        pass
    else:
        raise AssertionError("paragraph completed without a PCM block")
    wait_status(
        address, model=model, phase="idle", queued_requests=0, active_requests=0
    )
    after = wait_counters(address, lambda _: True, model=model)["cancelled"]
    if after != before + 1:
        raise AssertionError(f"disconnect retired {after - before} cancellations")
    if render(address, next_request) != expected:
        raise AssertionError("reusing a retired row changed playback")


def installed(check):
    """Stage a model once and restart the server around client-owned state."""
    parser = argparse.ArgumentParser(description=check.__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument(
        "--assets",
        type=Path,
        default=os.environ.get("LOOM_MODEL_ASSETS"),
        help="Asset installation (LOOM_MODEL_ASSETS or the model card directory)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assets = args.assets or args.model.parent
    if args.output is not None:
        output = args.output.absolute()
        output.mkdir(parents=True, exist_ok=False)
    elif os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR"):
        output = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"])
    else:
        parser.error("--output is required outside a Bazel test")

    with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_TMPDIR")) as temporary:
        card = stage_model(
            args.model.absolute(), assets.absolute(), Path(temporary) / "model"
        )

        @contextmanager
        def start(name, *options, config=None):
            """Apply per-run overrides to the selected speech service only."""
            model = card
            if config:
                instance = json.loads(card.read_text(encoding="utf-8"))
                (variant,) = instance["variants"].values()
                (service,) = variant["services"].values()
                service.setdefault("config", {}).update(config)
                model = card.with_name(f"{name}.json")
                model.write_text(json.dumps(instance), encoding="utf-8")
            log = output / (name + ".log")
            command = [
                str(args.server.absolute()),
                f"--model={model}",
                f"--device={args.device}",
                "--workers=4",
                "--listen=127.0.0.1:0",
                *options,
            ]
            with running_server(command, log, cwd=card.parent) as (_, bound):
                if not bound:
                    raise RuntimeError(
                        f"server failed before readiness:\n{log.read_text()}"
                    )
                yield urlsplit(f"http://{bound}")

        document = json.loads(card.read_text(encoding="utf-8"))
        result = check(start, document, output)
        result.update(model=document["model"]["id"], device=args.device)
    (output / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result), flush=True)
