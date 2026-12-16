# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Retained-state pressure through real source-JIT HTTP model ownership."""

import argparse
import http.client
import itertools
import json
import os
import struct
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from loom_serve_testing.http_harness import control, running_server, wait_status

# The shared elastic pool holds only weights and command workspace: one 4 KiB
# parameter page per text model and one for alpha's image projector. Every text
# model commits its K/V, row and record state whole at registration, in its own
# region of the fixed "state" pool. 15104 bytes is the smallest region that
# holds one model context: 512 bytes of K/V pages for 128 positions and 14592
# bytes that do not grow with pages. Two histories of PROMPT_TOKENS cannot share
# a region, so every new conversation puts the one before it under pressure.
MEMORY_BYTES = 12 * 1024
STATE_BYTES = 15104
PROMPT_TOKENS = 100


def completion(address, model, messages, session=None, *, checkpoint=None):
    connection = http.client.HTTPConnection(address.hostname, address.port)
    headers = {"Content-Type": "application/json"}
    if session is not None:
        headers["X-Loom-Session"] = session
    if checkpoint is not None:
        headers["X-Loom-Checkpoint"] = checkpoint
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(
                {
                    "model": model,
                    "messages": messages,
                    "max_tokens": 2,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ),
            headers=headers,
        )
        response = connection.getresponse()
        return response.status, response.read().decode()
    finally:
        connection.close()


def records(payload):
    result = [
        json.loads(line[6:])
        for line in payload.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert "data: [DONE]" in payload, payload
    return result


def output(payload):
    return "".join(
        choice.get("delta", {}).get("content", "")
        for record in records(payload)
        for choice in record.get("choices", [])
    )


def cached_tokens(payload):
    return next(
        record["usage"]["prompt_tokens_details"]["cached_tokens"]
        for record in records(payload)
        if record.get("usage")
    )


def oracle(text):
    hidden = history = total = position = 0

    def consume(token):
        nonlocal hidden, history, total, position
        hidden = (5 * hidden + token + 2) % 97
        history = (7 * history + hidden + position) % 101
        total += history
        position += 1

    tokens = (
        ("abx#".index(character) for character in text)
        if isinstance(text, str)
        else text
    )
    for token in tokens:
        consume(token)
    result = ""
    for _ in range(2):
        if position % 11 == 0:
            break
        token = (hidden + total) % 3
        result += "abx"[token]
        consume(token)
    return result


def prompt(index):
    # Distinct leading tokens keep conversations from sharing prefix pages.
    return (
        "abx"[index % 3]
        + "abx"[index // 3]
        + "".join("abx"[(i * (i + index)) % 3] for i in range(PROMPT_TOKENS - 2))
    )


def pool_memory(state):
    return {
        pool["key"]: pool["memory"] for pool in state["server"]["resources"]["pools"]
    }


def check_media(address):
    pam = (
        "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCAzCk1BWFZBTCAyNTUKVFVQTFRZUEUg"
        "UkdCCkVOREhEUgr/AAAA/wAAAP////8="
    )
    image = {
        "type": "image_url",
        "image_url": {
            "url": "data:image/x-portable-arbitrarymap;base64," + pam,
            "detail": "low",
        },
    }
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a"},
                image,
                image,
                {"type": "text", "text": "b"},
            ],
        }
    ]
    status, response = completion(address, "alpha", messages)
    assert status == 200, response
    # batch_units=1 requires two independently retained producer roots.
    # The actual projector fingerprints both pixels and cohort width.
    feature = struct.unpack("<I", struct.pack("<f", 511.0))[0]
    assert output(response) == oracle([0, feature, feature, 1]), response
    print(json.dumps({"media_status": status}), flush=True)


def check(server, source, directory, device, workers, retention):
    started_at = time.monotonic()

    def report_phase(phase):
        print(
            json.dumps(
                {
                    "workers": workers,
                    "retention": retention,
                    "phase": phase,
                    "elapsed_seconds": round(time.monotonic() - started_at, 3),
                }
            ),
            flush=True,
        )

    report_phase("prepare")
    configuration = directory / "models.flags"
    weights = directory / "weights.safetensors"
    header = b'{"bias":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}'
    header += b" " * (-len(header) % 8)
    weights.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<I", 2))
    flags = []
    for name in ("alpha", "beta"):
        model = {
            "name": name,
            "base_directory": str(source.resolve()),
            "definition": {
                **json.loads((source / "model.json").read_text())["definition"],
                "weights": str(weights),
                "tokenizer": str(source / "tokenizer.json"),
                "rows": 2,
                "context_capacity": 128,
                "prefill_capacity": 32,
                "checkpoint_capacity": 2,
                "session_cache_capacity": 2,
                "max_tokens": 2,
                "draft_depth": 0,
            },
        }
        if retention == "none" and name == "alpha":
            projector = source.parent / "projector"
            model["definition"]["sources"].append(str(projector / "project.loom"))
            model["definition"]["image"] = {
                "prepare": str(projector / "prepare.loom"),
                "control": str(projector / "control.loom"),
                "assets": str(projector),
                "options": {"batch_units": 1},
            }
        if retention == "park" and name == "alpha":
            # Without a RAM budget, every parked history is written to disk.
            spill = directory / "spill"
            spill.mkdir()
            model["definition"]["spill_directory"] = str(spill)
            model["definition"]["spill_ram_bytes"] = 0
        document = directory / f"{name}.json"
        document.write_text(json.dumps(model))
        flags.append(f"--model={document.resolve()}")
    configuration.write_text("\n".join(flags) + "\n")
    command = [
        str(server),
        f"--device={device}",
        "--pool_backing=elastic",
        "--weight_slab_bytes=4096",
        "--state_slab_bytes=4096",
        f"--memory_bytes={MEMORY_BYTES}",
        f"--state_bytes={STATE_BYTES}",
        f"--workers={workers}",
        f"--flagfile={configuration}",
        "--listen=127.0.0.1:0",
        "--heartbeat_ms=0",
    ]
    with running_server(command, directory / "server.log") as (_, endpoint):
        assert endpoint is not None, (directory / "server.log").read_text()
        report_phase("server_bound")
        address = urlsplit("http://" + endpoint)
        while True:
            state = control(address, "GET", "/v1/status", 200)
            models = state["data"]
            assert all(not model["loom"].get("error") for model in models), models
            if len(models) == 2 and all(
                model["loom"]["status"]["phase"] == "idle" for model in models
            ):
                break
        report_phase("models_ready")
        memory = pool_memory(state)
        assert memory["pool"]["storage"]["committed_bytes"] == 0, memory
        region = memory["state"]
        assert region["backing"] == "fixed" and region["retained"] is None, region
        state_bytes = region["storage"]["committed_bytes"]
        assert state_bytes == region["storage"]["reserved_bytes"], region
        assert 0 < state_bytes <= 2 * STATE_BYTES, region
        if retention == "none":
            check_media(address)
        answers = []
        for index in range(4):
            first_status, first = completion(
                address,
                "alpha",
                [{"role": "user", "content": prompt(index)}],
                f"conversation-{index}",
            )
            assert first_status == 200, first
            assert output(first) == oracle(prompt(index)), first
            answers.append(output(first))
        wait_status(address, model="alpha", active_requests=0)
        report_phase("histories_ready")
        if retention == "checkpoint":
            # The region holds only the newest history, and pinning it leaves
            # no room for another context. Nothing idle is left to park or
            # release and nothing runs to suspend, so a new one is refused.
            control(
                address,
                "POST",
                "/v1/checkpoints/kept",
                201,
                session="conversation-3",
                headers={"X-Loom-Model": "alpha"},
            )
            denied_status, denied = completion(
                address, "alpha", [{"role": "user", "content": prompt(4)}], "denied"
            )
            assert denied_status == 503, denied
            assert "retained state leaves insufficient completion capacity" in denied, (
                denied
            )
        messages = [{"role": "user", "content": prompt(0)}]
        before = control(address, "GET", "/v1/status", 200)
        second_status, second = completion(address, "beta", messages, "peer")
        after = control(address, "GET", "/v1/status", 200)
        memory_after = pool_memory(after)
        result = {
            "workers": workers,
            "state_bytes": state_bytes,
            "before": pool_memory(before)["pool"]["retained"],
            "after": memory_after["pool"]["retained"],
            "peer_status": second_status,
            "retention": retention,
        }
        print(json.dumps(result), flush=True)
        assert memory_after["pool"]["retained"]["peak_bytes"] <= MEMORY_BYTES, result
        assert memory_after["pool"]["storage"]["committed_bytes"] == 0, result
        assert memory_after["state"]["storage"] == region["storage"], memory_after
        # The peer's state has its own region: alpha's pressure never reaches it.
        assert second_status == 200, second
        assert output(second) == oracle(prompt(0)), second
        beta = next(item["loom"] for item in after["data"] if item["id"] == "beta")
        admission = beta["parameters"]["primary"]["admission"]
        assert not admission["waiting"] and admission["age_seconds"] == 0, beta
        assert beta["parameters"]["primary"]["pins"] == 0, beta
        assert admission["duration_seconds"] >= 0, beta
        connection = http.client.HTTPConnection(address.hostname, address.port)
        try:
            connection.request("GET", "/metrics")
            response = connection.getresponse()
            metrics = response.read().decode()
            assert response.status == 200, metrics
        finally:
            connection.close()
        identity = (
            f'model="beta",kind="text",incarnation="{beta["incarnation"]}",'
            'component="primary"'
        )
        assert (
            f"loom_serve_model_parameter_admission_waits_total{{{identity}}} "
            f"{admission['count']}\n"
        ) in metrics, metrics
        assert (
            f"loom_serve_model_parameter_admission_waiting{{{identity}}} 0\n"
        ) in metrics, metrics
        report_phase("peer_pressure_complete")

        def history(index):
            return [
                {"role": "user", "content": prompt(index)},
                {"role": "assistant", "content": answers[index]},
                {"role": "user", "content": "b"},
            ]

        def resumed_output(index):
            return oracle(prompt(index) + answers[index] + "#b")

        if retention == "checkpoint":
            # Explicitly retained history remains resumable after the denial,
            # and releasing it makes room for the refused conversation.
            resumed_status, resumed = completion(
                address, "alpha", history(3), checkpoint="kept"
            )
            assert resumed_status == 200, resumed
            assert output(resumed) == resumed_output(3), resumed
            assert cached_tokens(resumed) == PROMPT_TOKENS + 1, resumed
            control(
                address,
                "DELETE",
                "/v1/checkpoints/kept",
                200,
                headers={"X-Loom-Model": "alpha"},
            )
            admitted_status, admitted = completion(
                address, "alpha", [{"role": "user", "content": prompt(4)}], "denied"
            )
            assert admitted_status == 200, admitted
            assert output(admitted) == oracle(prompt(4)), admitted
        else:
            # Each return displaces the history resident before it. A parked
            # history wakes whole from disk; without a snapshot store, pressure
            # released it and its transcript is prefilled again.
            for index in range(4):
                resumed_status, resumed = completion(
                    address, "alpha", history(index), f"conversation-{index}"
                )
                assert resumed_status == 200, resumed
                assert output(resumed) == resumed_output(index), resumed
                assert cached_tokens(resumed) == (
                    PROMPT_TOKENS + 1 if retention == "park" else 0
                ), resumed
            if retention == "park":
                spill = directory / "spill"
                assert list(spill.glob("*.kvspill")), list(spill.iterdir())
        state = control(address, "GET", "/v1/status", 200)
        assert pool_memory(state)["state"]["storage"] == region["storage"], state
        report_phase("retention_recovery_complete")
        messages = [{"role": "user", "content": "abxa"}]
        # Removal owns pinned state as well as the service. A peer submitted
        # immediately after accepted unregister must complete without waiting
        # for a client-side polling loop to observe final model destruction.
        status, response = completion(address, "alpha", messages, "removing")
        assert status == 200, response
        assert output(response) == oracle("abxa"), response
        control(
            address,
            "POST",
            "/v1/checkpoints/removal",
            201,
            session="removing",
            headers={"X-Loom-Model": "alpha"},
        )
        control(
            address,
            "POST",
            "/v1/models/pin",
            200,
            body=json.dumps({"model": "alpha"}),
            headers={"Content-Type": "application/json"},
        )
        control(
            address,
            "POST",
            "/v1/models/unregister",
            202,
            body=json.dumps({"model": "alpha", "mode": "drain"}),
            headers={"Content-Type": "application/json"},
        )
        status, response = completion(address, "beta", messages, "replacement")
        assert status == 200, response
        assert output(response) == oracle("abxa"), response
        report_phase("removal_replacement_complete")
        # Joined removal returns model ownership before explicit pool trim
        # releases reusable permanent-storage and workspace backing.
        control(
            address,
            "POST",
            "/v1/models/unregister",
            202,
            body=json.dumps({"model": "beta", "mode": "drain"}),
            headers={"Content-Type": "application/json"},
        )
        report_phase("final_removal_accepted")
        while True:
            final = control(address, "GET", "/v1/status", 200)
            pool = pool_memory(final)["pool"]
            memory = pool["retained"]
            if (
                not final["data"]
                and not memory["pending_bytes"]
                and not memory["releasing_bytes"]
            ):
                break
            assert all(not model["loom"].get("error") for model in final["data"]), final
        report_phase("models_retired")
        assert memory["pending_bytes"] == 0, memory
        region = pool_memory(final)["state"]["storage"]
        assert region["committed_bytes"] == 0, region
        # Model removal can leave reusable allocator mappings. These remain
        # part of the physical total until explicit trim, without any model
        # retaining a permanent root or workspace reservation.
        storage = pool["storage"]
        workspace = pool["workspace"]
        assert storage["reserved_bytes"] == 0, storage
        assert (
            memory["committed_bytes"] - memory["cached_bytes"]
            == storage["committed_bytes"] + workspace["committed_bytes"]
        ), pool
        assert workspace["committed_bytes"] == workspace["free_bytes"], workspace
        allocator_virtual_bytes = memory["reserved_bytes"]
        assert allocator_virtual_bytes > 0, memory
        control(
            address,
            "POST",
            "/v1/pools/trim",
            200,
            body=json.dumps({"pool": "pool", "target_bytes": 0}),
            headers={"Content-Type": "application/json"},
        )
        report_phase("trim_accepted")
        while memory["committed_bytes"]:
            final = control(address, "GET", "/v1/status", 200)
            memory = pool_memory(final)["pool"]["retained"]
        assert memory["reserved_bytes"] == allocator_virtual_bytes, memory
        assert memory["committed_bytes"] == 0, memory
        assert memory["peak_bytes"] <= MEMORY_BYTES, memory
        assert control(address, "GET", "/readyz", 200) == {"status": "ready"}
        report_phase("complete")


def _run_cases(server, source, device, cases):
    output_directory = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if output_directory:
        root = Path(output_directory) / "pressure"
        root.mkdir()
        temporary = None
    else:
        temporary = tempfile.TemporaryDirectory(prefix="loom-pressure-")
        root = Path(temporary.name)
    try:
        for workers, retention in cases:
            directory = root / f"{workers}-{retention}"
            directory.mkdir()
            check(server, source, directory, device, workers, retention)
    finally:
        if temporary is not None:
            temporary.cleanup()


def run_from_command_line():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="run the complete retained-state pressure matrix",
    )
    arguments = parser.parse_args()
    server, source = arguments.server.absolute(), arguments.source.absolute().parent
    cases = _STRESS_CASES if arguments.stress else _PRESUBMIT_CASES
    _run_cases(server, source, arguments.device, cases)


# Two bounded integration witnesses cross source JIT, the fixed state region,
# a refusal when nothing can make room, parking to disk and waking, recovery,
# model replacement, and shared-pool trim.
_PRESUBMIT_CASES = ((1, "checkpoint"), (1, "park"))

# The manual stress target adds release without a snapshot store, with media
# beside text in the shared pool, at both execution widths.
_STRESS_CASES = tuple(itertools.product((1, 4), ("none", "checkpoint", "park")))


if __name__ == "__main__":
    run_from_command_line()
