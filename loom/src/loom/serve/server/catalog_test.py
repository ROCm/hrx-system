# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


"""Mixed HTTP lifecycle churn through the real source-JIT server."""

import argparse
import contextlib
import http.client
import json
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from catalog_test_util import (
    Client,
    check_counters,
    check_decision,
    check_first_output,
    check_latency,
    check_pcm,
    check_png,
    complete,
    prepare_catalog,
    run_round,
    running_server,
    telemetry_observation,
    write_startup,
)
from loom_serve_testing import workload
from loom_serve_testing.http_harness import running_server as child_server
from loom_serve_testing.http_harness import wait_counters, wait_status
from loom_serve_testing.logs import LogClient


@contextlib.contextmanager
def paused_log_reader(client, rounds):
    """Resume an old cursor after inference overwrites its retained records."""
    reader = LogClient("http://" + client.address, timeout=None)
    reader.poll("fixture-text")
    yield
    expected = check_counters(client, rounds)["fixture-text"]
    saw_gap = False
    while True:
        batch = reader.poll("fixture-text")
        saw_gap |= any(record["event"] == "gap" for record in batch.records)
        current = next(
            record["values"]
            for record in batch.records
            if record["event"] == "counters"
        )
        if current == expected:
            break
    assert saw_gap, batch
    assert client.request("/readyz") == {"status": "ready"}


def check_parameter_residency(client, backing, workers):
    """Keep source programs and a pinned conversation across weight release."""
    root = [{"role": "user", "content": "abxa"}]
    seed = client.text("residency-root", root, 2)
    pin = client.checkpoint("resident-prefix", "POST", "residency-root", status=201)
    assert pin["position"] == 5, pin
    history = root + [
        {"role": "assistant", "content": seed["text"]},
        {"role": "user", "content": "xx"},
    ]
    client.idle()

    def snapshot(name="fixture-text"):
        state = next(
            item["loom"]
            for item in client.request("/v1/status")["data"]
            if item["id"] == name
        )
        assert "error" not in state, state
        return state

    def settled_retained_memory():
        # Model deactivation can finish before its accepted native releases.
        # Compare pool totals only after those releases have retired.
        while True:
            pools = client.request("/v1/status")["server"]["resources"]["pools"]
            assert len(pools) == 1, pools
            assert pools[0]["memory"]["backing"] == backing, pools
            retained = pools[0]["memory"]["retained"]
            if retained is None or retained["releasing_bytes"] == 0:
                return retained

    before = snapshot()
    memory_before = settled_retained_memory()
    assert before["parameters"]["primary"]["active"], before
    assert before["parameters"]["primary"]["backing"] == backing, before
    selector = {"model": "fixture-text"}
    client.request("/v1/models/deactivate", selector, status=409)
    client.request("/v1/models/drain", selector)
    with ThreadPoolExecutor(max_workers=1) as clients:
        continuation = clients.submit(
            client.text, "residency-root", history, checkpoint="resident-prefix"
        )
        try:
            wait_status(
                urlsplit("http://" + client.address),
                model="fixture-text",
                held_requests=1,
            )
            client.request(
                "/v1/models/deactivate",
                selector,
                status=202 if backing == "elastic" else 409,
            )
            while True:
                cold = snapshot()
                if cold["parameter_operation"] == "idle":
                    break
            parameters = cold["parameters"]["primary"]
            assert cold["incarnation"] == before["incarnation"], cold
            assert cold["compilation"] == before["compilation"], cold
            assert cold["status"]["admission"] == "drained", cold
            assert cold["status"]["held_requests"] == 1, cold
            inventory_headers = {"X-Loom-Model": "fixture-text"}
            requests = client.request("/v1/requests", headers=inventory_headers)
            assert requests["incarnation"] == before["incarnation"], requests
            assert requests["held_requests"] == 1, requests
            assert requests["data"] == [], requests
            sessions = client.request("/v1/sessions", headers=inventory_headers)
            retained = [
                entry for entry in sessions["data"] if entry["name"] == "residency-root"
            ]
            assert len(retained) == 1 and retained[0]["request"] is None, sessions
            assert retained[0]["position"] == 5, retained
            assert retained[0]["counters"]["completed"] == 1, retained
            memory_cold = settled_retained_memory()
            if backing == "elastic":
                assert not parameters["active"], cold
                assert parameters["committed_bytes"] == 0, cold
                assert before["parameters"]["primary"]["committed_bytes"] > 0, before
                assert parameters["reserved_bytes"] > 0, cold
                assert 0 < memory_before["limit_bytes"] < 2**64 - 1, memory_before
                assert memory_cold["limit_bytes"] == memory_before["limit_bytes"]
                assert memory_cold["reserved_bytes"] == memory_before["reserved_bytes"]
                released = before["parameters"]["primary"]["committed_bytes"]
                assert (
                    memory_before["committed_bytes"] == memory_cold["committed_bytes"]
                )
                assert (
                    memory_cold["cached_bytes"] - memory_before["cached_bytes"]
                    == released
                ), (memory_before, memory_cold)
                assert (
                    memory_cold["released_bytes"] - memory_before["released_bytes"]
                    == released
                ), (memory_before, memory_cold)
                assert parameters["deactivations"] == (
                    before["parameters"]["primary"]["deactivations"] + 1
                ), cold
                # Repeating the operation cannot discard retained state or
                # count another detach of already-inactive weights.
                client.request("/v1/models/deactivate", selector, status=202)
                while snapshot()["parameter_operation"] != "idle":
                    pass
                assert snapshot()["parameters"]["primary"] == parameters
            else:
                assert memory_cold is memory_before is None
                assert parameters == before["parameters"]["primary"], cold
                assert "committed_bytes" not in parameters, cold
                assert "reserved_bytes" not in parameters, cold
            peer = client.request(
                "/v1/embeddings",
                {"model": "vectors", "input": "ab", "dimensions": 2},
            )
            assert peer["data"][0]["embedding"] == [3, 2], peer
            assert not continuation.done()
            warmed = client.activate("fixture-text")
            memory_warmed = settled_retained_memory()
            assert warmed["incarnation"] == before["incarnation"], warmed
            assert warmed["compilation"] == before["compilation"], warmed
            assert warmed["status"]["held_requests"] == 1, warmed
            assert warmed["parameters"]["primary"]["activations"] == (
                before["parameters"]["primary"]["activations"] + (backing == "elastic")
            ), warmed
            if backing == "elastic":
                assert (
                    memory_warmed["committed_bytes"] == memory_before["committed_bytes"]
                ), (memory_before, memory_warmed)
                assert memory_warmed["cached_bytes"] == memory_before["cached_bytes"]
                assert (
                    warmed["parameters"]["primary"]["committed_bytes"]
                    == (before["parameters"]["primary"]["committed_bytes"])
                ), warmed
            assert (
                client.activate("fixture-text")["parameters"]["primary"]
                == warmed["parameters"]["primary"]
            )
            assert not continuation.done()
        finally:
            client.request("/v1/models/undrain", selector)
        resumed = continuation.result()
    assert resumed["usage"]["prompt_tokens_details"]["cached_tokens"] == 5, resumed
    client.idle()
    after = snapshot()
    assert after["incarnation"] == before["incarnation"], after
    assert after["compilation"] == before["compilation"], after
    assert after["parameters"]["primary"]["active"], after
    assert after["parameters"]["primary"]["activations"] == (
        before["parameters"]["primary"]["activations"] + (backing == "elastic")
    ), after
    if backing == "elastic":
        assert (
            after["parameters"]["primary"]["committed_bytes"]
            == (before["parameters"]["primary"]["committed_bytes"])
        ), after
    assert client.request("/tokenize", {"model": "fixture-text", "content": "ab"}) == {
        "tokens": [0, 1]
    }
    client.checkpoint("resident-prefix", "DELETE")
    print(
        json.dumps(
            {
                "event": "parameter_residency_resumed",
                "workers": workers,
                "backing": backing,
                "before": before["parameters"]["primary"],
                "cold": cold["parameters"]["primary"],
                "warmed": warmed["parameters"]["primary"],
                "after": after["parameters"]["primary"],
                "cached_tokens": resumed["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ],
                "outputs_verified": True,
                "incarnation_preserved": True,
                "compilation_preserved": True,
                "shared_retained_memory": {
                    "before": memory_before,
                    "cold": memory_cold,
                    "warmed": memory_warmed,
                },
            }
        ),
        flush=True,
    )
    # Every native registration adapter owns this same boundary, including
    # source programs without a parameter checkpoint. Exercise their operation
    # and final HTTP result rather than inferring support from the text adapter.
    for model, target, payload in (
        ("vectors", "/v1/embeddings", {"input": "ab", "dimensions": 2}),
        (
            "speech",
            "/v1/audio/speech",
            {"input": "hi", "voice": "positive", "seed": 1, "response_format": "pcm"},
        ),
        (
            "pixels",
            "/v1/images/generations",
            {"prompt": "ab", "seed": 1, "response_format": "b64_json"},
        ),
        (
            "judge",
            "/v1/systemone",
            {
                "state": "a",
                "questions": {
                    "truth": {
                        "type": "noul",
                        "instructions": "???",
                        "criteria": {"false": "", "true": "x"},
                    }
                },
            },
        ),
    ):
        selector = {"model": model}
        identity = snapshot(model)["incarnation"]
        client.request("/v1/models/drain", selector)
        client.request(
            "/v1/models/deactivate",
            selector,
            status=202 if backing == "elastic" else 409,
        )
        while True:
            state = snapshot(model)
            parameters = state["parameters"]["primary"]
            if state["parameter_operation"] == "idle":
                break
        if backing == "elastic":
            assert not parameters["active"], parameters
            assert parameters["committed_bytes"] == 0, parameters
        warmed = client.activate(model)
        assert warmed["incarnation"] == identity, warmed
        client.request("/v1/models/undrain", selector)
        result = client.request(target, {**selector, **payload})
        if model == "vectors":
            assert result["data"][0]["embedding"] == [3, 2], result
        elif model == "pixels":
            check_png(result["data"][0]["b64_json"], "ab", 1)
        elif model == "speech":
            check_pcm(result, "hi", 1)
        else:
            check_decision(result)
        assert snapshot(model)["incarnation"] == identity


def check_workload_replay(client):
    """Use the benchmark client against source models and independent oracles."""
    catalog = client.request("/models")["data"]

    def model_for(output):
        matches = [
            model["id"]
            for model in catalog
            if output in model["architecture"]["output_modalities"]
        ]
        assert len(matches) == 1, (output, matches)
        return matches[0]

    root = [{"role": "user", "content": "abxa"}]
    seed, _ = complete(root, 2)
    history = root + [
        {"role": "assistant", "content": seed},
        {"role": "user", "content": "xx"},
    ]
    records = [
        {
            "id": "root",
            "at_ms": 0,
            "path": "/v1/chat/completions",
            "body": Client.text_payload(root, 2),
            "headers": {"X-Loom-Session": "replay-agent"},
        },
        {
            "id": "follow",
            "after": "root",
            "delay_ms": 0,
            "path": "/v1/chat/completions",
            "body": Client.text_payload(history, 4),
            "headers": {"X-Loom-Session": "replay-agent"},
        },
    ]
    expected = {}
    for identity, messages, maximum in (("root", root, 2), ("follow", history, 4)):
        text, finish = complete(messages, maximum)
        expected[identity] = workload.digest(
            {
                "text": text,
                "reasoning_content": "",
                "tool_calls": [],
                "finish_reason": finish,
            }
        )
    for identity, path, body in (
        (
            "vectors",
            "/v1/embeddings",
            {"model": model_for("embedding"), "input": "ab", "dimensions": 2},
        ),
        (
            "pixels",
            "/v1/images/generations",
            {
                "model": model_for("image"),
                "prompt": "ab",
                "seed": 1,
                "response_format": "b64_json",
            },
        ),
        (
            "judge",
            "/v1/systemone",
            {
                "model": model_for("decisions"),
                "state": "a",
                "questions": {
                    "truth": {
                        "type": "noul",
                        "instructions": "???",
                        "criteria": {"false": "", "true": "x"},
                    }
                },
            },
        ),
    ):
        result = client.request(path, body)
        if identity == "vectors":
            assert result["data"][0]["embedding"] == [3, 2], result
        elif identity == "pixels":
            check_png(result["data"][0]["b64_json"], "ab", 1)
        else:
            check_decision(result)
        expected[identity] = workload.digest(
            {
                name: value
                for name, value in result.items()
                if name not in ("id", "created", "model", "usage", "timings")
            }
        )
        records.append({"id": identity, "at_ms": 0, "path": path, "body": body})
    results = []
    summary = workload.replay(
        workload.origin("http://" + client.address),
        workload.parse(json.dumps(record) for record in records),
        4,
        results.append,
    )
    assert len(results) == len(records), results
    for result in results:
        assert result["outcome"] == "completed", result
        assert result["response_sha256"] == expected[result["id"]], result
    follow = next(result for result in results if result["id"] == "follow")
    assert follow["usage"]["prompt_tokens_details"]["cached_tokens"] == 5, follow
    assert len(summary["classes"]) == 4, summary
    client.idle()
    print(
        json.dumps(
            {
                "event": "workload_replayed",
                "requests": len(results),
                "classes": len(summary["classes"]),
                "outputs_verified": True,
                "cached_followup_tokens": 5,
            }
        ),
        flush=True,
    )


def check_pool_trim(client, backing, workers):
    """Release eligible shared backing while a retained continuation is held."""
    selector = {"model": "fixture-text"}
    root = [{"role": "user", "content": "abxa"}]
    seed = client.text("trim-root", root, 2)
    client.checkpoint("trim-prefix", "POST", "trim-root", status=201)
    history = root + [
        {"role": "assistant", "content": seed["text"]},
        {"role": "user", "content": "xx"},
    ]
    client.idle()

    def snapshot():
        state = next(
            item["loom"]
            for item in client.request("/v1/status")["data"]
            if item["id"] == "fixture-text"
        )
        assert "error" not in state, state
        return state

    def settled_pool():
        # Trim accepts asynchronous native returns. Compare the two completed
        # trims so the first return cannot be attributed to the second.
        while True:
            pool = client.request("/v1/status")["server"]["resources"]["pools"][0]
            retained = pool["memory"]["retained"]
            if retained is None or not retained["releasing_bytes"]:
                return pool

    before = snapshot()
    workspace_before = client.idle()["server"]["resources"]["pools"][0]["memory"][
        "workspace"
    ]
    counter_names = (
        "reserve_count",
        "release_count",
        "reuse_count",
        "reuse_miss_count",
        "fresh_count",
        "exhausted_count",
        "over_budget_count",
        "wait_count",
        "quarantine_eviction_count",
    )
    assert workspace_before["reserve_count"] > 0, workspace_before
    client.request("/v1/models/pin", selector)
    client.request("/v1/models/drain", selector)
    with ThreadPoolExecutor(max_workers=1) as clients:
        continuation = clients.submit(
            client.text, "trim-root", history, checkpoint="trim-prefix"
        )
        try:
            wait_status(
                urlsplit("http://" + client.address),
                model="fixture-text",
                held_requests=1,
            )
            pinned = client.request(
                "/v1/pools/trim", {"pool": "pool", "target_bytes": 0}
            )
            assert pinned["target_bytes"] == 0 and pinned["pool"]["key"] == "pool", (
                pinned
            )
            assert snapshot()["parameters"]["primary"] == {
                **before["parameters"]["primary"],
                "pinned": True,
            }
            memory_pinned = settled_pool()["memory"]["retained"]
            unpinned = client.request("/v1/models/unpin", selector)["loom"]
            assert (
                unpinned["parameters"]["primary"] == before["parameters"]["primary"]
            ), unpinned
            trimmed = client.request(
                "/v1/pools/trim", {"pool": "pool", "target_bytes": 0}
            )
            pool = settled_pool()
            memory_cold = pool["memory"]["retained"]
            cold = snapshot()
            assert cold["incarnation"] == before["incarnation"], cold
            assert cold["compilation"] == before["compilation"], cold
            assert cold["status"]["admission"] == "drained", cold
            assert cold["status"]["held_requests"] == 1, cold
            workspace_cold = pool["memory"]["workspace"]
            # Counters belong to the pool, not a trim generation or model.
            for name in counter_names:
                assert workspace_cold[name] >= workspace_before[name], (
                    name,
                    workspace_before,
                    workspace_cold,
                )
            if backing == "elastic":
                released = before["parameters"]["primary"]["committed_bytes"]
                assert released > 0, before
                assert not cold["parameters"]["primary"]["active"], cold
                assert cold["parameters"]["primary"]["committed_bytes"] == 0, cold
                assert memory_pinned["reserved_bytes"] == memory_cold["reserved_bytes"]
                # A retained continuation keeps its shared state parent alive.
                # The unused portion remains immediately reusable even though
                # no complete parent can be returned to native storage.
                pinned_live = (
                    memory_pinned["committed_bytes"] - memory_pinned["cached_bytes"]
                )
                cold_live = memory_cold["committed_bytes"] - memory_cold["cached_bytes"]
                assert memory_cold["cached_bytes"] > 0, memory_cold
                assert cold_live > 0, memory_cold
                assert pinned_live - cold_live == released, (memory_pinned, memory_cold)
                assert (
                    memory_cold["released_bytes"] - memory_pinned["released_bytes"]
                    == released
                ), (memory_pinned, memory_cold)
                # The target is deliberately unreachable: retained KV survives.
                assert memory_cold["committed_bytes"] > trimmed["target_bytes"], trimmed
            else:
                assert memory_pinned is memory_cold is None
                assert (
                    cold["parameters"]["primary"] == before["parameters"]["primary"]
                ), cold
            client.request("/v1/pools/trim", {"pool": "pool", "target_bytes": 0})
            assert snapshot()["parameters"]["primary"] == cold["parameters"]["primary"]
            assert not continuation.done()
        finally:
            client.request("/v1/models/undrain", selector)
        resumed = continuation.result()
    assert resumed["usage"]["prompt_tokens_details"]["cached_tokens"] == 5, resumed
    client.idle()
    after = snapshot()
    assert after["incarnation"] == before["incarnation"], after
    assert after["compilation"] == before["compilation"], after
    assert after["parameters"]["primary"]["activations"] == (
        before["parameters"]["primary"]["activations"] + (backing == "elastic")
    ), after
    client.checkpoint("trim-prefix", "DELETE")
    vectors = client.request(
        "/v1/embeddings", {"model": "vectors", "input": "ab", "dimensions": 2}
    )
    assert vectors["data"][0]["embedding"] == [3, 2], vectors
    workspace_after = client.idle()["server"]["resources"]["pools"][0]["memory"][
        "workspace"
    ]
    assert workspace_after["reserve_count"] > workspace_cold["reserve_count"], (
        workspace_cold,
        workspace_after,
    )
    print(
        json.dumps(
            {
                "event": "device_trim_resumed",
                "workers": workers,
                "backing": backing,
                "pinned": pinned,
                "trimmed": trimmed,
                "cached_tokens": 5,
                "outputs_verified": True,
                "incarnation_preserved": True,
                "compilation_preserved": True,
                "workspace_after": workspace_after,
            }
        ),
        flush=True,
    )


def check_startup_failures(server_command, directory, catalog):
    """Keep an incomplete registration inspectable while peers serve output."""
    models = catalog["models"]
    cases = [
        (model, Path(model["base_directory"]) / "control.loom") for model in models
    ]
    cases.append((models[-1], Path("providers/text/advance.loom")))
    # One process covers every model factory's missing control program. A
    # second keeps healthy peers live while the text model loses an external
    # numerical provider. Rebuilding all healthy peers once per diagnostic
    # adds no distinct startup behavior.
    for name, batch in (
        ("missing-controls", cases[:-1]),
        ("missing-provider", cases[-1:]),
    ):
        broken = {"models": models}
        catalog_path = directory / "configuration" / f"{name}.json"
        write_startup(catalog_path, broken)
        log_path = catalog_path.with_suffix(".log")
        saved_sources = []
        for _, missing in batch:
            source = directory / missing
            saved = source.with_suffix(".saved")
            source.rename(saved)
            saved_sources.append((source, saved))
        try:
            with child_server(
                [
                    *server_command,
                    f"--flagfile={catalog_path.relative_to(directory)}",
                    "--listen=127.0.0.1:0",
                    "--workers=1",
                ],
                log_path,
                cwd=directory,
            ) as (_, address):
                assert address is not None, log_path.read_text()
                client = Client(address)
                failures = {}
                while len(failures) != len(batch):
                    listing = client.request("/v1/status")
                    for model, missing in batch:
                        state = next(
                            item["loom"]
                            for item in listing["data"]
                            if item["id"] == model["name"]
                        )
                        if state["registration"] == "failed":
                            failures[model["name"]] = (state, missing)
                for failed, missing in failures.values():
                    assert missing.name in failed["error"]["message"], failed
                    assert failed["error"]["code"] == 5, failed
                try:
                    client.idle()
                except RuntimeError as error:
                    assert any(
                        model in str(error) and failed["error"]["message"] in str(error)
                        for model, (failed, _) in failures.items()
                    ), error
                else:
                    raise AssertionError("failed models cannot become idle")
                assert client.request("/readyz") == {"status": "ready"}
                if name == "missing-controls":
                    client.request("/ready", status=503)
                # The provider failure occurs after three peer models have
                # registered. It cannot terminate their serving path.
                if name == "missing-provider":
                    result = client.request(
                        "/v1/embeddings",
                        {"model": "vectors", "input": "ab", "dimensions": 2},
                    )
                    assert result["data"][0]["embedding"] == [3, 2], result
                    assert client.request("/health") == {"status": "ok"}
            diagnostic = log_path.read_text()
            assert (
                "Sanitizer" not in diagnostic and "runtime error:" not in diagnostic
            ), diagnostic
        finally:
            for source, saved in saved_sources:
                saved.rename(source)
        for model, missing in batch:
            print(
                json.dumps(
                    {
                        "event": "catalog_startup_rejected",
                        "model": model["name"],
                        "missing": str(missing),
                        "earlier_models": len(models) - len(batch),
                    }
                ),
                flush=True,
            )


def check_model_lookup_errors(client):
    for target, body, headers in (
        ("/v1/chat/completions", {"model": "absent"}, None),
        ("/v1/embeddings", {"model": "absent"}, None),
        ("/tokenize", {"model": "absent"}, None),
        ("/detokenize", {"model": "absent"}, None),
        ("/v1/models/variants", None, {"X-Loom-Model": "absent"}),
        ("/v1/models/variants/remove", {"model": "absent", "variant": 1}, None),
    ):
        error = client.request(target, body, headers=headers, status=404)["error"]
        assert error["code"] == "model_not_found", error
        assert error["type"] == "loom_route_error", error
        assert "absent" in error["message"] and "/v1/models" in error["message"], error
    unknown_route = client.request("/v1/absent-endpoint", status=404)["error"]
    assert unknown_route.get("code") != "model_not_found", unknown_route


def check_empty_server(server_command, directory, driver, backing):
    catalog = directory / "empty.flags"
    catalog.write_text("# No startup models\n")
    for mode, arguments in (
        ("omitted", []),
        ("empty", [f"--flagfile={catalog.name}"]),
    ):
        log_path = directory / f"{mode}-models.log"
        memory_limit = (
            16 * 1024 * 1024 if mode == "empty" and backing == "elastic" else 0
        )
        with child_server(
            [
                *server_command,
                *arguments,
                "--listen=127.0.0.1:0",
                "--workers=1",
                "--connections=19",
                "--held_requests=7",
                "--model_capacity=9",
                "--request_body_bytes=65536",
                f"--memory_bytes={memory_limit}",
            ],
            log_path,
            cwd=directory,
        ) as (_, address):
            assert address is not None, log_path.read_text()
            client = Client(address)
            for target in ("/healthz", "/readyz"):
                assert client.request(target) == {"status": "ready"}
            assert client.request("/v1/models") == {"object": "list", "data": []}
            status = client.request("/v1/status")
            server = status.pop("server")
            assert status == {"object": "list", "data": []}, status
            resources = server.pop("resources")
            identity = server.pop("identity")
            capture_ns = int(server["time_ns"])
            assert server == {
                "time_ns": str(capture_ns),
                "worker_count": 1,
                "model_capacity": 9,
                "connection_capacity": 19,
                "request_limits": {
                    "header_byte_capacity": 16384,
                    "body_byte_capacity": 65536,
                    "header_capacity": 64,
                    "multipart_header_byte_capacity": 65536,
                    "multipart_part_capacity": 1024,
                },
                "held_request_capacity": 7,
                "held_requests": 0,
                "observer_capacity": 18,
                "observers": 0,
            }, server
            assert resources["listeners"] == [
                {"address": address, "waiting_for_capacity": False}
            ], resources
            assert len(resources["devices"]) == 1, resources
            actual = resources["devices"][0]
            assert actual["key"] == "device" and actual["driver"] == driver, actual
            assert actual["id"] and actual["name"] and actual["backend"], actual
            assert actual["physical_devices"], actual
            for physical in actual["physical_devices"]:
                assert physical["ordinal"] >= 0 and physical["name"], physical
            assert len(resources["pools"]) == 1, resources
            actual = resources["pools"][0]
            assert actual["key"] == "pool" and actual["devices"] == [0], actual
            assert actual["idle"] == {"workspace_ms": 0, "parameter_ms": 0}, actual
            memory = actual["memory"]
            assert memory["backing"] == backing, memory
            # Elastic pool creation reserves one reusable address range to
            # discover its capabilities, without committing any backing.
            reserved_bytes = (
                memory["retained"]["reserved_bytes"] if backing == "elastic" else 0
            )
            assert (reserved_bytes > 0) == (backing == "elastic"), memory
            limit_bytes = 0
            if backing == "elastic":
                limit_bytes = memory["retained"]["limit_bytes"]
                assert 0 < limit_bytes < 2**64 - 1, memory
                if memory_limit:
                    assert limit_bytes == memory_limit, memory
            assert memory["retained"] == (
                {
                    "limit_bytes": limit_bytes,
                    "reserved_bytes": reserved_bytes,
                    "committed_bytes": 0,
                    "abandoned_bytes": 0,
                    "cached_bytes": 0,
                    "pending_bytes": 0,
                    "releasing_bytes": 0,
                    "peak_bytes": 0,
                    "released_bytes": 0,
                }
                if backing == "elastic"
                else None
            ), memory
            assert memory["workspace"] == {
                "reserved_bytes": 0,
                "committed_bytes": 0,
                "free_bytes": 0,
                "quarantined_bytes": 0,
                "budget_limit": 0,
                "reservation_count": 0,
                "slab_count": 1 if backing == "elastic" else 0,
                "reserve_count": 0,
                "release_count": 0,
                "reuse_count": 0,
                "reuse_miss_count": 0,
                "fresh_count": 0,
                "exhausted_count": 0,
                "over_budget_count": 0,
                "wait_count": 0,
                "quarantine_eviction_count": 0,
            }, memory
            for target in (0, 2**64 - 1):
                assert client.request(
                    "/v1/pools/trim", {"pool": "pool", "target_bytes": target}
                ) == {"target_bytes": target, "pool": actual}
            for value in (
                {},
                {"pool": 1, "target_bytes": 0},
                {"pool": "pool", "target_bytes": -1},
                {"pool": "pool", "target_bytes": 1.5},
                {"pool": "pool", "target_bytes": 2**64},
            ):
                client.request("/v1/pools/trim", value, status=400)
            error = client.request("/tokenize", {"content": "a"}, status=404)["error"]
            assert error == {
                "message": "no models are registered",
                "type": "loom_route_error",
            }, error
            check_model_lookup_errors(client)
            observer = LogClient("http://" + address, timeout=None)
            assert observer.models() == []
            batch = observer.poll()
            assert batch.stream["identity"] == identity, batch.stream
            snapshot = next(
                record for record in batch.records if record["event"] == "counters"
            )
            # Status and the later counter sample share the stream's clock.
            created_ns = int(identity.split(":")[0])
            assert created_ns <= capture_ns <= snapshot["time_ns"], snapshot
            counters = snapshot["values"]
            assert counters and all(value == 0 for value in counters.values())
            metrics = client.request("/metrics").splitlines()
            assert "loom_serve_server_counters_available 1" in metrics
            assert not any(line.startswith("loom_serve_model_") for line in metrics)
            for name in counters:
                assert f"loom_serve_server_{name}_total 0" in metrics
        locators = [
            json.loads(line)
            for line in log_path.read_text().splitlines()
            if line.startswith('{"event":"ready"')
        ]
        assert locators == [{"event": "ready", "address": address, "models": 0}]
        print(
            json.dumps(
                {
                    "event": "empty_server_joined",
                    "catalog": mode,
                    "resources": resources,
                }
            ),
            flush=True,
        )


def thread_snapshot(process):
    # Linux exposes kernel-created io_uring workers in the process task list.
    # PF_IO_WORKER (include/linux/sched.h) distinguishes their elastic lifetime
    # from the userspace threads owned by serving and its native dependencies.
    snapshot = {"userspace": {}, "kernel_io": {}, "retired_during_sample": []}
    for entry in Path(f"/proc/{process.pid}/task").iterdir():
        try:
            state = (entry / "stat").read_text()
        except FileNotFoundError:
            # An I/O worker may retire between enumeration and the stat read.
            # Retain that discontinuity; a lost required userspace identity
            # still fails the caller's equality check.
            snapshot["retired_during_sample"].append(entry.name)
            continue
        end = state.rindex(")")
        flags = int(state[end + 2 :].split()[6])
        kind = "kernel_io" if flags & 0x10 else "userspace"
        snapshot[kind][entry.name] = state[state.index("(") + 1 : end]
    return snapshot


def check_sporadic_connections(process, client, model, workers, target_counts=(8, 32)):
    expected_threads = thread_snapshot(process)

    address = urlsplit("http://" + client.address)
    peers = []
    try:
        for target_count in target_counts:
            while len(peers) < target_count:
                peer = socket.create_connection((address.hostname, address.port))
                peers.append(peer)
                # A partial header retains the connection but creates no
                # application request or worker task waiting on this client.
                peer.sendall(b"GET /healthz HTTP/1.1\r\nHost: local\r\n")
            vectors = client.request(
                "/v1/embeddings",
                {"model": model, "input": ["ab", "bbb"], "dimensions": 2},
            )
            assert [item["embedding"] for item in vectors["data"]] == [[3, 2], [6, 3]]
            current_threads = thread_snapshot(process)
            assert (
                current_threads["userspace"].keys()
                == expected_threads["userspace"].keys()
            ), (
                expected_threads,
                current_threads,
            )
        # Complete the most recently connected peers first; incomplete earlier
        # requests cannot hold later clients or inference behind them.
        completed = 0
        for offset in range(len(peers), 0, -16):
            batch = peers[max(0, offset - 16) : offset]
            for peer in batch:
                peer.sendall(b"\r\n")
            for peer in batch:
                response = http.client.HTTPResponse(peer)
                try:
                    response.begin()
                    assert response.status == 200
                    assert json.loads(response.read()) == {"status": "ready"}
                    completed += 1
                finally:
                    response.close()
                    peer.close()
            assert client.request("/readyz") == {"status": "ready"}
        assert completed == target_counts[-1]
        current_threads = thread_snapshot(process)
        assert (
            current_threads["userspace"].keys() == expected_threads["userspace"].keys()
        ), (
            expected_threads,
            current_threads,
        )
        print(
            json.dumps(
                {
                    "event": "sporadic_connections_joined",
                    "connections": completed,
                    "task_workers": workers,
                    "userspace_threads": len(current_threads["userspace"]),
                    "kernel_io_workers": len(current_threads["kernel_io"]),
                    "added_userspace_threads": 0,
                }
            ),
            flush=True,
        )
    finally:
        for peer in peers:
            peer.close()


def check_control_contracts(server_command, directory, catalog):
    """Well-formed source with the wrong host ABI never becomes ready."""
    catalog_path = directory / "contracts" / "models.flags"
    catalog_path.parent.mkdir()
    write_startup(catalog_path, catalog)
    models = {entry["definition"]["kind"]: entry for entry in catalog["models"]}
    # Model status exposes the primary error message. The runtime program tests
    # own the expected/source type-pair annotations attached to these errors.
    cases = [
        (
            "text",
            [
                (
                    "%capacity: i64) -> (buffer, i64, buffer) {",
                    "%capacity: i64) -> (buffer, i64, buffer, i64) {",
                ),
                # Append an argument to the return list without depending on
                # which local values the fixture produces for the real results.
                (
                    " : buffer, i64, buffer\n}",
                    ", %capacity : buffer, i64, buffer, i64\n}",
                ),
            ],
            "model export 'prepare_input' result count mismatch: "
            "host expects 3, source declares 4",
        ),
        (
            "text",
            [("%row: i32, %options: buffer", "%row: i64, %options: buffer")],
            "model export 'bind_request' argument 1 type mismatch",
        ),
        (
            "image",
            [("%tags: buffer, %ranges", "%tags: hal.buffer, %ranges")],
            "model export 'prepare_batch' argument 1 type mismatch",
        ),
        (
            "image",
            [
                (
                    "%loras: buffer) -> (buffer, i64, i64) {",
                    "%wrong_loras: hal.buffer) -> (buffer, i64, i64) {\n"
                    "  %empty = index.constant 0 : offset\n"
                    "  %loras = buffer.alloca<private> align(1) %empty : buffer",
                )
            ],
            "model export 'prepare_request' argument 5 type mismatch",
        ),
        (
            "embedding",
            [
                (
                    "func.def public @prepare_batch(%state: buffer, %tags: "
                    "buffer, %batch: ptr<@FiniteBatch>)",
                    "func.def public @prepare_batch(%state: buffer, %tags: "
                    "buffer, %batch: ptr<@FiniteBatch>, %extra: i32)",
                )
            ],
            "model export 'prepare_batch' argument count mismatch: "
            "host expects 3, source declares 4",
        ),
        (
            "decision",
            [
                (
                    "%state: buffer, %request: buffer)",
                    "%state: buffer, %request: buffer, %extra: i32)",
                )
            ],
            "model export 'prepare_request' argument count mismatch: "
            "host expects 2, source declares 3",
        ),
        (
            "speech",
            [
                (
                    "@prepare_work(%model: buffer, %state: buffer)",
                    "@prepare_work(%model: buffer, %state: buffer, %extra: i32)",
                )
            ],
            "model export 'prepare_work' argument count mismatch: "
            "host expects 2, source declares 3",
        ),
    ]
    with running_server(server_command, directory, catalog_path, 1) as (client, _):
        observer = LogClient("http://" + client.address, timeout=None)

        def snapshot():
            return next(
                (
                    item["loom"]
                    for item in client.request("/v1/status")["data"]
                    if item["id"] == "contract-check"
                ),
                None,
            )

        def remove():
            client.request(
                "/v1/models/unregister", {"model": "contract-check"}, status=202
            )
            while snapshot() is not None:
                pass

        for index, (kind, replacements, diagnostic) in enumerate(cases):
            model = models[kind]
            original = (Path(model["base_directory"]) / "control.loom").read_text()
            source = original
            for before, after in replacements:
                assert source.count(before) == 1, (kind, before)
                source = source.replace(before, after)
            path = directory / f"contract-{index}.loom"
            path.write_text(source)
            declaration = {
                **model,
                "name": "contract-check",
                "definition": {**model["definition"], "control": str(path)},
            }
            client.request("/v1/models/register", declaration, status=202)
            while True:
                state = snapshot()
                assert state is not None, state
                assert state["registration"] != "ready", state
                if state["registration"] == "failed":
                    break
            assert state["error"]["code"] == 3, state
            assert diagnostic in state["error"]["message"], state
            counters = next(
                record["values"]
                for record in observer.poll("contract-check").records
                if record["event"] == "counters"
            )
            assert counters["requests"] == counters["batches"] == 0, counters
            # An incompatible candidate cannot disturb an already serving model.
            client.text(f"contract-peer-{index}", [{"role": "user", "content": "ab"}])
            remove()

            # The retired name and all borrowed VM state can be reused normally.
            path.write_text(original)
            client.request("/v1/models/register", declaration, status=202)
            while True:
                ready = snapshot()
                assert ready is not None and "error" not in ready, ready
                if ready["registration"] == "ready":
                    break
            assert ready["incarnation"] != state["incarnation"], ready
            assert not ready["parameters"]["primary"]["active"], ready
            assert ready["parameters"]["primary"]["activations"] == 0, ready
            if kind == "text":
                messages = [{"role": "user", "content": "ab"}]
                payload = {
                    **client.text_payload(messages, 2),
                    "model": "contract-check",
                }
                result = client.request("/v1/chat/completions", payload)
                assert (result["text"], result["finish"]) == complete(messages, 2), (
                    result
                )
            elif kind == "embedding":
                result = client.request(
                    "/v1/embeddings",
                    {"model": "contract-check", "input": "ab", "dimensions": 2},
                )
                assert result["data"][0]["embedding"] == [3, 2], result
            elif kind == "image":
                result = client.request(
                    "/v1/images/generations",
                    {"model": "contract-check", "prompt": "ab", "seed": 1},
                )
                check_png(result["data"][0]["b64_json"], "ab", 1)
            elif kind == "speech":
                result = client.request(
                    "/v1/audio/speech",
                    {
                        "model": "contract-check",
                        "input": "ab",
                        "voice": "positive",
                        "response_format": "pcm",
                        "seed": 1,
                    },
                )
                check_pcm(result, "ab", 1)
            else:
                result = client.request(
                    "/v1/systemone",
                    {
                        "model": "contract-check",
                        "state": "a",
                        "questions": {
                            "truth": {
                                "type": "noul",
                                "instructions": "???",
                                "criteria": {"false": "", "true": "x"},
                            }
                        },
                    },
                )
                check_decision(result)
            remove()


def check_dynamic_catalog(
    server_command,
    directory,
    catalog,
    workers,
    *,
    copies=2,
    connection_counts=(8, 32),
):
    """Repeated real model owners share workers, clients and retirement state."""
    models_per_copy = len(catalog["models"])
    declarations = [
        {
            **model,
            "name": f"{model['definition']['kind']}-{index}",
            "admission": "drained",
        }
        for index in range(copies)
        for model in catalog["models"]
    ]
    model_capacity = len(declarations)
    connection_capacity = connection_counts[-1] + 64
    log_path = directory / f"dynamic-catalog-{workers}.log"
    arguments = [
        "--listen=127.0.0.1:0",
        f"--workers={workers}",
        f"--model_capacity={model_capacity}",
        f"--connections={connection_capacity}",
        "--heartbeat_ms=0",
    ]
    if workers == 4:
        # Process settings are separate from the dynamically registered catalog.
        settings = directory / "configuration" / "serve flags.txt"
        settings.write_text(
            "# Shared process resources\n" + "\n".join(arguments) + "\n"
        )
        arguments = [f"--flagfile={settings.relative_to(directory)}"]
    with (
        child_server(
            [*server_command, *arguments],
            log_path,
            cwd=directory,
        ) as (process, address),
        contextlib.ExitStack() as observations,
    ):
        assert address is not None, log_path.read_text()
        client = Client(address)
        initial_threads = thread_snapshot(process)
        assert client.request("/v1/models")["data"] == []
        initial_status = client.request("/v1/status")["server"]
        assert initial_status["worker_count"] == workers, initial_status
        assert initial_status["model_capacity"] == model_capacity, initial_status
        assert initial_status["connection_capacity"] == connection_capacity, (
            initial_status
        )
        for declaration in declarations:
            client.request("/v1/models/register", declaration, status=202)
        client.request(
            "/v1/models/register",
            {**declarations[0], "name": "beyond-capacity"},
            status=429,
        )
        registered = client.request("/v1/status")["data"]
        identities = {item["id"]: item["loom"]["incarnation"] for item in registered}
        assert len(identities) == model_capacity
        assert all(
            item["loom"]["registration"] == "registered"
            and item["loom"]["status"]["admission"] == "drained"
            for item in registered
        ), registered
        # Metadata-only registrations are already cold; deactivation must not
        # construct a model, prepare sources or change its registration identity.
        client.request(
            "/v1/models/deactivate", {"model": declarations[0]["name"]}, status=202
        )
        assert client.request("/v1/status")["data"] == registered
        # Retention policy can precede native preparation and does not warm or
        # open any modality. Every declared model uses the same owner contract.
        for declaration in declarations:
            pinned = client.request("/v1/models/pin", {"model": declaration["name"]})[
                "loom"
            ]
            assert pinned["parameters"]["primary"]["pinned"], pinned
            assert pinned["registration"] == "registered", pinned
            assert pinned["parameter_operation"] == "idle", pinned
            assert "active" not in pinned["parameters"]["primary"], pinned
            assert "compilation" not in pinned, pinned
        registered_threads = thread_snapshot(process)
        assert (
            registered_threads["userspace"].keys()
            == initial_threads["userspace"].keys()
        ), (
            initial_threads,
            registered_threads,
        )

        # Preparation and parameter I/O need no inference or open admission.
        # Submit every activation intent before awaiting any completion.
        for declaration in declarations:
            client.request(
                "/v1/models/activate", {"model": declaration["name"]}, status=202
            )
        for declaration in declarations:
            warmed = client.wait_activation(declaration["name"])
            assert warmed["incarnation"] == identities[declaration["name"]], warmed
            assert warmed["parameters"]["primary"]["pinned"], warmed
            selector = {"model": declaration["name"]}
            client.request("/v1/models/deactivate", selector, status=409)
            unpinned = client.request("/v1/models/unpin", selector)["loom"]
            assert not unpinned["parameters"]["primary"]["pinned"], unpinned
            assert unpinned["parameters"]["primary"] == {
                **warmed["parameters"]["primary"],
                "pinned": False,
            }, unpinned
        reader = LogClient("http://" + address, timeout=None)
        warm_counters = next(
            record["values"]
            for record in reader.poll().records
            if record["event"] == "counters"
        )
        assert warm_counters["requests"] == warm_counters["batches"] == 0, warm_counters
        print(
            json.dumps(
                {
                    "event": "drained_catalog_activated",
                    "models": len(declarations),
                    "workers": workers,
                    "inference_requests": warm_counters["requests"],
                    "inference_batches": warm_counters["batches"],
                    "all_admission_closed": True,
                }
            ),
            flush=True,
        )

        def infer(declaration, iteration):
            model = declaration["name"]
            kind = declaration["definition"]["kind"]
            if kind == "text":
                messages = [{"role": "user", "content": "abx" * (iteration + 1)}]
                result = client.request(
                    "/v1/chat/completions",
                    {**Client.text_payload(messages, 6), "model": model},
                    headers={"X-Loom-Session": "shared-name"},
                )
                assert (result["text"], result["finish"]) == complete(messages, 6)
            elif kind == "image":
                prompt = "ab" + "a" * (iteration % 2)
                result = client.request(
                    "/v1/images/generations",
                    {
                        "model": model,
                        "prompt": prompt,
                        "seed": iteration,
                        "response_format": "b64_json",
                    },
                )
                check_png(result["data"][0]["b64_json"], prompt, iteration)
            elif kind == "speech":
                text = "hi" * (iteration + 1)
                result = client.request(
                    "/v1/audio/speech",
                    {
                        "model": model,
                        "input": text,
                        "voice": "positive",
                        "seed": iteration,
                        "response_format": "pcm",
                    },
                )
                check_pcm(result, text, iteration)
            elif kind == "embedding":
                result = client.request(
                    "/v1/embeddings",
                    {"model": model, "input": ["ab", "bbb"], "dimensions": 2},
                )
                assert [row["embedding"] for row in result["data"]] == [[3, 2], [6, 3]]
            elif kind == "decision":
                result = client.request(
                    "/v1/systemone",
                    {
                        "model": model,
                        "state": "a",
                        "questions": {
                            "truth": {
                                "type": "noul",
                                "instructions": "???",
                                "criteria": {"false": "", "true": "x"},
                            }
                        },
                    },
                )
                check_decision(result)
            else:
                raise AssertionError(kind)

        # Observe the first request separately from activating every model.
        # Vulkan starts a queue's completion thread on first submission.
        first = next(
            item for item in declarations if item["definition"]["kind"] == "embedding"
        )
        observer = observations.enter_context(
            telemetry_observation(http.client.HTTPConnection(address), first["name"])
        )
        assert observer.counters["requests"] == observer.counters["completed"] == 0
        client.request("/v1/models/undrain", {"model": first["name"]})
        infer(first, 0)
        observer.completed(1)
        wait_status(
            urlsplit("http://" + address),
            model=first["name"],
            phase="idle",
            queued_requests=0,
            active_requests=0,
        )
        first_request_threads = thread_snapshot(process)
        assert (
            initial_threads["userspace"].keys()
            <= first_request_threads["userspace"].keys()
        ), (
            initial_threads,
            first_request_threads,
        )
        for declaration in declarations:
            if declaration is not first:
                client.request("/v1/models/undrain", {"model": declaration["name"]})

        with ThreadPoolExecutor(max_workers=model_capacity) as executor:
            work = [
                executor.submit(infer, declaration, 0) for declaration in declarations
            ]
            for future in work:
                future.result()
            client.idle()
            observer.completed(2)
            activated_threads = thread_snapshot(process)
            assert (
                first_request_threads["userspace"].keys()
                <= activated_threads["userspace"].keys()
            ), (
                first_request_threads,
                activated_threads,
            )
            check_sporadic_connections(
                process,
                client,
                "embedding-0",
                workers,
                connection_counts,
            )

            # Keep independent model work live while the first copy of each
            # modality retires. No client, public name or model kind owns peers.
            work = [
                executor.submit(infer, declaration, 1)
                for declaration in declarations[models_per_copy:]
            ]
            for declaration in declarations[:models_per_copy]:
                client.request(
                    "/v1/models/unregister", {"model": declaration["name"]}, status=202
                )
            for future in work:
                future.result()
            peers = {
                declaration["name"] for declaration in declarations[models_per_copy:]
            }
            while True:
                discovered = client.request("/v1/status")["data"]
                assert all(
                    item["loom"]["registration"] != "release_failed"
                    for item in discovered
                ), discovered
                if {item["id"] for item in discovered} == peers:
                    break
            # Retirement has already reclaimed the model; a lagging observer
            # owns only copied output and its connection, not that model/ring.
            while observer.read():
                pass
            for declaration in declarations[:models_per_copy]:
                client.request(
                    "/v1/models/register",
                    {**declaration, "admission": "open"},
                    status=202,
                )
            replaced = client.request("/v1/status")["data"]
            for item in replaced:
                if item["id"] not in peers:
                    assert item["loom"]["incarnation"] != identities[item["id"]]
                    assert not item["loom"]["parameters"]["primary"]["pinned"], item
            work = [
                executor.submit(infer, declaration, 2)
                for declaration in declarations[:models_per_copy]
            ]
            for future in work:
                future.result()
        client.idle()
        reader = LogClient("http://" + address, timeout=None)
        before = next(
            record["values"]
            for record in reader.poll().records
            if record["event"] == "counters"
        )
        # One activation request, every initial and peer request, one
        # replacement per modality, and one embedding probe per connection
        # scale complete while transport requests park.
        expected_requests = 1 + 2 * model_capacity + len(connection_counts)
        assert before["requests"] == before["completed"] == expected_requests, before
        before_metrics = client.request("/metrics")
        before_latency = check_latency(before_metrics, before)
        before_output = check_first_output(before_metrics)
        for index, declaration in enumerate(declarations):
            client.request(
                "/v1/models/unregister",
                {
                    "model": declaration["name"],
                    "mode": "drain" if index % 2 else "abort",
                },
                status=202,
            )
        while True:
            discovered = client.request("/v1/status")["data"]
            assert all(
                item["loom"]["registration"] != "release_failed" for item in discovered
            ), discovered
            if not discovered:
                break
        after = next(
            record["values"]
            for record in reader.poll().records
            if record["event"] == "counters"
        )
        assert before == after, (before, after)
        after_metrics = client.request("/metrics")
        assert check_latency(after_metrics, after) == before_latency
        assert check_first_output(after_metrics) == before_output
        retired_status = client.request("/v1/status")["server"]
        assert retired_status["resources"]["listeners"] == [
            {"address": address, "waiting_for_capacity": False}
        ]
        for pool in retired_status["resources"]["pools"]:
            retained = pool["memory"]["retained"]
            if retained is not None:
                # Removing every model preserves reusable allocator addresses
                # and backing, not any model-owned physical storage.
                assert retained["reserved_bytes"] > 0, retained
                assert retained["committed_bytes"] == (
                    retained["cached_bytes"]
                    + pool["memory"]["workspace"]["committed_bytes"]
                    + pool["memory"]["storage"]["committed_bytes"]
                ), pool["memory"]
                assert retained["pending_bytes"] == retained["releasing_bytes"] == 0, (
                    retained
                )
        # Reloads reuse the device queue. Its completion thread and the shared
        # application workers survive model churn with no new IDs.
        final_threads = thread_snapshot(process)
        assert (
            final_threads["userspace"].keys() == activated_threads["userspace"].keys()
        ), (
            activated_threads,
            final_threads,
        )
        assert client.request("/healthz") == {"status": "ready"}
        print(
            json.dumps(
                {
                    "event": "dynamic_catalog_joined",
                    "models": len(declarations),
                    "workers": workers,
                    "userspace_threads": len(final_threads["userspace"]),
                    "kernel_io_workers": len(final_threads["kernel_io"]),
                    "activation_added_userspace_threads": len(
                        activated_threads["userspace"]
                    )
                    - len(initial_threads["userspace"]),
                    "added_userspace_threads": 0,
                    "completed_requests": after["completed"],
                    "outputs_verified": True,
                    "retired_counters_preserved": True,
                    "sse_model_lifetime_verified": True,
                    "thread_samples": [
                        initial_threads,
                        first_request_threads,
                        activated_threads,
                        final_threads,
                    ],
                }
            ),
            flush=True,
        )


def check_multiple_bindings(server_command, directory, catalog, connection_counts=(8,)):
    socket_path = directory / 'serve "local".sock'
    log_path = directory / "multiple-bindings.log"
    settings = directory / "configuration" / "listeners.flags"
    settings.write_text(
        "\n".join(
            [
                f"--flagfile={catalog.relative_to(directory)}",
                "--listen=127.0.0.1:0",
                f"--listen=unix:{socket_path}",
                "--workers=1",
                f"--connections={connection_counts[-1] + 64}",
                "--heartbeat_ms=0",
            ]
        )
        + "\n"
    )
    with child_server(
        [*server_command, f"--flagfile={settings.relative_to(directory)}"],
        log_path,
        cwd=directory,
    ) as (process, address):
        assert address is not None, log_path.read_text()
        client = Client(address)
        client.idle()
        expected_models = client.request("/v1/models")
        resources = client.request("/v1/status")["server"]["resources"]
        assert resources["listeners"] == [
            {"address": address, "waiting_for_capacity": False},
            {"address": "unix:" + str(socket_path), "waiting_for_capacity": False},
        ], resources
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.connect(str(socket_path))
            peer.sendall(b"GET /v1/status HTTP/1.1\r\nHost: local\r\n\r\n")
            with http.client.HTTPResponse(peer) as response:
                response.begin()
                assert response.status == 200
                unix_resources = json.loads(response.read())["server"]["resources"]
        assert unix_resources["listeners"] == resources["listeners"]
        assert unix_resources["devices"] == resources["devices"]
        for tcp_pool, unix_pool in zip(
            resources["pools"], unix_resources["pools"], strict=True
        ):
            # Atomic workspace observations may change between owner turns.
            assert {
                key: value for key, value in tcp_pool.items() if key != "memory"
            } == {key: value for key, value in unix_pool.items() if key != "memory"}
        connection = http.client.HTTPConnection("localhost")
        connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.sock.connect(str(socket_path))
            connection.request(
                "POST",
                "/v1/pools/trim",
                json.dumps({"pool": "pool", "target_bytes": 0}),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            assert response.status == 200
            trimmed = json.loads(response.read())
        finally:
            connection.close()
        assert trimmed["target_bytes"] == 0 and trimmed["pool"]["key"] == "pool", (
            trimmed
        )
        assert [
            (item["id"], item["loom"]["incarnation"])
            for item in client.request("/v1/models")["data"]
        ] == [
            (item["id"], item["loom"]["incarnation"])
            for item in expected_models["data"]
        ]
        for model in expected_models["data"]:
            name = model["id"]
            headers = {"X-Loom-Model": name}
            for target in ("/v1/requests", "/v1/sessions"):
                expected_status = (
                    501
                    if target == "/v1/sessions" and model["loom"]["kind"] != "text"
                    else 200
                )
                tcp_inventory = client.request(
                    target, headers=headers, status=expected_status
                )
                connection = http.client.HTTPConnection("localhost")
                connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    connection.sock.connect(str(socket_path))
                    connection.request("GET", target, headers=headers)
                    response = connection.getresponse()
                    assert response.status == expected_status
                    unix_inventory = json.loads(response.read())
                finally:
                    connection.close()
                # Captures are distinct owner turns; identity and empty
                # ownership agree, not the monotonic capture timestamp.
                assert {
                    key: value
                    for key, value in tcp_inventory.items()
                    if key != "time_ns"
                } == {
                    key: value
                    for key, value in unix_inventory.items()
                    if key != "time_ns"
                }, (tcp_inventory, unix_inventory)
                if expected_status == 200:
                    assert tcp_inventory["data"] == []
                    assert tcp_inventory["next_offset"] is None
        observation_connection = http.client.HTTPConnection("localhost")
        observation_connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        observation_connection.sock.connect(str(socket_path))
        connection = http.client.HTTPConnection("localhost")
        connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with telemetry_observation(observation_connection, "vectors") as observer:
            try:
                connection.sock.connect(str(socket_path))
                connection.request(
                    "POST",
                    "/v1/embeddings",
                    json.dumps(
                        {"model": "vectors", "input": ["a", "bbb"], "dimensions": 2}
                    ),
                    {"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                assert response.status == 200
                result = json.loads(response.read())
                assert [entry["embedding"] for entry in result["data"]] == [
                    [1, 1],
                    [6, 3],
                ]
                assert result["usage"]["prompt_tokens"] == 4
                observer.completed(1)
                assert observer.counters["input_tokens"] == 4, observer.counters
            finally:
                connection.close()
        # The request submitted over Unix belongs to the same model observed
        # over TCP, not a second independently constructed deployment.
        wait_counters(
            urlsplit("http://" + address),
            lambda counts: counts["completed"] == 1,
            model="vectors",
        )
        assert client.request("/v1/models") == expected_models
        check_sporadic_connections(process, client, "vectors", 1, connection_counts)
    assert not socket_path.exists()
    locators = [
        json.loads(line)
        for line in log_path.read_text().splitlines()
        if line.startswith('{"event":"ready"')
    ]
    assert [locator["address"] for locator in locators] == [
        address,
        "unix:" + str(socket_path),
    ]
    print(json.dumps({"event": "multiple_bindings_joined", "bindings": 2}), flush=True)


def run_from_command_line(*, stress=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, action="append", required=True)
    parser.add_argument("--device", default="amdgpu")
    parser.add_argument("--driver", required=True)
    parser.add_argument("--pool_backing", choices=("fixed", "elastic"), default="fixed")
    parser.add_argument("--rounds", type=int, default=1, choices=range(1, 17))
    arguments = parser.parse_args()
    server_command = [
        str(arguments.server.absolute()),
        f"--device={arguments.device}",
        f"--pool_backing={arguments.pool_backing}",
        # The scalar checkpoint occupies one native page. Match the retained
        # physical class so deactivation exercises reuse, not tail disposal.
        "--weight_slab_bytes=4096",
    ]
    with tempfile.TemporaryDirectory(prefix="loom catalog ") as temporary:
        directory = Path(temporary)
        catalog, catalog_path = prepare_catalog(arguments.fixture, directory)
        workers = 1
        if stress:
            # These process-boundary contracts each construct independent server
            # and device applications. Keep them in the explicit stress suite;
            # the per-commit path below retains one complete catalog lifetime.
            check_empty_server(
                server_command, directory, arguments.driver, arguments.pool_backing
            )
            check_startup_failures(server_command, directory, catalog)
            check_control_contracts(server_command, directory, catalog)
            check_multiple_bindings(server_command, directory, catalog_path)
            check_dynamic_catalog(
                server_command,
                directory,
                catalog,
                workers,
                copies=3,
                connection_counts=(64, 256),
            )
        with running_server(server_command, directory, catalog_path, workers) as (
            client,
            observations,
        ):
            assert client.request("/readyz") == {"status": "ready"}
            discovered = client.request("/v1/models")
            assert sorted(item["id"] for item in discovered["data"]) == sorted(
                [
                    "pixels",
                    "vectors",
                    "judge",
                    "speech",
                    "fixture-text",
                ]
            )
            check_model_lookup_errors(client)
            if stress:
                with paused_log_reader(client, arguments.rounds):
                    for iteration in range(arguments.rounds):
                        print(
                            json.dumps(
                                {
                                    "event": "catalog_stress_churn",
                                    "workers": workers,
                                    **run_round(
                                        client,
                                        iteration,
                                        observations,
                                        conversation_count=12,
                                        fork_count=3,
                                    ),
                                }
                            ),
                            flush=True,
                        )
            else:
                for iteration in range(arguments.rounds):
                    print(
                        json.dumps(
                            {
                                "event": "catalog_churn",
                                "workers": workers,
                                **run_round(client, iteration, observations),
                            }
                        ),
                        flush=True,
                    )
            check_counters(client, arguments.rounds)
            check_parameter_residency(client, arguments.pool_backing, workers)
            check_pool_trim(client, arguments.pool_backing, workers)
            check_workload_replay(client)
        print(
            json.dumps(
                {
                    "event": "catalog_joined",
                    "workers": workers,
                    "external_sources": True,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    run_from_command_line()
