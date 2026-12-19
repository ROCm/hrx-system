# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Checks GPU access reports and serving behavior with both backing policies."""

import argparse
import contextlib
import json
import tempfile
from pathlib import Path

from catalog_test_util import Client, prepare_catalog
from loom_serve_testing.http_harness import running_server


@contextlib.contextmanager
def registered(server, options, model, log):
    with running_server(
        [str(server), "--listen=127.0.0.1:0", "--model_capacity=1", *options], log
    ) as (_, address):
        assert address, log.read_text()
        client = Client(address)
        client.request(
            "/v1/models/register", {**model, "admission": "drained"}, status=202
        )
        client.activate(model["name"])
        client.request("/v1/models/undrain", {"model": model["name"]})
        yield client


def infer(server, options, model, log, status=200):
    with registered(server, options, model, log) as client:
        result = client.request(
            "/v1/embeddings",
            {"model": model["name"], "input": ["a"], "dimensions": 2},
            status=status,
        )
        if status == 200:
            assert result["data"][0]["embedding"] == [1, 1], result
        else:
            # Device addresses and source paths belong only in the server log.
            assert result == {
                "error": {"type": "loom_execution_error", "message": "ABORTED"}
            }, result
    return log.read_text()


def check_report(diagnostics, source, line):
    assert diagnostics.count("type=asan_report") == 1, diagnostics
    assert "asan: write access of 4 bytes" in diagnostics, diagnostics
    assert f"{source.name}:{line}:" in diagnostics, diagnostics


def check_sparse_text(server, fixture, directory):
    catalog, _ = prepare_catalog([fixture], directory)
    model = catalog["models"][0]
    model["definition"].update(draft_depth=3, cache_target_bytes=262144)
    selector = {"model": model["name"]}
    root = [{"role": "user", "content": "abxa"}]
    options = [
        "--device=amdgpu:?asan_report_policy=fail-device",
        "--sanitizer=asan",
        "--memory_bytes=64mib",
        "--weight_slab_bytes=2mib",
        "--state_slab_bytes=64kib",
    ]
    log = directory / "text.log"
    with registered(server, options, model, log) as client:
        seed = client.text("root", root, 2)
        assert seed["text"] == "bx", seed
        pin = client.checkpoint("prefix", "POST", "root", status=201)
        assert pin["position"] == 5, pin
        client.request("/v1/models/drain", selector)
        client.request("/v1/models/deactivate", selector, status=202)
        while True:
            state = client.request("/v1/status")["data"][0]["loom"]
            assert "error" not in state, state
            if state["parameter_operation"] == "idle":
                assert not state["parameters"]["primary"]["active"], state
                break
        client.activate(model["name"])
        client.request("/v1/models/undrain", selector)
        history = root + [
            {"role": "assistant", "content": seed["text"]},
            {"role": "user", "content": "xx"},
        ]
        fork = client.text("fork", history, 4, "prefix")
        assert fork["text"] == "ab", fork
        assert fork["usage"]["prompt_tokens_details"]["cached_tokens"] == 5, fork
    assert "type=asan_report" not in log.read_text(), log.read_text()

    # The first turn backs the start of the history plane and the private
    # recurrent state after it. Inspect the hole halfway to the writer.
    # An explicit check never loads or stores an unbacked application byte.
    source = next(
        Path(model["base_directory"]) / name
        for name in model["definition"]["sources"]
        if Path(name).name == "advance.loom"
    )
    program = source.read_text()
    marker = "  view.store %final_h, %write_state[0] : i32, view<1xi32>"
    assert program.count(marker) == 1
    program = program.replace(
        marker,
        marker
        + """
  %two_u64 = scalar.constant 2 : i64
  %middle = scalar.divui %writer_bound, %two_u64 : i64
  %hole = index.cast %middle : i64 to offset
  %probe_global = buffer.assume.memory_space<global> %arena : buffer
  %probe = buffer.view %probe_global[%hole] : buffer -> view<1xi32>
  sanitizer.assert.access<write> %probe[%c0] : view<1xi32>""",
    )
    source.write_text(program)
    line = program[: program.index("sanitizer.assert.access")].count("\n") + 1
    log = directory / "hole.log"
    with registered(server, options, model, log) as client:
        result = client.request(
            "/v1/chat/completions",
            {**selector, "messages": root, "stream": False, "max_tokens": 2},
            status=503,
        )
        assert result == {
            "error": {
                "message": "Model became unavailable.",
                "code": "ABORTED",
                "type": "loom_model_error",
            }
        }, result
    check_report(log.read_text(), source, line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.fixture.read_text())
    model["base_directory"] = str(args.fixture.absolute().parent)
    definition = model["definition"]
    definition["options"]["batch_units"] = 2

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        source = directory / "checked.loom"
        program = (args.fixture.parent / "embed.loom").read_text()
        # The one live row writes four floats to a 16-byte-aligned allocation.
        # The unused fourth float lands in a physically backed right redzone.
        length = "%length = index.scale %units, %c16 : index, offset -> offset"
        assert program.count(length) == 1
        source.write_text(
            program.replace(length, "%length = index.constant 12 : offset")
        )
        definition["sources"][definition["sources"].index("embed.loom")] = str(source)
        last_store = "view.store %cohort_f32"
        assert program.count(last_store) == 1
        line = program[: program.index(last_store)].count("\n") + 1

        device_file = directory / "devices.json"
        device_file.write_text(
            json.dumps(
                {
                    "devices": {"gpu": {"uri": "amdgpu"}},
                    "pools": {"pool": {"devices": ["gpu"], "pool_backing": "fixed"}},
                }
            )
        )
        checked = infer(
            args.server,
            [
                f"--devices={device_file}",
                "--sanitizer=access|ubsan|tsan",
                "--sanitizer-reporting=report-only",
            ],
            model,
            directory / "checked.log",
        )
        provisioned = infer(
            args.server,
            ["--device=amdgpu:?asan", "--pool_backing=fixed"],
            model,
            directory / "provisioned.log",
        )
        assert "type=asan_report" not in provisioned, provisioned
        check_report(checked, source, line)
        elastic = infer(
            args.server,
            ["--device=amdgpu", "--sanitizer=asan"],
            model,
            directory / "elastic.log",
        )
        check_report(elastic, source, line)
        for backing in ("fixed", "elastic"):
            failed = infer(
                args.server,
                [
                    "--device=amdgpu:?asan_report_policy=fail-device",
                    f"--pool_backing={backing}",
                    "--sanitizer=asan",
                ],
                model,
                directory / f"failed-{backing}.log",
                status=500,
            )
            check_report(failed, source, line)

        # Restore the full allocation and violate a value assumption on the
        # unused fourth result. Token "a" has ID zero. This check needs only
        # feedback.
        source.write_text(
            program.replace(
                last_store,
                "%token = scalar.assume %first_id [range(%first_id, 1, 2)] : i32\n"
                "    %token_f32 = scalar.uitofp %token : i32 to f32\n"
                "    view.store %token_f32",
            )
        )
        values = infer(
            args.server,
            ["--device=amdgpu", "--sanitizer=value", "--pool_backing=elastic"],
            model,
            directory / "values.log",
        )
        assert values.count("type=ubsan_report") == 1, values
        assert "ubsan: check=assertion" in values, values
        assert f"{source.name}:{line}:" in values, values
        check_sparse_text(args.server, args.text, directory)


if __name__ == "__main__":
    main()
