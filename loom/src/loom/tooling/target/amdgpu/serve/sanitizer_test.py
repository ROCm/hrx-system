# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Checks compiler-inserted GPU reports from a dynamically registered model."""

import argparse
import json
import tempfile
from pathlib import Path

from catalog_test_util import Client
from loom_serve_testing.http_harness import running_server


def infer(server, options, model, log, status=200):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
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
        failed = infer(
            args.server,
            [
                "--device=amdgpu:?asan_report_policy=fail-device",
                "--pool_backing=fixed",
                "--sanitizer=asan",
            ],
            model,
            directory / "failed.log",
            status=500,
        )
        for diagnostics in (checked, failed):
            assert diagnostics.count("type=asan_report") == 1, diagnostics
            assert "asan: write access of 4 bytes" in diagnostics, diagnostics
            assert f"{source.name}:{line}:" in diagnostics, diagnostics

        # Restore the full allocation and violate a value assumption on the
        # unused fourth result. Token "a" has ID zero. This check needs only
        # feedback, so the pool can keep its ordinary elastic backing.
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


if __name__ == "__main__":
    main()
