# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercises benchmark execution contracts through the public CLI."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from loom.reporting.compile_report import parse_compile_report
from loom.reporting.compile_report_view import (
    build_compile_report_show,
    format_compile_report_show_text,
)

TOOL = Path(sys.argv.pop(1)).resolve()
SCENARIO_SOURCE = Path(sys.argv.pop(1)).resolve()
COMMAND_SOURCE = Path(sys.argv.pop(1)).resolve()
SEQUENCE_SOURCE = Path(sys.argv.pop(1)).resolve()
HOST_VALUES_SOURCE = Path(sys.argv.pop(1)).resolve()
REUSED_PRODUCTS_SOURCE = Path(sys.argv.pop(1)).resolve()
CAPTURE_SOURCE = Path(sys.argv.pop(1)).resolve()


class BenchmarkExecutionTest(unittest.TestCase):
    def run_tool(
        self, source: Path, *arguments: str
    ) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "results.jsonl"
            result = subprocess.run(
                [
                    str(TOOL),
                    str(source),
                    "--device=task",
                    *arguments,
                    "--iterations=1",
                    "--warmup-iterations=0",
                    "--min-time-ms=0",
                    "--warmup-time-ms=0",
                    "--max-batches=1",
                    "--output-format=jsonl",
                    f"--output={output_path}",
                ],
                capture_output=True,
                text=True,
            )
            rows = []
            if output_path.exists():
                rows = [
                    json.loads(line) for line in output_path.read_text().splitlines()
                ]
            return result, rows

    def run_comparison(
        self, candidate: str
    ) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
        return self.run_tool(
            SCENARIO_SOURCE,
            f"--compare=@scenario_benchmark_baseline_throughput,@{candidate}",
            "--sample=2",
            "--repetitions=1",
            "--interleave=ABABA",
            "--batch-size=1",
            "--input-ring-count=2",
        )

    def test_captures_are_written_only_in_the_correctness_phase(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for correctness in (False, True):
                with self.subTest(correctness=correctness):
                    result, rows = self.run_tool(
                        CAPTURE_SOURCE,
                        f"--scenario-correctness={str(correctness).lower()}",
                        f"--file-output-root={root}",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(any(row["row"] == "benchmark" for row in rows))
                    expected = (
                        {
                            Path("scenario-capture/configuration-0/trial-0-0")
                            / side
                            / "value.npy"
                            for side in ("actual", "expected")
                        }
                        if correctness
                        else set()
                    )
                    self.assertEqual(
                        {path.relative_to(root) for path in root.rglob("*.npy")},
                        expected,
                    )
                    for path in expected:
                        self.assertEqual(
                            (root / path).read_bytes()[-4:], b"\x2a\x00\x00\x00"
                        )

    def test_reused_products_keep_trial_values_and_layouts(self):
        result, rows = self.run_tool(
            REUSED_PRODUCTS_SOURCE,
            "--scenario-correctness=true",
            "--input-ring-count=2",
            "--batch-size=2",
            "--profile-final-batch=true",
            "--profile-data=dispatch-events",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        results = {
            (value["benchmark"], value["trial_index"]): value
            for row in rows
            if row["row"] == "benchmark"
            for value in (row["benchmark_result"],)
        }
        self.assertEqual(
            set(results),
            {
                (f"reused_{kind}_latency", trial)
                for kind in ("function", "kernel", "command")
                for trial in (0, 1)
            },
        )
        for (benchmark, trial), value in results.items():
            self.assertEqual(value["state"], "ok")
            self.assertEqual(value["correctness"]["state"], "passed")
            self.assertEqual(value["correctness"]["sample_count"], 1)
            self.assertEqual(value["correctness"]["failed_sample_count"], 0)
            dispatch_count = 2 if benchmark == "reused_command_latency" else 1
            self.assertEqual(
                value["measurement"]["physical_dispatches_per_logical_operation"],
                dispatch_count,
            )
            if benchmark != "reused_function_latency":
                self.assertEqual(
                    value["data_cache"]["binding_set_bytes"], 4 if trial == 0 else 12
                )

    def test_equivalent_scenarios_share_one_interleaved_schedule(self):
        result, rows = self.run_comparison("scenario_benchmark_candidate_throughput")
        self.assertEqual(result.returncode, 0, result.stderr)

        repetitions = [row for row in rows if row["row"] == "benchmark.repetition"]
        self.assertEqual(
            [(row["schedule_token"], row["candidate_id"]) for row in repetitions],
            [("A", "c0"), ("B", "c1"), ("A", "c0")],
        )
        for row in repetitions:
            self.assertEqual(row["benchmark_sample_index"], 2)
            self.assertEqual(row["configuration_ordinal"], 0)
            self.assertEqual(row["trial_index"], 0)
            self.assertEqual(row["trial_ordinal"], 2)
            cache = row["benchmark_result"]["data_cache"]
            self.assertEqual(cache["binding_count"], 2)
            self.assertEqual(cache["binding_ring_count"], 2)
            self.assertEqual(cache["binding_ring_bytes"], 64)
            self.assertEqual(cache["binding_range_count"], 1)
            self.assertEqual(cache["binding_range_set_bytes"], 20)
            self.assertEqual(cache["binding_range_ring_bytes"], 40)
            self.assertEqual(cache["materialized_storage_count"], 1)
            self.assertEqual(cache["materialized_storage_set_bytes"], 32)
            self.assertEqual(cache["materialized_storage_ring_bytes"], 64)

        comparisons = [row for row in rows if row["row"] == "comparison"]
        self.assertEqual(len(comparisons), 1)
        self.assertEqual(comparisons[0]["method"], "ABABA")
        self.assertEqual(comparisons[0]["baseline_repetition_count"], 2)
        self.assertEqual(comparisons[0]["candidate_repetition_count"], 1)

    def test_different_materialized_values_are_rejected_before_timing(self):
        result, rows = self.run_comparison("scenario_benchmark_mismatch_throughput")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("value 0 buffer contents differ", result.stderr)
        self.assertIn(
            "comparison candidate `scenario_benchmark_mismatch_throughput` "
            "materialized trial does not match baseline "
            "`scenario_benchmark_baseline_throughput`",
            result.stderr,
        )
        self.assertFalse(any(row["row"] == "benchmark.repetition" for row in rows))

    def test_sequence_ring_counts_unique_reachable_ranges(self):
        result, rows = self.run_tool(
            SEQUENCE_SOURCE,
            "--benchmark=@shared_sequence_throughput",
            "--measure=dispatch_complete",
            "--input-ring-min-bytes=25",
            "--batch-size=4",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        benchmark_rows = [row for row in rows if row["row"] == "benchmark"]
        self.assertEqual(len(benchmark_rows), 1)
        benchmark_result = benchmark_rows[0]["benchmark_result"]
        self.assertEqual(benchmark_result["state"], "ok")
        self.assertEqual(benchmark_result["correctness"]["sample_count"], 1)
        self.assertEqual(benchmark_result["correctness"]["failed_sample_count"], 0)

        cache = benchmark_result["data_cache"]
        self.assertEqual(cache["binding_count"], 4)
        self.assertEqual(cache["binding_ring_count"], 3)
        self.assertEqual(cache["binding_set_bytes"], 16)
        self.assertEqual(cache["binding_ring_bytes"], 48)
        self.assertEqual(cache["binding_range_count"], 3)
        self.assertEqual(cache["binding_range_set_bytes"], 12)
        self.assertEqual(cache["binding_range_ring_bytes"], 36)
        self.assertEqual(cache["materialized_storage_count"], 3)
        self.assertEqual(cache["materialized_storage_set_bytes"], 32)
        self.assertEqual(cache["materialized_storage_ring_bytes"], 96)
        self.assertTrue(cache["ring_byte_target_met"])

    def test_dispatch_materialization_executes_host_value_prefixes(self):
        result, rows = self.run_tool(
            HOST_VALUES_SOURCE,
            "--measure=dispatch_complete",
            "--input-ring-count=2",
            "--batch-size=1",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        benchmark_results = {
            row["benchmark_result"]["benchmark"]: row["benchmark_result"]
            for row in rows
            if row["row"] == "benchmark"
        }
        self.assertEqual(
            set(benchmark_results),
            {
                "single_host_value_throughput",
                "sequence_host_value_throughput",
            },
        )
        for benchmark_result in benchmark_results.values():
            self.assertEqual(benchmark_result["state"], "ok")
            self.assertEqual(benchmark_result["correctness"]["sample_count"], 1)
            self.assertEqual(benchmark_result["correctness"]["failed_sample_count"], 0)
            self.assertEqual(benchmark_result["data_cache"]["binding_ring_count"], 2)

        single_result = benchmark_results["single_host_value_throughput"]
        self.assertEqual(single_result["data_cache"]["binding_count"], 1)
        self.assertEqual(
            single_result["measurement"]["physical_dispatches_per_batch"], 1
        )

        sequence_result = benchmark_results["sequence_host_value_throughput"]
        self.assertEqual(sequence_result["data_cache"]["binding_count"], 2)
        self.assertEqual(
            sequence_result["measurement"]["physical_dispatches_per_batch"], 2
        )

    def test_scenario_result_binding_contributes_to_reachable_ranges(self):
        result, rows = self.run_tool(
            SCENARIO_SOURCE,
            "--benchmark=@scenario_argument_free_results_throughput",
            "--sample=1",
            "--input-ring-min-bytes=25",
            "--batch-size=2",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        benchmark_rows = [row for row in rows if row["row"] == "benchmark"]
        self.assertEqual(len(benchmark_rows), 1)
        benchmark_result = benchmark_rows[0]["benchmark_result"]
        self.assertEqual(benchmark_result["state"], "ok")

        cache = benchmark_result["data_cache"]
        self.assertEqual(cache["binding_count"], 1)
        self.assertEqual(cache["binding_ring_count"], 2)
        self.assertEqual(cache["binding_set_bytes"], 16)
        self.assertEqual(cache["binding_ring_bytes"], 32)
        self.assertEqual(cache["binding_range_count"], 1)
        self.assertEqual(cache["binding_range_set_bytes"], 16)
        self.assertEqual(cache["binding_range_ring_bytes"], 32)
        self.assertEqual(cache["materialized_storage_count"], 0)
        self.assertEqual(cache["materialized_storage_set_bytes"], 0)
        self.assertEqual(cache["materialized_storage_ring_bytes"], 0)
        self.assertTrue(cache["ring_byte_target_met"])

    def test_command_reports_reach_debug_bundles_and_reader(self):
        for mode in ("none", "summary", "details"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                result, rows = self.run_tool(
                    COMMAND_SOURCE,
                    "--benchmark=@dependent_stage_values_throughput",
                    "--sample=5",
                    "--input-ring-count=1",
                    "--batch-size=1",
                    f"--artifact-bundle-dir={directory}",
                    "--artifact-bundle-policy=debug",
                    f"--compile-report={mode}",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                reports = [
                    json.loads(path.read_text())
                    for path in (Path(directory) / "compile_reports").glob("*")
                ]
                if mode == "none":
                    self.assertEqual(reports, [])
                    continue
                self.assertTrue(reports)
                self.assertTrue(
                    all(report["kind"] == "loom.compile_report" for report in reports)
                )
                command_reports = [
                    report for report in reports if "command_programs" in report
                ]
                self.assertEqual(len(command_reports), 1)
                native_reports = [
                    report for report in reports if report.get("target_family") == "x86"
                ]
                self.assertEqual(len(native_reports), 3)
                self.assertEqual(
                    {
                        entry["source_function"]
                        for report in native_reports
                        for entry in report["entries"]["rows"]
                    },
                    {
                        "add_stage_bias",
                        "scale_stage_values",
                        "copy_stage_values",
                        "iree_hal_executable_library_query",
                    },
                )
                view = build_compile_report_show(
                    parse_compile_report(command_reports[0])
                )
                self.assertEqual(view["commands"]["count"], 1)
                plan = view["commands"]["rows"][0]
                benchmark = next(
                    row["benchmark_result"] for row in rows if row["row"] == "benchmark"
                )
                self.assertEqual(
                    plan["command_count"],
                    benchmark["measurement"][
                        "physical_dispatches_per_logical_operation"
                    ],
                )
                self.assertEqual(plan["command_count"], 5)
                self.assertEqual(plan["barrier_before_count"], 4)
                self.assertEqual(plan["transient"]["required_byte_length"], 64)
                self.assertEqual(plan["parameter_count"], 1)
                text = format_compile_report_show_text(view)
                if mode == "summary":
                    self.assertNotIn("commands", plan)
                    self.assertIn("command and placement details: not collected", text)
                    continue
                self.assertEqual(
                    [command["entry"] for command in plan["commands"]],
                    [
                        "add_stage_bias",
                        "scale_stage_values",
                        "scale_stage_values",
                        "scale_stage_values",
                        "copy_stage_values",
                    ],
                )
                self.assertEqual(
                    [command["barrier_before"] for command in plan["commands"]],
                    [False, True, True, True, True],
                )
                for command in plan["commands"][1:]:
                    self.assertEqual(command["source_domain"], "dispatch")
                    self.assertEqual(command["target_domain"], "dispatch")
                self.assertEqual(
                    [command["workgroups"] for command in plan["commands"]],
                    [[1, 1, 1]] * 5,
                )
                self.assertEqual(
                    [command["argument_count"] for command in plan["commands"]],
                    [3, 1, 1, 1, 2],
                )
                self.assertEqual(plan["parameters"][0]["key"], "bias")
                self.assertEqual(plan["parameters"][0]["byte_length"], 4)
                self.assertIn("@copy_stage_values", text)

    def test_command_scenario_replays_complete_programs(self):
        result, rows = self.run_tool(
            COMMAND_SOURCE,
            "--benchmark=@dependent_stage_values_throughput",
            "--sample=5",
            "--input-ring-count=2",
            "--batch-size=4",
            "--profile-final-batch=true",
            "--profile-data=dispatch-events",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        benchmark_rows = [row for row in rows if row["row"] == "benchmark"]
        self.assertEqual(len(benchmark_rows), 1)
        benchmark_result = benchmark_rows[0]["benchmark_result"]
        self.assertEqual(benchmark_result["state"], "ok")
        self.assertEqual(benchmark_result["configuration_ordinal"], 2)
        self.assertEqual(benchmark_result["trial_ordinal"], 1)

        measurement = benchmark_result["measurement"]
        self.assertEqual(measurement["logical_operations_per_batch"], 4)
        self.assertEqual(measurement["physical_dispatches_per_batch"], 20)
        self.assertEqual(measurement["physical_dispatches_per_logical_operation"], 5)

        cache = benchmark_result["data_cache"]
        self.assertEqual(cache["binding_count"], 3)
        self.assertEqual(cache["binding_ring_count"], 2)
        self.assertEqual(cache["command_buffer_ring_count"], 2)
        self.assertEqual(cache["binding_set_bytes"], 384)
        self.assertEqual(cache["binding_ring_bytes"], 768)
        self.assertEqual(cache["materialized_storage_count"], 3)
        self.assertEqual(cache["materialized_storage_ring_bytes"], 1504)


if __name__ == "__main__":
    unittest.main()
