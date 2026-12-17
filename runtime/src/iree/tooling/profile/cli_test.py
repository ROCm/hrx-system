# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

_TOOL_PATHS = argparse.Namespace(fixture_generator=None, iree_profile=None)


def _runfile_path(relative_path):
    workspace = os.environ.get("TEST_WORKSPACE")
    roots = [
        os.environ.get("RUNFILES_DIR"),
        os.environ.get("TEST_SRCDIR"),
        os.getcwd(),
    ]
    suffixes = ["", ".exe"] if os.name == "nt" else [""]
    for root in roots:
        if not root:
            continue
        prefixes = [root]
        if workspace:
            prefixes.insert(0, os.path.join(root, workspace))
        for prefix in prefixes:
            for suffix in suffixes:
                path = os.path.join(prefix, relative_path) + suffix
                if os.path.exists(path):
                    return path
    raise FileNotFoundError(relative_path)


def _run_checked(argv):
    completed = subprocess.run(
        argv,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        command = " ".join(argv)
        raise AssertionError(
            f"command failed: {command}\n"
            f"exit_code={completed.returncode}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return completed


def _parse_jsonl(lines):
    def reject_constant(token):
        raise ValueError(f"Invalid JSON number {token}")

    return [json.loads(line, parse_constant=reject_constant) for line in lines]


def _find_row(rows, row_type):
    for row in rows:
        if row.get("type") == row_type or row.get("record_type") == row_type:
            return row
    raise AssertionError(f"missing row type {row_type!r}: {rows!r}")


def _find_rows(rows, row_type):
    return [
        row
        for row in rows
        if row.get("type") == row_type or row.get("record_type") == row_type
    ]


def _row_type_set(rows):
    return {row.get("type", row.get("record_type")) for row in rows}


def _parse_tool_paths(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fixture-generator")
    parser.add_argument("--iree-profile")
    return parser.parse_known_args(argv)


class IreeProfileCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_generator = (
            _TOOL_PATHS.fixture_generator
            if _TOOL_PATHS.fixture_generator
            else _runfile_path(
                "runtime/src/iree/tooling/profile/test_fixture_generator"
            )
        )
        cls.iree_profile = (
            _TOOL_PATHS.iree_profile
            if _TOOL_PATHS.iree_profile
            else _runfile_path("tools/iree-profile")
        )

    def _create_profile(self, directory, *fixture_flags):
        profile_path = os.path.join(directory, "smoke.ireeprof")
        _run_checked(
            [self.fixture_generator, *fixture_flags, f"--output={profile_path}"],
        )
        return profile_path

    def _profile_jsonl(self, profile_path, command, *flags):
        report = _run_checked(
            [self.iree_profile, "--format=jsonl", *flags, command, profile_path]
        )
        return _parse_jsonl(report.stdout.splitlines())

    def _export_jsonl(self, profile_path):
        output_path = f"{profile_path}.jsonl"
        _run_checked(
            [
                self.iree_profile,
                "--format=ireeperf-jsonl",
                f"--output={output_path}",
                "export",
                profile_path,
            ]
        )
        with open(output_path, "r", encoding="utf-8") as file:
            return _parse_jsonl(file)

    def test_packed_records_at_every_byte_alignment(self):
        # The session name shifts all subsequent records by its byte length.
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory, "--session_name=x")
            statistics = self._profile_jsonl(profile_path, "statistics")
            export = self._export_jsonl(profile_path)
            for offset in range(1, 8):
                with self.subTest(offset=offset):
                    self._create_profile(directory, "--session_name=x" + "x" * offset)
                    self.assertEqual(
                        self._profile_jsonl(profile_path, "statistics"), statistics
                    )
                    self.assertEqual(self._export_jsonl(profile_path), export)

    def test_reports_fail_when_stdout_is_unwritable(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory)
            # A read-only handle rejects writes regardless of file permissions.
            with open(profile_path, "rb") as read_only:
                for args in (
                    ["--format=jsonl", "summary"],
                    ["--format=ireeperf-jsonl", "export"],
                ):
                    with self.subTest(args=args):
                        result = subprocess.run(
                            [self.iree_profile, *args, profile_path],
                            stdout=read_only,
                            stderr=subprocess.PIPE,
                            text=True,
                            check=False,
                        )
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("DATA_LOSS", result.stderr)

    def test_report_commands_load_production_sink_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory)
            summary_rows = self._profile_jsonl(profile_path, "summary")
            queue_rows = self._profile_jsonl(profile_path, "queue")
            command_rows = self._profile_jsonl(profile_path, "command")
            executable_rows = self._profile_jsonl(profile_path, "executable")
            dispatch_rows = self._profile_jsonl(profile_path, "dispatch")
            statistics_rows = self._profile_jsonl(profile_path, "statistics")
            counter_rows = self._profile_jsonl(
                profile_path, "counter", "--counter_samples"
            )

        self.assertIn("summary", _row_type_set(summary_rows))
        self.assertIn("device_summary", _row_type_set(summary_rows))
        summary = _find_row(summary_rows, "summary")
        self.assertGreater(summary["device_metric_sample_records"], 0)
        self.assertIn("queue_event", _row_type_set(queue_rows))
        self.assertIn("queue_device_event", _row_type_set(queue_rows))
        self.assertIn("host_execution_event", _row_type_set(queue_rows))
        self.assertIn("command_operation", _row_type_set(command_rows))
        self.assertIn("command_execution", _row_type_set(command_rows))
        self.assertIn("command_host_execution", _row_type_set(command_rows))
        self.assertIn(
            "executable_function_host_dispatch_group", _row_type_set(executable_rows)
        )
        self.assertIn("host_dispatch_group", _row_type_set(dispatch_rows))
        self.assertIn("statistics_summary", _row_type_set(statistics_rows))
        self.assertIn("statistics_row", _row_type_set(statistics_rows))
        counter_sample = _find_row(counter_rows, "counter_sample")
        self.assertEqual(counter_sample["values"], [0x102030405, 17])
        self.assertEqual(counter_sample["value"], 0x102030405 + 17)

    def test_producer_local_ids_are_scoped_to_their_session(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory, "--duplicate_local_ids")
            summary_rows = self._profile_jsonl(profile_path, "summary")
            command_rows = self._profile_jsonl(profile_path, "command")
            filtered_command_rows = self._profile_jsonl(
                profile_path, "command", "--id=7"
            )
            dispatch_rows = self._profile_jsonl(
                profile_path, "dispatch", "--dispatch_events"
            )
            memory_rows = self._profile_jsonl(profile_path, "memory")
            filtered_memory_rows = self._profile_jsonl(
                profile_path, "memory", "--id=31"
            )
            statistics_rows = self._profile_jsonl(profile_path, "statistics")

            export_rows = self._export_jsonl(profile_path)

        device_rows = _find_rows(summary_rows, "device_summary")
        self.assertEqual({row["session_id"] for row in device_rows}, {1, 2})
        self.assertEqual(
            {row["tick_frequency_hz"] for row in device_rows},
            {50_000_000.0, 100_000_000.0},
        )

        operations = _find_rows(command_rows, "command_operation")
        self.assertEqual({row["session_id"] for row in operations}, {1, 2})
        self.assertEqual({row["command_buffer_id"] for row in operations}, {7})
        filtered_operations = _find_rows(filtered_command_rows, "command_operation")
        self.assertEqual({row["session_id"] for row in filtered_operations}, {1, 2})

        dispatches = _find_rows(dispatch_rows, "dispatch_event")
        self.assertEqual({row["session_id"] for row in dispatches}, {1, 2})
        self.assertEqual({row["event_id"] for row in dispatches}, {200})

        memory_devices = _find_rows(memory_rows, "memory_device")
        self.assertEqual({row["session_id"] for row in memory_devices}, {1, 2})
        allocations = _find_rows(memory_rows, "memory_allocation")
        self.assertEqual({row["session_id"] for row in allocations}, {1, 2})
        self.assertEqual({row["allocation_id"] for row in allocations}, {31, 32})
        filtered_allocations = _find_rows(filtered_memory_rows, "memory_allocation")
        self.assertEqual({row["session_id"] for row in filtered_allocations}, {1, 2})
        self.assertEqual({row["allocation_id"] for row in filtered_allocations}, {31})

        function_rows = [
            row
            for row in statistics_rows
            if row.get("type") == "statistics_row"
            and row.get("row_type") == "dispatch_function"
        ]
        self.assertEqual({row["session_id"] for row in function_rows}, {1, 2})
        self.assertEqual(
            {row["function_name"] for row in function_rows},
            {"smoke_function", "smoke_function_second"},
        )

        schema = _find_row(export_rows, "schema")
        self.assertEqual(schema["schema_version"], 18)
        exported_functions = _find_rows(export_rows, "executable_function")
        self.assertEqual(
            {
                (row["session_id"], row["executable_id"], row["name"])
                for row in exported_functions
            },
            {
                (1, 13, "smoke_function"),
                (2, 13, "smoke_function_second"),
            },
        )

    def test_statistics_reports_aggregate_row_families(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self._profile_jsonl(self._create_profile(directory), "statistics")

        summary = _find_row(rows, "statistics_summary")
        self.assertGreater(summary["row_count"], 0)
        self.assertEqual(summary["dropped_record_count"], 0)

        row_types = {
            row["row_type"] for row in rows if row.get("type") == "statistics_row"
        }
        self.assertIn("dispatch_function", row_types)
        self.assertIn("queue_device_operation", row_types)
        self.assertIn("queue_host_operation", row_types)
        self.assertIn("host_execution_function", row_types)
        self.assertIn("memory_lifecycle", row_types)

        function_row = next(
            row
            for row in rows
            if row.get("type") == "statistics_row"
            and row.get("row_type") == "dispatch_function"
        )
        self.assertEqual(function_row["function_name"], "smoke_function")
        self.assertGreater(function_row["total_duration_ns"], 0)

    def test_queue_projection_separates_host_and_device_time(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self._profile_jsonl(self._create_profile(directory), "queue")

        queue_event = _find_row(rows, "queue_event")
        self.assertEqual(queue_event["host_time_domain"], "iree_host_time_ns")
        self.assertLessEqual(
            queue_event["host_time_ns"], queue_event["ready_host_time_ns"]
        )

        device_event = _find_row(rows, "queue_device_event")
        self.assertIn("start_tick", device_event)
        self.assertIn("end_tick", device_event)
        self.assertIn("duration_ns", device_event)

        host_event = _find_row(rows, "host_execution_event")
        self.assertEqual(host_event["host_time_domain"], "iree_host_time_ns")
        self.assertEqual(queue_event["submission_id"], device_event["submission_id"])
        self.assertEqual(queue_event["submission_id"], host_event["submission_id"])
        self.assertEqual(queue_event["op"], device_event["op"])
        self.assertEqual(queue_event["op"], host_event["op"])

    def test_command_and_dispatch_projections_join_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory)
            command_rows = self._profile_jsonl(profile_path, "command")
            dispatch_rows = self._profile_jsonl(
                profile_path, "dispatch", "--dispatch_events"
            )

        operation = _find_row(command_rows, "command_operation")
        self.assertEqual(operation["op"], "dispatch")

        execution = _find_row(command_rows, "command_execution")
        self.assertEqual(operation["command_buffer_id"], execution["command_buffer_id"])

        dispatch_event = _find_row(dispatch_rows, "dispatch_event")
        self.assertEqual(
            operation["command_buffer_id"], dispatch_event["command_buffer_id"]
        )
        self.assertEqual(operation["command_index"], dispatch_event["command_index"])
        self.assertEqual(dispatch_event["device_tick_domain"], "device_tick")
        self.assertEqual(
            dispatch_event["duration_time_domain"], "device_tick_duration_ns"
        )

        host_dispatch_event = _find_row(dispatch_rows, "host_dispatch_event")
        self.assertEqual(
            operation["command_buffer_id"], host_dispatch_event["command_buffer_id"]
        )
        self.assertEqual(
            operation["command_index"], host_dispatch_event["command_index"]
        )
        self.assertEqual(host_dispatch_event["timing_source"], "host_execution_event")
        self.assertEqual(host_dispatch_event["time_domain"], "iree_host_time_ns")
        self.assertEqual(
            host_dispatch_event["duration_time_domain"], "iree_host_duration_ns"
        )

    def test_unaligned_clock_retains_device_durations(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory, "--unaligned_device_clock")
            summary_rows = self._profile_jsonl(profile_path, "summary")
            dispatch_rows = self._profile_jsonl(
                profile_path, "dispatch", "--dispatch_events"
            )
            queue_rows = self._profile_jsonl(profile_path, "queue")
            explain_rows = self._profile_jsonl(profile_path, "explain")
            memory_rows = self._profile_jsonl(profile_path, "memory")
            statistics_rows = self._profile_jsonl(profile_path, "statistics")

            export_rows = self._export_jsonl(profile_path)

        device_summary = _find_row(summary_rows, "device_summary")
        self.assertFalse(device_summary["clock_fit_available"])
        self.assertTrue(device_summary["duration_scale_available"])
        self.assertEqual(device_summary["duration_scale_source"], "device_metadata")
        self.assertGreater(device_summary["total_dispatch_ns"], 0)

        dispatch_event = _find_row(dispatch_rows, "dispatch_event")
        self.assertFalse(dispatch_event["clock_fit_available"])
        self.assertTrue(dispatch_event["duration_scale_available"])
        self.assertEqual(dispatch_event["duration_scale_source"], "device_metadata")
        self.assertGreater(dispatch_event["duration_ns"], 0)

        queue_event = _find_row(queue_rows, "queue_device_event")
        self.assertFalse(queue_event["clock_fit_available"])
        self.assertTrue(queue_event["duration_scale_available"])
        self.assertGreater(queue_event["duration_ns"], 0)

        explain_device = _find_row(explain_rows, "explain_device")
        self.assertFalse(explain_device["clock_fit_available"])
        self.assertTrue(explain_device["duration_scale_available"])
        self.assertGreater(explain_device["active_dispatch_ns"], 0)

        memory_allocation = next(
            row
            for row in memory_rows
            if row.get("type") == "memory_allocation"
            and row["device_lifetime_available"]
        )
        self.assertTrue(memory_allocation["device_lifetime_time_ns_available"])
        self.assertEqual(
            memory_allocation["device_lifetime_duration_scale_source"],
            "device_metadata",
        )

        statistics_row = next(
            row
            for row in statistics_rows
            if row.get("type") == "statistics_row"
            and row.get("row_type") == "dispatch_function"
        )
        self.assertGreater(statistics_row["total_duration_ns"], 0)

        exported_device = _find_row(export_rows, "device")
        self.assertTrue(exported_device["timestamp_frequency_hz_present"])
        exported_dispatch = _find_row(export_rows, "dispatch_event")
        self.assertFalse(exported_dispatch["derived_time_available"])
        self.assertTrue(exported_dispatch["duration_scale_available"])
        self.assertGreater(exported_dispatch["duration_ns"], 0)

    def test_explain_uses_host_dispatch_spans_without_device_dispatches(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory, "--omit_dispatch_events")
            rows = self._profile_jsonl(profile_path, "explain")

        summary = _find_row(rows, "explain_summary")
        self.assertEqual(summary["valid_dispatches"], 0)
        self.assertGreater(summary["valid_host_dispatches"], 0)

        top_function = _find_row(rows, "explain_top_function")
        self.assertEqual(top_function["timing_source"], "host_execution_event")
        self.assertGreater(top_function["total_ns"], 0)
        self.assertGreater(top_function["total_tile_count"], 0)

        top_dispatch = _find_row(rows, "explain_top_dispatch")
        self.assertEqual(top_dispatch["timing_source"], "host_execution_event")
        self.assertGreater(top_dispatch["duration_ns"], 0)
        self.assertGreater(top_dispatch["tile_count"], 0)

    def test_export_ireeperf_jsonl_decodes_record_families(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = self._create_profile(directory)
            rows = self._export_jsonl(profile_path)

        schema = _find_row(rows, "schema")
        self.assertEqual(schema["format"], "ireeperf-jsonl")
        self.assertEqual(schema["row_key"], "record_type")

        queue_event = _find_row(rows, "queue_event")
        self.assertEqual(queue_event["host_time_domain"], "iree_host_time_ns")
        self.assertLessEqual(
            queue_event["host_time_ns"], queue_event["ready_host_time_ns"]
        )

        device_event = _find_row(rows, "queue_device_event")
        self.assertIn("derived_time_available", device_event)
        self.assertIn("duration_ns", device_event)

        relationship = _find_row(rows, "event_relationship")
        self.assertEqual(relationship["kind"], "queue_event_host_execution_event")
        self.assertEqual(relationship["source_type"], "queue_event")
        self.assertEqual(relationship["target_type"], "host_execution_event")

        counter_sample = _find_row(rows, "counter_sample")
        self.assertEqual(counter_sample["values"], [0x102030405, 17])

        metric_source = _find_row(rows, "device_metric_source")
        self.assertEqual(metric_source["device_class"], "gpu")
        self.assertEqual(metric_source["name"], "smoke.metrics")

        metric_descriptor = _find_row(rows, "device_metric_descriptor")
        self.assertIn(metric_descriptor["unit"], {"count", "millipercent"})

        metric_sample = _find_row(rows, "device_metric_sample")
        self.assertEqual(metric_sample["host_time_domain"], "iree_host_time_ns")
        self.assertEqual(len(metric_sample["values"]), 2)
        self.assertEqual(
            [(v["name"], v["value"]) for v in metric_sample["values"]],
            [
                ("activity.compute", 87500),
                ("smoke.source_specific", 1.0000000000000002),
            ],
        )

    def test_binary64_metric_values_round_trip_in_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self._export_jsonl(self._create_profile(directory))
        values = [
            sample["values"][1] for sample in _find_rows(rows, "device_metric_sample")
        ]
        finite = [0x3FF0000000000001, 0x8000000000000000, 1, 0x7FEFFFFFFFFFFFFF]
        nonfinite = [
            0x7FF0000000000000,
            0xFFF0000000000000,
            0x7FF0000000000042,
            0xFFF8000000000017,
        ]
        self.assertEqual([v["value_bits"] for v in values], finite + nonfinite)
        for metric in values:
            bits = metric["value_bits"]
            with self.subTest(bits=hex(bits)):
                self.assertEqual(metric["value_kind"], "f64")
                if bits in finite:
                    self.assertEqual(
                        struct.pack(">d", metric["value"]), struct.pack(">Q", bits)
                    )
                else:
                    self.assertIsNone(metric["value"])


if __name__ == "__main__":
    _TOOL_PATHS, remaining_argv = _parse_tool_paths(sys.argv[1:])
    unittest.main(argv=[sys.argv[0], *remaining_argv])
