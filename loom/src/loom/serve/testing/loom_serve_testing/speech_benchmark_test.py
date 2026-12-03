# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import queue
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from loom_serve_testing import playback, speech, speech_benchmark, workload


def block(ms, frames):
    return speech.Chunk(ms * 1_000_000, frames, 1000)


def options(scenario):
    return SimpleNamespace(
        scenario=scenario,
        model="speech",
        voice=None,
        return_take=False,
        arrival_seed=17,
        turns=4,
        mean_interval_ms=8000,
        concurrency=8,
        preroll_ms=150,
        lookahead=1,
        prefetch_buffer_ms=0,
        document=None,
        start_paragraph=3,
        seek_to=7,
        seek_after_ms=1,
    )


class PlaybackTest(unittest.TestCase):
    def test_buffer_start_and_stall_follow_media_time(self):
        events = [
            block(100, 50),
            block(130, 60),
            block(260, 80),
            playback.End(310_000_000),
        ]
        buffered = []
        end, r = playback.play(events, 0, 100, on_buffered_until=buffered.append)
        self.assertEqual(
            (r["startup_ms"], r["played_ms"], r["stalls_ms"]), (130, 190, [20])
        )
        self.assertEqual((r["gap_free_start_ms"], end), (150, 340_000_000))
        self.assertEqual(buffered, [240_000_000, 340_000_000])

    def test_short_final_and_seek_into_a_prefetched_block(self):
        end, r = playback.play([block(20, 40), playback.End(50_000_000)], 0, 150)
        self.assertEqual((r["startup_ms"], end), (50, 90_000_000))
        end, r = playback.play(
            [block(10, 40), playback.End(50_000_000)],
            90_000_000,
            0,
            selectable_ns=120_000_000,
        )
        self.assertEqual((r["startup_ms"], end), (30, 160_000_000))
        end, r = playback.play(
            [block(10, 40), block(30, 80)], 200_000_000, 0, stop_after_ms=65
        )
        self.assertEqual(
            (r["buffered_at_cursor_ms"], r["played_ms"], r["startup_ms"], end),
            (65, 65, 0, 265_000_000),
        )
        with self.assertRaisesRegex(ValueError, "beyond"):
            playback.play([block(0, 40), playback.End(0)], 0, 0, stop_after_ms=100)

    def test_seek_inside_initial_preroll_still_waits_for_playback(self):
        end, r = playback.play(
            [block(10, 40), block(70, 120)], 0, 150, stop_after_ms=35
        )
        self.assertEqual((r["startup_ms"], r["played_ms"], end), (70, 35, 105_000_000))
        end, r = playback.play(
            [block(10, 40), playback.End(90_000_000)], 0, 150, stop_after_ms=35
        )
        self.assertEqual((r["startup_ms"], end), (90, 125_000_000))

    def test_prefetch_remains_live_until_the_seek_is_heard(self):
        # One second of samples has already arrived. While the first second
        # plays, later samples or a completed short clip can still open the
        # window. At the seek the destination takes priority over further work.
        for name, times_ms, events, buffered_ms, ended in (
            (
                "reached reserve",
                [400, 450, 450, 600],
                [block(450, 200), block(600, 500)],
                [1200, 1700],
                False,
            ),
            ("seek during wait", [400, 1000], [block(1000, 500)], [], False),
            ("stream still open", [400], [queue.Empty()], [], False),
            ("short stream ended", [400, 550], [None], [], True),
            ("end after seek", [400, 1100], [None], [], False),
        ):
            with (
                self.subTest(name=name),
                patch.object(speech_benchmark, "time") as clock,
            ):
                clock.perf_counter_ns.side_effect = [ms * 1_000_000 for ms in times_ms]
                blocks = Mock()
                blocks.get.side_effect = events
                observed = []
                complete = Mock()

                def buffered(until):
                    observed.append(until // 1_000_000)
                    return until >= 1_500_000_000

                speech_benchmark._prefetch_before_seek(
                    blocks, 1_000_000_000, 1_000_000_000, buffered, complete
                )
                self.assertEqual(observed, buffered_ms)
                self.assertEqual(complete.called, ended)
                self.assertEqual(blocks.get.call_args_list[0].kwargs["timeout"], 0.6)

    def test_audition_varies_lines_without_staggering_or_losing_the_voice(self):
        args = options("audition")
        args.voice = "reader"
        args.return_take = True
        with tempfile.TemporaryDirectory() as directory:
            args.document = Path(directory) / "lines.txt"
            args.document.write_text(
                "[warmly] Hello.\n\nA much longer line for the same actor.\n",
                encoding="utf-8",
            )
            plan = speech_benchmark.requests(args)
            self.assertEqual([r.delay_ns for r in plan], [0, 0])
            self.assertEqual([r.identity for r in plan], ["take-1", "take-2"])
            bodies = [json.loads(r.body) for r in plan]
            self.assertEqual(
                [b["input"] for b in bodies],
                ["[warmly] Hello.", "A much longer line for the same actor."],
            )
            self.assertEqual([b["seed"] for b in bodies], [7, 8])
            self.assertTrue(
                all(b["voice"] == "reader" and b["return_take"] for b in bodies)
            )
            args.document.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no lines"):
                speech_benchmark.requests(args)

    def test_random_arrivals_preserve_utterances_and_sampling_seeds(self):
        args = options("assistants")
        first = speech_benchmark.requests(args)
        self.assertEqual(first, speech_benchmark.requests(args))
        args.arrival_seed = 29
        other = speech_benchmark.requests(args)
        self.assertEqual([r.body for r in first], [r.body for r in other])
        self.assertNotEqual([r.delay_ns for r in first], [r.delay_ns for r in other])

    def test_reader_promotes_the_original_stream_and_seeks_once(self):
        args = options("seek")
        plan = speech_benchmark.requests(args)
        observed = []

        def render(address, body, headers, *, on_chunk):
            observed.append(body["input"])
            now = time.perf_counter_ns()
            chunk = speech.Chunk(now, 48, 24000)
            on_chunk(chunk)
            return dict(
                started_ns=now,
                completed_ns=now,
                frames=48,
                channels=1,
                chunks=[chunk],
                pcm_sha256="pcm",
                take_sha256=None,
            )

        # Each clip finishes before the startup preroll. An immediate window
        # and one released by the end marker both submit the same paragraphs.
        submitted = (0, 1, 4, 5)
        for reserve in (0, 100):
            with (
                self.subTest(reserve=reserve),
                patch.object(speech, "request_body", render),
            ):
                observed.clear()
                args.prefetch_buffer_ms = reserve
                records, cursors = speech_benchmark.read_document(
                    workload.origin("http://localhost"), plan, args
                )
                self.assertCountEqual(
                    observed, [json.loads(plan[i].body)["input"] for i in submitted]
                )
                self.assertEqual(
                    [c["id"] for c in cursors],
                    ["paragraph-3", "paragraph-7", "paragraph-8"],
                )
                self.assertEqual(
                    [c["prefetched"] for c in cursors], [False, False, True]
                )
                self.assertEqual([c["played_ms"] for c in cursors], [1, 2, 2])
                self.assertEqual(len(records), len(submitted))

    def test_failed_prefetch_wakes_the_reader(self):
        args = options("reader")
        with patch.object(
            speech, "request_body", side_effect=RuntimeError("failed stream")
        ):
            with self.assertRaisesRegex(RuntimeError, "paragraph-3.*failed stream"):
                speech_benchmark.read_document(
                    workload.origin("http://localhost"),
                    speech_benchmark.requests(args),
                    args,
                )


if __name__ == "__main__":
    unittest.main()
