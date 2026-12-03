# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
        end, r = playback.play(events, 0, 100)
        self.assertEqual(
            (r["startup_ms"], r["played_ms"], r["stalls_ms"]), (130, 190, [20])
        )
        self.assertEqual((r["gap_free_start_ms"], end), (150, 340_000_000))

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

        with patch.object(speech, "request_body", render):
            records, cursors = speech_benchmark.read_document(
                workload.origin("http://localhost"), plan, args
            )
        self.assertCountEqual(
            observed, [json.loads(plan[i].body)["input"] for i in (0, 1, 4, 5)]
        )
        self.assertEqual(
            [c["id"] for c in cursors], ["paragraph-3", "paragraph-7", "paragraph-8"]
        )
        self.assertEqual([c["prefetched"] for c in cursors], [False, False, True])
        self.assertEqual([c["played_ms"] for c in cursors], [1, 2, 2])
        self.assertEqual(len(records), 4)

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
