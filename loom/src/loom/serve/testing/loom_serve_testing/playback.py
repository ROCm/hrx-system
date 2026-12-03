# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A 1× audio playhead driven by live or previously recorded PCM arrivals."""

from typing import NamedTuple

from loom_serve_testing.speech import Chunk


class End(NamedTuple):
    # Receipt of the terminal event lets even a short final clip start playback.
    received_ns: int


def recorded_events(record):
    """Replay frame receipts on the benchmark-relative clock."""
    audio = record["audio"]
    for arrival, count in zip(
        record["output_chunk_ms"], audio["chunk_frames"], strict=True
    ):
        yield Chunk(
            round((record["started_ms"] + arrival) * 1e6), count, audio["sample_rate"]
        )
    yield End(round(record["completed_ms"] * 1e6))


def play(
    events,
    wanted_ns,
    preroll_ms,
    *,
    selectable_ns=None,
    stop_after_ms=None,
    on_buffered_until=None,
):
    """Play up to a media position, buffering the requested duration at startup.

    Wall time spent stalled does not advance the media cursor. A seek inside a
    block consumes only the prefix and leaves the rest of the source independent.
    Returning the next due time lets a document carry one playhead across tracks.
    A live observer can use the time the received audio would run out to
    decide when to submit background work.
    """
    started = None
    frames = 0
    stop_frame = None
    buffered_at_cursor = 0
    rate = 0
    stalls = []
    stalled_ns = 0
    # An end marker can arrive after the previous paragraph has audibly
    # drained. The next paragraph is due then, but cannot yet be selected.
    earliest = wanted_ns if selectable_ns is None else max(wanted_ns, selectable_ns)
    gap_free = earliest
    for event in events:
        arrival = event.received_ns
        if isinstance(event, End):
            if not frames:
                raise ValueError("playback received no audio")
            if stop_frame is not None and frames < stop_frame:
                raise ValueError("requested seek falls beyond the paragraph")
            if started is None:
                started = max(earliest, arrival)
            break
        if not rate:
            rate = event.sample_rate
            if stop_after_ms is not None:
                stop_frame = (stop_after_ms * rate + 999) // 1000
        duration_ns = frames * 1_000_000_000 // rate
        if stop_frame is None or frames < stop_frame:
            gap_free = max(gap_free, arrival - duration_ns)
        if started is not None:
            gap = arrival - (started + duration_ns + stalled_ns)
            if gap > 0:
                stalls.append(gap / 1e6)
                stalled_ns += gap
        frames += event.frames
        if arrival <= wanted_ns:
            buffered_at_cursor = frames
        if started is None and frames * 1000 >= preroll_ms * rate:
            started = max(earliest, arrival)
        if started is not None and on_buffered_until is not None:
            on_buffered_until(started + frames * 1_000_000_000 // rate + stalled_ns)
        if started is not None and stop_frame is not None and frames >= stop_frame:
            break
    else:
        raise ValueError("missing end of speech stream")
    if stop_frame is not None:
        frames = stop_frame
    end = started + frames * 1_000_000_000 // rate + stalled_ns
    return end, {
        "startup_ms": (started - wanted_ns) / 1e6,
        "buffered_at_cursor_ms": min(buffered_at_cursor, frames) * 1000 / rate,
        "gap_free_start_ms": (gap_free - wanted_ns) / 1e6,
        "stalls_ms": stalls,
        "played_frames": frames,
        "played_ms": frames * 1000 / rate,
    }
