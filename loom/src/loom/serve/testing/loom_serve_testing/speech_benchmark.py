# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Replay listening workloads against a running speech service."""

import argparse
import json
import queue
import random
import re
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

from loom_serve_testing import playback, workload

# Each assistant answers independently. The corpus mixes confirmations with
# longer replies and keeps the generated words fixed when arrival timing changes.
REPLIES = (
    (
        "The kitchen lights are on.",
        "There are two trains left tonight. The earlier one leaves at nine.",
        "Your timer is set.",
        "Rain is likely this afternoon. Take a jacket if you walk home.",
    ),
    (
        "I found the missing appointment.",
        "The library opens at ten this morning and closes just before sunset.",
        "The back door is locked.",
        "There is enough time to walk. The next bus arrives in twelve minutes.",
    ),
)
PARAGRAPHS = (
    "The first trains came in the spring. The timetable hung beside a gate at the edge of town.",
    "A road followed the rails through the fields. Where the reeds grew tall, the tracks turned east.",
    "At the edge of the marsh stood a little station. Each morning the keeper opened both windows to hear the first train.",
    "One morning a letter lay on the sill. It was addressed to a passenger who had never stopped there.",
    "The keeper turned the envelope over. Someone had drawn a map of the footpath behind the station.",
    "Beyond the last bend the path disappeared under long grass. A narrow bridge crossed the stream.",
    "On the far bank, a girl was waiting with a bicycle. She knew exactly where the letter belonged.",
    "They reached the village at noon. The clock struck twelve as the keeper knocked on the blue door.",
)


def requests(args):
    entries = []

    def add(identity, text, seed, arrival_ms=0):
        body = dict(
            model=args.model,
            input=text,
            seed=seed,
            response_format="pcm_native",
            stream_format="sse",
        )
        if args.voice is not None:
            body["voice"] = args.voice
        if args.return_take:
            body["return_take"] = True
        entries.append(
            json.dumps(
                dict(id=identity, path="/v1/audio/speech", body=body, at_ms=arrival_ms)
            )
        )

    paragraphs = None
    if args.document is not None:
        text = args.document.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError("speech document contains no lines")
        if args.scenario == "assistants":
            raise ValueError("--document is supported for audition, reader, and seek")
        paragraphs = re.split(r"\n\s*\n", text)
    if args.scenario == "audition":
        for variant, text in enumerate(paragraphs or ("Good evening. Come in.",) * 4):
            add(f"take-{variant + 1}", text, 7 + variant)
    elif args.scenario == "assistants":
        for user, lines in enumerate(REPLIES):
            rng = random.Random(2 * args.arrival_seed + user)
            arrival = rng.uniform(0, args.mean_interval_ms / 2) if user else 0
            for turn in range(args.turns):
                add(
                    f"user-{user + 1}/{turn + 1}",
                    lines[turn % len(lines)],
                    100 + 2 * turn + user,
                    arrival,
                )
                # Half an interval of quiet time plus an independent exponential
                # tail. An overloaded server cannot slow down the input clock.
                arrival += args.mean_interval_ms * (0.5 + rng.expovariate(2))
    else:
        paragraphs = paragraphs or PARAGRAPHS
        if (
            not 1 <= args.start_paragraph <= len(paragraphs)
            or not paragraphs[args.start_paragraph - 1].strip()
        ):
            raise ValueError("start paragraph is outside the document")
        if args.scenario == "seek" and not args.start_paragraph < args.seek_to <= len(
            paragraphs
        ):
            raise ValueError("seek must select a later paragraph in the document")
        for number, text in enumerate(
            paragraphs[args.start_paragraph - 1 :], args.start_paragraph
        ):
            add(f"paragraph-{number}", text, 17 + number)
    return workload.parse(entries)


def _success(record):
    if record["outcome"] != "completed":
        raise RuntimeError(f"{record['id']}: {record.get('error', record['outcome'])}")
    if not record["audio"]["frames"]:
        raise ValueError(f"{record['id']}: empty performance")
    return record


def isolated(address, plan):
    """Render the same frozen requests outside workload timing."""
    expected = {}
    for request in plan:
        now = time.perf_counter_ns()
        record, _ = workload.execute(address, request, now, now)
        expected[request.identity] = _success(record)["response_sha256"]
    return expected


def _prefetch_before_seek(blocks, seek_ns, buffered_until, buffered, complete):
    """Observe real arrivals while the already-received prefix is still playing."""
    while (remaining := seek_ns - time.perf_counter_ns()) > 0:
        try:
            block = blocks.get(timeout=remaining / 1e9)
        except queue.Empty:
            return
        if time.perf_counter_ns() >= seek_ns:
            return
        if block is None:
            complete()
            return
        # Received audio already covers the seek position. Any additional
        # samples arriving before the user gets there extend the same buffer.
        buffered_until += block.frames * 1_000_000_000 // block.sample_rate
        if buffered(buffered_until):
            return


def read_document(address, plan, args):
    """Prefetch actual HTTP streams, advancing one playhead on its media clock."""
    start = time.perf_counter_ns()
    wanted = start
    selectable = start
    streams = {}
    cursors = []
    route = (
        chain((0,), range(args.seek_to - args.start_paragraph, len(plan)))
        if args.scenario == "seek"
        else range(len(plan))
    )
    with ThreadPoolExecutor(max_workers=min(args.concurrency, len(plan))) as clients:

        def submit(index, scheduled):
            if index in streams:
                return
            blocks = queue.SimpleQueue()
            job = clients.submit(
                workload.execute,
                address,
                plan[index],
                scheduled,
                start,
                on_speech_chunk=blocks.put,
            )
            # A failed request must also wake a reader awaiting its next block.
            job.add_done_callback(lambda _: blocks.put(None))
            streams[index] = job, blocks

        for step, index in enumerate(route):
            # A paragraph finishing synthesis never advances the reader. Only
            # the end of audible playback (or an explicit seek) releases demand.
            remaining_ns = max(wanted, selectable) - time.perf_counter_ns()
            if remaining_ns > 0:
                time.sleep(remaining_ns / 1e9)
            prefetched = index in streams
            submit(index, wanted)
            ahead = [
                j
                for j in range(index + 1, min(len(plan), index + args.lookahead + 1))
                if j not in streams
            ]
            buffered_until = None

            def open_window(scheduled):
                for j in ahead:
                    submit(j, scheduled)
                ahead.clear()

            def buffered(until):
                nonlocal buffered_until
                buffered_until = until
                now = time.perf_counter_ns()
                if until - now >= args.prefetch_buffer_ms * 1_000_000:
                    open_window(now)
                return not ahead

            if not args.prefetch_buffer_ms:
                open_window(wanted)
            job, blocks = streams[index]

            def complete():
                record, completed = job.result()
                _success(record)
                # A short paragraph can finish without ever filling the reserve.
                open_window(time.perf_counter_ns())
                return playback.End(completed)

            def events():
                while (block := blocks.get()) is not None:
                    yield block
                yield complete()

            seeking = args.scenario == "seek"
            finished, listen = playback.play(
                events(),
                wanted,
                args.preroll_ms if step == 0 or (seeking and step == 1) else 0,
                selectable_ns=selectable,
                stop_after_ms=args.seek_after_ms if seeking and step == 0 else None,
                on_buffered_until=buffered if args.prefetch_buffer_ms else None,
            )
            if seeking and step == 0 and ahead:
                _prefetch_before_seek(
                    blocks, finished, buffered_until, buffered, complete
                )
            cursors.append(
                dict(
                    id=plan[index].identity,
                    wanted_ms=(wanted - start) / 1e6,
                    prefetched=prefetched,
                    **listen,
                )
            )
            wanted = finished
            # A user seek takes effect at its played frame without waiting for
            # the abandoned stream's completion or resubmitting the destination.
            selectable = finished if seeking and step == 0 else job.result()[1]
        records = [_success(job.result()[0]) for job, _ in streams.values()]
    by_id = {record["id"]: record for record in records}
    for cursor in cursors:
        row = by_id[cursor["id"]]
        wanted_ms = cursor["wanted_ms"]
        if row["completed_ms"] <= wanted_ms:
            state = "complete"
        elif row["started_ms"] + row["first_output_ms"] <= wanted_ms:
            state = "streaming"
        elif row["started_ms"] <= wanted_ms:
            state = "awaiting_audio"
        else:
            state = "client_pending"
        cursor["state_at_cursor"] = state
    return records, cursors


def independent(address, plan, args):
    records = []
    workload.replay(address, plan, min(args.concurrency, len(plan)), records.append)
    records.sort(key=lambda row: (row["scheduled_ms"], row["id"]))
    cursors = []
    free = {}
    for record in records:
        _success(record)
        # Each user hears their own replies in order. Audition variants are
        # independently available for preview, not one concatenated utterance.
        listener = record["id"].split("/")[0]
        arrival = round(record["scheduled_ms"] * 1e6)
        wanted = max(arrival, free.get(listener, arrival))
        end, listen = playback.play(
            playback.recorded_events(record), wanted, args.preroll_ms
        )
        free[listener] = end
        cursors.append(
            dict(
                id=record["id"],
                wanted_ms=wanted / 1e6,
                prior_playback_ms=(wanted - arrival) / 1e6,
                **listen,
            )
        )
    return records, cursors


def measure(address, plan, args, expected=None):
    if args.scenario in ("reader", "seek"):
        records, cursors = read_document(address, plan, args)
    else:
        records, cursors = independent(address, plan, args)
    if expected is not None:
        for record in records:
            if record["response_sha256"] != expected[record["id"]]:
                raise ValueError(
                    f"{record['id']}: PCM or take differs from isolated playback"
                )
    wall = max(row["completed_ms"] for row in records)
    generated = sum(
        row["audio"]["frames"] * 1000 / row["audio"]["sample_rate"] for row in records
    )
    played = sum(row["played_ms"] for row in cursors)
    result = dict(
        scenario=args.scenario,
        model=args.model,
        arrivals_sha256=workload.digest(
            [(r.identity, r.delay_ns, r.body) for r in plan]
        ),
        preroll_ms=args.preroll_ms,
        concurrency=args.concurrency,
        verified_solo=expected is not None,
        generation_finished_ms=wall,
        generated_audio_ms=generated,
        generated_audio_per_wall=generated / wall if wall else None,
        unplayed_audio_ms=max(0, generated - played),
        requests=records,
        playback=cursors,
    )
    if args.scenario == "audition":
        previews = [r["started_ms"] + r["first_output_ms"] for r in records]
        result.update(first_preview_ms=min(previews), all_previews_ms=max(previews))
    elif args.scenario == "assistants":
        result.update(
            arrival_seed=args.arrival_seed, mean_interval_ms=args.mean_interval_ms
        )
        lanes = {
            user: [
                (r, c)
                for r, c in zip(records, cursors, strict=True)
                if r["id"].startswith(user + "/")
            ]
            for user in ("user-1", "user-2")
        }
        result["listeners"] = {}
        for user, peer in (("user-1", "user-2"), ("user-2", "user-1")):
            starts = sorted(r["started_ms"] for r, _ in lanes[peer])
            ends = sorted(r["completed_ms"] for r, _ in lanes[peer])
            for r, c in lanes[user]:
                at = r["scheduled_ms"]
                c["peer_in_flight"] = bisect_right(starts, at) > bisect_right(ends, at)
            waits = [r["client_lag_ms"] + r["first_output_ms"] for r, _ in lanes[user]]
            result["listeners"][user] = dict(
                turns=len(waits),
                mean_first_audio_ms=sum(waits) / len(waits),
                worst_first_audio_ms=max(waits),
                overlap_turns=sum(c["peer_in_flight"] for _, c in lanes[user]),
                stall_ms=sum(sum(c["stalls_ms"]) for _, c in lanes[user]),
            )
    else:
        seeking = args.scenario == "seek"
        result.update(
            lookahead=args.lookahead,
            prefetch_buffer_ms=args.prefetch_buffer_ms,
            start_paragraph=args.start_paragraph,
            initial_play_ms=cursors[0]["startup_ms"],
            boundary_silence_ms=sum(
                c["startup_ms"] for c in cursors[2 if seeking else 1 :]
            ),
            within_paragraph_stall_ms=sum(sum(c["stalls_ms"]) for c in cursors),
        )
        if seeking:
            result.update(
                seek_to=args.seek_to,
                seek_after_ms=args.seek_after_ms,
                seek_wait_ms=cursors[1]["startup_ms"],
            )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=workload.origin, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--voice", help="voice already available on the server")
    parser.add_argument("--return-take", action="store_true")
    parser.add_argument(
        "--verify-solo",
        action="store_true",
        help="compare PCM and any take with isolated renders",
    )
    parser.add_argument(
        "--scenario",
        required=True,
        choices=("audition", "assistants", "reader", "seek"),
    )
    parser.add_argument(
        "--preroll-ms",
        type=int,
        default=150,
        help="audio buffered before initial playback or a seek",
    )
    parser.add_argument("--arrival-seed", type=int, default=17)
    parser.add_argument(
        "--mean-interval-ms",
        type=int,
        default=8000,
        help="mean time between arrivals per assistant",
    )
    parser.add_argument("--turns", type=int, default=4, help="requests per assistant")
    parser.add_argument(
        "--concurrency", type=int, default=8, help="maximum outstanding HTTP calls"
    )
    parser.add_argument(
        "--document", type=Path, help="UTF-8 paragraphs separated by blank lines"
    )
    parser.add_argument(
        "--start-paragraph",
        type=int,
        default=3,
        help="one-based initial document cursor",
    )
    parser.add_argument(
        "--lookahead",
        type=int,
        default=3,
        help="future paragraphs submitted beyond the cursor",
    )
    parser.add_argument(
        "--prefetch-buffer-ms",
        type=int,
        default=0,
        help="playable audio held on the current paragraph before submitting future paragraphs",
    )
    parser.add_argument(
        "--seek-to", type=int, default=7, help="one-based destination paragraph"
    )
    parser.add_argument(
        "--seek-after-ms",
        type=int,
        default=1000,
        help="milliseconds played in the starting paragraph before the seek",
    )
    args = parser.parse_args(argv)
    if (
        min(args.preroll_ms, args.lookahead, args.prefetch_buffer_ms) < 0
        or min(args.turns, args.mean_interval_ms, args.seek_after_ms, args.concurrency)
        <= 0
    ):
        parser.error(
            "Buffering and lookahead must be nonnegative. Concurrency, turns, and time intervals must be positive."
        )
    try:
        plan = requests(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    expected = isolated(args.server, plan) if args.verify_solo else None
    result = measure(args.server, plan, args, expected)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
