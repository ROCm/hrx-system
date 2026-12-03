# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Measure PCM delivery from the public speech endpoint without retaining audio."""

import base64
import hashlib
import http.client
import json
import time
from typing import NamedTuple


class Chunk(NamedTuple):
    # Client performance clock when the complete SSE event became available.
    received_ns: int
    # Playback frames per channel in this event.
    frames: int
    # Native playback frames per second.
    sample_rate: int


def _events(response):
    name = b""
    data = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line:
            if data:
                yield time.perf_counter_ns(), name, json.loads(b"\n".join(data))
            name, data = b"", []
            continue
        field, _, value = line.partition(b":")
        if field == b"event":
            name = value.removeprefix(b" ")
        elif field == b"data":
            data.append(value.removeprefix(b" "))


def request_body(address, body, headers=None, *, on_chunk=None, on_take=None):
    """Consume one speech SSE stream. An optional live observer receives Chunk.

    Frame positions and format are checked before exposing each block. Digests
    cover concatenated PCM16LE and the optional opaque take, independently of
    chunk boundaries. A caller that replays a take receives its bytes via on_take.
    """
    connection_type = (
        http.client.HTTPSConnection
        if address.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = connection_type(address.hostname, address.port)
    chunks = []
    frames = 0
    geometry = None
    pcm = hashlib.sha256()
    started = time.perf_counter_ns()
    try:
        connection.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(body),
            {"Content-Type": "application/json", **(headers or {})},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(1024)!r}")
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("speech replay requires a text/event-stream response")
            for received, name, event in _events(response):
                if name == b"speech.audio.done":
                    if type(event["frames"]) is not int or event["frames"] != frames:
                        raise ValueError(
                            "final speech frame count differs from the received PCM"
                        )
                    take = (
                        base64.b64decode(event["take"], validate=True)
                        if "take" in event
                        else None
                    )
                    if body.get("return_take") and not take:
                        raise ValueError("missing requested speech take")
                    if take is not None and on_take is not None:
                        on_take(take)
                    return {
                        "started_ns": started,
                        "completed_ns": received,
                        "chunks": chunks,
                        "frames": frames,
                        "channels": geometry[1] if geometry else None,
                        "pcm_sha256": pcm.hexdigest(),
                        "take_sha256": hashlib.sha256(take).hexdigest()
                        if take
                        else None,
                    }
                if name != b"speech.audio.delta":
                    raise ValueError(f"unexpected speech event {name!r}")
                rate, channels = event["sample_rate"], event["channels"]
                count, position = event["frames"], event["position"]
                if not all(type(n) is int and n > 0 for n in (rate, channels, count)):
                    raise ValueError(
                        "invalid speech sample rate, channels, or block size"
                    )
                if type(position) is not int or position != frames:
                    raise ValueError("noncontiguous speech frame position")
                if geometry is not None and geometry != (rate, channels):
                    raise ValueError("speech stream changed PCM geometry")
                geometry = (rate, channels)
                samples = base64.b64decode(event["audio"], validate=True)
                if len(samples) != 2 * count * channels:
                    raise ValueError("speech PCM byte length differs from its geometry")
                frames += count
                pcm.update(samples)
                chunk = Chunk(received, count, rate)
                chunks.append(chunk)
                if on_chunk is not None:
                    on_chunk(chunk)
            raise ValueError("speech stream ended before its final event")
    finally:
        connection.close()
