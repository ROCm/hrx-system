# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Consume a speech event stream and check its delivered audio and take."""

import base64
import hashlib
import http.client
import json
from contextlib import closing


def _events(response):
    name = b""
    data = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line:
            if data:
                yield name, json.loads(b"\n".join(data))
            name, data = b"", []
            continue
        field, _, value = line.partition(b":")
        if field == b"event":
            name = value.removeprefix(b" ")
        elif field == b"data":
            data.append(value.removeprefix(b" "))
    if name or data:
        raise ValueError("incomplete speech event")


def _consume(response, capture, on_chunk, on_take):
    block_frames = []
    frames = 0
    geometry = None
    pcm = hashlib.sha256()
    done = None
    for name, event in _events(response):
        if done is not None:
            raise ValueError("speech stream continued after completion")
        if name == b"speech.audio.done":
            done = event
            continue
        if name != b"speech.audio.delta":
            raise ValueError(f"unexpected speech event {name!r}")
        rate, channels = event["sample_rate"], event["channels"]
        count, position = event["frames"], event["position"]
        if not all(type(n) is int and n > 0 for n in (rate, channels, count)):
            raise ValueError("invalid speech sample rate, channels, or block size")
        if type(position) is not int or position != frames:
            raise ValueError("noncontiguous speech frame position")
        if geometry is not None and geometry != (rate, channels):
            raise ValueError("speech stream changed PCM geometry")
        geometry = (rate, channels)
        samples = base64.b64decode(event["audio"], validate=True)
        if len(samples) != 2 * count * channels:
            raise ValueError("speech PCM byte length differs from its geometry")
        frames += count
        block_frames.append(count)
        pcm.update(samples)
        if on_chunk is not None:
            on_chunk(samples)

    if done is None:
        raise ValueError("speech stream ended before its final event")
    if type(done["frames"]) is not int or done["frames"] != frames:
        raise ValueError("final speech frame count differs from the received PCM")
    if done.get("finish_reason") == "length":
        raise ValueError(f"speech used the full context window: {done['usage']}")
    if not frames:
        raise ValueError("expected a nonempty speech performance")
    if capture != ("take" in done):
        raise ValueError("final event does not match requested take capture")
    take = base64.b64decode(done["take"], validate=True) if capture else None
    if capture:
        if not take:
            raise ValueError("empty speech take")
        if on_take is not None:
            on_take(take)
    return {
        "rate": geometry[0],
        "channels": geometry[1],
        "frames": frames,
        "block_frames": block_frames,
        "pcm_sha256": pcm.hexdigest(),
        "take_sha256": hashlib.sha256(take).hexdigest() if capture else None,
    }


def request_body(address, body, *, on_chunk=None, on_take=None):
    """Require a complete utterance. Optional observers receive PCM or take bytes."""
    connection_type = (
        http.client.HTTPSConnection
        if address.scheme == "https"
        else http.client.HTTPConnection
    )
    with closing(connection_type(address.hostname, address.port)) as connection:
        connection.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(1024)!r}")
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("expected a speech event stream")
            return _consume(response, body.get("return_take", False), on_chunk, on_take)
