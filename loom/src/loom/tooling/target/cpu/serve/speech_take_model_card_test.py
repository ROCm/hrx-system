# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Replay independent speech takes across an installed server restart."""

import base64
import json
import struct

from catalog_test_util import check_pcm
from loom_serve_testing import speech_check
from loom_serve_testing.http_harness import control


def synthesize(address, model, text, seed, prior=(), capture=True, references=()):
    body = {
        "model": model,
        "input": text,
        "seed": seed,
        "references": [base64.b64encode(take).decode() for take in references],
        "history": [base64.b64encode(take).decode() for take in prior],
        "return_take": capture,
    }
    if not references:
        body["voice"] = "reader"
    phase = seed
    for take in references:
        phase = phase * 5 + int.from_bytes(take, "little")
    for take in prior:
        phase = phase * 3 + int.from_bytes(take, "little")

    pcm = bytearray()
    takes = []
    result = speech_check.render(
        address, body, on_chunk=pcm.extend, on_take=takes.append
    )
    assert (result["rate"], result["channels"]) == (24000, 1)
    check_pcm(pcm, text, phase, voice="positive" if references else "negative")
    if capture:
        assert takes == [struct.pack("<I", phase + len(pcm) // 2)]
        return takes[0]
    assert not takes


def upload_reader(address, model):
    fields = (
        ("model", model.encode()),
        ("id", b"reader"),
        ("transcript", b"negative"),
        ("return_take", b"true"),
        ("file", struct.pack("<h", 4096)),
    )
    body = bytearray()
    for name, value in fields:
        body.extend(
            f'--speech-input\r\nContent-Disposition: form-data; name="{name}"'.encode()
        )
        if name == "file":
            body.extend(
                b'; filename="voice.pcm"\r\nContent-Type: audio/pcm;rate=24000;channels=1'
            )
        body.extend(b"\r\n\r\n" + value + b"\r\n")
    body.extend(b"--speech-input--\r\n")
    receipt = control(
        address,
        "POST",
        "/v1/audio/voices",
        200,
        body=body,
        headers={"Content-Type": "multipart/form-data; boundary=speech-input"},
    )
    assert receipt["id"] == "reader"
    return base64.b64decode(receipt["take"], validate=True)


def qualify(start, document, output):
    """Preserve portable voice enrollment and dialogue across server retirement."""
    model = document["model"]["id"]
    with start("synthesis", "--pool_backing=fixed") as address:
        registered = upload_reader(address, model)
        assert registered == struct.pack("<I", len("negative"))
        (entry,) = control(address, "GET", "/v1/models", 200)["data"]
        assert entry["loom"]["voice_selection"] == "ordered"
        readings = speech_check.check_cohort(
            address,
            [
                dict(
                    model=model,
                    voice="reader",
                    input="line",
                    seed=seed,
                    return_take=True,
                )
                for seed in (1, 7)
            ],
            clients=2,
        )
        assert readings[0]["take_sha256"] != readings[1]["take_sha256"]
        accepted = synthesize(address, model, "line", 7)

    with start("continuation", "--pool_backing=fixed") as address:
        synthesize(address, model, "fresh", 1, references=(registered, accepted))
        assert upload_reader(address, model) == registered
        left = synthesize(address, model, "left", 2, (accepted,))
        right = synthesize(address, model, "right", 2, (accepted,))
        synthesize(address, model, "voices", 1, (accepted,), references=(right, left))
        synthesize(address, model, "again", 0, (left, right))
        synthesize(address, model, "again", 0, (right, left), capture=False)
        rejected = control(
            address,
            "POST",
            "/v1/audio/speech",
            400,
            body=json.dumps(
                dict(
                    model=model,
                    input="bad",
                    voice="reader",
                    response_format="pcm",
                    history=["AA=="],
                )
            ),
            headers={"Content-Type": "application/json"},
        )
        assert "four-byte speech fixture take" in rejected["error"]["message"]
    return {"readings": readings}


if __name__ == "__main__":
    speech_check.installed(qualify)
