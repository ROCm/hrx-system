# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A completed take can condition independent requests after a server restart."""

import base64
import http.client
import json
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from catalog_test_util import Client, check_pcm
from loom_serve_testing.http_harness import running_server


def synthesize(address, model, text, seed, prior=(), capture=True, references=()):
    body = {
        "model": model,
        "input": text,
        "seed": seed,
        "references": [base64.b64encode(take).decode() for take in references],
        "history": [base64.b64encode(take).decode() for take in prior],
        "response_format": "pcm_native",
        "stream_format": "sse",
        "return_take": capture,
    }
    if not references:
        body["voice"] = "reader"
    phase = seed
    for take in references:
        phase = phase * 5 + int.from_bytes(take, "little")
    for take in prior:
        phase = phase * 3 + int.from_bytes(take, "little")
    connection = http.client.HTTPConnection(address)
    try:
        connection.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        assert response.status == 200, (response.status, response.read())
        assert response.getheader("Content-Type") == "text/event-stream"
        pcm = bytearray()
        while True:
            event = response.readline()
            assert event, "connection closed before the completed take"
            data = response.readline()
            assert data.startswith(b"data: "), data
            block = json.loads(data[6:])
            assert response.readline() == b"\n"
            if event == b"event: speech.audio.done\n":
                assert block["frames"] * 2 == len(pcm)
                assert response.read() == b""
                break
            assert event == b"event: speech.audio.delta\n", event
            audio = base64.b64decode(block["audio"], validate=True)
            assert block["position"] * 2 == len(pcm)
            assert block["frames"] * 2 == len(audio) > 0
            assert (block["sample_rate"], block["channels"]) == (24000, 1)
            pcm.extend(audio)
        check_pcm(pcm, text, phase, voice="positive" if references else "negative")
        if capture:
            take = base64.b64decode(block["take"], validate=True)
            assert take == struct.pack("<I", phase + len(pcm) // 2)
            return take
        assert "take" not in block
    finally:
        connection.close()


def upload_reader(address, model):
    # The audio selects the amplitude, and the transcript selects its polarity.
    fields = (
        ("model", model.encode(), ""),
        ("id", b"reader", ""),
        ("transcript", b"negative", ""),
        ("return_take", b"true", ""),
        ("file", struct.pack("<h", 4096), 'filename="voice.pcm"'),
    )
    body = bytearray()
    for name, value, filename in fields:
        body.extend(
            f'--speech-input\r\nContent-Disposition: form-data; name="{name}"'.encode()
        )
        if filename:
            body.extend(
                f"; {filename}\r\nContent-Type: audio/pcm;rate=24000;channels=1".encode()
            )
        body.extend(b"\r\n\r\n" + value + b"\r\n")
    body.extend(b"--speech-input--\r\n")
    connection = http.client.HTTPConnection(address)
    try:
        connection.request(
            "POST",
            "/v1/audio/voices",
            body,
            {"Content-Type": "multipart/form-data; boundary=speech-input"},
        )
        response = connection.getresponse()
        assert response.status == 200, (response.status, response.read())
        receipt = json.load(response)
        assert receipt["id"] == "reader"
        return base64.b64decode(receipt["take"], validate=True)
    finally:
        connection.close()


def main(server, deployment):
    card = Path(deployment).resolve()
    manifest = json.loads(card.read_text())
    model = (
        manifest["model"]["id"] if "schema_version" in manifest else manifest["name"]
    )
    command = [
        str(Path(server).resolve()),
        "--device=task",
        "--workers=4",
        "--pool_backing=fixed",
        "--listen=127.0.0.1:0",
        "--model=" + str(card),
    ]
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        saved = directory / "accepted.take"
        with running_server(command, directory / "synthesis.log", cwd=directory) as (
            first,
            address,
        ):
            assert address, (directory / "synthesis.log").read_text()
            registered = upload_reader(address, model)
            assert registered == struct.pack("<I", len("negative"))
            with ThreadPoolExecutor(max_workers=2) as clients:
                readings = list(
                    clients.map(
                        lambda seed: synthesize(address, model, "line", seed), (1, 7)
                    )
                )
            assert readings[0] != readings[1]
            saved.write_bytes(readings[1])
        assert first.returncode == 0
        with running_server(command, directory / "continuation.log", cwd=directory) as (
            second,
            address,
        ):
            assert address, (directory / "continuation.log").read_text()
            accepted = saved.read_bytes()
            synthesize(address, model, "fresh", 1, references=(registered, accepted))
            upload_reader(address, model)
            left = synthesize(address, model, "left", 2, (accepted,))
            right = synthesize(address, model, "right", 2, (accepted,))
            synthesize(
                address, model, "voices", 1, (accepted,), references=(right, left)
            )
            synthesize(address, model, "again", 0, (left, right))
            synthesize(address, model, "again", 0, (right, left), capture=False)
            bad = {
                "model": model,
                "input": "bad",
                "voice": "reader",
                "response_format": "pcm",
                "history": ["AA=="],
            }
            rejected = Client(address).request("/v1/audio/speech", bad, status=400)
            assert "four-byte speech fixture take" in rejected["error"]["message"]
        assert second.returncode == 0


if __name__ == "__main__":
    main(*sys.argv[1:])
