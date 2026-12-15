# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generated special tokens through legacy and token-aware chat policies."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from loom.model import ModelCard
from loom_serve_testing.chat import request_body
from loom_serve_testing.http_harness import control, running_server

SERVER = Path(sys.argv.pop(1)).absolute()
CARD = Path(sys.argv.pop(1)).absolute()


class TextOutputControlsTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # The weighted model generates exactly the same IDs for both policies.
        # Make x and b special, and leave the physical stop token # ordinary.
        source = CARD.read_text()
        card = ModelCard.parse(source)
        for path in card.select("check").files:
            shutil.copyfile(CARD.parent / path, directory / path)
        tokenizer = directory / "tokenizer.json"
        vocab = json.loads(tokenizer.read_text())
        marker = vocab["added_tokens"][0]
        vocab["added_tokens"] = [
            dict(marker, id=token_id, content=text)
            for token_id, text in ((1, "b"), (2, "x"))
        ]
        tokenizer.write_text(json.dumps(vocab))
        (directory / CARD.name).write_text(source)
        command = [str(SERVER), "--device=task", "--workers=1", "--listen=127.0.0.1:0"]
        for name, service in (("legacy", "development"), ("aware", "chat")):
            model = directory / f"{name}.json"
            model.write_text(
                json.dumps(
                    {
                        "name": name,
                        "model": {
                            "path": CARD.name,
                            "preset": "check",
                            "service": service,
                        },
                        "definition": {"kind": "text"},
                    }
                )
            )
            command.append(f"--model={model}")
        log = directory / "server.log"
        _, bound = self.enterContext(running_server(command, log))
        self.assertIsNotNone(bound, log.read_text())
        self.address = urlsplit("http://" + bound)

    def post(self, path, body, session=None):
        return control(
            self.address,
            "POST",
            path,
            200,
            session=session,
            headers={"Content-Type": "application/json"},
            body=json.dumps(body),
        )

    def test_special_tokens_and_terminal_are_independent(self):
        # The last prediction is # at position 11. A length cutoff can end on
        # either a regular token or x, and neither is a physical stop.
        messages = [{"role": "user", "content": "aab"}]
        for limit, raw, legacy, aware, finish, count in (
            (16, "abaxaabb", "aaaa", "aaxaa", "stop", 9),
            (3, "aba", "aa", "aa", "length", 3),
            (4, "abax", "aa", "aax", "length", 4),
        ):
            for model, expected in (("legacy", legacy), ("aware", aware)):
                with self.subTest(model=model, limit=limit):
                    options = dict(model=model, max_tokens=limit, temperature=0)
                    completion = self.post(
                        "/v1/completions", dict(options, prompt="aab")
                    )
                    self.assertEqual(completion["choices"][0]["text"], raw)
                    body = dict(options, messages=messages)
                    final = self.post("/v1/chat/completions", body)
                    stream = request_body(
                        self.address,
                        dict(body, stream=True, stream_options={"include_usage": True}),
                    )
                    self.assertEqual(
                        final["choices"][0]["message"]["content"], expected
                    )
                    self.assertEqual(stream["text"], expected)
                    for result in (completion, final):
                        self.assertEqual(result["choices"][0]["finish_reason"], finish)
                    self.assertEqual(stream["finish_reason"], finish)
                    for result in (completion, final, stream):
                        self.assertEqual(result["usage"]["completion_tokens"], count)

    def test_selected_controls_survive_history_reuse(self):
        # This prompt produces adjacent x tokens, no b, and a terminal #.
        # The next turn reuses the prompt and all seven consumed predictions.
        messages = [{"role": "user", "content": "abaa"}]
        body = dict(model="aware", messages=messages, max_tokens=16, temperature=0)
        path = "/v1/chat/completions"
        first = self.post(path, body, "history")["choices"][0]["message"]
        self.assertEqual(first["content"], "xxaaaax")
        messages.extend([first, {"role": "user", "content": "a"}])
        next_turn = self.post(path, body, "history")
        self.assertEqual(
            next_turn["usage"]["prompt_tokens_details"]["cached_tokens"], 11
        )
        replay = self.post(path, body)
        self.assertEqual(
            next_turn["choices"][0]["message"], replay["choices"][0]["message"]
        )

        # Hiding b changed the transcript. Echoing just the visible bytes
        # cannot authorize reuse of a row that consumed those hidden IDs.
        messages = [{"role": "user", "content": "aab"}]
        body = dict(body, messages=messages)
        first = self.post(path, body, "filtered")["choices"][0]["message"]
        self.assertEqual(first["content"], "aaxaa")
        messages.extend([first, {"role": "user", "content": "a"}])
        next_turn = self.post(path, body, "filtered")
        self.assertEqual(
            next_turn["usage"]["prompt_tokens_details"]["cached_tokens"], 0
        )


if __name__ == "__main__":
    unittest.main()
