# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Actual HTTP chat response forms over a source-JIT CPU model."""

import http.client
import json
import math
import shutil
import struct
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from loom_serve_testing.http_harness import control, running_server, wait_status

SERVER = Path(sys.argv.pop(1)).resolve()
PACKAGE = Path(sys.argv.pop(1)).resolve().parent


class ClientTest(unittest.TestCase):
    def request(self, address, body, session=None, expected=200, *, query=""):
        connection = http.client.HTTPConnection(address.hostname, address.port)
        headers = {"Content-Type": "application/json"}
        if session is not None:
            headers["X-Loom-Session"] = session
        try:
            connection.request(
                "POST", "/v1/chat/completions" + query, json.dumps(body), headers
            )
            response = connection.getresponse()
            payload = response.read()
            self.assertEqual(response.status, expected, payload)
            if body.get("stream") and expected == 200:
                self.assertEqual(
                    response.getheader("Content-Type"), "text/event-stream"
                )
                lines = [
                    line[6:]
                    for line in payload.splitlines()
                    if line.startswith(b"data: ")
                ]
                self.assertEqual(lines.pop(), b"[DONE]")
                return [json.loads(line) for line in lines]
            self.assertEqual(response.getheader("Content-Type"), "application/json")
            return json.loads(payload)
        finally:
            connection.close()

    @staticmethod
    def body(**options):
        return {
            "model": "text",
            "messages": [{"role": "user", "content": "abxa"}],
            "max_tokens": 2,
            **options,
        }

    def check_completion(self, result, text, finish, inputs, outputs):
        self.assertTrue(result["id"].startswith("loom-"))
        self.assertEqual(result["object"], "chat.completion")
        self.assertIs(type(result["created"]), int)
        self.assertEqual(result["model"], "text")
        self.assertEqual(
            result["choices"],
            [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                    "logprobs": None,
                }
            ],
        )
        usage = result["usage"]
        self.assertEqual(usage["prompt_tokens"], inputs)
        self.assertEqual(usage["completion_tokens"], outputs)
        self.assertEqual(usage["total_tokens"], inputs + outputs)
        self.assertLessEqual(usage["prompt_tokens_details"]["cached_tokens"], inputs)
        self.check_timings(result["timings"], usage)

    def check_timings(self, timings, usage):
        count_fields = ("cache_n", "prompt_n", "predicted_n")
        duration_fields = (
            "queue_ms",
            "prompt_ms",
            "prompt_per_second",
            "predicted_ms",
            "predicted_per_second",
        )
        for name in count_fields:
            self.assertIs(type(timings[name]), int)
            self.assertGreaterEqual(timings[name], 0)
        for name in duration_fields:
            self.assertIn(type(timings[name]), (int, float))
            self.assertTrue(math.isfinite(timings[name]))
            self.assertGreaterEqual(timings[name], 0)
        self.assertEqual(
            timings["cache_n"] + timings["prompt_n"], usage["prompt_tokens"]
        )
        self.assertEqual(timings["predicted_n"], usage["completion_tokens"])
        if timings["prompt_ms"] > 0:
            self.assertAlmostEqual(
                timings["prompt_per_second"],
                timings["prompt_n"] * 1000 / timings["prompt_ms"],
                places=4,
            )
        else:
            self.assertEqual(timings["prompt_per_second"], 0)
        if timings["predicted_ms"] == 0:
            self.assertEqual(timings["predicted_per_second"], 0)
        self.assertEqual("draft_n" in timings, "draft_n_accepted" in timings)
        if "draft_n" in timings:
            self.assertIs(type(timings["draft_n"]), int)
            self.assertIs(type(timings["draft_n_accepted"]), int)
            self.assertGreater(timings["draft_n"], 0)
            self.assertGreaterEqual(timings["draft_n_accepted"], 0)
            self.assertLessEqual(timings["draft_n_accepted"], timings["draft_n"])

    def check_stream(self, events, *, include_usage):
        chunks = events[:-1] if include_usage else events
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        for event in events:
            self.assertEqual(event["id"], events[0]["id"])
            self.assertEqual(event["created"], events[0]["created"])
            self.assertIs(type(event["created"]), int)
            self.assertEqual(event["model"], "text")
            self.assertEqual(event["object"], "chat.completion.chunk")
        for chunk in chunks:
            self.assertNotIn("timings", chunk)
            if include_usage:
                self.assertIsNone(chunk["usage"])
            else:
                self.assertNotIn("usage", chunk)
        if include_usage:
            self.assertEqual(events[-1]["choices"], [])
            self.assertEqual(events[-1]["usage"]["completion_tokens"], 2)
            self.check_timings(events[-1]["timings"], events[-1]["usage"])
        return "".join(
            chunk["choices"][0]["delta"].get("content", "") for chunk in chunks
        )

    def check_request_diagnostics(self, address):
        def post(body, expected):
            return control(
                address,
                "POST",
                "/v1/chat/completions",
                expected,
                body=body,
                headers={"Content-Type": "application/json"},
            )

        missing_value = '{"model":"text","messages":'
        for body, terms in (
            (missing_value + "}", ("JSON", "value", f"byte {len(missing_value)}")),
            ('{"messages":[]}', ("requires", "model")),
            ('{"model":7}', ("model", "string")),
            ('{"model":"text","model":"text"}', ("duplicate", "model")),
            ('{"model":"text","messages":""}', ("messages", "array")),
            ('{"model":"text","messages":[],"messages":[]}', ("duplicate", "messages")),
            (json.dumps(self.body(stream="yes")), ("stream", "boolean", "null")),
        ):
            with self.subTest(body=body):
                error = post(body, 400)["error"]
                for term in terms:
                    self.assertIn(term, error["message"])
        for streaming in (False, True):
            error = self.request(
                address, self.body(stream=streaming, messages=[]), expected=400
            )["error"]
            self.assertIn("at least one message", error["message"])

        # Recover via the advertised catalog after a misspelled model ID.
        name = 'missing-"model"'
        error = post(json.dumps(self.body(model=name)), 404)["error"]
        self.assertIn(name, error["message"])
        self.assertIn("/v1/models", error["message"])
        models = control(address, "GET", "/v1/models", 200)["data"]
        body = self.body(model=models[0]["id"])
        result = post("\n" + json.dumps(body, indent=2) + "\n", 200)
        self.check_completion(result, "bx", "length", 4, 2)

    def check_prompt_compaction(self, address):
        (model,) = control(address, "GET", "/v1/models", 200)["data"]
        window = model["context_length"]
        content = "ab" * window
        message = {"role": "user", "content": content}
        body = self.body(
            model=model["id"],
            messages=[message],
            tools=[{"type": "function", "function": {"name": "read"}}],
            max_tokens=1,
        )

        def count():
            return control(
                address,
                "POST",
                "/v1/chat/completions/input_tokens",
                200,
                body=json.dumps(body),
                headers={"Content-Type": "application/json"},
            )["input_tokens"]

        full_count = count()
        # The fixture renders one token per character and one for the tool.
        self.assertEqual(full_count, len(content) + 1)
        self.request(address, body, expected=400)
        excess = full_count - (window - 1)
        message["content"] = content[excess:]
        trimmed_count = count()
        self.assertEqual(trimmed_count, window - 1)
        result = self.request(address, body)
        self.assertEqual(result["usage"]["prompt_tokens"], trimmed_count)
        self.assertEqual(result["usage"]["completion_tokens"], 1)

    def check_tool_history(self, address, declaration, package):
        # Agent clients return a call in their own shape, and a tool result
        # often carries only the id of the call it answers.
        control_path = package / "control.loom"
        source = control_path.read_text()
        plain = (
            "  %plain = scalar.cmpi eq, %fields, %c0_i64 : i64\n"
            "  func.call @check(%plain) : (i1)\n"
        )
        roles = "  %supported = scalar.ori %ordinary, %assistant : i1\n"
        self.assertEqual(source.count(plain), 1)
        self.assertEqual(source.count(roles), 1)
        source = source.replace(
            plain,
            """  %tool_role = buffer.constant utf8("tool") : buffer
  %tool = func.call @equal(%role, %tool_role) : (buffer, buffer) -> (i1)
  %function = buffer.constant utf8("inspect") : buffer
  %named = func.call @names(%raw, %function) : (buffer, buffer) -> (i1)
  %true = scalar.constant true : i1
  %answered = scf.select %tool, %named, %true : i1
  %answered32 = scalar.extui %answered : i1 to i32
  %unnamed = buffer.constant utf8("tool message does not name its function") : buffer
  func.call @require(%answered32, %unnamed) : (i32, buffer)
""",
        ).replace(
            roles,
            "  %conversational = scalar.ori %ordinary, %assistant : i1\n"
            "  %supported = scalar.ori %conversational, %tool : i1\n",
        )
        source += """
func.def @decoded(%json: buffer, %begin: i64, %length: i64, %storage: buffer) -> (buffer) {
  %origin = index.constant 0 : offset
  %zero = scalar.constant 0 : i64
  %used = func.call @unescape(%json, %begin, %length, %storage, %zero) : (buffer, i64, i64, buffer, i64) -> (i64)
  %bounded = scalar.assume %used [range(%used, 0, 9223372036854775807)] : i64
  %size = index.cast %bounded : i64 to offset
  %value = buffer.alloca<private> align(1) %size : buffer
  buffer.copy %storage[%origin], %value[%origin], %size
  func.return %value : buffer
}

func.def @names(%raw: buffer, %expected: buffer) -> (i1) {
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %false = scalar.constant false : i1
  %name = buffer.constant utf8("name") : buffer
  %fields, %type, %count = func.call @members(%raw) : (buffer) -> (buffer, i32, i64)
  %bounded = scalar.assume %count [range(%count, 0, 2147483647)] : i64
  %extent = index.cast %bounded : i64 to index
  %records = buffer.view %fields[%origin] : buffer -> view<[%extent]x5xi64>
  %capacity = buffer.length %raw
  %storage = buffer.alloca<private> align(1) %capacity : buffer
  %found = scf.for %i = [%c0 to %extent step %c1](%matched = %false : i1) -> (i1) {
    %key_begin = view.load %records[%i, 0] : view<[%extent]x5xi64> -> i64
    %key_length = view.load %records[%i, 1] : view<[%extent]x5xi64> -> i64
    %value_begin = view.load %records[%i, 2] : view<[%extent]x5xi64> -> i64
    %value_length = view.load %records[%i, 3] : view<[%extent]x5xi64> -> i64
    %key = func.call @decoded(%raw, %key_begin, %key_length, %storage) : (buffer, i64, i64, buffer) -> (buffer)
    %value = func.call @decoded(%raw, %value_begin, %value_length, %storage) : (buffer, i64, i64, buffer) -> (buffer)
    %is_name = func.call @equal(%key, %name) : (buffer, buffer) -> (i1)
    %is_expected = func.call @equal(%value, %expected) : (buffer, buffer) -> (i1)
    %both = scalar.andi %is_name, %is_expected : i1
    %next = scalar.ori %matched, %both : i1
    scf.yield %next : i1
  }
  func.return %found : i1
}
"""
        control_path.write_text(source)
        control(
            address,
            "POST",
            "/v1/models/register",
            202,
            body=json.dumps(
                {**declaration, "name": "history", "base_directory": str(package)}
            ),
        )
        first = self.request(address, self.body(model="history", max_tokens=16))
        self.assertEqual(first["choices"][0]["finish_reason"], "tool_calls")
        assistant = first["choices"][0]["message"]
        (call,) = assistant["tool_calls"]
        self.assertEqual(call["type"], "function")
        function = call["function"]
        untyped = {key: value for key, value in call.items() if key != "type"}

        def history(call, **fields):
            tool = {"role": "tool", "tool_call_id": call["id"], "content": "ab"}
            return self.body(
                model="history",
                max_tokens=16,
                messages=[
                    {"role": "user", "content": "abxa"},
                    {**assistant, "tool_calls": [call]},
                    {**tool, **fields},
                    {"role": "user", "content": "b"},
                ],
            )

        accepted = {
            "string arguments, typed call, named result": history(call, name="inspect"),
            "object arguments": history(
                {
                    **call,
                    "function": {
                        **function,
                        "arguments": json.loads(function["arguments"]),
                    },
                },
                name="inspect",
            ),
            "missing type": history(untyped, name="inspect"),
            "null type": history({**untyped, "type": None}, name="inspect"),
            "result without name": history(call),
        }
        prompts = set()
        for label, body in accepted.items():
            for streaming in (False, True):
                with self.subTest(history=label, streaming=streaming):
                    if streaming:
                        body = {
                            **body,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        }
                    result = self.request(address, body)
                    if streaming:
                        usage = result[-1]["usage"]
                        finish = result[-2]["choices"][0]["finish_reason"]
                    else:
                        usage = result["usage"]
                        finish = result["choices"][0]["finish_reason"]
                    self.assertEqual(finish, "tool_calls")
                    prompts.add(usage["prompt_tokens"])
        self.assertEqual(len(prompts), 1, prompts)

        rejected = {
            "number arguments": (
                history(
                    {**call, "function": {**function, "arguments": 7}},
                    name="inspect",
                ),
                "chat field 'arguments' expects JSON type",
            ),
            "custom type": (
                history({**call, "type": "custom"}, name="inspect"),
                "assistant tool_calls must be functions",
            ),
            "result for an unknown call": (
                history(call, tool_call_id="call_unknown"),
                "tool message does not name its function",
            ),
        }
        for label, (body, message) in rejected.items():
            with self.subTest(history=label):
                error = self.request(address, body, expected=400)["error"]
                self.assertIn(message, error["message"])

    def test_output_forms_share_execution_history_and_failure_semantics(self):
        # HTTP response semantics are independent of worker count. This suite
        # owns concurrent response forms, while pressure coverage owns the
        # single-worker server lifecycle.
        for workers in (4,):
            with (
                self.subTest(workers=workers),
                tempfile.TemporaryDirectory() as temporary,
            ):
                directory = Path(temporary)
                header = b'{"bias":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}'
                header += b" " * (-len(header) % 8)
                (directory / "weights.safetensors").write_bytes(
                    struct.pack("<Q", len(header)) + header + struct.pack("<I", 2)
                )
                declaration = {
                    "name": "text",
                    "base_directory": str(PACKAGE),
                    "definition": {
                        **json.loads((PACKAGE / "model.json").read_text())[
                            "definition"
                        ],
                        "weights": str(directory / "weights.safetensors"),
                        "tokenizer": str(PACKAGE / "tokenizer.json"),
                        "rows": 4,
                        "context_capacity": 96,
                        "prefill_capacity": 32,
                        "checkpoint_capacity": 2,
                        "max_tokens": 16,
                        "draft_depth": 0,
                    },
                }
                (directory / "model.json").write_text(
                    json.dumps({**declaration, "admission": "drained"})
                )
                log = directory / "server.log"
                with running_server(
                    [
                        str(SERVER),
                        "--model=model.json",
                        "--device=task",
                        "--pool_backing=fixed",
                        f"--workers={workers}",
                        "--listen=127.0.0.1:0",
                    ],
                    log,
                    cwd=directory,
                ) as (process, bound):
                    self.assertIsNotNone(bound, log.read_text())
                    address = urlsplit(f"http://{bound}")
                    # Hold the first chat request across model preparation.
                    # Its route must survive the handoff to the text service.
                    peer = http.client.HTTPConnection(address.hostname, address.port)
                    try:
                        peer.request(
                            "POST",
                            "/v1/chat/completions?request_id=first",
                            json.dumps(self.body()),
                            {"Content-Type": "application/json"},
                        )
                        wait_status(address, model="text", held_requests=1)
                        control(
                            address,
                            "POST",
                            "/v1/models/undrain",
                            200,
                            body=json.dumps({"model": "text"}),
                        )
                        with peer.getresponse() as response:
                            self.assertEqual(response.status, 200)
                            self.check_completion(
                                json.load(response), "bx", "length", 4, 2
                            )
                    finally:
                        peer.close()
                    self.check_request_diagnostics(address)
                    self.check_prompt_compaction(address)
                    for options in (
                        {},
                        {"stream": False},
                        {"stream": None},
                        {"stream": False, "stream_options": None},
                        {"stream_options": {}},
                        {"stream": False, "stream_options": {"include_usage": True}},
                    ):
                        result = self.request(address, self.body(**options))
                        self.check_completion(result, "bx", "length", 4, 2)
                    # Common SDK defaults and extensions share the normal
                    # JSON/SSE path, without changing the source's prompt.
                    compatible = self.body(
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "abxa",
                                        "cache_control": {"type": "ephemeral"},
                                    }
                                ],
                                "reasoning_content": None,
                                "tool_calls": None,
                            }
                        ],
                        tools=None,
                        max_tokens=None,
                        max_completion_tokens=2,
                        store=True,
                        user="client",
                        n=1,
                        stop=None,
                        logprobs=False,
                        top_logprobs=None,
                        presence_penalty=0,
                        frequency_penalty=0,
                        response_format={"type": "text"},
                        stream_options={
                            "include_usage": True,
                            "include_obfuscation": False,
                        },
                        media_io_kwargs=None,
                        client_extension={"request_label": "example"},
                    )
                    query = "?request_id=chat%2F1"
                    count = control(
                        address,
                        "POST",
                        "/v1/chat/completions/input_tokens" + query,
                        200,
                        body=json.dumps(compatible),
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(count["object"], "response.input_tokens")
                    for streaming in (False, True):
                        result = self.request(
                            address, {**compatible, "stream": streaming}, query=query
                        )
                        if streaming:
                            self.assertEqual(
                                self.check_stream(result, include_usage=True), "bx"
                            )
                        else:
                            self.check_completion(result, "bx", "length", 4, 2)
                            self.assertEqual(
                                count["input_tokens"], result["usage"]["prompt_tokens"]
                            )
                    tools = [
                        {
                            "type": "function",
                            "function": {
                                "name": "inspect",
                                "description": "Inspect the input",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ]
                    for streaming in (False, True):
                        result = self.request(
                            address,
                            self.body(
                                tools=tools, tool_choice="none", stream=streaming
                            ),
                        )
                        if streaming:
                            self.assertEqual(
                                self.check_stream(result, include_usage=False), "bb"
                            )
                        else:
                            self.check_completion(result, "bb", "length", 5, 2)
                    # A completed inference proves model readiness; the bound
                    # listener alone does not publish a usable model.
                    models = control(address, "GET", "/v1/models", 200)["data"]
                    self.assertEqual(len(models), 1)
                    self.assertIs(models[0]["reasoning"], False)
                    self.assertNotIn("supported_reasoning_levels", models[0])
                    self.assertNotIn("default_reasoning_level", models[0])
                    registered = models[0]["created"]
                    self.assertIs(type(registered), int)
                    result = self.request(address, self.body(max_tokens=16))
                    self.check_completion(result, "bxaaaxb", "stop", 4, 8)
                    result = self.request(
                        address,
                        self.body(
                            messages=[{"role": "user", "content": "a" * 11}],
                            max_tokens=16,
                        ),
                    )
                    self.check_completion(result, "", "stop", 11, 1)

                    # Context rejection carries the counts the server used,
                    # and is distinguishable from an execution failure.
                    for streaming in (False, True):
                        rejected = self.request(
                            address,
                            self.body(max_tokens=94, stream=streaming),
                            expected=400,
                        )
                        self.assertEqual(rejected["error"]["code"], "OUT_OF_RANGE")
                        self.assertEqual(
                            rejected["error"]["message"],
                            "request exceeds the available context size of 96 tokens: "
                            "4 input tokens and max_tokens=94 require 97 stored tokens; "
                            "compact history or lower max_tokens",
                        )
                        rejected = self.request(
                            address,
                            self.body(
                                messages=[{"role": "user", "content": "b" * 97}],
                                stream=streaming,
                            ),
                            expected=400,
                        )
                        self.assertEqual(rejected["error"]["code"], "OUT_OF_RANGE")
                        self.assertEqual(
                            rejected["error"]["message"],
                            "input exceeds the available context size of 96 tokens; "
                            "compact history or shorten the prompt",
                        )

                    # Real concurrent requests can use different output modes
                    # without changing the model's scheduling or math.
                    with ThreadPoolExecutor(max_workers=4) as clients:
                        requests = [
                            clients.submit(self.request, address, self.body()),
                            clients.submit(
                                self.request, address, self.body(stream=True)
                            ),
                            clients.submit(
                                self.request,
                                address,
                                self.body(
                                    stream=True, stream_options={"include_usage": True}
                                ),
                            ),
                            clients.submit(
                                self.request, address, self.body(stream=False)
                            ),
                        ]
                        self.check_completion(
                            requests[0].result(), "bx", "length", 4, 2
                        )
                        self.assertEqual(
                            self.check_stream(
                                requests[1].result(), include_usage=False
                            ),
                            "bx",
                        )
                        self.assertEqual(
                            self.check_stream(requests[2].result(), include_usage=True),
                            "bx",
                        )
                        self.check_completion(
                            requests[3].result(), "bx", "length", 4, 2
                        )

                    # A JSON completion is a valid retained prefix for SSE and
                    # vice versa. Full replay is the independent comparison.
                    first = self.request(address, self.body(), "retained")
                    followup = self.body(
                        messages=[
                            {"role": "user", "content": "abxa"},
                            first["choices"][0]["message"],
                            {"role": "user", "content": "b"},
                        ]
                    )
                    streamed = self.request(
                        address,
                        {
                            **followup,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        },
                        "retained",
                    )
                    text = self.check_stream(streamed, include_usage=True)
                    self.assertEqual(
                        streamed[-1]["usage"]["prompt_tokens_details"]["cached_tokens"],
                        5,
                    )
                    replayed = self.request(address, followup)
                    self.check_completion(replayed, text, "length", 8, 2)
                    last = self.request(
                        address,
                        self.body(
                            messages=[
                                *followup["messages"],
                                {"role": "assistant", "content": text},
                                {"role": "user", "content": "a"},
                            ]
                        ),
                        "retained",
                    )
                    self.assertEqual(
                        last["usage"]["prompt_tokens_details"]["cached_tokens"], 9
                    )

                    for options in (
                        {"stream": "false"},
                        {"stream": True, "stream_options": {"include_usage": "yes"}},
                        {"tools": {}},
                        {"max_completion_tokens": 0},
                        {
                            "messages": [
                                {"role": "user", "content": [{"type": "unknown"}]}
                            ]
                        },
                        {"temperature": 0.7},
                    ):
                        error = self.request(
                            address, self.body(**options), expected=400
                        )
                        self.assertIn("message", error["error"])
                    self.check_completion(
                        self.request(address, self.body()), "bx", "length", 4, 2
                    )

                    models = control(address, "GET", "/v1/models", 200)["data"]
                    self.assertEqual(models[0]["created"], registered)

                    # A source package can fail while interpreting completed
                    # output. The native service must encode that real failure
                    # according to whether successful headers were published.
                    broken = directory / "broken"
                    broken.mkdir()
                    for name in (
                        "advance.loom",
                        "control.loom",
                        "prepare.loom",
                        "sequence.loom",
                        "storage.loom",
                        "model.json",
                        "tokenizer.json",
                        "weights.loom",
                    ):
                        shutil.copyfile(PACKAGE / name, broken / name)
                    path = broken / "control.loom"
                    source = path.read_text()
                    marker = '%empty = buffer.constant utf8("[]") : buffer\n  func.return %empty : buffer'
                    self.assertEqual(source.count(marker), 1)
                    path.write_text(
                        source.replace(marker, marker.replace('utf8("[]")', 'utf8("")'))
                    )
                    control(
                        address,
                        "POST",
                        "/v1/models/register",
                        202,
                        body=json.dumps(
                            {
                                **declaration,
                                "name": "broken",
                                "base_directory": str(broken),
                            }
                        ),
                    )
                    failed = self.request(
                        address, self.body(model="broken"), expected=500
                    )
                    self.assertIn("message", failed["error"])
                    failed = self.request(
                        address, self.body(model="broken", stream=True)
                    )
                    self.assertIn("message", failed[-1]["error"])

                    # Generated tool records are data, not native permission
                    # decisions. Source owns their translation and history.
                    calls = json.dumps(
                        [
                            {
                                "type": "function",
                                "function": {"name": "inspect", "arguments": "{}"},
                            }
                        ]
                    )
                    marker = 'buffer.constant utf8("[]") : buffer'
                    self.assertEqual(source.count(marker), 1)
                    # The source owns call translation, but the native session
                    # owns why generation stopped. A complete call must not turn
                    # an exhausted budget into a normal tool handoff.
                    call_source = source.replace(
                        marker, f"buffer.constant utf8({json.dumps(calls)}) : buffer"
                    )
                    begin = call_source.index("func.def public @render_tool(")
                    end = call_source.index("\n}", begin)
                    renderer = call_source[begin:end]
                    failure = "  func.call @require(%c0, %error) : (i32, buffer)\n"
                    self.assertEqual(renderer.count(failure), 1)
                    call_source = call_source.replace(
                        renderer, renderer.replace(failure, "")
                    )
                    # This fixture has no canonical tool-history rendering.
                    call_source = call_source.replace(
                        "%reusable = scalar.constant 1 : i32",
                        "%reusable = scalar.constant 0 : i32",
                    )
                    path.write_text(call_source)
                    control(
                        address,
                        "POST",
                        "/v1/models/register",
                        202,
                        body=json.dumps(
                            {
                                **declaration,
                                "name": "tools",
                                "base_directory": str(broken),
                            }
                        ),
                    )
                    for options in (
                        {"tools": tools, "tool_choice": "none"},
                        {"tools": [], "tool_choice": "auto"},
                        {"tool_choice": "required"},
                        {
                            "tool_choice": {
                                "type": "function",
                                "function": {"name": "yield"},
                            }
                        },
                        {},
                    ):
                        for streaming in (False, True):
                            result = self.request(
                                address,
                                self.body(model="tools", stream=streaming, **options),
                            )
                            if streaming:
                                returned = [
                                    call
                                    for event in result
                                    for call in event["choices"][0]["delta"].get(
                                        "tool_calls", []
                                    )
                                ]
                            else:
                                returned = result["choices"][0]["message"]["tool_calls"]
                            self.assertEqual(len(returned), 1)
                            self.assertEqual(
                                returned[0]["function"],
                                json.loads(calls)[0]["function"],
                            )

                    for streaming in (False, True):
                        for budget, finish, outputs in (
                            (2, "length", 2),
                            (6, "length", 6),
                            (7, "tool_calls", 7),
                            (16, "tool_calls", 7),
                        ):
                            with self.subTest(streaming=streaming, budget=budget):
                                result = self.request(
                                    address,
                                    self.body(
                                        model="tools",
                                        tools=tools,
                                        stream=streaming,
                                        max_tokens=budget,
                                        **(
                                            {"stream_options": {"include_usage": True}}
                                            if streaming
                                            else {}
                                        ),
                                    ),
                                )
                                if streaming:
                                    self.assertEqual(result[-1]["choices"], [])
                                    usage = result[-1]["usage"]
                                    timings = result[-1]["timings"]
                                    for event in result[:-1]:
                                        self.assertNotIn("timings", event)
                                    chunks = [
                                        event["choices"][0] for event in result[:-1]
                                    ]
                                    self.assertEqual(
                                        chunks[-1]["finish_reason"], finish
                                    )
                                    returned = [
                                        call
                                        for chunk in chunks
                                        for call in chunk["delta"].get("tool_calls", [])
                                    ]
                                else:
                                    usage = result["usage"]
                                    timings = result["timings"]
                                    choice = result["choices"][0]
                                    self.assertEqual(choice["finish_reason"], finish)
                                    returned = choice["message"]["tool_calls"]
                                self.assertEqual(len(returned), 1)
                                self.assertEqual(
                                    returned[0]["function"],
                                    {
                                        "name": "inspect",
                                        "arguments": "{}",
                                    },
                                )
                                self.assertEqual(usage["prompt_tokens"], 5)
                                self.assertEqual(usage["completion_tokens"], outputs)
                                self.assertEqual(usage["total_tokens"], 5 + outputs)
                                self.check_timings(timings, usage)
                    history = directory / "history"
                    shutil.copytree(broken, history)
                    self.check_tool_history(address, declaration, history)
                    result = self.request(address, self.body())
                    self.check_completion(result, "bx", "length", 4, 2)
                self.assertEqual(process.returncode, 0, log.read_text())


if __name__ == "__main__":
    unittest.main()
