# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Complete source-tool transactions through the production chat caller."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(sys.argv.pop(1)).resolve()
CONTROL = Path(sys.argv.pop(1)).resolve()


class ToolPolicyTest(unittest.TestCase):
    def execute(
        self,
        calls,
        stream=True,
        messages=None,
        tools=None,
        checker_args=(),
        control_source=None,
        chunk_size=7,
        **options,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            control = CONTROL
            if control_source is not None:
                control = directory / "control.loom"
                control.write_text(control_source, encoding="utf-8")
            tokenizer = directory / "tokenizer.json"
            markers = {"</think>": 128, "<tools>": 129}
            tokenizer.write_text(
                json.dumps(
                    {
                        "added_tokens": [
                            {
                                "id": token_id,
                                "content": spelling,
                                "special": True,
                                "single_word": False,
                                "normalized": False,
                                "lstrip": False,
                                "rstrip": False,
                            }
                            for spelling, token_id in markers.items()
                        ],
                        "decoder": {"type": "ByteFallback"},
                        "model": {
                            "type": "BPE",
                            "vocab": {
                                **{chr(index): index for index in range(128)},
                                **markers,
                                "<0xC3>": 130,
                            },
                            "merges": [],
                        },
                        "post_processor": {
                            "type": "TemplateProcessing",
                            "single": [
                                {"SpecialToken": {"id": "^", "type_id": 0}},
                                {"Sequence": {"id": "A", "type_id": 0}},
                            ],
                            "pair": [],
                            "special_tokens": {
                                "^": {"id": "^", "ids": [94], "tokens": ["^"]}
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            request = directory / "request.json"
            request.write_text(
                json.dumps(
                    {
                        "model": "portable-chat",
                        "messages": messages or [{"role": "user", "content": "hello"}],
                        "stream": stream,
                        "tools": tools
                        if tools is not None
                        else [
                            {
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            }
                            for name in ("read", "list")
                        ],
                        **options,
                    }
                ),
                encoding="utf-8",
            )
            response = directory / "response.txt"
            if isinstance(calls, str):
                response.write_text(calls, encoding="utf-8")
                response_arg = f"--response={response}"
            else:
                response.write_bytes(
                    calls
                    if isinstance(calls, bytes)
                    else struct.pack(f"<{len(calls)}i", *calls)
                )
                response_arg = f"--response_tokens={response}"
            return subprocess.run(
                [
                    str(CHECKER),
                    f"--control={control}",
                    f"--tokenizer={tokenizer}",
                    f"--request={request}",
                    response_arg,
                    f"--response_chunk_size={chunk_size}",
                    *checker_args,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )

    def test_render_context_contract(self):
        source = CONTROL.read_text().replace(
            "func.def public @chat_end(", "func.def @fixture_end("
        )
        cases = [
            ("", "", "'chat_end' argument count mismatch"),
            (
                ", %context: buffer",
                """
  %origin = index.constant 0 : offset
  %byte = scalar.constant 65 : i32
  buffer.store.i8 %byte, %context[%origin]
""",
                "PERMISSION_DENIED",
            ),
        ]
        for context, body, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                control_source = (
                    source
                    + f"""
func.def public @chat_end(%state: i64{context}) -> (buffer, i64) {{
  {body}
  %empty = buffer.constant utf8("") : buffer
  func.return %empty, %state : buffer, i64
}}
"""
                )
                result = self.execute("[]", control_source=control_source)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)

    def test_render_context_distinguishes_empty_from_null(self):
        source = CONTROL.read_text().replace(
            "func.def public @chat_begin(", "func.def @fixture_begin("
        )
        cases = [
            ('%context = buffer.constant utf8("") : buffer', None),
            (
                "%context = buffer.null : buffer",
                "source returned a null chat render context",
            ),
        ]
        for context, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                control_source = (
                    source
                    + f"""
func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64, buffer) {{
  %empty = buffer.constant utf8("") : buffer
  %state = scalar.constant 0 : i64
  {context}
  func.return %empty, %state, %context : buffer, i64, buffer
}}
"""
                )
                result = self.execute("[]", control_source=control_source)
                if diagnostic:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(diagnostic, result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_count_includes_source_selected_beginning_of_sequence(self):
        result = self.execute("[]")
        self.assertEqual(result.returncode, 0, result.stderr)
        prepared = json.loads(result.stdout)
        self.assertEqual(prepared["tokens"], [ord("^"), *map(ord, prepared["prompt"])])
        # Exactly the rendered characters fit. Only the source's BOS puts
        # this prompt over the window.
        result = self.execute(
            "[]",
            checker_args=("--count_only=true", f"--capacity={len(prepared['prompt'])}"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["input_tokens"], len(prepared["tokens"])
        )

    @staticmethod
    def call(name="read", arguments='{"path":"a"}'):
        return {
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }

    def test_control_ids_frame_the_response_but_literal_spellings_do_not(self):
        call = self.call("read", "{}")
        # ByteFallback must flush the incomplete UTF-8 prefix before </think>.
        ids = [*b"why", 130, 128, *b"print('</think><tools>')", 129]
        ids.extend(json.dumps([call]).encode())
        for chunk_size in (0, 1, len(ids)):
            with self.subTest(chunk_size=chunk_size):
                result = self.execute(ids, chunk_size=chunk_size)
                self.assertEqual(result.returncode, 0, result.stderr)
                value = json.loads(result.stdout)
                self.assertEqual(value["reasoning_content"], "why\ufffd")
                self.assertEqual(value["content"], "print('</think><tools>')")
                self.assertEqual(
                    value["tool_calls"], [{"id": "call_1_0", "index": 0, **call}]
                )

    def test_replayed_tokens_require_valid_ids_and_one_input_format(self):
        for tokens, arguments, diagnostic in (
            (b"\x01", (), "requires whole i32 IDs"),
            ([-1], (), "unknown response token -1"),
            ([128, 131], (), "unknown response token 131"),
            ([128], ("--response=ambiguous",), "mutually exclusive"),
        ):
            with self.subTest(tokens=tokens):
                result = self.execute(tokens, checker_args=arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(diagnostic, result.stderr)

    def test_template_and_user_can_emit_the_same_control_spelling(self):
        source = CONTROL.read_text(encoding="utf-8")
        for role in ("chat_begin", "chat_end", "prepare_input", "complete_text"):
            source = source.replace(
                f"func.def public @{role}(", f"func.def @plain_{role}("
            )
        source += """
func.decl import("input") @encode_prompt(%text: buffer, %flags: i32, %capacity: i64, %controls: buffer) -> (buffer, i64)
func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64, buffer) {
  %prefix = buffer.constant utf8("<tools>") : buffer
  %state = scalar.constant 0 : i64
  %separator = buffer.constant utf8(": ") : buffer
  func.return %prefix, %state, %separator : buffer, i64, buffer
}
func.def public @chat_end(%state: i64, %separator: buffer) -> (buffer, i64, buffer) {
  %tail, %next = func.call @plain_chat_end(%state, %separator) : (i64, buffer) -> (buffer, i64)
  // Only the first seven bytes came from chat_begin.
  %controls = buffer.constant bytes("000000000000000007000000") : buffer
  func.return %tail, %next, %controls : buffer, i64, buffer
}
func.def public @prepare_input(%text: buffer, %media: buffer, %count: i64, %format: i32, %boundary: i32, %capacity: i64, %controls: buffer) -> (buffer, i64, buffer) {
  %flags = scalar.constant 65536 : i32
  %one = scalar.constant 1 : i64
  %measure = scalar.constant -1 : i64
  %measuring = scalar.cmpi eq, %capacity, %measure : i64
  %bounded = scalar.addi %capacity, %one : i64
  %probe = scf.select %measuring, %measure, %bounded : i64
  %ids, %length = func.call @encode_prompt(%text, %flags, %probe, %controls) : (buffer, i32, i64, buffer) -> (buffer, i64)
  %fits = scalar.cmpi ule, %length, %capacity : i64
  %empty = buffer.constant utf8("") : buffer
  %output = scf.select %fits, %ids, %empty : buffer
  func.return %output, %length, %empty : buffer, i64, buffer
}
func.def public @complete_text(%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial: i64, %final: i64, %controls: buffer) -> (buffer, i32, buffer) {
  %history, %reuse = func.call @plain_complete_text(%prompt, %response, %content, %reasoning, %tools, %initial, %final) : (buffer, buffer, buffer, buffer, buffer, i64, i64) -> (buffer, i32)
  func.return %history, %reuse, %controls : buffer, i32, buffer
}
"""
        calls = json.dumps([self.call("read", "<tools>")])
        messages = [{"role": "user", "content": "<tools>"}]
        result = self.execute(calls, messages=messages, control_source=source)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["tokens"], [129, *b"user: <tools>\nassistant: "])
        self.assertEqual(value["checkpoint"], value["prompt"] + calls + "\n")
        self.assertTrue(value["reusable"])

        # The first call resolved the writable range to one ID. The count
        # retry must receive all seven original bytes again.
        result = self.execute(
            calls,
            messages=messages,
            control_source=source,
            checker_args=("--count_only=true", "--capacity=2"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["input_tokens"], len(value["tokens"])
        )

    def test_complete_records_have_stable_ids_and_decoded_values(self):
        arguments = json.dumps({"path": 'λ\n"a"'}, ensure_ascii=False)
        calls = [self.call(arguments=arguments), self.call("list", "{}")]
        source = json.dumps(calls).replace('"read"', '"r\\u0065ad"')
        for stream in (False, True):
            with self.subTest(stream=stream):
                result = self.execute(source, stream)
                self.assertEqual(result.returncode, 0, result.stderr)
                value = json.loads(result.stdout)
                expected = [
                    {"id": f"call_1_{index}", **call}
                    for index, call in enumerate(calls)
                ]
                if stream:
                    for index, call in enumerate(expected):
                        call["index"] = index
                self.assertEqual(value["tool_calls"], expected)
                self.assertEqual(value["content"], "")
                self.assertEqual(
                    value["checkpoint"],
                    value["prompt"] + "read: " + arguments + "\nlist: {}\n\n",
                )
                self.assertFalse(value["reusable"])

    def test_grouped_xml_calls_have_individual_ids_and_history(self):
        # Keep the fixture's control-token handling and decode its tool suffix
        # with the optional XML import before returning records to the host.
        control = CONTROL.read_text(encoding="utf-8").replace(
            "func.def public @parse_tools(", "func.def @tool_suffix("
        )
        control += """
func.decl import("tools") @parse_xml(%schemas: buffer, %text: buffer, %truncated: i64) -> (buffer)
func.def public @parse_tools(%schemas: buffer, %response: buffer, %controls: buffer, %truncated: i64, %origin: i64) -> (buffer) {
  %suffix = func.call @tool_suffix(%schemas, %response, %controls, %truncated, %origin) : (buffer, buffer, buffer, i64, i64) -> (buffer)
  %calls = func.call @parse_xml(%schemas, %suffix, %truncated) : (buffer, buffer, i64) -> (buffer)
  func.return %calls : buffer
}
"""
        group = (
            b"<tool_call><function=read><parameter=path>a</parameter></function>"
            b"<function=list></function></tool_call>"
        )
        partial = b"<tool_call><function=discard></function><function="
        for stream in (False, True):
            for tail in (b"", partial):
                with self.subTest(stream=stream, truncated=bool(tail)):
                    result = self.execute(
                        [*b"Checking.\n", 129, *group, *tail],
                        stream=stream,
                        control_source=control,
                        chunk_size=1,
                        checker_args=("--response_truncated=true",) if tail else (),
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    value = json.loads(result.stdout)
                    expected = [
                        {"id": "call_1_0", **self.call()},
                        {"id": "call_1_1", **self.call("list", "{}")},
                    ]
                    if stream:
                        for index, call in enumerate(expected):
                            call["index"] = index
                    self.assertEqual(value["tool_calls"], expected)
                    self.assertEqual(value["content"], "Checking.\n")
                    self.assertEqual(
                        value["checkpoint"],
                        value["prompt"] + 'Checking.\nread: {"path":"a"}\nlist: {}\n\n',
                    )
                    self.assertFalse(value["reusable"])

    def test_later_invalid_record_publishes_no_partial_result(self):
        invalid = (
            {"type": "function", "function": {"name": "read"}},
            {"type": "function", "function": {"arguments": "{}"}},
            {"type": "function", "function": {"name": "read", "arguments": {}}},
            {"function": {"name": "read", "arguments": "{}"}},
            {"type": None, "function": {"name": "read", "arguments": "{}"}},
            {"type": "unknown", "function": {"name": "read", "arguments": "{}"}},
            {
                "type": "function",
                "function": {"name": "read", "arguments": "{}", "extra": 1},
            },
            [],
        )
        for final in invalid:
            with self.subTest(final=final):
                result = self.execute(json.dumps([self.call(), final]))
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("INVALID_ARGUMENT", result.stderr)
                self.assertIn("tool call record 1 failed", result.stderr)

    def test_invalid_returned_record_set_identifies_source_root(self):
        result = self.execute("[not-json")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            "source parse_tools returned invalid tool-call records", result.stderr
        )

    def test_renderer_owns_name_policy_for_history_and_generated_calls(self):
        calls = [self.call(), self.call("", "{}")]
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": None, "tool_calls": calls},
        ]
        # The portable formatter accepts both names. The same request must
        # reach a stricter renderer without losing either call.
        result = self.execute("[]", messages=messages)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertIn('read: {"path":"a"}\n: {}\n', value["prompt"])
        self.assertEqual(
            json.loads(bytes(value["request_options"]))["messages"], messages
        )

        control = CONTROL.read_text(encoding="utf-8")
        declaration = (
            'func.decl import("input") @encode(%text: buffer, %flags: i32, '
            "%capacity: i64) -> (buffer, i64)\n"
        )
        self.assertIn(declaration, control)
        control = control.replace(
            declaration,
            declaration + '\nfunc.decl import("input") @require(%condition: i32, '
            "%diagnostic: buffer)\n",
            1,
        )
        signature = (
            "func.def public @render_tool(%name: buffer, %arguments: buffer, "
            "%ordinal: i64) -> (buffer, i64) {\n"
        )
        self.assertIn(signature, control)
        control = control.replace(
            signature,
            signature
            + "  %name_length = buffer.length %name\n"
            + "  %bytes = index.cast %name_length : offset to i64\n"
            + "  %zero = scalar.constant 0 : i64\n"
            + "  %valid = scalar.cmpi ne, %bytes, %zero : i64\n"
            + "  %condition = scalar.extui %valid : i1 to i32\n"
            + '  %diagnostic = buffer.constant utf8("empty tool name") : buffer\n'
            + "  func.call @require(%condition, %diagnostic) : (i32, buffer)\n",
            1,
        )
        result = self.execute("[]", control_source=control, messages=messages)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("messages[1].tool_calls[1]: empty tool name", result.stderr)

        result = self.execute(json.dumps(calls), control_source=control)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            "source render_tool failed for tool call 1: empty tool name",
            result.stderr,
        )

    def test_argument_strings_are_opaque_to_the_protocol(self):
        calls = [
            self.call("unknown_tool", '{"q":"where?"}'),
            self.call(arguments='{"path":"one","path":"two"}'),
            self.call(arguments='{"path":'),
        ]
        for stream in (False, True):
            with self.subTest(stream=stream):
                result = self.execute(json.dumps(calls), stream=stream)
                self.assertEqual(result.returncode, 0, result.stderr)
                value = json.loads(result.stdout)
                self.assertEqual(
                    [call["function"] for call in value["tool_calls"]],
                    [call["function"] for call in calls],
                )
                self.assertFalse(value["reusable"])

    def test_generated_calls_are_not_checked_against_request_policy(self):
        calls = [self.call("yield", '{"result":"done"}')]
        for stream in (False, True):
            for options in (
                {"tools": []},
                {"tool_choice": "none"},
                {"tool_choice": "required"},
                {"tool_choice": {"type": "function", "function": {"name": "read"}}},
            ):
                with self.subTest(stream=stream, options=options):
                    result = self.execute(json.dumps(calls), stream=stream, **options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    value = json.loads(result.stdout)
                    retained_request = json.loads(bytes(value["request_options"]))
                    for name, expected in options.items():
                        self.assertEqual(retained_request[name], expected)
                    self.assertEqual(
                        value["tool_calls"][0]["function"], calls[0]["function"]
                    )
                    self.assertIn('yield: {"result":"done"}', value["checkpoint"])

    def test_native_admission_does_not_define_model_options(self):
        # This policy ignores model options. Native transport must not impose
        # another model's names, types, or template keyword vocabulary.
        options = {
            "temperature": {"schedule": [1, 0]},
            "top_k": None,
            "reasoning_effort": {"budget": 64},
            "model_options": ["custom"],
            "chat_template_kwargs": {"custom_option": True},
            "parallel_tool_calls": False,
            "response_format": {"type": "json_object"},
            "stop": ["done"],
            "user": "client",
            "n": 1,
            "logprobs": True,
            "top_logprobs": 5,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "store": True,
        }
        result = self.execute("[]", **options)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["prompt"], "user: hello\nassistant: ")
        retained_request = json.loads(bytes(value["request_options"]))
        for name, expected in options.items():
            self.assertEqual(retained_request[name], expected)

    def test_message_extensions_reach_source_unchanged(self):
        messages = [{"role": "user", "content": "hello", "model_metadata": {"mode": 7}}]
        result = self.execute("[]", messages=messages)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(
            json.loads(bytes(value["request_options"]))["messages"], messages
        )

    def test_history_extensions_and_nullable_fields_reach_source_unchanged(self):
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello", "cache_control": {}}],
                "name": None,
                "tool_calls": None,
                "reasoning_content": None,
                "tool_call_id": None,
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        **self.call(),
                        "index": 0,
                        "function": {**self.call()["function"], "extension": True},
                    }
                ],
            },
        ]
        result = self.execute("[]", messages=messages)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertIn('read: {"path":"a"}', value["prompt"])
        self.assertEqual(
            json.loads(bytes(value["request_options"]))["messages"], messages
        )

    def test_replay_preserves_prompt_and_tokens_across_call_representations(self):
        arguments = {"path": "a\\b", "offsets": [0, 3]}
        encoded = json.dumps(arguments)
        for stream in (False, True):
            generated = self.execute(json.dumps([self.call(arguments=encoded)]), stream)
            self.assertEqual(generated.returncode, 0, generated.stderr)
            record = json.loads(generated.stdout)["tool_calls"][0]
            self.assertEqual(record.pop("type"), "function")
            self.assertEqual(record["function"]["arguments"], encoded)
            reply = {"role": "tool", "tool_call_id": record["id"], "content": "ok"}
            for tag in ({"type": "function"}, {}, {"type": None}):
                for payload in (encoded, arguments):
                    with self.subTest(stream=stream, tag=tag, payload=payload):
                        call = {
                            **record,
                            **tag,
                            "function": {**record["function"], "arguments": payload},
                        }
                        messages = [
                            {"role": "user", "content": "hello"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [call],
                            },
                            reply,
                        ]
                        result = self.execute("[]", stream, messages=messages)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        value = json.loads(result.stdout)
                        prompt = f"user: hello\nassistant: read: {encoded}\n\ntool: ok\nassistant: "
                        self.assertEqual(value["prompt"], prompt)
                        self.assertEqual(value["tokens"], list(b"^" + prompt.encode()))
                        self.assertEqual(
                            json.loads(bytes(value["request_options"]))["messages"],
                            messages,
                        )

    def test_replay_rejects_ambiguous_or_malformed_calls(self):
        function = {"function": self.call()["function"]}
        for call in (
            {**function, "type": "custom"},
            {**function, "type": False},
            {**function, "custom": {"name": "other", "input": ""}},
            {**function, "type": None, "custom": {}},
            {**function, "type": "function", "custom": {}},
            {"type": None},
            {"function": {"name": "read"}},
            *(self.call(arguments=a) for a in (None, 1, False, [])),
        ):
            with self.subTest(call=call):
                result = self.execute(
                    "[]",
                    messages=[
                        {"role": "user", "content": "hello"},
                        {
                            "role": "assistant",
                            "tool_calls": [self.call(arguments={}), call],
                        },
                    ],
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("INVALID_ARGUMENT", result.stderr)
                self.assertIn("messages[1].tool_calls[1]:", result.stderr)
                self.assertEqual(result.stdout, "")
        for call in (function, self.call(arguments={})):
            with self.subTest(role="user", call=call):
                result = self.execute(
                    "[]", messages=[{"role": "user", "tool_calls": [call]}]
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("INVALID_ARGUMENT", result.stderr)

    def test_harness_repairs_read_without_replaying_completed_image(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "$defs": {"path": {"type": "string"}},
                        "properties": {
                            "path": {"$ref": "#/$defs/path"},
                            "offset": {
                                "anyOf": [{"type": "integer"}, {"type": "null"}]
                            },
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            },
            {"type": "function", "function": {"name": "generate_image"}},
        ]
        image = {
            "id": "call_previous_0",
            **self.call("generate_image", '{"prompt":"CI dashboard"}'),
        }
        for stream in (False, True):
            with self.subTest(stream=stream):
                messages = [
                    {
                        "role": "user",
                        "content": "Generate a dashboard, then read its CSS.",
                    },
                    {"role": "assistant", "content": None, "tool_calls": [image]},
                    {
                        "role": "tool",
                        "tool_call_id": image["id"],
                        "content": '{"image":"already-created.png"}',
                    },
                ]
                result = self.execute(
                    json.dumps([self.call(arguments='{"q":"styles.css"}')]),
                    stream=stream,
                    messages=messages,
                    tools=tools,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                failed_call = json.loads(result.stdout)["tool_calls"][0]
                failed_call.pop("index", None)
                messages.extend(
                    [
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [failed_call],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": failed_call["id"],
                            "content": "Invalid arguments for read: missing required property path",
                        },
                    ]
                )
                corrected = self.call(arguments='{"path":"styles.css"}')
                result = self.execute(
                    json.dumps([corrected]),
                    stream=stream,
                    messages=messages,
                    tools=tools,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                value = json.loads(result.stdout)
                self.assertEqual(len(value["tool_calls"]), 1)
                self.assertEqual(
                    value["tool_calls"][0]["function"], corrected["function"]
                )
                self.assertEqual(value["prompt"].count("generate_image:"), 1)
                self.assertIn("already-created.png", value["prompt"])
                self.assertIn('read: {"q":"styles.css"}', value["prompt"])
                self.assertIn("missing required property path", value["prompt"])

    def test_history_and_generated_calls_share_decoded_function_fields(self):
        call = {"id": "call_1_0", **self.call(arguments="{}")}
        call["function"]["name"] = "r\\u0065ad"
        # The request writer preserves this literal backslash. A decoded name
        # remains literal; only JSON syntax escapes are decoded by the parser.
        result = self.execute(
            "[]",
            messages=[
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "user", "content": "hello"},
            ],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("r\\u0065ad: {}\n", json.loads(result.stdout)["prompt"])
        del call["function"]["name"]
        result = self.execute(
            "[]",
            messages=[
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "user", "content": "hello"},
            ],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            "messages[0].tool_calls[0]: missing chat field 'name'", result.stderr
        )


if __name__ == "__main__":
    unittest.main()
