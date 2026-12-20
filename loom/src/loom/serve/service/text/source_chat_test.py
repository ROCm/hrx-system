# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source chat-policy checks through the actual VM and tokenizer."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(sys.argv.pop(1)).resolve()
PACKAGE = Path(sys.argv.pop(1)).resolve().parent


class RequestTest(unittest.TestCase):
    def execute(self, request, response=None, capacity=96, card=None, control=None):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            request_path = directory / "request.json"
            request_path.write_text(request)
            command = [
                str(CHECKER),
                f"--tokenizer={PACKAGE / 'tokenizer.json'}",
                f"--request={request_path}",
                f"--capacity={capacity}",
            ]
            if card is not None:
                command.extend([f"--model={card}", "--preset=check"])
            else:
                command.append(f"--control={control or PACKAGE / 'control.loom'}")
            if response is not None:
                response_path = directory / "response.txt"
                response_path.write_text(response)
                command.append(f"--response={response_path}")
            return subprocess.run(command, capture_output=True, text=True, check=False)

    @staticmethod
    def request(messages=None, **options):
        return json.dumps(
            {
                "model": "fixture-text",
                "stream": True,
                "messages": messages or [{"role": "user", "content": "abxa"}],
                **options,
            }
        )

    def test_prompt_completion_and_assistant_delimiter(self):
        result = self.execute(self.request(), "bx")
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["model"], "fixture-text")
        self.assertEqual(value["prompt"], "abxa")
        self.assertEqual(value["tokens"], [0, 1, 2, 0])
        self.assertEqual(value["checkpoint"], "abxabx")
        self.assertEqual(value["output_cursor"], 2)
        self.assertEqual(value["tool_calls"], [])
        result = self.execute(
            self.request(
                [
                    {"role": "user", "content": "abxa"},
                    {"role": "assistant", "content": "bx"},
                    {"role": "user", "content": "ba"},
                ],
                enable_thinking=False,
                model_options={},
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["prompt"], "abxabx#ba")
        self.assertEqual(value["tokens"], [0, 1, 2, 0, 1, 2, 3, 1, 0])

    def test_escaped_native_keys_cannot_hide_in_extensions(self):
        for member, field in (
            (r'"str\u0065am":false', "stream"),
            (r'"max_completion_token\u0073":1', "max_completion_tokens"),
        ):
            with self.subTest(member=member):
                result = self.execute(self.request()[:-1] + "," + member + "}")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"escaped chat field '{field}'", result.stderr)

        for key in (r"m\u0065ta", r"\u0061_very_long_name_for_a_model_specific_option"):
            with self.subTest(key=key):
                result = self.execute(self.request()[:-1] + ',"' + key + '":1}')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["prompt"], "abxa")

    def test_card_selects_versioned_policy_with_identical_chat_behavior(self):
        request = self.request()
        direct = self.execute(request, "bx")
        selected = self.execute(request, "bx", card=PACKAGE / "native.card.json")
        self.assertEqual(direct.returncode, 0, direct.stderr)
        self.assertEqual(selected.returncode, 0, selected.stderr)
        self.assertEqual(json.loads(selected.stdout), json.loads(direct.stdout))

    def test_card_rejects_unsupported_service_before_compilation(self):
        for kind, version in (("text", 1), ("text", 3), ("image", 1)):
            with self.subTest(kind=kind, version=version):
                document = json.loads((PACKAGE / "native.card.json").read_text())
                document["services"]["chat"] = {"kind": kind, "version": version}
                with tempfile.TemporaryDirectory() as temporary:
                    card = Path(temporary) / "model.json"
                    card.write_text(json.dumps(document))
                    result = self.execute(self.request(), card=card)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("require text service version 2", result.stderr)

    def test_raised_result_preserves_chat_without_render_context(self):
        source = (
            (PACKAGE / "control.loom")
            .read_text()
            .replace("func.def public @chat_begin(", "func.def @fixture_begin(")
        )
        source += """
func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, error {role = raised}, i64) {
  %prefix = buffer.constant utf8("") : buffer
  %ok = error.none : error
  %state = scalar.constant 0 : i64
  func.return %prefix, %ok, %state : buffer, error, i64
}
"""
        with tempfile.TemporaryDirectory() as root:
            control = Path(root) / "control.loom"
            control.write_text(source)
            result = self.execute(self.request(), "bx", control=control)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["checkpoint"], "abxabx")

    def test_output_controls_require_both_callbacks(self):
        source = (PACKAGE / "control.loom").read_text()
        for before, after in (
            ("%phase: i32)", "%phase: i32, %controls: buffer)"),
            (
                "%response: buffer, %truncated: i64)",
                "%response: buffer, %controls: buffer, %truncated: i64, %origin: i64)",
            ),
        ):
            with self.subTest(signature=after), tempfile.TemporaryDirectory() as root:
                self.assertEqual(source.count(before), 1)
                control = Path(root) / "control.loom"
                control.write_text(source.replace(before, after))
                result = self.execute(self.request(), control=control)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("'parse_tools' argument count mismatch", result.stderr)

    def test_invalid_source_reasoning_declaration_rejects_before_rendering(self):
        source = (PACKAGE / "control.loom").read_text()
        declaration = """func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c0 = scalar.constant 0 : i32
  func.return %c0, %c0, %c0 : i32, i32, i32
}"""
        self.assertIn(declaration, source)
        with tempfile.TemporaryDirectory() as temporary:
            control = Path(temporary) / "control.loom"
            for enabled, efforts, default in ((2, 0, 0), (1, 4, 3), (0, 4, 2)):
                replacement = f"""func.def public @chat_reasoning() -> (i32, i32, i32) {{
  %enabled = scalar.constant {enabled} : i32
  %efforts = scalar.constant {efforts} : i32
  %default = scalar.constant {default} : i32
  func.return %enabled, %efforts, %default : i32, i32, i32
}}"""
                control.write_text(source.replace(declaration, replacement))
                result = self.execute(self.request(), control=control)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("source chat_reasoning", result.stderr)

    def test_large_tool_catalog_renders(self):
        def tool(index):
            return {
                "type": "function",
                "function": {
                    "name": f"tool_{index}",
                    "description": f"Fixture tool {index}",
                    "parameters": {"type": "object", "properties": {}},
                },
            }

        tools = [tool(index) for index in range(24)]
        result = self.execute(self.request(tools=tools))
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["prompt"], "#" * 24 + "abxa")
        self.assertEqual(value["tokens"], [3] * 24 + [0, 1, 2, 0])

        tools[-1]["function"]["name"] = tools[7]["function"]["name"]
        result = self.execute(self.request(tools=tools))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["prompt"], "#" * 24 + "abxa")

        result = self.execute(
            self.request(tools=[tool(index) for index in range(4097)])
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("at most 4096 entries", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_media_forms_share_transport_validation(self):
        for kind, diagnostic in (
            ("image_url", "base64 PNG, JPEG, GIF, WebP, or PAM data URL"),
            ("video_url", "data:video/jpeg;base64"),
        ):
            remote = "https://example.com/media"
            for field in (remote, {"url": remote}):
                with self.subTest(kind=kind, field=field):
                    part = {"type": kind, kind: field}
                    request = self.request([{"role": "user", "content": [part]}])
                    result = self.execute(request)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("messages[0].content[0]:", result.stderr)
                    self.assertIn(diagnostic, result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_tool_choice_preserves_declared_catalog_and_prompt(self):
        tool = {
            "type": "function",
            "function": {
                "name": "inspect",
                "description": "Inspect the input",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for choice in (
            None,
            "auto",
            "none",
            "required",
            "unknown",
            {"type": "function", "function": {"name": "yield"}},
        ):
            with self.subTest(choice=choice):
                options = {} if choice is None else {"tool_choice": choice}
                result = self.execute(self.request(tools=[tool], **options))
                self.assertEqual(result.returncode, 0, result.stderr)
                value = json.loads(result.stdout)
                self.assertEqual(value["prompt"], "#abxa")
                self.assertEqual(value["tokens"], [3, 0, 1, 2, 0])

        request = self.request(tools=[tool], tool_choice="none")
        result = self.execute(request.replace('"none"', '"n\\u006fne"'))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["prompt"], "#abxa")

        result = self.execute(self.request(tools=[tool, tool], tool_choice="none"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["prompt"], "##abxa")

    def test_catalog_metadata_is_not_native_policy(self):
        for tool in (
            {"type": "function", "function": {"name": "read", "strict": True}},
            {"type": "custom", "custom": {"name": "read", "format": "text"}},
            {"type": "function", "function": {"name": "read", "parameters": True}},
        ):
            with self.subTest(tool=tool):
                result = self.execute(self.request(tools=[tool]))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["prompt"], "#abxa")

    def test_policy_errors_publish_no_partial_success(self):
        requests = [
            self.request(enable_thinking=True),
            self.request(reasoning_effort="none"),
            self.request(reasoning_effort="high"),
            self.request(reasoning_effort=None),
            self.request(reasoning_effort=False),
            self.request(reasoning_effort=1),
            self.request(reasoning_effort={}),
            self.request(reasoning_effort=[]),
            self.request(preserve_thinking=True),
            self.request(preserve_thinking=False),
            self.request(chat_template_kwargs={"preserve_thinking": True}),
            self.request(chat_template_kwargs={"enable_thinking": False}),
            self.request(chat_template_kwargs={"reasoning_effort": "none"}),
            self.request(chat_template_kwargs={}),
            self.request(chat_template_kwargs={"unknown": True}),
            self.request(chat_template_kwargs={"enable_thinking": "false"}),
            self.request(chat_template_kwargs={"reasoning_effort": None}),
            self.request(chat_template_kwargs={"preserve_thinking": 1}),
            self.request(chat_template_kwargs=[]),
            self.request(model_options={"unknown": True}),
            self.request([{"role": "user", "content": "?"}]),
            self.request(
                [{"role": "assistant", "content": "a", "reasoning_content": "b"}]
            ),
            self.request(enable_thinking=True).replace(
                "enable_thinking", "enable_think\\u0069ng"
            ),
            self.request(model_options={"unknown": True}).replace(
                "model_options", "model_opt\\u0069ons"
            ),
            self.request(temperature=0.7),
            self.request(top_p=0.95),
            self.request(top_k=20),
            self.request(seed=1.5),
        ]
        for request in requests:
            with self.subTest(request=request):
                result = self.execute(request)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("INVALID_ARGUMENT", result.stderr)
                self.assertEqual(result.stdout, "")
        result = self.execute(self.request(), capacity=3)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("input exceeds the available context size", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_deterministic_sampling_options(self):
        result = self.execute(
            self.request(temperature=0, top_p=1, top_k=1, seed=9007199254740993)
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["prompt"], "abxa")


if __name__ == "__main__":
    unittest.main()
