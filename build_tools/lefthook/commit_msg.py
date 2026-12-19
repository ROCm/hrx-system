#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Formats and validates Git commit message text."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

COMMENT_PREFIX = "#"
SCISSORS_MARKER = ">8"
LINE_LENGTH_LIMIT = 72

LITERAL_ESCAPE_PATTERN = re.compile(r"\\[nr]")
BEAD_ID_PATTERN = re.compile(
    r"\b(?P<id>(?:bd-[0-9a-z]+|loom-[0-9a-z]*[0-9][0-9a-z]*)(?:\.\d+)?)\b",
    re.IGNORECASE,
)
SUBJECT_TAG_PATTERN = re.compile(
    r"^\[(?P<tag>[A-Za-z][A-Za-z0-9]*(?:/[A-Za-z][A-Za-z0-9]*)?)\](?:\s+|$)"
)
AUTOSQUASH_SUBJECT_PREFIX_PATTERN = re.compile(r"^(?P<prefix>fixup|squash|amend)!\s+")
CODE_FENCE_PATTERN = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_SPAN_PATTERN = re.compile(r"(?P<delimiter>`+)(?P<body>.*?)(?P=delimiter)")
INDENTED_CODE_PATTERN = re.compile(r"^(?: {4,}|\t)")
LIST_ITEM_PATTERN = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
MARKDOWN_TABLE_PATTERN = re.compile(r"^\s*\|.*\|\s*$")
URL_PATTERN = re.compile(r"\b(?:[a-z][a-z0-9+.-]*://|www\.)", re.IGNORECASE)
TRAILER_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9-]*: .+")
CO_AUTHOR_PATTERN = re.compile(r"^\s*co-authored-by\s*:\s*(.*)", re.IGNORECASE)
# Several tool names are also given names or surnames. Match whole identities
# and explicit model/agent designations, never a contributor's employer alone.
AI_TOOL_NAME = re.compile(
    r"(?:(?:anthropic )?claude|cursor|(?:github )?copilot(?:-swe-agent)?"
    r"|(?:google )?gemini|gemini-code-assist|openai-codex"
    r"|(?:openai )?(?:codex|chatgpt|gpt-?\d[\w.-]*)"
    r"|aider|windsurf|cline|opencode|devin ai|google jules|amazon q developer"
    r"|qwen code|deepseek|coderabbit|codeium|llm)"
    r"(?:[ -](?:code|opus|sonnet|haiku|fable|agent|assistant|ai|cli|bot|chat)\b.*"
    r"|[ -]v?\d.*| ?[\[(].*)?",
    re.IGNORECASE,
)
AI_AGENT_MARKER = re.compile(
    r"\b(?:ai|llm)[ -](?:coding[ -])?(?:agent|assistant|bot|model|pair programmer)\b",
    re.IGNORECASE,
)
AI_TOOL_EMAIL = re.compile(
    r"(?:(?:no-?reply|claude)@anthropic\.com"
    r"|(?:no-?reply|codex|chatgpt)@openai\.com"
    r"|(?:cursoragent|no-?reply)@cursor\.com"
    r"|(?:\d+\+)?(?:(?:claude|copilot|codex|cursor)\[bot\]"
    r"|(?:copilot-swe-agent|openai-codex|cursoragent|gemini-code-assist"
    r"|devin-ai|google-labs-jules)(?:\[bot\])?)@users\.noreply\.github\.com)",
    re.IGNORECASE,
)
TAG_EXAMPLES = ("[Loom]", "[HRX]", "[HAL]", "[Runtime]", "[Infra]", "[CI]")


@dataclass(frozen=True)
class TagSuggestionRule:
    tag: str
    score: int
    path_prefixes: tuple[str, ...]
    exact_paths: tuple[str, ...] = ()


TAG_SUGGESTION_RULES = (
    TagSuggestionRule(
        tag="[HAL/AMDGPU]",
        score=40,
        path_prefixes=(
            "runtime/src/iree/hal/driver/amd/gpu/",
            "build_tools/amdgpu/",
        ),
    ),
    TagSuggestionRule(
        tag="[Loom/AMDGPU]",
        score=38,
        path_prefixes=(
            "loom/src/loom/target/arch/amdgpu/",
            "loom/py/loom/target/arch/amdgpu/",
        ),
    ),
    TagSuggestionRule(
        tag="[Runtime/VM]",
        score=36,
        path_prefixes=("runtime/src/iree/vm/",),
    ),
    TagSuggestionRule(
        tag="[Loom]",
        score=30,
        path_prefixes=("loom/",),
    ),
    TagSuggestionRule(
        tag="[HRX]",
        score=30,
        path_prefixes=("libhrx/",),
    ),
    TagSuggestionRule(
        tag="[HAL]",
        score=28,
        path_prefixes=("runtime/src/iree/hal/",),
    ),
    TagSuggestionRule(
        tag="[Runtime]",
        score=24,
        path_prefixes=("runtime/src/iree/",),
    ),
    TagSuggestionRule(
        tag="[CI]",
        score=22,
        path_prefixes=(".github/workflows/", "build_tools/devtools/ci"),
    ),
    TagSuggestionRule(
        tag="[Infra]",
        score=20,
        path_prefixes=(
            ".github/",
            "build_tools/",
            "requirements",
            "third_party/",
        ),
        exact_paths=(
            ".bazelrc",
            ".bazelversion",
            "AGENTS.override.md",
            "BUILD.bazel",
            "CONTRIBUTING.md",
            "MODULE.bazel",
            "MODULE.bazel.lock",
            "README.md",
            "WORKSPACE",
            "WORKSPACE.bazel",
            "WORKSPACE.bzlmod",
            "dev.py",
            "lefthook.yml",
        ),
    ),
)


@dataclass(frozen=True)
class CommitMessageDiagnostic:
    line_number: int
    message: str
    text: str
    hint: str = ""
    kind: str = "policy"


def staged_commit_paths() -> list[str]:
    """Returns paths staged for the commit being validated."""

    output = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMRT"],
        cwd=REPO_ROOT,
        text=True,
    )
    return [line for line in output.splitlines() if line]


def commit_message_text_lines(message_text: str) -> list[tuple[int, str]]:
    """Returns user-authored commit message lines with Git comments removed."""

    lines: list[tuple[int, str]] = []
    for line_number, line in enumerate(message_text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith(COMMENT_PREFIX):
            if SCISSORS_MARKER in stripped:
                break
            continue
        lines.append((line_number, line))
    return lines


def commit_message_user_text(message_text: str) -> str:
    """Returns the commit message text that Git would commit."""

    lines = [line for _, line in commit_message_text_lines(message_text)]
    return "\n".join(lines).rstrip() + "\n"


def tag_suggestions_for_paths(paths: Sequence[str]) -> list[str]:
    """Returns ranked subsystem tag suggestions for changed paths."""

    scores: dict[str, int] = {}
    for path in paths:
        for rule in TAG_SUGGESTION_RULES:
            if path in rule.exact_paths or any(
                path.startswith(prefix) for prefix in rule.path_prefixes
            ):
                scores[rule.tag] = scores.get(rule.tag, 0) + rule.score
    if not scores:
        return list(TAG_EXAMPLES)

    order = {rule.tag: index for index, rule in enumerate(TAG_SUGGESTION_RULES)}
    return sorted(scores, key=lambda tag: (-scores[tag], order.get(tag, 999)))[:5]


def tag_hint(paths: Sequence[str]) -> str:
    suggestions = tag_suggestions_for_paths(paths)
    hint = (
        "You need to start the subject with a [Tag], such as "
        f"{', '.join(TAG_EXAMPLES)}. Suggested tag"
        f"{'' if len(suggestions) == 1 else 's'} for the staged paths: "
        f"{', '.join(suggestions)}."
    )
    if paths:
        shown_paths = list(paths[:5])
        path_list = ", ".join(shown_paths)
        if len(paths) > len(shown_paths):
            path_list += f", and {len(paths) - len(shown_paths)} more"
        hint += f" Staged paths considered: {path_list}."
    return hint


def unwrap_autosquash_subject(subject: str) -> tuple[str, bool]:
    """Returns the subject after removing Git autosquash prefixes."""

    unwrapped_subject = subject
    is_autosquash_subject = False
    while True:
        prefix_match = AUTOSQUASH_SUBJECT_PREFIX_PATTERN.match(unwrapped_subject)
        if prefix_match is None:
            return unwrapped_subject, is_autosquash_subject
        is_autosquash_subject = True
        unwrapped_subject = unwrapped_subject[prefix_match.end() :]


def trailer_line_numbers(text_lines: Sequence[tuple[int, str]]) -> set[int]:
    """Returns line numbers that are part of a final Git trailer block."""

    trailer_lines: set[int] = set()
    continuation_lines: list[int] = []
    index = len(text_lines) - 1
    while index >= 0 and text_lines[index][1] == "":
        index -= 1

    while index >= 0:
        line_number, line = text_lines[index]
        if line.startswith((" ", "\t")):
            continuation_lines.append(line_number)
            index -= 1
            continue
        if TRAILER_PATTERN.match(line):
            trailer_lines.add(line_number)
            trailer_lines.update(continuation_lines)
            continuation_lines.clear()
            index -= 1
            continue
        break
    return trailer_lines


def is_markdown_table_line(line: str) -> bool:
    if MARKDOWN_TABLE_PATTERN.match(line):
        return True
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def has_overlong_inline_code_token(line: str) -> bool:
    """Returns whether an inline code span makes a word unwrappable."""

    for match in INLINE_CODE_SPAN_PATTERN.finditer(line):
        token_start = match.start()
        while token_start > 0 and not line[token_start - 1].isspace():
            token_start -= 1
        token_end = match.end()
        while token_end < len(line) and not line[token_end].isspace():
            token_end += 1
        if token_end - token_start > LINE_LENGTH_LIMIT:
            return True
    return False


def is_line_length_exempt(line_number: int, line: str, trailer_lines: set[int]) -> bool:
    """Returns whether line length should be preserved instead of checked."""

    return (
        line_number in trailer_lines
        or INDENTED_CODE_PATTERN.match(line) is not None
        or is_markdown_table_line(line)
        or URL_PATTERN.search(line) is not None
        or has_overlong_inline_code_token(line)
    )


def is_reflowable_body_line(
    line_number: int,
    line: str,
    trailer_lines: set[int],
) -> bool:
    """Returns whether a body line is ordinary prose safe to wrap."""

    if not line or CO_AUTHOR_PATTERN.match(line):
        return False
    if is_line_length_exempt(line_number, line, trailer_lines):
        return False
    if line[0].isspace():
        return False
    if LIST_ITEM_PATTERN.match(line):
        return False
    if line.lstrip().startswith(">"):
        return False
    return True


def protect_inline_code_whitespace(text: str) -> tuple[str, dict[str, str]]:
    """Makes whitespace inside inline code spans indivisible while wrapping."""

    used_characters = set(text)
    whitespace_sentinels: dict[str, str] = {}
    sentinel_replacements: dict[str, str] = {}
    next_sentinel_codepoint = 0xE000

    def sentinel_for(whitespace: str) -> str:
        nonlocal next_sentinel_codepoint
        sentinel = whitespace_sentinels.get(whitespace)
        if sentinel is not None:
            return sentinel
        while (
            next_sentinel_codepoint <= 0xF8FF
            and chr(next_sentinel_codepoint) in used_characters
        ):
            next_sentinel_codepoint += 1
        if next_sentinel_codepoint > 0xF8FF:
            raise ValueError("commit message exhausts inline-code sentinels")
        sentinel = chr(next_sentinel_codepoint)
        next_sentinel_codepoint += 1
        whitespace_sentinels[whitespace] = sentinel
        sentinel_replacements[sentinel] = whitespace
        return sentinel

    protected_parts: list[str] = []
    previous_end = 0
    for match in INLINE_CODE_SPAN_PATTERN.finditer(text):
        protected_parts.append(text[previous_end : match.start()])
        protected_parts.append(
            "".join(
                sentinel_for(character) if character.isspace() else character
                for character in match.group(0)
            )
        )
        previous_end = match.end()
    protected_parts.append(text[previous_end:])
    return "".join(protected_parts), sentinel_replacements


def wrap_prose_paragraph(paragraph_lines: Sequence[str]) -> list[str]:
    """Wraps one prose paragraph without splitting inline code spans."""

    paragraph_text = " ".join(line.strip() for line in paragraph_lines)
    protected_text, sentinel_replacements = protect_inline_code_whitespace(
        paragraph_text
    )
    wrapped_lines = textwrap.wrap(
        protected_text,
        width=LINE_LENGTH_LIMIT,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [""]
    if not sentinel_replacements:
        return wrapped_lines
    translation = str.maketrans(sentinel_replacements)
    return [line.translate(translation) for line in wrapped_lines]


def reflow_commit_message_text(message_text: str) -> str:
    """Reflows ordinary prose paragraphs while preserving structured lines."""

    text_lines = commit_message_text_lines(message_text)
    if not text_lines:
        return "\n"

    subject_line_number = text_lines[0][0]
    trailer_lines = trailer_line_numbers(text_lines)
    output_lines: list[str] = []
    paragraph_lines: list[str] = []
    in_code_block = False

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        output_lines.extend(wrap_prose_paragraph(paragraph_lines))
        paragraph_lines.clear()

    for line_number, line in text_lines:
        is_code_fence = CODE_FENCE_PATTERN.match(line) is not None
        if is_code_fence:
            flush_paragraph()
            output_lines.append(line)
            in_code_block = not in_code_block
            continue

        if (
            in_code_block
            or line_number == subject_line_number
            or not is_reflowable_body_line(line_number, line, trailer_lines)
        ):
            flush_paragraph()
            output_lines.append(line)
            continue

        paragraph_lines.append(line)

    flush_paragraph()
    return "\n".join(output_lines).rstrip() + "\n"


def validate_subject_line(
    line_number: int,
    subject: str,
    changed_paths: Sequence[str],
) -> list[CommitMessageDiagnostic]:
    diagnostics: list[CommitMessageDiagnostic] = []
    if not subject:
        diagnostics.append(
            CommitMessageDiagnostic(
                line_number=line_number,
                message="commit message must start with a non-empty subject line",
                text=subject,
                hint=(
                    "Use a short subject such as "
                    f"{tag_suggestions_for_paths(changed_paths)[0]} Describe the change."
                ),
            )
        )
        return diagnostics

    policy_subject, is_autosquash_subject = unwrap_autosquash_subject(subject)

    if len(policy_subject) > LINE_LENGTH_LIMIT:
        diagnostics.append(
            CommitMessageDiagnostic(
                line_number=line_number,
                message=(
                    f"subject line is {len(policy_subject)} characters; keep it at or "
                    f"below {LINE_LENGTH_LIMIT}"
                ),
                text=policy_subject,
                hint="Move detail into the body and keep the subject crisp.",
            )
        )

    tag_match = SUBJECT_TAG_PATTERN.match(policy_subject)
    if tag_match is None:
        diagnostics.append(
            CommitMessageDiagnostic(
                line_number=line_number,
                message=(
                    "autosquash target subject must start with a bracketed "
                    "subsystem tag"
                    if is_autosquash_subject
                    else "subject line must start with a bracketed subsystem tag"
                ),
                text=policy_subject,
                hint=tag_hint(changed_paths),
            )
        )
    elif policy_subject[tag_match.end() :].strip() == "":
        diagnostics.append(
            CommitMessageDiagnostic(
                line_number=line_number,
                message="subject line must include a description after the tag",
                text=subject,
                hint=(
                    f"Write the subject as {tag_match.group(0).strip()} "
                    "Describe the change."
                ),
            )
        )
    return diagnostics


def validate_line_lengths(
    text_lines: Sequence[tuple[int, str]],
    subject_line_number: int,
) -> list[CommitMessageDiagnostic]:
    diagnostics: list[CommitMessageDiagnostic] = []
    in_code_block = False
    trailer_lines = trailer_line_numbers(text_lines)
    for line_number, line in text_lines:
        if CODE_FENCE_PATTERN.match(line):
            in_code_block = not in_code_block
            continue
        if (
            in_code_block
            or line_number == subject_line_number
            or not line
            or is_line_length_exempt(line_number, line, trailer_lines)
        ):
            continue
        if len(line) > LINE_LENGTH_LIMIT:
            diagnostics.append(
                CommitMessageDiagnostic(
                    line_number=line_number,
                    message=(
                        f"commit message body line is {len(line)} characters; "
                        f"wrap prose to {LINE_LENGTH_LIMIT} columns"
                    ),
                    text=line,
                    hint=(
                        "Wrap this structured or unbreakable line manually; "
                        "ordinary prose is reflowed automatically."
                    ),
                    kind="line-length",
                )
            )
    return diagnostics


def validate_co_authors(
    text_lines: Iterable[tuple[int, str]],
) -> list[CommitMessageDiagnostic]:
    """Check each credit independently, even across multiple trailer blocks."""

    diagnostics = []
    for line_number, line in text_lines:
        match = CO_AUTHOR_PATTERN.match(line)
        if not match:
            continue
        name, _, address = match.group(1).partition("<")
        name = " ".join(name.split())
        if (
            name == "AI"
            or AI_TOOL_NAME.fullmatch(name)
            or AI_AGENT_MARKER.search(name)
            or AI_TOOL_EMAIL.fullmatch(address.partition(">")[0].strip())
        ):
            diagnostics.append(
                CommitMessageDiagnostic(
                    line_number=line_number,
                    message=(
                        "Remove the AI tool's Co-authored-by line and keep human "
                        "credits (see CONTRIBUTING.md)"
                    ),
                    text=line,
                )
            )
    return diagnostics


def validate_commit_message_text(
    message_text: str,
    changed_paths: Sequence[str] = (),
) -> list[CommitMessageDiagnostic]:
    """Returns diagnostics for commit-message policy violations."""

    diagnostics: list[CommitMessageDiagnostic] = []
    text_lines = commit_message_text_lines(message_text)
    if not text_lines:
        diagnostics.append(
            CommitMessageDiagnostic(
                line_number=1,
                message="commit message must start with a non-empty subject line",
                text="",
                hint=(
                    "Use a short subject such as "
                    f"{tag_suggestions_for_paths(changed_paths)[0]} Describe the change."
                ),
            )
        )
        return diagnostics

    subject_line_number, subject = text_lines[0]
    diagnostics.extend(
        validate_subject_line(subject_line_number, subject, changed_paths)
    )
    diagnostics.extend(validate_line_lengths(text_lines, subject_line_number))
    diagnostics.extend(validate_co_authors(text_lines))

    for line_number, line in text_lines:
        literal_escape = LITERAL_ESCAPE_PATTERN.search(line)
        if literal_escape:
            diagnostics.append(
                CommitMessageDiagnostic(
                    line_number=line_number,
                    message=(
                        "literal newline/carriage-return escape sequences are "
                        "not allowed; use real paragraph breaks"
                    ),
                    text=literal_escape.group(0),
                )
            )
        for match in BEAD_ID_PATTERN.finditer(line):
            diagnostics.append(
                CommitMessageDiagnostic(
                    line_number=line_number,
                    message="bead identifiers must not appear in commit messages",
                    text=match.group("id"),
                )
            )
    return diagnostics


def validate_commit_message_file(
    path: Path,
    changed_paths: Sequence[str] = (),
) -> list[CommitMessageDiagnostic]:
    """Reads and validates a Git commit message file."""

    return validate_commit_message_text(
        path.read_text(encoding="utf-8"),
        changed_paths=changed_paths,
    )


def format_commit_message_file(message_file: Path) -> bool:
    """Canonicalizes reflowable prose in a commit message file."""

    message_text = message_file.read_text(encoding="utf-8")
    reflowed_text = reflow_commit_message_text(message_text)
    if reflowed_text == commit_message_user_text(message_text):
        return False
    message_file.write_text(reflowed_text, encoding="utf-8")
    return True


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format",
        action="store_true",
        help=(
            "Print the commit message with ordinary prose paragraphs reflowed "
            "to 72 columns. Structured lines are preserved."
        ),
    )
    parser.add_argument(
        "message_file",
        type=Path,
        help="Git commit message file passed to the commit-msg hook.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_arguments(argv)
    message_text = args.message_file.read_text(encoding="utf-8")
    if args.format:
        print(reflow_commit_message_text(message_text), end="")
        return 0

    if format_commit_message_file(args.message_file):
        print(
            f"[fix] Reflowed commit-message prose to {LINE_LENGTH_LIMIT} columns.",
            file=sys.stderr,
        )

    diagnostics = validate_commit_message_file(
        args.message_file,
        changed_paths=staged_commit_paths(),
    )
    if not diagnostics:
        return 0

    print("commit message policy failed:", file=sys.stderr)
    if any(diagnostic.kind == "line-length" for diagnostic in diagnostics):
        print("", file=sys.stderr)
        print(
            "Structured and unbreakable commit-message body lines must be "
            f"wrapped to {LINE_LENGTH_LIMIT} columns.",
            file=sys.stderr,
        )
        print("", file=sys.stderr)

    for diagnostic in diagnostics:
        print(
            f"  {args.message_file}:{diagnostic.line_number}: "
            f"{diagnostic.message}: {diagnostic.text!r}",
            file=sys.stderr,
        )
        if diagnostic.hint:
            print(f"    hint: {diagnostic.hint}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
