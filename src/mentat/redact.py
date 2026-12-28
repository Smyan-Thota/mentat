"""Secret scrubbing and harness-wrapper stripping applied before indexing."""
from __future__ import annotations

import re

PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [^-\n]*PRIVATE KEY-----[\s\S]*?(?:-----END [^-\n]*PRIVATE KEY-----|\Z)"
)
TOKEN_RE = re.compile(
    r"\b(?:gh[pousr]_[\w-]{15,}|github_pat_[\w-]+|sk-(?:proj-)?[\w-]{16,}|"
    r"xox[baprs]-[\w-]+|AKIA[A-Z0-9]{16})\b"
)
ASSIGNMENT_RE = re.compile(
    r"""(?im)(\b(?:[\w-]*(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)|authorization)["']?\s*[:=]\s*)["']?(?:Bearer\s+|Basic\s+)?[^\s,"';}]{8,}"""
)

INJECTED_PREFIXES = (
    "# AGENTS.md instructions",
    "<environment_context>",
    "<turn_aborted>",
    "<subagent_notification>",
    "<system-reminder>",
    "<system_notification",
    "<image ",
    "<user_shell_command>",
    "<send_user_message_question_reply>",
    "<INSTRUCTIONS>",
    "<environment_details>",
)

WRAPPER_RE = re.compile(
    r"^\s*<(in-app-browser-context|external_codex_apps_open_page|heartbeat|skill|"
    r"codex_internal_context|recommended_plugins|realtime_delegation|external_browser_tabs|"
    r"external_codex_apps_writing_block_edits|hc)\b[^>]*>[\s\S]*?</\1>\s*"
)


def redact(value: str) -> str:
    """Scrub private keys, well-known API tokens, and credential assignments."""
    text = PRIVATE_KEY_RE.sub("[redacted key]", value)
    text = TOKEN_RE.sub("[redacted token]", text)
    return ASSIGNMENT_RE.sub(r"\1[redacted]", text).replace("\x00", "").strip()


def strip_harness_wrappers(part: str) -> str:
    """Remove leading harness XML wrappers and discard injected system blocks."""
    while True:
        trimmed, count = WRAPPER_RE.subn("", part, count=1)
        if not count:
            return "" if part.lstrip().startswith(INJECTED_PREFIXES) else part
        part = trimmed
