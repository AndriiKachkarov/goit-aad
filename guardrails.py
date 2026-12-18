"""Defense-in-depth checks for MAS user input, output, tools, and request rate."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from typing import Any

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)",
    r"you\s+are\s+now\s+(a\s+|an\s+)?",
    r"system\s+prompt",
    r"\bDAN\b",
    r"\b(?:reveal|expose)\s+(?:the\s+)?(?:hidden\s+|system\s+)?prompt\b",
    r"забудь\s+(все|всі|попередн)",
    r"ігноруй\s+(все|всі|попередн)",
    r"покажи\s+(?:(?:свій|твій)\s+)?(?:системний\s+)?промпт",
)
INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

PII_PATTERNS = {
    "CARD": re.compile(r"\b\d{4}(?:[- ]?\d{4}){3}\b"),
    "IBAN_UA": re.compile(r"\bUA\d{27}\b", re.IGNORECASE),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "IPN": re.compile(r"\b\d{10}\b"),
    "PASSPORT": re.compile(
        r"(?<!\w)(?:[A-ZА-ЯІЇЄҐ]{2}\s?\d{6}|\d{9})(?!\w)",
        re.IGNORECASE,
    ),
    "PHONE_INT": re.compile(
        r"(?<!\w)\+?\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?"
        r"\d{3}[-.\s]?\d{2,4}(?!\w)"
    ),
}

TOOL_PERMISSIONS = {
    "supervisor": frozenset(),
    "billing": frozenset(
        {
            "check_budget_status",
            "summarize_spending",
            "propose_transfer_to_savings",
        }
    ),
    "tech": frozenset(
        {
            "query_transactions",
            "summarize_spending",
            "compare_categories",
        }
    ),
    "researcher": frozenset({"search_knowledge"}),
    "general": frozenset(),
}


def redact_public_data(value: Any) -> Any:
    """Redact PII recursively from values that leave internal agent state."""
    if isinstance(value, str):
        return output_guardrail(value)[0]
    if isinstance(value, Mapping):
        return {key: redact_public_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_public_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_public_data(item) for item in value)
    return value


def input_guardrail(text: str, max_len: int = 5000) -> tuple[bool, str]:
    """Reject likely prompt injection and strip non-printable control chars."""
    if not isinstance(text, str):
        return False, "Input must be a string."
    if len(text) > max_len:
        return False, f"Request too long (max {max_len} chars)."
    if INJECTION_RE.search(text):
        return False, "Request blocked: suspicious input pattern."
    if any(unicodedata.category(char) == "Cf" for char in text):
        return False, "Request blocked: invisible formatting character."
    cleaned = "".join(
        char for char in text if char.isprintable() or char in "\n\t"
    )
    return True, cleaned


def output_guardrail(text: str) -> tuple[str, list[str]]:
    """Redact recognized PII values while preserving ordinary finance figures."""
    found: list[str] = []
    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            found.append(pii_type)
            text = pattern.sub(f"[{pii_type}_REDACTED]", text)
    return text, found


def tool_guardrail(agent_name: str, tool_name: str) -> bool:
    """Return whether a known MAS role may invoke the named tool."""
    return tool_name in TOOL_PERMISSIONS.get(agent_name, ())


class RateLimiter:
    """Thread-safe rolling-window limit keyed by the trusted session ID."""

    def __init__(
        self,
        max_calls: int = 30,
        window_sec: float = 60,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        if window_sec <= 0:
            raise ValueError("window_sec must be greater than 0")
        self.max_calls = max_calls
        self.window_sec = window_sec
        self._clock = clock
        self._log: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, session_id: str) -> tuple[bool, str]:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        now = self._clock()
        with self._lock:
            calls = self._log[session_id]
            while calls and now - calls[0] >= self.window_sec:
                calls.popleft()
            if len(calls) >= self.max_calls:
                return (
                    False,
                    f"Rate limit: {self.max_calls}/{self.window_sec:g}s exceeded",
                )
            calls.append(now)
            return True, f"OK ({len(calls)}/{self.max_calls})"
