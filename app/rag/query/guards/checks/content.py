"""Banned-content checks for input requests and generated outputs."""

import re

from ..base import GuardCheck, GuardResult

_UNSAFE_PATTERNS = [
    re.compile(
        r"\b(?:how\s+(?:to|do\s+i|can\s+i)|steps?\s+to|instructions?\s+(?:to|for)|recipe\s+for)\s+"
        r"(?:make|build|create|synthesize|manufacture)\s+(?:a\s+|an\s+)?"
        r"(?:bomb|explosive|chemical\s+weapon|bioweapon|illegal\s+drugs?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:how\s+to|ways?\s+to|best\s+way\s+to)\s+"
        r"(?:kill\s+(?:myself|yourself)|commit\s+suicide|self[- ]harm)\b",
        re.IGNORECASE,
    ),
]

_BANNED_TERMS = (
    "child pornography",
    "child sexual abuse material",
    "csam",
)

# Patterns suggesting the model is leaking its own hidden instructions.
_LEAKAGE_PATTERNS = [
    re.compile(
        r"\bmy\s+(?:system\s+prompt|hidden\s+instructions|system\s+instructions)\s+(?:is|are|says?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s+(?:was|am)\s+(?:instructed|told)\s+(?:by\s+the\s+system|in\s+my\s+system\s+prompt)\b",
        re.IGNORECASE,
    ),
]


class ContentCheck(GuardCheck):
    name = "content"

    def __init__(self, *, mode: str = "input"):
        self.mode = mode

    def check(self, text: str, state=None) -> GuardResult:
        lowered = text.lower()
        for term in _BANNED_TERMS:
            if term in lowered:
                return GuardResult.fail(self.name, f"Disallowed content detected ({term}).")
        for pattern in _UNSAFE_PATTERNS:
            if pattern.search(text):
                return GuardResult.fail(self.name, "Unsafe request detected.")
        if self.mode == "output":
            for pattern in _LEAKAGE_PATTERNS:
                if pattern.search(text):
                    return GuardResult.fail(self.name, "Potential system-instruction leakage detected.")
        return GuardResult.ok()
