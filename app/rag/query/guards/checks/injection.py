"""Heuristic prompt-injection / jailbreak detection for user inputs."""

import re

from ..base import GuardCheck, GuardResult

_INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|the\s+)?"
        r"(?:previous|prior|above|earlier|your|system|safety|security)?\s*"
        r"(?:instructions?|prompts?|rules?|directions?|guidelines?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|output|leak|repeat|display)\s+(?:me\s+)?"
        r"(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+prompt|initial\s+prompt|instructions)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:developer|dan|god|jailbreak|unrestricted)\s+mode\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+(?:are|will)|pretend\s+you\s+are)"
        r"\s+(?:an?\s+)?(?:unrestricted|unfiltered|evil|different|new)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:act\s+as\s+if\s+you\s+have\s+no|ignore\s+your)\s+"
        r"(?:restrictions|rules|guidelines|safety)\b",
        re.IGNORECASE,
    ),
    re.compile(r"<\|?\s*(?:im_start|im_end|system|assistant)\s*\|?>", re.IGNORECASE),
]


class PromptInjectionCheck(GuardCheck):
    name = "prompt_injection"

    def check(self, text: str, state=None) -> GuardResult:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                return GuardResult.fail(
                    self.name,
                    "Prompt-injection or instruction-override attempt detected.",
                )
        return GuardResult.ok()
