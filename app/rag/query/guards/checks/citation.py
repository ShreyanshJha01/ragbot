"""Validates that citation markers in a generated answer point to real context blocks."""

import re

from ..base import GuardCheck, GuardResult

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class CitationCheck(GuardCheck):
    name = "citation_validity"

    def check(self, text: str, state=None) -> GuardResult:
        if state is None:
            return GuardResult.ok()
        available = len(state.ranked)
        referenced: set[int] = set()
        for match in _CITATION_RE.finditer(text):
            for part in match.group(1).split(","):
                referenced.add(int(part.strip()))
        invalid = sorted(index for index in referenced if index < 1 or index > available)
        if invalid:
            return GuardResult.fail(
                self.name,
                f"Answer cites source(s) that do not exist: {invalid} (available: 1-{available}).",
            )
        return GuardResult.ok()
