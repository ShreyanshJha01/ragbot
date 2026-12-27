"""Guardrail abstractions: guards compose independent checks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import QueryState


@dataclass
class GuardResult:
    passed: bool
    check: str | None = None
    reason: str | None = None

    @classmethod
    def ok(cls) -> "GuardResult":
        return cls(passed=True)

    @classmethod
    def fail(cls, check: str, reason: str) -> "GuardResult":
        return cls(passed=False, check=check, reason=reason)


class GuardCheck(ABC):
    name: str = "check"

    @abstractmethod
    def check(self, text: str, state: "QueryState | None" = None) -> GuardResult:
        raise NotImplementedError


class Guard(ABC):
    """Runs a list of checks in order and stops at the first failure."""

    def __init__(self, name: str, label: str, checks: list[GuardCheck]):
        self.name = name
        self.label = label
        self.checks = checks

    def run(self, text: str, state: "QueryState | None" = None) -> GuardResult:
        for check in self.checks:
            result = check.check(text, state)
            if not result.passed:
                return result
        return GuardResult.ok()
