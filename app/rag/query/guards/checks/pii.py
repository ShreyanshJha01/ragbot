"""Regex-based PII detection (emails, phone numbers, cards, SSN/Aadhaar-like IDs)."""

import re

from ..base import GuardCheck, GuardResult

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_AADHAAR_LIKE_RE = re.compile(r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)")
_CARD_RE = re.compile(r"(?<![A-Za-z0-9])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9])")

_PHONE_PATTERNS = [
    re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?(?:\(?\d{1,4}\)?[\s.-]?){2,4}\d{2,4}(?!\w)"),
    re.compile(r"(?<!\d)\(\d{3}\)\s?\d{3}[-.\s]\d{4}(?!\d)"),
    re.compile(r"(?<!\d)\d{3}[-.\s]\d{3}[-.\s]\d{4}(?!\d)"),
    re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)"),
    re.compile(r"(?<!\d)\d{10}(?!\d)"),
]


def _luhn_valid(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _contains_card_number(text: str) -> bool:
    for match in _CARD_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            return True
    return False


def _contains_phone(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PHONE_PATTERNS)


class PIICheck(GuardCheck):
    name = "pii"

    def check(self, text: str, state=None) -> GuardResult:
        if _EMAIL_RE.search(text):
            return GuardResult.fail(self.name, "Personal information detected (email address).")
        if _contains_card_number(text):
            return GuardResult.fail(self.name, "Personal information detected (payment card number).")
        if _SSN_RE.search(text) or _AADHAAR_LIKE_RE.search(text):
            return GuardResult.fail(self.name, "Personal information detected (national ID number).")
        if _contains_phone(text):
            return GuardResult.fail(self.name, "Personal information detected (phone number).")
        return GuardResult.ok()
