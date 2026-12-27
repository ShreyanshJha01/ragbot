from ..base import GuardCheck, GuardResult


class LengthCheck(GuardCheck):
    name = "length"

    def __init__(self, *, min_chars: int = 1, max_chars: int = 2000):
        self.min_chars = min_chars
        self.max_chars = max_chars

    def check(self, text: str, state=None) -> GuardResult:
        stripped = text.strip()
        if len(stripped) < self.min_chars:
            return GuardResult.fail(self.name, "Text is empty.")
        if len(stripped) > self.max_chars:
            return GuardResult.fail(
                self.name,
                f"Text is too long ({len(stripped)} characters; maximum is {self.max_chars}).",
            )
        return GuardResult.ok()
