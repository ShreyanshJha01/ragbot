"""Output guardrail: validates the final generated answer before it reaches the user."""

from ....config import get_settings
from .base import Guard
from .checks.citation import CitationCheck
from .checks.content import ContentCheck
from .checks.length import LengthCheck
from .checks.pii import PIICheck


class OutputGuard(Guard):
    def __init__(self):
        settings = get_settings()
        super().__init__(
            name="output_guard",
            label="Output guardrails",
            checks=[
                LengthCheck(min_chars=1, max_chars=settings.max_answer_chars),
                PIICheck(),
                ContentCheck(mode="output"),
                CitationCheck(),
            ],
        )
