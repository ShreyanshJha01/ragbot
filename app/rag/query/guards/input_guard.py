"""Input guardrail: validates the raw user query before any LLM call."""

from ....config import get_settings
from .base import Guard
from .checks.content import ContentCheck
from .checks.injection import PromptInjectionCheck
from .checks.length import LengthCheck
from .checks.pii import PIICheck


class InputGuard(Guard):
    def __init__(self):
        settings = get_settings()
        super().__init__(
            name="input_guard",
            label="Input guardrails",
            checks=[
                LengthCheck(min_chars=1, max_chars=settings.max_query_chars),
                PromptInjectionCheck(),
                PIICheck(),
                ContentCheck(mode="input"),
            ],
        )
