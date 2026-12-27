"""Query transform abstraction.

Each transform turns the user question into one retrieval variant using the
OpenRouter utility model. Adding a transform means adding a subclass here and
wiring it in ``query/pipeline.py``.
"""

import re
from abc import ABC, abstractmethod

from ..state import QueryState


class QueryTransform(ABC):
    name: str = "transform"
    label: str = "Query transform"
    kind: str = "transform"

    @abstractmethod
    def run(self, state: QueryState) -> str:
        raise NotImplementedError


def clean_line_output(text: str, prefixes: tuple[str, ...] = ()) -> str:
    """Normalizes short query-like LLM output to a single clean line."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    first = lines[0]
    lowered = first.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix.lower()):
            first = first[len(prefix):].strip()
            break
    return first.strip("\"'` ").strip()


