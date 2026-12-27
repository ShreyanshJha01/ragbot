from ...core.llm_openrouter import chat_complete
from ..prompts import REWRITE_SYSTEM, REWRITE_USER
from ..state import QueryState
from .base import QueryTransform, clean_line_output


class RewriteTransform(QueryTransform):
    name = "rewrite"
    label = "Rewriting query"
    kind = "rewrite"

    def run(self, state: QueryState) -> str:
        text = chat_complete(
            "utility",
            system=REWRITE_SYSTEM,
            user=REWRITE_USER.format(query=state.raw_query),
            temperature=0.0,
        )
        cleaned = clean_line_output(
            text,
            prefixes=("standalone search query:", "rewritten query:", "rewritten question:", "search query:", "query:"),
        )
        if not cleaned:
            raise ValueError("Rewrite produced an empty query.")
        return cleaned
