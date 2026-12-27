from ...core.llm_openrouter import chat_complete
from ..prompts import STEPBACK_SYSTEM, STEPBACK_USER
from ..state import QueryState
from .base import QueryTransform, clean_line_output


class StepBackTransform(QueryTransform):
    name = "stepback"
    label = "Step-back prompting"
    kind = "stepback"

    def run(self, state: QueryState) -> str:
        text = chat_complete(
            "utility",
            system=STEPBACK_SYSTEM,
            user=STEPBACK_USER.format(query=state.raw_query),
            temperature=0.0,
        )
        cleaned = clean_line_output(
            text,
            prefixes=("step-back question:", "step back question:", "stepback question:", "question:"),
        )
        if not cleaned:
            raise ValueError("Step-back produced an empty question.")
        return cleaned
