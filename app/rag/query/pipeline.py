"""
Query pipeline orchestrator.

Only wires stages together and emits progress events; each stage's logic lives
in its own module so pieces can be swapped independently.

Order:
  input guard -> rewrite -> step-back -> retrieve -> rerank
  -> generate -> output guard (with one regeneration attempt on failure)
"""

from typing import Any, Iterator

from ...config import get_settings
from ..core.llm_openrouter import is_llm_configured
from ..core.reranker import get_reranker
from .events import PipelineEvent, error_event, final_event, stage_event
from .generate import GenerateStage
from .guards.input_guard import InputGuard
from .guards.output_guard import OutputGuard
from .prompts import INPUT_BLOCK_MESSAGE, NO_ANSWER_MESSAGE, OUTPUT_BLOCK_MESSAGE
from .rerank import RerankStage
from .retrieve import RetrieveStage
from .state import QueryState, QueryVariant
from .transforms.rewrite import RewriteTransform
from .transforms.stepback import StepBackTransform


def _short_error(exc: Exception, limit: int = 300) -> str:
    text = str(exc) or exc.__class__.__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _preview(text: str, limit: int = 140) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def stream_query(
    raw_query: str,
    *,
    trace: dict[str, Any] | None = None,
) -> Iterator[PipelineEvent]:
    settings = get_settings()
    state = QueryState(raw_query=(raw_query or "").strip())
    if trace is not None:
        trace["state"] = state

    # 1. Input guardrail
    input_guard = InputGuard()
    yield stage_event(input_guard.name, input_guard.label, "started")
    guard_result = input_guard.run(state.raw_query, state)
    if not guard_result.passed:
        state.blocked = True
        state.block_stage = input_guard.name
        state.block_reason = guard_result.reason
        yield stage_event(input_guard.name, input_guard.label, "blocked", guard_result.reason)
        yield final_event(
            answer=INPUT_BLOCK_MESSAGE,
            citations=[],
            blocked=True,
            reason=guard_result.reason,
        )
        return
    
    yield stage_event(input_guard.name, input_guard.label, "ok")

    if not is_llm_configured():
        yield error_event(
            "OpenRouter API key is not configured. Add OPENROUTER_API_KEY to .env and restart the server."
        )
        return

    # 2. Query transforms: rewrite + step-back (utility model)
    transforms = [RewriteTransform(), StepBackTransform()]
    for transform in transforms:
        yield stage_event(transform.name, transform.label, "started")
        try:
            text = transform.run(state)
        except Exception as exc:
            if transform.name == "rewrite":
                # Fall back to the raw query so retrieval still has a variant.
                state.variants.append(QueryVariant("rewrite", state.raw_query))
            yield stage_event(
                transform.name,
                transform.label,
                "skipped",
                f"Failed, continuing without it: {_short_error(exc)}",
            )
            continue

        if transform.name == "rewrite":
            state.rewritten_query = text
        elif transform.name == "stepback":
            state.stepback_query = text
        state.variants.append(QueryVariant(transform.kind, text))
        yield stage_event(transform.name, transform.label, "ok", f"“{_preview(text)}”")

    # 3. Retrieve
    retrieve_stage = RetrieveStage(top_k=settings.retrieve_top_k)
    yield stage_event(retrieve_stage.name, retrieve_stage.label, "started")
    try:
        state.candidates = retrieve_stage.run(state)
    except Exception as exc:
        yield stage_event(retrieve_stage.name, retrieve_stage.label, "error", _short_error(exc))
        yield error_event(f"Retrieval failed: {_short_error(exc)}")
        return
    yield stage_event(
        retrieve_stage.name,
        retrieve_stage.label,
        "ok",
        f"Found {len(state.candidates)} candidate chunk(s)",
    )

    # 4. Rerank
    rerank_stage = RerankStage(get_reranker(), top_k=settings.rerank_top_k)
    yield stage_event(rerank_stage.name, rerank_stage.label, "started")
    try:
        state.ranked = rerank_stage.run(state)
    except Exception as exc:
        yield stage_event(rerank_stage.name, rerank_stage.label, "error", _short_error(exc))
        yield error_event(f"Reranking failed: {_short_error(exc)}")
        return
    yield stage_event(
        rerank_stage.name,
        rerank_stage.label,
        "ok",
        f"Kept top {len(state.ranked)} chunk(s)",
    )

    # 5. Generate
    generate_stage = GenerateStage()
    yield stage_event(generate_stage.name, generate_stage.label, "started")
    try:
        state.answer, state.citations = generate_stage.run(state)
    except Exception as exc:
        yield stage_event(generate_stage.name, generate_stage.label, "error", _short_error(exc))
        yield error_event(f"Answer generation failed: {_short_error(exc)}")
        return
    if state.answer == NO_ANSWER_MESSAGE:
        yield stage_event(
            generate_stage.name,
            generate_stage.label,
            "ok",
            "No relevant source passages found",
        )
    else:
        yield stage_event(generate_stage.name, generate_stage.label, "ok")

    # 6. Output guardrail (one regeneration attempt on failure)
    output_guard = OutputGuard()
    yield stage_event(output_guard.name, output_guard.label, "started")
    guard_result = output_guard.run(state.answer or "", state)
    if not guard_result.passed:
        yield stage_event(output_guard.name, output_guard.label, "blocked", guard_result.reason)

        yield stage_event(
            generate_stage.name,
            generate_stage.label,
            "started",
            "Retrying after guardrail failure",
        )
        try:
            state.answer, state.citations = generate_stage.run(state, feedback=guard_result.reason)
        except Exception as exc:
            yield stage_event(generate_stage.name, generate_stage.label, "error", _short_error(exc))
            yield error_event(f"Answer regeneration failed: {_short_error(exc)}")
            return
        yield stage_event(generate_stage.name, generate_stage.label, "ok", "Regenerated answer")

        yield stage_event(output_guard.name, output_guard.label, "started")
        guard_result = output_guard.run(state.answer or "", state)
        if not guard_result.passed:
            state.blocked = True
            state.block_stage = output_guard.name
            state.block_reason = guard_result.reason
            yield stage_event(output_guard.name, output_guard.label, "blocked", guard_result.reason)
            yield final_event(
                answer=OUTPUT_BLOCK_MESSAGE,
                citations=[],
                blocked=True,
                reason=guard_result.reason,
            )
            return

    yield stage_event(output_guard.name, output_guard.label, "ok")
    yield final_event(
        answer=state.answer or "",
        citations=[citation.to_dict() for citation in state.citations],
        blocked=False,
    )
