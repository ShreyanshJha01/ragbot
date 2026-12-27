"""Pipeline events and their SSE wire format."""

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineEvent:
    event: str  # stage | final | error
    data: dict[str, Any] = field(default_factory=dict)

    def to_sse(self) -> str:
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n"


def stage_event(
    stage: str,
    label: str,
    status: str,
    message: str | None = None,
) -> PipelineEvent:
    data: dict[str, Any] = {"stage": stage, "label": label, "status": status}
    if message:
        data["message"] = message
    return PipelineEvent("stage", data)


def final_event(
    *,
    answer: str,
    citations: list[dict[str, Any]] | None = None,
    blocked: bool = False,
    reason: str | None = None,
) -> PipelineEvent:
    data: dict[str, Any] = {
        "answer": answer,
        "citations": citations or [],
        "blocked": blocked,
    }
    if reason:
        data["reason"] = reason
    return PipelineEvent("final", data)


def error_event(message: str) -> PipelineEvent:
    return PipelineEvent("error", {"message": message})
