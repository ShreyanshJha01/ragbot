from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..rag.query.events import error_event
from ..rag.query.pipeline import stream_query

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    query: str = Field(default="", max_length=20000)


@router.post("/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    def event_stream():
        try:
            for event in stream_query(request.query):
                yield event.to_sse()
        except Exception:
            yield error_event("Unexpected server error while processing the query.").to_sse()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
        },
    )
