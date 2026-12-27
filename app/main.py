from contextlib import asynccontextmanager
from fastapi import FastAPI
from .config import get_settings
from .db import init_db
from .routes import chat, pages, sources



@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_dirs()
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="SUPERBOT", lifespan=lifespan)
    app.include_router(pages.router)
    app.include_router(sources.router)
    app.include_router(chat.router)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
