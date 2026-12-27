from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

from ..config import ALLOWED_EXTENSIONS, get_settings

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

router = APIRouter()


@router.get("/")
def index(request: Request):
    settings = get_settings()
    context = {
        "request": request,
        "app_name": settings.app_name,
        "max_upload_mb": settings.max_upload_mb,
        "max_query_chars": settings.max_query_chars,
        "accept_extensions": ",".join(f".{ext}" for ext in ALLOWED_EXTENSIONS),
        "llm_configured": bool(settings.openrouter_api_key.strip()),
        "main_model": settings.openrouter_main_model,
    }
    return templates.TemplateResponse(request=request, name="index.html", context=context)

