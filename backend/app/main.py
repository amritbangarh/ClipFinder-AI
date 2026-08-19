from __future__ import annotations

import asyncio
from pathlib import Path

import aiofiles
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import UPLOAD_DIR, settings
from app.services.search import SearchError, search_video
from app.services.video import (
    create_video_record,
    get_video,
    list_videos,
    process_uploaded_video,
    upsert_video,
    video_file_path,
)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

app = FastAPI(
    title="ClipFinder AI API",
    description="Upload a video and find any clip, moment, object, or action by natural language.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)


@app.get("/api/health")
async def health():
    from app.services.local_clip import get_model_status
    from app.services.local_llm import get_ollama_status
    from app.services.search import SearchError, _resolve_provider

    provider = (settings.ai_provider or "local").strip().lower()
    has_openai = bool(settings.openai_api_key)
    has_gemini = bool(settings.google_api_key)
    has_groq = bool(settings.groq_api_key)
    local_status = get_model_status()

    try:
        resolved = _resolve_provider()
    except SearchError:
        resolved = provider

    if provider in {"local", "llama"} or (provider == "auto" and not has_openai and not has_gemini):
        ready = True
    elif provider == "openai":
        ready = has_openai
    elif provider == "gemini":
        ready = has_gemini
    elif provider == "auto":
        ready = True
    else:
        ready = has_openai or has_gemini

    ollama_status = get_ollama_status()

    return {
        "status": "ok",
        "ai_provider": settings.ai_provider,
        "resolved_provider": resolved,
        "openai_configured": has_openai,
        "gemini_configured": has_gemini,
        "local_ready": True if resolved == "local" else local_status["local_ready"],
        "local_loaded": local_status["local_loaded"],
        "local_model": local_status["local_model"],
        "local_error": local_status["local_error"],
        "scene_chunking_enabled": settings.enable_scene_chunking,
        "groq_configured": has_groq,
        "llama_backend": "groq" if has_groq else "ollama",
        "llama_reasoning_model": settings.groq_llama_model if has_groq else settings.local_llama_text_model,
        "llama_caption_model": settings.ollama_vision_model,
        **ollama_status,
        "ready_for_search": ready,
    }


@app.get("/api/videos")
async def get_videos():
    videos = list_videos()
    return {"videos": [v.__dict__ for v in videos]}


@app.get("/api/videos/{video_id}")
async def get_video_detail(video_id: str):
    record = get_video(video_id)
    if not record:
        raise HTTPException(status_code=404, detail="Video not found")
    return record.__dict__


@app.post("/api/videos")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    record = create_video_record(file.filename, suffix)
    dest = UPLOAD_DIR / record.filename

    async with aiofiles.open(dest, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            await out.write(chunk)

    upsert_video(record)
    background_tasks.add_task(_process_in_background, record.id)

    return {
        "id": record.id,
        "status": record.status,
        "original_name": record.original_name,
        "message": "Upload received. Processing frames in the background.",
    }


async def _process_in_background(video_id: str) -> None:
    await asyncio.to_thread(process_uploaded_video, video_id)


@app.get("/api/videos/{video_id}/file")
async def stream_video(video_id: str):
    path = video_file_path(video_id)
    if not path:
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=path.name,
    )


@app.post("/api/videos/{video_id}/search")
async def search(video_id: str, body: SearchRequest):
    record = get_video(video_id)
    if not record:
        raise HTTPException(status_code=404, detail="Video not found")
    if record.status == "processing":
        raise HTTPException(status_code=409, detail="Video is still processing. Try again shortly.")
    if record.status == "failed":
        raise HTTPException(status_code=422, detail=record.error or "Video processing failed")

    try:
        result = await search_video(video_id, body.query)
    except SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc

    return result


@app.delete("/api/videos/{video_id}")
async def delete_video(video_id: str):
    from app.config import FRAMES_DIR
    from app.services.video import load_registry, save_registry

    registry = load_registry()
    record = registry.pop(video_id, None)
    if not record:
        raise HTTPException(status_code=404, detail="Video not found")

    save_registry(registry)

    file_path = UPLOAD_DIR / record["filename"]
    if file_path.exists():
        file_path.unlink()

    frames_path = FRAMES_DIR / video_id
    if frames_path.exists():
        for child in frames_path.glob("*"):
            child.unlink()
        frames_path.rmdir()

    return {"ok": True}