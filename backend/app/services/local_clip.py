from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.config import settings
from app.services.video import format_timestamp, frames_dir_for, load_chunks, load_frames

_model = None
_model_lock = threading.Lock()
_model_error: str | None = None
_model_loaded = False


def embeddings_path(video_id: str) -> Path:
    return frames_dir_for(video_id) / "embeddings.npy"


def get_model_status() -> dict[str, Any]:
    return {
        "local_ready": _model is not None and _model_error is None,
        "local_loaded": _model_loaded,
        "local_error": _model_error,
        "local_model": settings.local_clip_model,
    }


def _load_model():
    global _model, _model_error, _model_loaded
    with _model_lock:
        if _model is not None:
            return _model
        if _model_loaded and _model_error:
            raise RuntimeError(_model_error)
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(settings.local_clip_model)
            _model_error = None
            _model_loaded = True
            return _model
        except Exception as exc:  # noqa: BLE001
            _model_error = str(exc)
            _model_loaded = True
            raise RuntimeError(
                f"Failed to load local CLIP model '{settings.local_clip_model}': {exc}"
            ) from exc


def ensure_model_loaded() -> bool:
    """Try loading the model; return True if ready."""
    try:
        _load_model()
        return True
    except Exception:
        return False


def embed_frames(video_id: str, frames: list[dict[str, Any]] | None = None) -> np.ndarray:
    """Encode all video frames and cache embeddings to disk."""
    frames = frames if frames is not None else load_frames(video_id)
    if not frames:
        raise ValueError("No frames available to embed")

    model = _load_model()
    images: list[Image.Image] = []
    for frame in frames:
        path = Path(frame["path"])
        if not path.exists():
            raise FileNotFoundError(f"Frame missing: {path}")
        images.append(Image.open(path).convert("RGB"))

    vectors = model.encode(
        images,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    arr = np.asarray(vectors, dtype=np.float32)
    out = embeddings_path(video_id)
    np.save(out, arr)
    return arr


def load_embeddings(video_id: str) -> np.ndarray | None:
    path = embeddings_path(video_id)
    if not path.exists():
        return None
    return np.load(path)


def get_or_build_embeddings(video_id: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    frames = load_frames(video_id)
    if not frames:
        raise ValueError("No frames available for this video")

    cached = load_embeddings(video_id)
    if cached is not None and len(cached) == len(frames):
        return frames, cached

    vectors = embed_frames(video_id, frames)
    return frames, vectors


def top_k_frames_for_query(video_id: str, query: str, k: int) -> list[dict[str, Any]]:
    """Rank all extracted frames by CLIP similarity to the query and return the
    top k frame dicts — fast, local, no LLM call. Used to narrow down which
    frames are worth the expensive vision-captioning step."""
    frames, embeddings = get_or_build_embeddings(video_id)
    model = _load_model()

    query_vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].astype(np.float32)

    scores = embeddings @ query_vec
    ranked = sorted(enumerate(scores.tolist()), key=lambda x: x[1], reverse=True)
    top = ranked[: max(1, k)]
    return [frames[idx] for idx, _ in top]


def search_local(video_id: str, query: str) -> dict[str, Any]:
    frames, embeddings = get_or_build_embeddings(video_id)
    model = _load_model()

    query_vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].astype(np.float32)

    scores = embeddings @ query_vec  # cosine sim because both are normalized
    threshold = settings.local_match_threshold
    top_k = max(1, settings.local_top_k)

    ranked = sorted(enumerate(scores.tolist()), key=lambda x: x[1], reverse=True)

    chunks_by_frame = {c["frame_index"]: c for c in load_chunks(video_id)}

    matches: list[dict[str, Any]] = []
    for idx, score in ranked:
        if score < threshold:
            continue
        frame = frames[idx]
        ts = float(frame["timestamp"])
        if any(abs(ts - m["timestamp"]) < 1.5 for m in matches):
            continue
        confidence = float(max(0.0, min(1.0, score)))
        chunk = chunks_by_frame.get(frame["index"])
        matches.append(
            {
                "timestamp": ts,
                "timestamp_end": float(chunk["end"]) if chunk else ts,
                "timestamp_label": format_timestamp(ts),
                "confidence": confidence,
                "label": query,
                "reason": f"Local CLIP similarity {confidence:.2f} at this moment",
                "source": "clip_frame",
            }
        )
        if len(matches) >= top_k:
            break

    matches.sort(key=lambda m: m["timestamp"])

    if matches:
        summary = f'Found {len(matches)} moment(s) matching "{query}" with local CLIP.'
    else:
        summary = "No matching moments found."

    return {
        "matches": matches,
        "summary": summary,
        "provider": "local",
        "frames_analyzed": len(frames),
        "query": query,
    }


def should_precompute_embeddings() -> bool:
    provider = (settings.ai_provider or "local").strip().lower()
    if provider in {"local", "llama"}:
        return True
    if provider == "auto":
        return not (settings.openai_api_key or settings.google_api_key)
    return False