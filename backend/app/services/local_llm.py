from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.config import settings
from app.services.video import frames_dir_for, load_chunks, load_frames

CAPTION_PROMPT = (
    "Describe this single video frame in one short, specific sentence: the main "
    "objects, any action taking place, and the setting. No preamble, no markdown."
)


def captions_path(video_id: str) -> Path:
    return frames_dir_for(video_id) / "captions.json"


def chunk_embeddings_path(video_id: str) -> Path:
    return frames_dir_for(video_id) / "chunk_embeddings.npy"


def ollama_available() -> bool:
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2.0)
        return resp.status_code == 200
    except Exception:
        return False


def get_ollama_status() -> dict[str, Any]:
    reachable = ollama_available()
    return {
        "ollama_enabled": settings.enable_local_llm_chunks,
        "ollama_reachable": reachable,
        "ollama_vision_model": settings.ollama_vision_model,
        "ollama_text_embed_model": settings.ollama_text_embed_model,
    }


def caption_frame(image_path: Path) -> str:
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    resp = httpx.post(
        f"{settings.ollama_base_url}/api/generate",
        json={
            "model": settings.ollama_vision_model,
            "prompt": CAPTION_PROMPT,
            "images": [data],
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    return str(resp.json().get("response", "")).strip()


async def caption_frame_async(image_path: Path, client: httpx.AsyncClient) -> str:
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    resp = await client.post(
        f"{settings.ollama_base_url}/api/generate",
        json={
            "model": settings.ollama_vision_model,
            "prompt": CAPTION_PROMPT,
            "images": [data],
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    return str(resp.json().get("response", "")).strip()


def embed_text(text: str) -> np.ndarray:
    resp = httpx.post(
        f"{settings.ollama_base_url}/api/embeddings",
        json={"model": settings.ollama_text_embed_model, "prompt": text},
        timeout=30.0,
    )
    resp.raise_for_status()
    vec = np.asarray(resp.json().get("embedding") or [], dtype=np.float32)
    if vec.size == 0:
        raise ValueError("Ollama returned an empty embedding")
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def caption_and_embed_frames(
    video_id: str,
    frames: list[dict[str, Any]] | None = None,
    on_progress: Any = None,
) -> None:
    """Caption each keyframe with a local vision LLM, embed the caption with a local
    text-embedding model, and cache both alongside the CLIP frame embeddings.

    `on_progress(done, total)`, if given, is called after each frame so callers can
    persist progress for a "captioning 4/15" style UI instead of a silent multi-minute gap.
    """
    if not ollama_available():
        raise RuntimeError(
            f"Ollama not reachable at {settings.ollama_base_url}. "
            "Install it, run `ollama serve`, and pull "
            f"{settings.ollama_vision_model} + {settings.ollama_text_embed_model}."
        )

    frames = frames if frames is not None else load_frames(video_id)
    if not frames:
        raise ValueError("No frames available to caption")

    total = len(frames)
    captions: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []
    for i, frame in enumerate(frames):
        path = Path(frame["path"])
        if not path.exists():
            if on_progress:
                on_progress(i + 1, total)
            continue
        caption = caption_frame(path)
        if caption:
            vec = embed_text(caption)
            captions.append(
                {
                    "frame_index": frame["index"],
                    "timestamp": frame["timestamp"],
                    "caption": caption,
                }
            )
            vectors.append(vec)
        if on_progress:
            on_progress(i + 1, total)

    if not vectors:
        raise RuntimeError("Ollama produced no usable captions for this video")

    captions_path(video_id).write_text(json.dumps(captions, indent=2), encoding="utf-8")
    np.save(chunk_embeddings_path(video_id), np.stack(vectors).astype(np.float32))


def load_captions(video_id: str) -> list[dict[str, Any]]:
    path = captions_path(video_id)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def load_chunk_embeddings(video_id: str) -> np.ndarray | None:
    path = chunk_embeddings_path(video_id)
    if not path.exists():
        return None
    return np.load(path)


def search_local_llm(video_id: str, query: str) -> list[dict[str, Any]]:
    """Rank chunks by caption-embedding similarity to the query. Returns raw matches
    (timestamp/end/confidence/label/reason) without merging into the CLIP results."""
    captions = load_captions(video_id)
    vectors = load_chunk_embeddings(video_id)
    if not captions or vectors is None or len(captions) != len(vectors):
        return []

    chunks_by_frame = {c["frame_index"]: c for c in load_chunks(video_id)}

    query_vec = embed_text(query)
    scores = vectors @ query_vec
    threshold = settings.local_llm_match_threshold
    top_k = max(1, settings.local_llm_top_k)

    ranked = sorted(enumerate(scores.tolist()), key=lambda x: x[1], reverse=True)

    matches: list[dict[str, Any]] = []
    for idx, score in ranked:
        if score < threshold:
            continue
        item = captions[idx]
        chunk = chunks_by_frame.get(item["frame_index"])
        ts = float(item["timestamp"])
        if any(abs(ts - m["timestamp"]) < 1.5 for m in matches):
            continue
        confidence = float(max(0.0, min(1.0, score)))
        matches.append(
            {
                "timestamp": ts,
                "timestamp_end": float(chunk["end"]) if chunk else ts,
                "confidence": confidence,
                "label": item["caption"],
                "reason": f"Local LLM caption match ({confidence:.2f} similarity)",
                "source": "llm_caption",
            }
        )
        if len(matches) >= top_k:
            break

    matches.sort(key=lambda m: m["timestamp"])
    return matches
