from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from app.services.video import frames_dir_for, load_frames

_reader = None
_reader_lock = threading.Lock()


def _load_reader():
    global _reader
    with _reader_lock:
        if _reader is None:
            import easyocr

            try:
                _reader = easyocr.Reader(["en"], gpu=True)
            except Exception:
                _reader = easyocr.Reader(["en"], gpu=False)
        return _reader


def ocr_path(video_id: str) -> Path:
    return frames_dir_for(video_id) / "ocr_text.json"


def _normalize(text: str) -> str:
    """Strip everything but letters/digits so 'MH12 AB-1234' matches 'mh12ab1234'."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def build_ocr_index(video_id: str, frames: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Run OCR once over every extracted frame and cache the results. Vision-LLM
    captions tend to paraphrase or misread exact text (license plates, signs,
    codes); reading it directly is far more reliable for that kind of query."""
    frames = frames if frames is not None else load_frames(video_id)
    reader = _load_reader()

    entries: list[dict[str, Any]] = []
    for frame in frames:
        path = Path(frame["path"])
        if not path.exists():
            continue
        try:
            pieces = reader.readtext(str(path), detail=0)
        except Exception:
            pieces = []
        text = " ".join(pieces)
        entries.append(
            {
                "frame_index": frame["index"],
                "timestamp": frame["timestamp"],
                "text": text,
                "normalized": _normalize(text),
            }
        )

    ocr_path(video_id).write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return entries


def load_ocr_index(video_id: str) -> list[dict[str, Any]] | None:
    path = ocr_path(video_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_or_build_ocr_index(video_id: str) -> list[dict[str, Any]]:
    frames = load_frames(video_id)
    cached = load_ocr_index(video_id)
    if cached is not None and len(cached) == len(frames):
        return cached
    return build_ocr_index(video_id, frames)


def find_text_matches(video_id: str, query: str) -> list[dict[str, Any]]:
    """Exact substring match of the (normalized) query against OCR'd frame text.
    Reliable for specific alphanumeric strings — license plates, codes, signs —
    that CLIP's semantic similarity and small vision-LLM captions tend to miss
    or misread."""
    query_norm = _normalize(query)
    if len(query_norm) < 3:
        return []

    index = get_or_build_ocr_index(video_id)
    return [entry for entry in index if query_norm in entry["normalized"]]
