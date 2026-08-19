from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, FRAMES_DIR, UPLOAD_DIR, settings


@dataclass
class VideoRecord:
    id: str
    filename: str
    original_name: str
    duration: float
    width: int
    height: int
    fps: float
    frame_count: int
    created_at: str
    status: str
    error: str | None = None
    caption_done: int = 0
    caption_total: int = 0


def _registry_path() -> Path:
    return DATA_DIR / "videos.json"


def load_registry() -> dict[str, dict[str, Any]]:
    path = _registry_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, dict[str, Any]]) -> None:
    _registry_path().write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )


def get_video(video_id: str) -> VideoRecord | None:
    registry = load_registry()
    raw = registry.get(video_id)
    if not raw:
        return None
    return VideoRecord(**raw)


def upsert_video(record: VideoRecord) -> None:
    registry = load_registry()
    registry[record.id] = asdict(record)
    save_registry(registry)


def list_videos() -> list[VideoRecord]:
    registry = load_registry()
    videos = [VideoRecord(**v) for v in registry.values()]
    return sorted(videos, key=lambda v: v.created_at, reverse=True)


def video_file_path(video_id: str) -> Path | None:
    record = get_video(video_id)
    if not record:
        return None
    path = UPLOAD_DIR / record.filename
    return path if path.exists() else None


def frames_dir_for(video_id: str) -> Path:
    path = FRAMES_DIR / video_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def probe_video(path: Path) -> dict[str, float | int]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)

    video_stream = next(
        (s for s in payload.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if not video_stream:
        raise ValueError("No video stream found in uploaded file")

    duration = float(payload.get("format", {}).get("duration") or video_stream.get("duration") or 0)
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)

    fps_raw = video_stream.get("r_frame_rate") or "0/1"
    try:
        num, den = fps_raw.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except Exception:
        fps = 0.0

    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
    }


def _extract_frames_fixed_interval(
    video_path: Path, out_dir: Path, interval: float
) -> list[dict[str, Any]]:
    """Sample one frame every `interval` seconds across the whole video."""
    pattern = str(out_dir / "frame_%06d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps=1/{interval}",
        "-q:v",
        "3",
        pattern,
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)

    frames: list[dict[str, Any]] = []
    for idx, frame_path in enumerate(sorted(out_dir.glob("frame_*.jpg"))):
        timestamp = round(idx * interval, 2)
        frames.append(
            {
                "index": idx,
                "timestamp": timestamp,
                "path": str(frame_path),
                "filename": frame_path.name,
            }
        )
    if not frames:
        raise ValueError("ffmpeg produced no frames at fixed interval")
    return frames


def _extract_frames_scene_chunks(
    video_path: Path, out_dir: Path, duration: float
) -> list[dict[str, Any]]:
    """Partition the video by real scene cuts, then grab one keyframe per chunk."""
    from app.services.scene_detect import detect_scene_boundaries

    boundaries = detect_scene_boundaries(video_path, duration)
    if len(boundaries) < 2:
        raise ValueError("scene detection produced no usable chunks")
    if len(boundaries) - 1 > 300:
        raise ValueError("too many scene cuts for per-chunk keyframe extraction")

    frames: list[dict[str, Any]] = []
    for idx in range(len(boundaries) - 1):
        start, end = boundaries[idx], boundaries[idx + 1]
        ts = min(round(start + (end - start) / 2, 2), max(0.0, duration - 0.05))
        frame_path = out_dir / f"frame_{idx:06d}.jpg"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(ts),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(frame_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        if not frame_path.exists():
            continue
        frames.append(
            {
                "index": idx,
                "timestamp": ts,
                "path": str(frame_path),
                "filename": frame_path.name,
                "chunk_start": round(start, 2),
                "chunk_end": round(end, 2),
            }
        )
    if not frames:
        raise ValueError("scene chunking produced no frames")
    return frames


def _chunks_from_frames(frames: list[dict[str, Any]], fallback_span: float) -> list[dict[str, Any]]:
    """Derive a start/end range per frame, whether it came from scene chunks or fixed sampling."""
    chunks: list[dict[str, Any]] = []
    for i, frame in enumerate(frames):
        if "chunk_start" in frame:
            start, end = frame["chunk_start"], frame["chunk_end"]
        else:
            start = frame["timestamp"]
            end = frames[i + 1]["timestamp"] if i + 1 < len(frames) else start + fallback_span
        chunks.append(
            {
                "index": i,
                "frame_index": frame["index"],
                "start": round(start, 2),
                "end": round(end, 2),
                "keyframe_timestamp": frame["timestamp"],
            }
        )
    return chunks


def extract_frames(
    video_path: Path,
    video_id: str,
    interval: float | None = None,
    duration: float | None = None,
) -> list[dict[str, Any]]:
    """Extract keyframes (scene-chunked when possible, fixed-interval otherwise)."""
    interval = interval or settings.frame_interval_seconds
    out_dir = frames_dir_for(video_id)

    # Clear previous frames
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    frames: list[dict[str, Any]] | None = None
    if settings.enable_scene_chunking and duration and duration > 0:
        try:
            frames = _extract_frames_scene_chunks(video_path, out_dir, duration)
        except Exception:
            frames = None

    if frames is None:
        frames = _extract_frames_fixed_interval(video_path, out_dir, interval)

    chunks = _chunks_from_frames(frames, fallback_span=interval)

    meta_path = out_dir / "frames.json"
    meta_path.write_text(json.dumps(frames, indent=2), encoding="utf-8")
    chunks_path = out_dir / "chunks.json"
    chunks_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    return frames


def load_frames(video_id: str) -> list[dict[str, Any]]:
    meta_path = frames_dir_for(video_id) / "frames.json"
    if not meta_path.exists():
        return []
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_chunks(video_id: str) -> list[dict[str, Any]]:
    meta_path = frames_dir_for(video_id) / "chunks.json"
    if not meta_path.exists():
        return []
    return json.loads(meta_path.read_text(encoding="utf-8"))


def create_video_record(original_name: str, suffix: str) -> VideoRecord:
    video_id = uuid.uuid4().hex[:12]
    filename = f"{video_id}{suffix}"
    return VideoRecord(
        id=video_id,
        filename=filename,
        original_name=original_name,
        duration=0.0,
        width=0,
        height=0,
        fps=0.0,
        frame_count=0,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="processing",
    )


def process_uploaded_video(video_id: str) -> VideoRecord:
    record = get_video(video_id)
    if not record:
        raise ValueError("Video not found")

    path = UPLOAD_DIR / record.filename
    try:
        info = probe_video(path)
        duration = float(info["duration"])
        frames = extract_frames(path, video_id, duration=duration)
        record.duration = duration
        record.width = int(info["width"])
        record.height = int(info["height"])
        record.fps = float(info["fps"])
        record.frame_count = len(frames)
        # Checkpoint now so the UI can show real metadata while the (slower) embedding
        # steps below are still running, instead of zeros the whole time.
        upsert_video(record)

        # Precompute local CLIP embeddings so searches are fast
        from app.services.local_clip import embed_frames, should_precompute_embeddings

        if should_precompute_embeddings() and frames:
            embed_frames(video_id, frames)

        # AI_PROVIDER=llama reads on-screen text (license plates, signs, codes) via
        # OCR to ground the vision-LLM captions — precompute it here so the first
        # search on this video isn't the one paying for it. Best-effort: OCR
        # unavailable/broken should never fail the whole upload.
        if (settings.ai_provider or "local").strip().lower() == "llama" and frames:
            try:
                from app.services.ocr import build_ocr_index

                build_ocr_index(video_id, frames)
            except Exception as ocr_exc:  # noqa: BLE001
                print(f"[ocr] skipped indexing for {video_id}: {ocr_exc}")

        # Optional local-LLM caption + embedding layer, per chunk. Best-effort: a
        # missing/unreachable Ollama install should never fail the whole upload.
        if settings.enable_local_llm_chunks and frames:
            try:
                from app.services.local_llm import caption_and_embed_frames

                def _on_progress(done: int, total: int) -> None:
                    record.caption_done = done
                    record.caption_total = total
                    upsert_video(record)

                caption_and_embed_frames(video_id, frames, on_progress=_on_progress)
            except Exception as llm_exc:  # noqa: BLE001
                print(f"[local_llm] skipped captioning for {video_id}: {llm_exc}")

        record.status = "ready"
        record.error = None
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)

    upsert_video(record)
    return record


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"