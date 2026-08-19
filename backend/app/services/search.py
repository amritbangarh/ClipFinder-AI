from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from app.config import settings
from app.services.video import format_timestamp, load_frames


class SearchError(Exception):
    pass


def _resolve_provider() -> str:
    provider = (settings.ai_provider or "local").strip().lower()
    if provider == "auto":
        if not settings.openai_api_key and not settings.google_api_key:
            return "local"
        if settings.openai_api_key:
            return "openai"
        if settings.google_api_key:
            return "gemini"
        return "local"
    if provider in {"local", "llama"}:
        return provider
    if provider == "openai" and not settings.openai_api_key:
        raise SearchError("OPENAI_API_KEY is missing in backend/.env")
    if provider == "gemini" and not settings.google_api_key:
        raise SearchError("GOOGLE_API_KEY is missing in backend/.env")
    if provider not in {"openai", "gemini", "local", "llama"}:
        raise SearchError("AI_PROVIDER must be local, llama, openai, gemini, or auto")
    return provider


def _sample_frames(frames: list[dict[str, Any]], max_frames: int | None = None) -> list[dict[str, Any]]:
    max_frames = max(1, max_frames if max_frames is not None else settings.max_frames_per_search)
    if len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    picked = [frames[int(i * step)] for i in range(max_frames)]
    # Always include last frame
    if picked[-1] is not frames[-1]:
        picked[-1] = frames[-1]
    return picked


def _encode_image(path: str) -> str:
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode("ascii")


SYSTEM_PROMPT = """You are a precise video moment finder.
You receive still frames from a video, each labeled with a timestamp.
The user will describe something they want to find (objects, people, actions, scenes, text, colors, etc.).

Return ONLY valid JSON with this shape:
{
  "matches": [
    {
      "timestamp": 12.5,
      "confidence": 0.0,
      "label": "short description of what matches",
      "reason": "one sentence why this frame matches"
    }
  ],
  "summary": "one short sentence about overall findings"
}

Rules:
- Only include frames that genuinely match the query.
- confidence is 0 to 1.
- Prefer distinct moments; merge near-duplicates closer than ~1.5s by keeping the stronger one.
- If nothing matches, return {"matches": [], "summary": "No matching moments found."}
- Do not invent timestamps that were not provided with frames.
"""


def _parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _normalize_matches(
    raw: dict[str, Any],
    available_timestamps: set[float],
) -> dict[str, Any]:
    matches = []
    for item in raw.get("matches") or []:
        try:
            ts = float(item.get("timestamp"))
        except (TypeError, ValueError):
            continue

        # Snap to nearest available frame timestamp if close
        if ts not in available_timestamps:
            nearest = min(available_timestamps, key=lambda t: abs(t - ts)) if available_timestamps else ts
            if abs(nearest - ts) <= 1.6:
                ts = nearest
            else:
                continue

        confidence = item.get("confidence", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.5

        matches.append(
            {
                "timestamp": ts,
                "timestamp_label": format_timestamp(ts),
                "confidence": confidence,
                "label": str(item.get("label") or "Match"),
                "reason": str(item.get("reason") or ""),
            }
        )

    # Deduplicate nearby matches
    matches.sort(key=lambda m: (-m["confidence"], m["timestamp"]))
    filtered: list[dict[str, Any]] = []
    for match in matches:
        if any(abs(match["timestamp"] - kept["timestamp"]) < 1.5 for kept in filtered):
            continue
        filtered.append(match)

    filtered.sort(key=lambda m: m["timestamp"])
    return {
        "matches": filtered,
        "summary": str(raw.get("summary") or ""),
    }


async def search_with_openai(query: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f'User query: "{query}"\n\n'
                "Each image below is labeled with its timestamp in seconds. "
                "Find every moment that matches the query."
            ),
        }
    ]

    for frame in frames:
        content.append(
            {
                "type": "text",
                "text": f"Frame timestamp: {frame['timestamp']} seconds",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{_encode_image(frame['path'])}",
                    "detail": "low",
                },
            }
        )

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    )
    text = response.choices[0].message.content or "{}"
    return _parse_json_response(text)


async def search_with_gemini(query: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
    import google.generativeai as genai

    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    parts: list[Any] = [
        SYSTEM_PROMPT,
        (
            f'User query: "{query}"\n\n'
            "Each image below is labeled with its timestamp in seconds. "
            "Find every moment that matches the query. Return JSON only."
        ),
    ]

    for frame in frames:
        parts.append(f"Frame timestamp: {frame['timestamp']} seconds")
        parts.append({"mime_type": "image/jpeg", "data": Path(frame["path"]).read_bytes()})

    response = await model.generate_content_async(
        parts,
        generation_config={
            "temperature": 0.1,
            "response_mime_type": "application/json",
        },
    )
    text = response.text or "{}"
    return _parse_json_response(text)


LLAMA_REASONING_PROMPT = """You are a precise video moment finder.
You receive a list of frame captions from a video, each labeled with a timestamp in seconds.
Some captions include a trailing "On-screen text detected: ..." section — that is
OCR output read directly off the frame's pixels, not a paraphrase, so treat it as
ground truth for exact text/number/code/license-plate queries even if it reads oddly
or the general caption sentence doesn't mention it. Minor OCR noise (misread
punctuation, spacing, a lookalike character) is still a match if the rest of the
string lines up with the query.
The user will describe something they want to find (objects, people, actions, scenes, text, colors, etc.).

Return ONLY valid JSON with this shape:
{
  "matches": [
    {
      "timestamp": 12.5,
      "confidence": 0.0,
      "label": "short description of what matches",
      "reason": "one sentence why this frame matches"
    }
  ],
  "summary": "one short sentence about overall findings"
}

Rules:
- Only include captions that genuinely match the query.
- confidence is 0 to 1.
- Do not invent timestamps that were not provided with captions.
- If nothing matches, return {"matches": [], "summary": "No matching moments found."}
"""


CAPTION_CONCURRENCY = 3


async def _caption_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Caption sampled frames with the local vision model (Ollama), a few at a
    time instead of strictly one-by-one, to shave wall-clock time off the
    slowest stage of the llama search pipeline."""
    import asyncio

    import httpx

    from app.services.local_llm import caption_frame_async

    semaphore = asyncio.Semaphore(CAPTION_CONCURRENCY)

    async def _caption_one(frame: dict[str, Any], client: httpx.AsyncClient) -> dict[str, Any] | None:
        path = Path(frame["path"])
        if not path.exists():
            return None
        async with semaphore:
            caption = await caption_frame_async(path, client)
        return {"timestamp": frame["timestamp"], "caption": caption} if caption else None

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(_caption_one(f, client) for f in frames))

    return [r for r in results if r is not None]


async def _reason_with_llama_text(
    query: str,
    captions: list[dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    caption_lines = "\n".join(f'- {c["timestamp"]}s: {c["caption"]}' for c in captions)
    user_text = f'User query: "{query}"\n\nFrame captions:\n{caption_lines}\n\nReturn JSON only.'

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    response = await client.chat.completions.create(
        model=model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": LLAMA_REASONING_PROMPT},
            {"role": "user", "content": user_text},
        ],
    )
    text = response.choices[0].message.content or "{}"
    return _parse_json_response(text)


async def search_with_llama(video_id: str, query: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pre-filter frames with fast local CLIP similarity (no LLM call), caption
    only the top candidates locally (llava via Ollama), then reason over the
    captions with a real Llama text model to pick matching moments — hosted
    Llama 3.3 70B on Groq when configured, otherwise a local Llama text model
    via Ollama's OpenAI-compatible API.

    Captioning is the expensive step (~10-20s/frame on CPU), so narrowing to
    query-relevant candidates first instead of blindly sampling across the whole
    video cuts search time by roughly max_frames / llama_max_frames.

    CLIP similarity and vision-LLM captions both tend to miss or misread exact
    alphanumeric text (license plates, codes, signs), so OCR runs alongside:
    any frame whose on-screen text literally contains the query is guaranteed
    a candidate slot, and every caption gets grounded with its OCR'd text."""
    from app.services.local_clip import top_k_frames_for_query
    from app.services.ocr import find_text_matches, get_or_build_ocr_index
    from app.services.video import load_frames

    candidates = top_k_frames_for_query(video_id, query, settings.llama_max_frames)

    ocr_matches = find_text_matches(video_id, query)
    if ocr_matches:
        frames_by_index = {f["index"]: f for f in load_frames(video_id)}
        known_indices = {c["index"] for c in candidates}
        for match in ocr_matches:
            frame = frames_by_index.get(match["frame_index"])
            if frame and frame["index"] not in known_indices:
                candidates.append(frame)
                known_indices.add(frame["index"])

    captions = await _caption_frames(candidates)
    if not captions:
        return {"matches": [], "summary": "No frames could be captioned."}, candidates

    ocr_text_by_ts = {e["timestamp"]: e["text"] for e in get_or_build_ocr_index(video_id) if e["text"]}
    for c in captions:
        text = ocr_text_by_ts.get(c["timestamp"])
        if text:
            c["caption"] = f'{c["caption"]} On-screen text detected: "{text}".'

    if settings.groq_api_key:
        raw = await _reason_with_llama_text(
            query,
            captions,
            model=settings.groq_llama_model,
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
        )
    else:
        raw = await _reason_with_llama_text(
            query,
            captions,
            model=settings.local_llama_text_model,
            base_url=f"{settings.ollama_base_url}/v1",
            api_key="ollama",
        )
    return raw, candidates


async def search_with_local(video_id: str, query: str) -> dict[str, Any]:
    from app.services.local_clip import search_local

    try:
        result = search_local(video_id, query)
    except Exception as exc:  # noqa: BLE001
        raise SearchError(f"Local CLIP search failed: {exc}") from exc

    if settings.enable_local_llm_chunks:
        try:
            from app.services.local_llm import search_local_llm

            llm_matches = search_local_llm(video_id, query)
        except Exception:  # noqa: BLE001
            # LLM chunk search is a best-effort addition; CLIP results still stand on their own.
            llm_matches = []

        if llm_matches:
            for match in llm_matches:
                match["timestamp_label"] = format_timestamp(match["timestamp"])
            combined = result["matches"] + llm_matches
            combined.sort(key=lambda m: m["timestamp"])
            result["matches"] = combined
            result["summary"] = (
                f'{result["summary"]} Plus {len(llm_matches)} local-LLM caption match(es).'
            )

    return result


async def search_video(video_id: str, query: str) -> dict[str, Any]:
    query = query.strip()
    if not query:
        raise SearchError("Search query cannot be empty")

    frames = load_frames(video_id)
    if not frames:
        raise SearchError("No frames available for this video. Re-upload or wait until processing finishes.")

    provider = _resolve_provider()

    if provider == "local":
        return await search_with_local(video_id, query)

    if provider == "llama":
        try:
            raw, sampled = await search_with_llama(video_id, query)
        except Exception as exc:  # noqa: BLE001
            if settings.groq_api_key:
                raise SearchError(f"Llama search via Groq failed: {exc}") from exc
            raise SearchError(
                f"Llama search failed: {exc}. Make sure Ollama is running (`ollama serve`) "
                f"with `ollama pull {settings.ollama_vision_model}` and "
                f"`ollama pull {settings.local_llama_text_model}`, or set GROQ_API_KEY in "
                "backend/.env to use hosted Llama instead."
            ) from exc
        available = {float(f["timestamp"]) for f in sampled}
        result = _normalize_matches(raw, available)
        result["provider"] = "llama"
        result["frames_analyzed"] = len(sampled)
        result["query"] = query
        return result

    sampled = _sample_frames(frames)
    if provider == "openai":
        raw = await search_with_openai(query, sampled)
    else:
        raw = await search_with_gemini(query, sampled)

    available = {float(f["timestamp"]) for f in sampled}
    result = _normalize_matches(raw, available)
    result["provider"] = provider
    result["frames_analyzed"] = len(sampled)
    result["query"] = query
    return result