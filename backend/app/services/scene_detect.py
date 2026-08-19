from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

from app.config import settings

_PTS_TIME_RE = re.compile(r"pts_time:([0-9.]+)")


def detect_scene_cuts(video_path: Path, threshold: float) -> list[float]:
    """Return sorted cut timestamps (seconds) using ffmpeg's built-in scene-change score.

    No new dependency: ffmpeg's `select='gt(scene,threshold)'` filter emits one frame per
    detected cut, and `showinfo` prints that frame's pts_time to stderr.
    """
    cmd = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    cuts: list[float] = []
    for line in result.stderr.splitlines():
        if "pts_time:" not in line:
            continue
        match = _PTS_TIME_RE.search(line)
        if match:
            cuts.append(float(match.group(1)))
    return sorted(set(cuts))


def build_chunk_boundaries(
    cuts: list[float],
    duration: float,
    min_chunk_seconds: float,
    max_chunk_seconds: float,
    frame_interval_seconds: float,
) -> list[float]:
    """Turn raw ffmpeg cut points into clean chunk boundaries spanning [0, duration].

    - Cuts closer than `min_chunk_seconds` to the previous boundary are dropped (flicker cuts).
    - If ffmpeg found no cuts at all (e.g. a static screen recording), fall back to the old
      fixed-interval sampling instead of one giant chunk.
    - Any remaining gap longer than `max_chunk_seconds` (a long static shot) gets evenly spaced
      sub-boundaries so it still yields periodic keyframes.
    """
    if duration <= 0:
        return [0.0]

    if not cuts:
        step = max(0.1, frame_interval_seconds)
        boundaries = [round(t, 2) for t in _frange(0.0, duration, step)]
        if boundaries[-1] < duration:
            boundaries.append(duration)
        return boundaries

    filtered = [0.0]
    for cut in cuts:
        if cut - filtered[-1] >= min_chunk_seconds and cut < duration - min_chunk_seconds:
            filtered.append(round(cut, 2))
    filtered.append(duration)

    boundaries = [0.0]
    for target in filtered[1:]:
        gap = target - boundaries[-1]
        if gap <= max_chunk_seconds:
            boundaries.append(target)
            continue
        steps = math.ceil(gap / max_chunk_seconds)
        step = gap / steps
        start = boundaries[-1]
        for i in range(1, steps + 1):
            boundaries.append(round(start + step * i, 2))

    return boundaries


def _frange(start: float, stop: float, step: float):
    t = start
    while t < stop:
        yield t
        t += step


def detect_scene_boundaries(video_path: Path, duration: float) -> list[float]:
    cuts = detect_scene_cuts(video_path, settings.scene_threshold)
    return build_chunk_boundaries(
        cuts,
        duration,
        settings.min_chunk_seconds,
        settings.max_chunk_seconds,
        settings.frame_interval_seconds,
    )
