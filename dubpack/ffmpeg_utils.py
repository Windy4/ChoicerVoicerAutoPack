"""Thin subprocess wrappers around ffmpeg/ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from . import DubpackError


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise DubpackError(
                f"{tool} not found on PATH — install ffmpeg (with libtheora, "
                "libvorbis and libmp3lame support) to use dubpack"
            )


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise DubpackError(f"command failed: {' '.join(cmd)}\n{tail}")
    return proc


def ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    return run(["ffmpeg", "-hide_banner", "-y", *args])


def probe(path: str | Path) -> dict:
    proc = run(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    return json.loads(proc.stdout)


def probe_duration(path: str | Path) -> float:
    info = probe(path)
    fmt = info.get("format", {})
    if "duration" in fmt:
        return float(fmt["duration"])
    for stream in info.get("streams", []):
        if "duration" in stream:
            return float(stream["duration"])
    raise DubpackError(f"could not determine duration of {path}")


def audio_levels(path: str | Path) -> tuple[float, float]:
    """(mean_volume_db, max_volume_db) via ffmpeg volumedetect."""
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(path),
            "-af", "volumedetect", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    mean = max_ = None
    for line in proc.stderr.splitlines():
        if "mean_volume:" in line:
            mean = float(line.split("mean_volume:")[1].split("dB")[0])
        elif "max_volume:" in line:
            max_ = float(line.split("max_volume:")[1].split("dB")[0])
    if mean is None or max_ is None:
        raise DubpackError(f"volumedetect failed on {path}")
    return mean, max_
