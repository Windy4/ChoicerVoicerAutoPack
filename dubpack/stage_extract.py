"""Stage 1 & 2 — probe the source MP4, extract working audio, encode OGV."""

from __future__ import annotations

from pathlib import Path

from . import DubpackError
from .ffmpeg_utils import ffmpeg, probe, probe_duration

# Godot's video engine only supports Ogg Theora/Vorbis, and the game
# requires this exact (case-sensitive) filename.
DUB_VIDEO_NAME = "dub_video.ogv"

# Keep resolution reasonable for Godot's picky decoder: cap height at 720
# while forcing even dimensions and yuv420p.
_SCALE_FILTER = "scale='trunc(min(1,720/ih)*iw/2)*2':'trunc(min(1,720/ih)*ih/2)*2'"


def probe_source(video: Path) -> float:
    """Sanity-check the input container and return its duration in seconds."""
    info = probe(video)
    streams = info.get("streams", [])
    if not any(s.get("codec_type") == "video" for s in streams):
        raise DubpackError(f"{video} has no video stream")
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise DubpackError(f"{video} has no audio stream — nothing to dub")
    return probe_duration(video)


def extract_audio(video: Path, out_wav: Path) -> Path:
    """Mono 48kHz WAV working master (matches the shipped pack's clips)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(["-i", str(video), "-vn", "-ac", "1", "-ar", "48000", str(out_wav)])
    return out_wav


def convert_video(video: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ogv = out_dir / DUB_VIDEO_NAME
    ffmpeg(
        [
            "-i", str(video),
            "-vf", _SCALE_FILTER,
            "-pix_fmt", "yuv420p",
            "-c:v", "libtheora", "-q:v", "7",
            "-c:a", "libvorbis", "-q:a", "4",
            str(out_ogv),
        ]
    )
    return out_ogv
