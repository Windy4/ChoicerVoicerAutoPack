"""Stage 7 — per-clip export with loudness normalization.

"Loud is better than quiet": each clip is cut from the working audio and
normalized independently (the shipped pack's clips are standalone
normalized exports, not slices of a pre-normalized master).
"""

from __future__ import annotations

from pathlib import Path

from .ffmpeg_utils import ffmpeg

LOUDNORM_FILTER = "loudnorm=I=-14:TP=-1.5:LRA=11"


def export_clip(src_audio: Path, start: float, end: float, out_mp3: Path) -> Path:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(
        [
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", str(src_audio),
            "-af", LOUDNORM_FILTER,
            "-ar", "48000", "-ac", "1",
            "-codec:a", "libmp3lame", "-b:a", "192k",
            str(out_mp3),
        ]
    )
    return out_mp3
