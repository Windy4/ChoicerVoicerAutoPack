"""Stage 3 — optional vocal separation via Demucs (htdemucs).

Vocals stem feeds transcription/segmentation; the accompaniment stem
becomes ``_backing_track.mp3`` so the player's live take sits on the
original music/noise bed.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from . import DependencyError, DubpackError
from .ffmpeg_utils import ffmpeg

BACKING_TRACK_NAME = "_backing_track.mp3"


def _demucs_command() -> list[str]:
    if shutil.which("demucs"):
        return ["demucs"]
    try:
        import demucs  # noqa: F401
    except ImportError:
        raise DependencyError(
            "vocal separation needs demucs — install with: pip install 'dubpack[separate]'"
        ) from None
    return [sys.executable, "-m", "demucs"]


def separate(audio_wav: Path, workdir: Path) -> tuple[Path, Path]:
    """Split *audio_wav* into (vocals_wav, accompaniment_wav)."""
    cmd = _demucs_command() + [
        "--two-stems", "vocals",
        "-n", "htdemucs",
        "-o", str(workdir / "demucs"),
        str(audio_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
        raise DubpackError(f"demucs failed:\n{tail}")

    stem_dir = workdir / "demucs" / "htdemucs" / audio_wav.stem
    vocals = stem_dir / "vocals.wav"
    accompaniment = stem_dir / "no_vocals.wav"
    for p in (vocals, accompaniment):
        if not p.is_file():
            raise DubpackError(f"demucs did not produce expected stem: {p}")
    return vocals, accompaniment


def export_backing_track(accompaniment_wav: Path, pack_dir: Path) -> Path:
    out = pack_dir / BACKING_TRACK_NAME
    ffmpeg(
        [
            "-i", str(accompaniment_wav),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "48000",
            "-codec:a", "libmp3lame", "-b:a", "192k",
            str(out),
        ]
    )
    return out
