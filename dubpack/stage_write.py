"""Stage 8 — file naming and metadata writing.

Numbering is idempotent: re-running on a folder a human has since edited
keeps every existing clip (matched by character + first timestamp) and
appends new clips after the highest existing index instead of renumbering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import CastConfig
from .ini_format import format_clip_txt, format_pack_info, parse_ini_like
from .stage_segment import Clip

CLIP_FILE_RE = re.compile(r"^(?P<index>\d+)_(?P<character>.+)\.(?P<ext>mp3|txt)$")
PACK_INFO_NAME = "_pack_info.ini"
# Re-run matching tolerance: timestamps within this window count as the
# same clip a human may have nudged.
TIMESTAMP_TOLERANCE = 0.05


@dataclass
class ExistingClip:
    index: int
    character: str
    first_timestamp: float | None


def scan_existing(pack_dir: Path) -> list[ExistingClip]:
    existing: list[ExistingClip] = []
    if not pack_dir.is_dir():
        return existing
    for path in sorted(pack_dir.iterdir()):
        m = CLIP_FILE_RE.match(path.name)
        if not m or m.group("ext") != "txt":
            continue
        data = parse_ini_like(path.read_text(encoding="utf-8", errors="replace"))
        timestamps = data.get("dub_timestamps")
        first = None
        if isinstance(timestamps, list) and timestamps:
            try:
                first = float(timestamps[0])
            except (TypeError, ValueError):
                first = None
        existing.append(
            ExistingClip(
                index=int(m.group("index")),
                character=m.group("character"),
                first_timestamp=first,
            )
        )
    return existing


def _already_present(clip: Clip, existing: list[ExistingClip]) -> bool:
    if not clip.timestamps or not clip.characters:
        return False
    first = min(clip.timestamps)
    for ex in existing:
        if ex.character != clip.characters[0]:
            continue
        if ex.first_timestamp is None:
            continue
        if abs(ex.first_timestamp - first) <= TIMESTAMP_TOLERANCE:
            return True
    return False


def plan_clip_names(pack_dir: Path, clips: list[Clip]) -> list[tuple[Clip, str]]:
    """Return (clip, basename-without-extension) for clips that need
    writing, skipping clips already present from a previous run."""
    existing = scan_existing(pack_dir)
    next_index = max((e.index for e in existing), default=0) + 1
    width = max(2, len(str(next_index + len(clips) - 1)))
    planned: list[tuple[Clip, str]] = []
    for clip in clips:
        if _already_present(clip, existing):
            continue
        character = clip.characters[0] if clip.characters else "Unknown"
        planned.append((clip, f"{next_index:0{width}d}_{character}"))
        next_index += 1
    return planned


def write_clip_txt(pack_dir: Path, basename: str, clip: Clip, cast: CastConfig) -> Path:
    character = cast.resolve_speaker(clip.characters[0])
    text = format_clip_txt(
        caption=clip.text,
        image=character.image_filename,
        timestamps=clip.timestamps,
        characters=clip.characters,
    )
    out = pack_dir / f"{basename}.txt"
    out.write_bytes(text.encode("utf-8"))
    return out


def write_pack_info(pack_dir: Path, cast: CastConfig) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    text = format_pack_info(
        title=cast.pack.title,
        icon=cast.pack.icon,
        authors=cast.pack.authors,
        readme=cast.pack.readme,
    )
    out = pack_dir / PACK_INFO_NAME
    out.write_bytes(text.encode("utf-8"))
    return out
