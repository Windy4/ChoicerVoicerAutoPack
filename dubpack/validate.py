"""Stage 10 — pack validation.

The content-guide checklist encoded as assertions, runnable against any
pack folder (freshly built or hand-edited): ``dubpack validate <folder>``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .ffmpeg_utils import audio_levels, probe, probe_duration
from .ini_format import parse_ini_like
from .stage_extract import DUB_VIDEO_NAME
from .stage_separate import BACKING_TRACK_NAME
from .stage_write import CLIP_FILE_RE, PACK_INFO_NAME

SOFT_MAX_CLIP_SECONDS = 6.0   # guide says "try to" — warn only
HARD_MAX_CLIP_SECONDS = 60.0  # voice_packs spec hard limit
CLIPPING_PEAK_DB = -0.1
SILENCE_MEAN_DB = -50.0

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    status: str
    name: str
    detail: str = ""


def validate_pack(pack_dir: Path) -> list[Check]:
    checks: list[Check] = []
    if not pack_dir.is_dir():
        return [Check(FAIL, "pack folder", f"{pack_dir} is not a directory")]

    checks.append(_check_pack_info(pack_dir))
    video_duration = _check_video(pack_dir, checks)
    mp3s, txts = _collect_clips(pack_dir)
    _check_pairing(checks, mp3s, txts)
    for stem in sorted(txts):
        _check_txt(pack_dir, stem, video_duration, checks)
    for stem in sorted(mp3s):
        if stem in txts:
            _check_mp3(pack_dir, stem, checks)
    _check_backing_track(pack_dir, checks)
    return checks


def _check_pack_info(pack_dir: Path) -> Check:
    path = pack_dir / PACK_INFO_NAME
    if not path.is_file():
        return Check(FAIL, PACK_INFO_NAME, "missing")
    data = parse_ini_like(path.read_text(encoding="utf-8", errors="replace"))
    if not data.get("title"):
        return Check(FAIL, PACK_INFO_NAME, "has no title")
    icon = data.get("icon")
    if isinstance(icon, str) and icon and not (pack_dir / icon).is_file():
        return Check(WARN, PACK_INFO_NAME, f"icon {icon!r} not found in pack folder")
    return Check(PASS, PACK_INFO_NAME, f"title={data['title']!r}")


def _check_video(pack_dir: Path, checks: list[Check]) -> float | None:
    path = pack_dir / DUB_VIDEO_NAME
    if not path.is_file():
        # The game requires this exact case-sensitive filename.
        near_miss = [
            p.name for p in pack_dir.iterdir()
            if p.name.lower() == DUB_VIDEO_NAME and p.name != DUB_VIDEO_NAME
        ]
        hint = f" (found {near_miss[0]!r} — filename is case-sensitive)" if near_miss else ""
        checks.append(Check(FAIL, DUB_VIDEO_NAME, "missing" + hint))
        return None
    try:
        duration = probe_duration(path)
        checks.append(Check(PASS, DUB_VIDEO_NAME, f"{duration:.2f}s"))
        return duration
    except Exception as exc:
        checks.append(Check(FAIL, DUB_VIDEO_NAME, f"unreadable: {exc}"))
        return None


def _collect_clips(pack_dir: Path) -> tuple[set[str], set[str]]:
    mp3s: set[str] = set()
    txts: set[str] = set()
    for path in pack_dir.iterdir():
        m = CLIP_FILE_RE.match(path.name)
        if not m:
            continue
        (mp3s if m.group("ext") == "mp3" else txts).add(path.stem)
    return mp3s, txts


def _check_pairing(checks: list[Check], mp3s: set[str], txts: set[str]) -> None:
    if not mp3s and not txts:
        checks.append(Check(FAIL, "clips", "no NN_Character clip files found"))
        return
    for stem in sorted(mp3s - txts):
        checks.append(Check(FAIL, f"{stem}.mp3", "has no matching .txt"))
    for stem in sorted(txts - mp3s):
        checks.append(Check(FAIL, f"{stem}.txt", "has no matching .mp3"))
    if mp3s == txts:
        checks.append(Check(PASS, "clips", f"{len(mp3s)} mp3/txt pairs"))


def _check_txt(
    pack_dir: Path, stem: str, video_duration: float | None, checks: list[Check]
) -> None:
    name = f"{stem}.txt"
    data = parse_ini_like((pack_dir / name).read_text(encoding="utf-8", errors="replace"))

    problems: list[str] = []
    caption = data.get("caption")
    if not isinstance(caption, str) or not caption.strip():
        problems.append("empty caption")

    image = data.get("image")
    if not isinstance(image, str) or not image:
        problems.append("no image reference")
    elif not (pack_dir / image).is_file():
        problems.append(f"image {image!r} not found in pack folder")

    timestamps = data.get("dub_timestamps")
    if not isinstance(timestamps, list) or not timestamps:
        problems.append("empty dub_timestamps")
    elif not all(isinstance(t, float) for t in timestamps):
        problems.append(f"non-float dub_timestamps: {timestamps!r}")
    elif video_duration is not None:
        bad = [t for t in timestamps if t < 0 or t > video_duration]
        if bad:
            problems.append(
                f"timestamps outside [0, {video_duration:.2f}]: {bad}"
            )

    characters = data.get("dub_characters")
    if not isinstance(characters, list) or not characters or not all(
        isinstance(c, str) and c for c in characters
    ):
        problems.append("empty dub_characters")

    if problems:
        checks.append(Check(FAIL, name, "; ".join(problems)))
    else:
        checks.append(Check(PASS, name, ""))


def _check_mp3(pack_dir: Path, stem: str, checks: list[Check]) -> None:
    name = f"{stem}.mp3"
    path = pack_dir / name
    try:
        duration = probe_duration(path)
        mean_db, max_db = audio_levels(path)
    except Exception as exc:
        checks.append(Check(FAIL, name, f"unreadable: {exc}"))
        return
    if duration > HARD_MAX_CLIP_SECONDS:
        checks.append(Check(FAIL, name, f"{duration:.1f}s exceeds 60s hard limit"))
        return
    problems = []
    if duration > SOFT_MAX_CLIP_SECONDS:
        problems.append(f"{duration:.1f}s > ~6s guideline")
    if max_db > CLIPPING_PEAK_DB:
        problems.append(f"peak {max_db:.1f}dB may be clipping")
    if mean_db < SILENCE_MEAN_DB:
        problems.append(f"mean {mean_db:.1f}dB is near-silent (loud is better than quiet)")
    if problems:
        checks.append(Check(WARN, name, "; ".join(problems)))
    else:
        checks.append(Check(PASS, name, f"{duration:.1f}s, mean {mean_db:.1f}dB"))


def _check_backing_track(pack_dir: Path, checks: list[Check]) -> None:
    path = pack_dir / BACKING_TRACK_NAME
    if not path.is_file():
        return  # optional
    try:
        info = probe(path)
        duration = probe_duration(path)
    except Exception as exc:
        checks.append(Check(FAIL, BACKING_TRACK_NAME, f"unreadable: {exc}"))
        return
    streams = info.get("streams", [])
    if any(s.get("codec_type") == "video" for s in streams):
        checks.append(Check(FAIL, BACKING_TRACK_NAME, "contains a video stream"))
    elif duration <= 0:
        checks.append(Check(FAIL, BACKING_TRACK_NAME, "zero length"))
    else:
        checks.append(Check(PASS, BACKING_TRACK_NAME, f"{duration:.2f}s"))


def print_report(checks: list[Check]) -> bool:
    """Print the pass/fail table; returns True when nothing FAILed."""
    width = max((len(c.name) for c in checks), default=4)
    for c in checks:
        print(f"  [{c.status}] {c.name:<{width}}  {c.detail}".rstrip())
    fails = sum(1 for c in checks if c.status == FAIL)
    warns = sum(1 for c in checks if c.status == WARN)
    passes = sum(1 for c in checks if c.status == PASS)
    print(f"\n  {passes} passed, {warns} warnings, {fails} failed")
    if fails == 0:
        print(
            "  Final step the tool can't automate: drop the folder into the "
            "game's packs_voice directory and confirm it appears and plays."
        )
    return fails == 0
