"""Stage 9 — character portraits.

Configured images copy in directly; otherwise a representative frame is
grabbed from the video during that character's longest clip, with an
optional face-centered crop when OpenCV is available. Auto-crops are a
good-enough default the human should feel free to overwrite.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import CastConfig, Character
from .ffmpeg_utils import ffmpeg
from .stage_segment import Clip


def ensure_portraits(
    cast: CastConfig,
    clips: list[Clip],
    pack_dir: Path,
    video: Path | None,
) -> list[str]:
    """Make sure every character referenced by a clip has a portrait in the
    pack folder. Returns warnings for portraits that could not be produced."""
    warnings: list[str] = []
    used = {name for clip in clips for name in clip.characters}
    for name in sorted(used):
        character = cast.resolve_speaker(name)
        dest = pack_dir / character.image_filename
        if dest.exists():
            continue
        src = cast.resolve_image_path(character)
        if src is not None:
            shutil.copyfile(src, dest)
            continue
        if character.image:
            warnings.append(
                f"{name}: configured image {character.image!r} not found on disk"
            )
        if video is None:
            warnings.append(f"{name}: no portrait available (no image, no video)")
            continue
        t = _longest_clip_midpoint(clips, name)
        _grab_frame(video, t, dest)
        _try_face_crop(dest)
        warnings.append(
            f"{name}: auto-cropped portrait from video at {t:.2f}s — review {dest.name}"
        )
    return warnings


def _longest_clip_midpoint(clips: list[Clip], character: str) -> float:
    own = [c for c in clips if character in c.characters]
    longest = max(own, key=lambda c: c.duration)
    return (longest.start + longest.end) / 2


def _grab_frame(video: Path, t: float, dest: Path) -> None:
    ffmpeg(["-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", str(dest)])


def _try_face_crop(image_path: Path) -> None:
    """Best-effort only: the plain frame grab is already saved at
    image_path, so any failure here (missing cv2.data on some
    opencv-python-headless builds, no cascade file, etc.) just leaves
    that plain grab in place instead of aborting the build."""
    try:
        import cv2
    except ImportError:
        return
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        # Pad the detected box by 40% and clamp to the frame.
        pad_w, pad_h = int(w * 0.4), int(h * 0.4)
        x0 = max(0, x - pad_w)
        y0 = max(0, y - pad_h)
        x1 = min(img.shape[1], x + w + pad_w)
        y1 = min(img.shape[0], y + h + pad_h)
        cv2.imwrite(str(image_path), img[y0:y1, x0:x1])
    except Exception:
        return
