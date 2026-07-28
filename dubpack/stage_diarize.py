"""Stage 6 — speaker assignment.

Primary path: pyannote.audio diarization, mapped onto cast.yaml characters
via aliases. Unmapped labels fail loud with a list of offending segments —
a wrong ``dub_characters`` tag is the one place bad output actively breaks
the pack. Fallback path: single-speaker cast, no diarization needed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import DependencyError, UnmappedSpeakerError
from .config import CastConfig
from .stage_segment import Clip


@dataclass
class Turn:
    start: float
    end: float
    label: str


def diarize(audio_wav: Path, hf_token: str | None = None) -> list[Turn]:
    """Label speech turns SPEAKER_00, SPEAKER_01, ... The pretrained
    pipeline is gated on Hugging Face, so a token is required."""
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        raise DependencyError(
            "diarization needs pyannote.audio — install with: "
            "pip install 'dubpack[diarize]' (or use --single-speaker)"
        ) from None

    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        raise DependencyError(
            "pyannote's pretrained pipeline is gated — pass --hf-token or set HF_TOKEN"
        )
    # pyannote.audio/huggingface_hub renamed the auth keyword from
    # use_auth_token to token across versions; try both rather than pin
    # to one and break on whichever version isn't installed.
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", token=token
        )
    except TypeError:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", use_auth_token=token
        )
    annotation = pipeline(str(audio_wav))
    return [
        Turn(start=turn.start, end=turn.end, label=str(label))
        for turn, _, label in annotation.itertracks(yield_label=True)
    ]


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(clips: list[Clip], turns: list[Turn], cast: CastConfig) -> None:
    """Tag each clip with the character whose diarized turns overlap it
    most. Collects every unmapped label before failing so the user can fix
    cast.yaml in one pass."""
    unmapped: dict[str, list[str]] = {}
    for clip in clips:
        overlaps: dict[str, float] = {}
        for turn in turns:
            ov = _overlap(clip.start, clip.end, turn.start, turn.end)
            if ov > 0:
                overlaps[turn.label] = overlaps.get(turn.label, 0.0) + ov
        if not overlaps:
            unmapped.setdefault("<no speech detected>", []).append(_describe(clip))
            continue
        label = max(overlaps, key=overlaps.get)
        try:
            clip.characters = [cast.resolve_speaker(label).name]
        except UnmappedSpeakerError:
            unmapped.setdefault(label, []).append(_describe(clip))
    if unmapped:
        lines = [
            "diarization produced speaker labels with no cast.yaml mapping — "
            "add them to a character's aliases:"
        ]
        for label, descs in unmapped.items():
            lines.append(f"  {label}:")
            lines.extend(f"    {d}" for d in descs)
        raise UnmappedSpeakerError("\n".join(lines))


def assign_single_speaker(clips: list[Clip], cast: CastConfig) -> None:
    character = cast.single_character()
    for clip in clips:
        clip.characters = [character.name]


def _describe(clip: Clip) -> str:
    text = clip.text if len(clip.text) <= 50 else clip.text[:47] + "..."
    return f"[{clip.start:.2f}-{clip.end:.2f}s] {text!r}"
