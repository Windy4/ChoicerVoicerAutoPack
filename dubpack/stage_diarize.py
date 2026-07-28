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

from . import DependencyError, DubpackError, UnmappedSpeakerError
from .config import CastConfig
from .stage_segment import Clip


@dataclass
class Turn:
    start: float
    end: float
    label: str


def _load_waveform(path: Path) -> dict:
    """Read a WAV file into pyannote's in-memory input format, bypassing
    its default torchcodec-based file decoding entirely. torchcodec's
    native DLLs frequently fail to load on Windows (version mismatches
    with the installed PyTorch build) even though the file itself decodes
    fine — pyannote's own warning about this names preloaded audio as the
    workaround."""
    import torch

    try:
        import soundfile as sf

        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T.copy())
    except ImportError:
        import wave

        import numpy as np

        with wave.open(str(path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sample_width != 2:
            raise DubpackError(
                f"cannot decode {path}: unsupported WAV sample width "
                f"({sample_width * 8}-bit) — install soundfile for broader "
                "format support: pip install soundfile"
            ) from None
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        audio = audio.reshape(-1, n_channels).T if n_channels > 1 else audio.reshape(1, -1)
        waveform = torch.from_numpy(audio.copy())
    return {"waveform": waveform, "sample_rate": sample_rate}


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
    result = pipeline(_load_waveform(audio_wav))
    annotation = _unwrap_annotation(result)
    return [
        Turn(start=turn.start, end=turn.end, label=str(label))
        for turn, _, label in annotation.itertracks(yield_label=True)
    ]


def _unwrap_annotation(result):
    """pyannote.audio 4.0 wraps the plain Annotation the pipeline used to
    return in a result object exposing .speaker_diarization /
    .exclusive_speaker_diarization instead; itertracks() lives on the
    inner Annotation now. Older 3.x installs still return the Annotation
    directly, which has no such attribute."""
    return getattr(result, "speaker_diarization", result)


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
