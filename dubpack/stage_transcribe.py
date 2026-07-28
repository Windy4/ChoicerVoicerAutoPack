"""Stage 4 — transcription with word-level timestamps (Whisper).

The transcript is cached to JSON so later stages (and re-runs) never need
the model again. Any transcript source works as long as it matches the
JSON schema below — you can hand-write one for testing or corrections.

Schema::

    {"segments": [{"start": 0.1, "end": 2.4, "text": "...",
                   "words": [{"start": 0.1, "end": 0.4, "text": "It's"}]}]}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import DependencyError


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    segments: list[Segment]

    def to_json(self) -> str:
        return json.dumps(
            {
                "segments": [
                    {
                        "start": s.start,
                        "end": s.end,
                        "text": s.text,
                        "words": [
                            {"start": w.start, "end": w.end, "text": w.text}
                            for w in s.words
                        ],
                    }
                    for s in self.segments
                ]
            },
            indent=2,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, text: str) -> "Transcript":
        raw = json.loads(text)
        segments = []
        for s in raw.get("segments", []):
            words = [
                Word(start=float(w["start"]), end=float(w["end"]), text=str(w["text"]))
                for w in s.get("words", [])
            ]
            segments.append(
                Segment(
                    start=float(s["start"]),
                    end=float(s["end"]),
                    text=str(s["text"]).strip(),
                    words=words,
                )
            )
        return cls(segments=segments)

    def save(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Transcript":
        return cls.from_json(path.read_text(encoding="utf-8"))


def transcribe(
    audio_wav: Path,
    model_size: str = "small",
    language: str | None = None,
) -> Transcript:
    """Run faster-whisper with word timestamps. Model weights download on
    first use (can be large) — mention this to users up front."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise DependencyError(
            "transcription needs faster-whisper — install with: "
            "pip install 'dubpack[transcribe]' (or supply --transcript-json)"
        ) from None

    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments_iter, _info = model.transcribe(
        str(audio_wav),
        language=language,
        word_timestamps=True,
    )
    segments = []
    for seg in segments_iter:
        words = [
            Word(start=w.start, end=w.end, text=w.word.strip())
            for w in (seg.words or [])
        ]
        segments.append(
            Segment(start=seg.start, end=seg.end, text=seg.text.strip(), words=words)
        )
    return Transcript(segments=segments)
