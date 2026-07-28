"""Stage 5 — segment the transcript into per-line clips.

Splits at sentence/phrase boundaries (terminal punctuation and pause gaps
>= ~300ms), enforces the guide's <=6s rule of thumb by re-splitting long
clips at their widest internal pause, and merges fuzzy-duplicate lines
into one clip with multiple ``dub_timestamps`` entries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .stage_transcribe import Transcript, Word

SENTENCE_END = ("...", ".", "!", "?", "…")
DEFAULT_MAX_SECONDS = 6.0
DEFAULT_PAUSE_GAP = 0.3
# Small head/tail padding so the exported audio doesn't clip word onsets.
EDGE_PAD = 0.05


@dataclass
class Clip:
    start: float
    end: float
    text: str
    timestamps: list[float] = field(default_factory=list)
    characters: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


def _flatten_words(transcript: Transcript) -> list[Word]:
    words: list[Word] = []
    for seg in transcript.segments:
        if seg.words:
            words.extend(seg.words)
        elif seg.text:
            # Segment-level fallback when a transcript has no word timing.
            words.append(Word(start=seg.start, end=seg.end, text=seg.text))
    return [w for w in words if w.text.strip()]


def _is_boundary(word: Word, next_word: Word | None, pause_gap: float) -> bool:
    if next_word is None:
        return True
    stripped = word.text.rstrip("\"'”’)")
    if stripped.endswith(SENTENCE_END):
        return True
    return (next_word.start - word.end) >= pause_gap


def _widest_gap_split(words: list[Word]) -> int:
    """Index to split before, at the widest inter-word pause (never 0)."""
    best_idx, best_gap = len(words) // 2 or 1, -1.0
    for i in range(1, len(words)):
        gap = words[i].start - words[i - 1].end
        if gap > best_gap:
            best_gap, best_idx = gap, i
    return best_idx


def _make_clip(words: list[Word]) -> Clip:
    start = max(0.0, words[0].start - EDGE_PAD)
    return Clip(
        start=start,
        end=words[-1].end + EDGE_PAD,
        text=_join_words(words),
        timestamps=[start],
    )


def _join_words(words: list[Word]) -> str:
    return re.sub(r"\s+", " ", " ".join(w.text for w in words)).strip()


def _enforce_max(words: list[Word], max_seconds: float) -> list[list[Word]]:
    if len(words) <= 1 or (words[-1].end - words[0].start) <= max_seconds:
        return [words]
    idx = _widest_gap_split(words)
    return _enforce_max(words[:idx], max_seconds) + _enforce_max(words[idx:], max_seconds)


def segment(
    transcript: Transcript,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    pause_gap: float = DEFAULT_PAUSE_GAP,
) -> list[Clip]:
    words = _flatten_words(transcript)
    clips: list[Clip] = []
    current: list[Word] = []
    for i, word in enumerate(words):
        current.append(word)
        next_word = words[i + 1] if i + 1 < len(words) else None
        if _is_boundary(word, next_word, pause_gap):
            for group in _enforce_max(current, max_seconds):
                clips.append(_make_clip(group))
            current = []
    return clips


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def merge_duplicates(clips: list[Clip], threshold: float = 0.9) -> list[Clip]:
    """Fold repeated lines into one clip file with several timestamps —
    mirrors the real pack's one-list-per-clip pattern instead of shipping
    duplicate audio. Only merges clips with matching characters (or clips
    not yet assigned)."""
    merged: list[Clip] = []
    for clip in clips:
        target = None
        for existing in merged:
            if existing.characters != clip.characters:
                continue
            ratio = SequenceMatcher(
                None, _normalize_text(existing.text), _normalize_text(clip.text)
            ).ratio()
            if ratio >= threshold:
                target = existing
                break
        if target is not None:
            target.timestamps = sorted(set(target.timestamps + clip.timestamps))
        else:
            merged.append(clip)
    return merged
