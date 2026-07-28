"""dubpack — build dub content packs for The Choicer Voicer from MP4 videos."""

__version__ = "0.1.0"


class DubpackError(Exception):
    """Base class for all errors raised by dubpack."""


class DependencyError(DubpackError):
    """An optional heavy dependency (whisper/demucs/pyannote) is missing."""


class UnmappedSpeakerError(DubpackError):
    """Diarization produced speaker labels that cast.yaml does not map."""
