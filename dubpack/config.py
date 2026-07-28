"""Cast config: the one piece of human input the tool can't infer —
who each voice belongs to and which portrait goes with it."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import DubpackError, UnmappedSpeakerError


@dataclass
class PackMeta:
    title: str
    authors: list[str] = field(default_factory=list)
    readme: str = ""
    icon: str = ""


@dataclass
class Character:
    name: str
    image: str = ""
    aliases: list[str] = field(default_factory=list)

    @property
    def image_filename(self) -> str:
        """Portrait filename inside the pack folder (basename of image,
        or ``<Name>.png`` when no image was configured)."""
        if self.image:
            return Path(self.image).name
        return f"{self.name}.png"


@dataclass
class CastConfig:
    pack: PackMeta
    characters: dict[str, Character]
    source_dir: Path = field(default_factory=Path)

    @classmethod
    def load(cls, path: str | Path) -> "CastConfig":
        path = Path(path)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise DubpackError(f"could not parse {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise DubpackError(f"{path}: expected a mapping at top level")

        pack_raw = raw.get("pack") or {}
        title = pack_raw.get("title", "")
        authors = pack_raw.get("authors") or []
        if isinstance(authors, str):
            authors = [authors]
        pack = PackMeta(
            title=title,
            authors=list(authors),
            readme=pack_raw.get("readme", "") or "",
            icon=pack_raw.get("icon", "") or "",
        )

        chars_raw = raw.get("characters") or {}
        if not chars_raw:
            raise DubpackError(f"{path}: at least one character is required")
        characters: dict[str, Character] = {}
        for name, spec in chars_raw.items():
            spec = spec or {}
            aliases = spec.get("aliases") or []
            if isinstance(aliases, str):
                aliases = [aliases]
            characters[name] = Character(
                name=name,
                image=spec.get("image", "") or "",
                aliases=[str(a) for a in aliases],
            )
        return cls(pack=pack, characters=characters, source_dir=path.parent)

    def resolve_speaker(self, label: str) -> Character:
        """Map a diarization label (or character name) to a Character.
        Raises UnmappedSpeakerError rather than guessing — a wrong
        dub_characters tag actively breaks the pack."""
        needle = label.strip().lower()
        for char in self.characters.values():
            if char.name.lower() == needle:
                return char
            if any(a.strip().lower() == needle for a in char.aliases):
                return char
        raise UnmappedSpeakerError(
            f"speaker label {label!r} has no mapping in cast config; "
            f"add it to a character's aliases. Known characters: "
            f"{', '.join(self.characters)}"
        )

    def single_character(self) -> Character:
        if len(self.characters) != 1:
            raise DubpackError(
                "single-speaker mode needs exactly one character in the cast "
                f"config, found {len(self.characters)}"
            )
        return next(iter(self.characters.values()))

    def resolve_image_path(self, char: Character) -> Path | None:
        """Absolute path to the configured portrait, if it exists on disk.
        Relative paths resolve against the cast.yaml location."""
        if not char.image:
            return None
        p = Path(char.image)
        if not p.is_absolute():
            p = self.source_dir / p
        return p if p.is_file() else None
