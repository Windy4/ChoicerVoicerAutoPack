"""Hand-rolled serializer/parser for the game's INI-ish pack format.

The Choicer Voicer's parser was reverse-engineered from one shipped pack
("Popped the AI Bubble"). A generic INI/TOML library might reformat quoting
or spacing, so this module writes the exact observed byte layout:

    [data]\r\n
    \r\n
    key="value"\r\n
    listkey=["a", "b"]\r\n

- CRLF line endings throughout (matches the shipped pack).
- Captions wrapped in curly/smart quotes inside the string value.
- Timestamps written with 3 decimals and the integer part padded to at
  least two digits (``00.130``, ``11.405``), matching the shipped pack.
"""

from __future__ import annotations

import re

CRLF = "\r\n"
HEADER = "[data]" + CRLF + CRLF

LEFT_QUOTE = "“"
RIGHT_QUOTE = "”"


def smart_quote(text: str) -> str:
    """Wrap *text* in curly quotes, converting any embedded straight double
    quotes to curly ones so they can't terminate the surrounding string."""
    out = []
    open_next = True
    for ch in text:
        if ch == '"':
            out.append(LEFT_QUOTE if open_next else RIGHT_QUOTE)
            open_next = not open_next
        else:
            out.append(ch)
    return LEFT_QUOTE + "".join(out) + RIGHT_QUOTE


def format_timestamp(seconds: float) -> str:
    """Seconds as float text: 3 decimals, integer part padded to 2 digits
    (``0.13`` -> ``00.130``, ``11.405`` -> ``11.405``)."""
    if seconds < 0:
        raise ValueError(f"negative timestamp: {seconds}")
    return f"{seconds:06.3f}"


def _quote(value: str) -> str:
    return '"' + value + '"'


def _string_list(values: list[str]) -> str:
    return "[" + ", ".join(_quote(v) for v in values) + "]"


def format_clip_txt(
    caption: str,
    image: str,
    timestamps: list[float],
    characters: list[str],
) -> str:
    """Render one ``NN_Character.txt`` in the confirmed on-disk format."""
    if not timestamps:
        raise ValueError("clip needs at least one timestamp")
    if not characters:
        raise ValueError("clip needs at least one character")
    ts = "[" + ", ".join(format_timestamp(t) for t in sorted(timestamps)) + "]"
    lines = [
        "caption=" + _quote(smart_quote(caption)),
        "image=" + _quote(image),
        "dub_timestamps=" + ts,
        "dub_characters=" + _string_list(characters),
    ]
    return HEADER + CRLF.join(lines) + CRLF


def format_pack_info(
    title: str,
    icon: str = "",
    authors: list[str] | None = None,
    readme: str = "",
) -> str:
    """Render ``_pack_info.ini``. Only confirmed keys are ever emitted."""
    if not title:
        raise ValueError("pack title is required")
    lines = ["title=" + _quote(title)]
    if icon:
        lines.append("icon=" + _quote(icon))
    if authors:
        lines.append("authors=" + _string_list(authors))
    if readme:
        lines.append("readme=" + _quote(readme))
    return HEADER + CRLF.join(lines) + CRLF


_KV_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>.*)$")


def parse_ini_like(text: str) -> dict[str, object]:
    """Parse a pack ``.ini``/``.txt`` back into a dict (for validation and
    idempotent re-runs). Values become str, list[str], or list[float]."""
    data: dict[str, object] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[") or line.startswith(";"):
            continue
        m = _KV_RE.match(line)
        if not m:
            continue
        key, value = m.group("key"), m.group("value").strip()
        data[key] = _parse_value(value)
    return data


def _parse_value(value: str) -> object:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        items = _split_list(inner)
        if all(i.startswith('"') and i.endswith('"') for i in items):
            return [i[1:-1] for i in items]
        try:
            return [float(i) for i in items]
        except ValueError:
            return items
    if value.startswith('"') and value.endswith('"') and len(value) >= 2:
        return value[1:-1]
    return value


def _split_list(inner: str) -> list[str]:
    items: list[str] = []
    current = []
    in_string = False
    for ch in inner:
        if ch == '"':
            in_string = not in_string
            current.append(ch)
        elif ch == "," and not in_string:
            items.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        items.append("".join(current).strip())
    return items
