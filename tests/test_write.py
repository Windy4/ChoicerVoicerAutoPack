"""Numbering idempotency and metadata writing."""

from pathlib import Path

from dubpack.config import CastConfig
from dubpack.stage_segment import Clip
from dubpack.stage_write import plan_clip_names, scan_existing, write_clip_txt

CAST_YAML = """\
pack:
  title: T
characters:
  Deku:
    image: Deku.png
    aliases: ["SPEAKER_00"]
"""


def make_cast(tmp_path) -> CastConfig:
    path = tmp_path / "cast.yaml"
    path.write_text(CAST_YAML, encoding="utf-8")
    return CastConfig.load(path)


def clip(start: float, text: str = "hello there") -> Clip:
    return Clip(start, start + 1.0, text, [start], ["Deku"])


def test_fresh_folder_numbers_from_01(tmp_path):
    planned = plan_clip_names(tmp_path, [clip(0.1), clip(2.0)])
    assert [name for _, name in planned] == ["01_Deku", "02_Deku"]


def test_rerun_skips_existing_and_appends(tmp_path):
    cast = make_cast(tmp_path)
    pack = tmp_path / "pack"
    pack.mkdir()

    first = clip(0.1, "line one")
    planned = plan_clip_names(pack, [first])
    for c, name in planned:
        write_clip_txt(pack, name, c, cast)
        (pack / f"{name}.mp3").write_bytes(b"")

    # Re-run with the same clip plus a new one: existing clip is kept
    # untouched, the new clip continues the numbering.
    before = (pack / "01_Deku.txt").read_bytes()
    planned = plan_clip_names(pack, [clip(0.1, "line one EDITED BY HUMAN"), clip(5.0)])
    assert [name for _, name in planned] == ["02_Deku"]
    assert (pack / "01_Deku.txt").read_bytes() == before


def test_rerun_respects_gapped_human_numbering(tmp_path):
    cast = make_cast(tmp_path)
    pack = tmp_path / "pack"
    pack.mkdir()
    # Simulate the shipped pack's gapped runs (01-08 then 201-202).
    c = clip(30.0)
    write_clip_txt(pack, "201_Deku", c, cast)
    (pack / "201_Deku.mp3").write_bytes(b"")

    planned = plan_clip_names(pack, [clip(50.0)])
    assert [name for _, name in planned] == ["202_Deku"]


def test_scan_existing_reads_first_timestamp(tmp_path):
    cast = make_cast(tmp_path)
    pack = tmp_path / "pack"
    pack.mkdir()
    write_clip_txt(pack, "01_Deku", clip(12.34), cast)
    (existing,) = scan_existing(pack)
    assert existing.character == "Deku"
    assert existing.index == 1
    assert abs(existing.first_timestamp - 12.34) < 1e-6


def test_write_clip_txt_uses_character_image(tmp_path):
    cast = make_cast(tmp_path)
    pack = tmp_path / "pack"
    pack.mkdir()
    out = write_clip_txt(pack, "01_Deku", clip(0.13, "It's finally over"), cast)
    text = out.read_bytes().decode("utf-8")
    assert 'image="Deku.png"' in text
    assert "\r\n" in text
