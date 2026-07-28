import pytest

from dubpack import UnmappedSpeakerError
from dubpack.config import CastConfig
from dubpack.stage_diarize import Turn, assign_single_speaker, assign_speakers
from dubpack.stage_segment import Clip

CAST_YAML = """\
pack:
  title: T
characters:
  Deku:
    aliases: ["SPEAKER_00"]
  Tung Tung:
    aliases: ["SPEAKER_01"]
"""


@pytest.fixture
def cast(tmp_path):
    path = tmp_path / "cast.yaml"
    path.write_text(CAST_YAML, encoding="utf-8")
    return CastConfig.load(path)


def test_assign_by_max_overlap(cast):
    clips = [Clip(0.0, 2.0, "a", [0.0]), Clip(3.0, 5.0, "b", [3.0])]
    turns = [
        Turn(0.0, 2.5, "SPEAKER_00"),
        Turn(2.5, 6.0, "SPEAKER_01"),
        Turn(3.0, 3.2, "SPEAKER_00"),  # brief overlap loses to the bigger one
    ]
    assign_speakers(clips, turns, cast)
    assert clips[0].characters == ["Deku"]
    assert clips[1].characters == ["Tung Tung"]


def test_unmapped_label_fails_loud_and_lists_clips(cast):
    clips = [Clip(0.0, 2.0, "mystery line", [0.0])]
    turns = [Turn(0.0, 2.0, "SPEAKER_09")]
    with pytest.raises(UnmappedSpeakerError) as exc:
        assign_speakers(clips, turns, cast)
    assert "SPEAKER_09" in str(exc.value)
    assert "mystery line" in str(exc.value)


def test_single_speaker_fallback(tmp_path):
    path = tmp_path / "cast.yaml"
    path.write_text("pack:\n  title: T\ncharacters:\n  Solo: {}\n", encoding="utf-8")
    cast = CastConfig.load(path)
    clips = [Clip(0.0, 1.0, "a", [0.0]), Clip(2.0, 3.0, "b", [2.0])]
    assign_single_speaker(clips, cast)
    assert all(c.characters == ["Solo"] for c in clips)
