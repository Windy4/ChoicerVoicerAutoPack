import pytest

from dubpack import DubpackError, UnmappedSpeakerError
from dubpack.config import CastConfig

CAST_YAML = """\
pack:
  title: "My Pack"
  authors: ["YourName"]
  readme: "Optional description"
  icon: TungTung.png

characters:
  Deku:
    image: Deku.png
    aliases: ["deku", "SPEAKER_00"]
  Tung Tung:
    image: TripleT.png
    aliases: ["tung tung", "SPEAKER_01"]
"""


@pytest.fixture
def cast(tmp_path):
    path = tmp_path / "cast.yaml"
    path.write_text(CAST_YAML, encoding="utf-8")
    return CastConfig.load(path)


def test_pack_meta(cast):
    assert cast.pack.title == "My Pack"
    assert cast.pack.authors == ["YourName"]
    assert cast.pack.icon == "TungTung.png"


def test_resolve_by_alias_case_insensitive(cast):
    assert cast.resolve_speaker("speaker_00").name == "Deku"
    assert cast.resolve_speaker("SPEAKER_01").name == "Tung Tung"


def test_resolve_by_name(cast):
    assert cast.resolve_speaker("Deku").name == "Deku"
    assert cast.resolve_speaker("tung tung").name == "Tung Tung"


def test_unmapped_speaker_fails_loud(cast):
    with pytest.raises(UnmappedSpeakerError):
        cast.resolve_speaker("SPEAKER_07")


def test_image_filename(cast):
    assert cast.characters["Tung Tung"].image_filename == "TripleT.png"


def test_image_filename_defaults_to_character_name(tmp_path):
    path = tmp_path / "cast.yaml"
    path.write_text("pack:\n  title: T\ncharacters:\n  Solo: {}\n", encoding="utf-8")
    cfg = CastConfig.load(path)
    assert cfg.characters["Solo"].image_filename == "Solo.png"
    assert cfg.single_character().name == "Solo"


def test_single_character_requires_exactly_one(cast):
    with pytest.raises(DubpackError):
        cast.single_character()


def test_no_characters_rejected(tmp_path):
    path = tmp_path / "cast.yaml"
    path.write_text("pack:\n  title: T\n", encoding="utf-8")
    with pytest.raises(DubpackError):
        CastConfig.load(path)
