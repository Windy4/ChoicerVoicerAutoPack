"""Byte-for-byte tests of the pack serializer against the confirmed
on-disk examples from the shipped "Popped the AI Bubble" pack."""

from dubpack.ini_format import (
    format_clip_txt,
    format_pack_info,
    format_timestamp,
    parse_ini_like,
    smart_quote,
)

# Confirmed real example #1 (01_Deku.txt style)
EXPECTED_CLIP_1 = (
    b"[data]\r\n"
    b"\r\n"
    b'caption="\xe2\x80\x9cIt\'s finally over\xe2\x80\x9d"\r\n'
    b'image="Deku.png"\r\n'
    b"dub_timestamps=[00.130]\r\n"
    b'dub_characters=["Deku"]\r\n'
)

# Confirmed real example #2
EXPECTED_CLIP_2 = (
    b"[data]\r\n"
    b"\r\n"
    b'caption="\xe2\x80\x9cI\'ll always be... Tung Tung... Sa-Here\xe2\x80\x9d"\r\n'
    b'image="TripleT.png"\r\n'
    b"dub_timestamps=[11.405]\r\n"
    b'dub_characters=["Tung Tung"]\r\n'
)

EXPECTED_PACK_INFO = (
    b"[data]\r\n"
    b"\r\n"
    b'title="Popped the AI Bubble"\r\n'
    b'icon="TungTung.png"\r\n'
    b'authors=["Squidge"]\r\n'
    b'readme="We did it, we finally popped the AI Bubble"\r\n'
)


def test_clip_txt_matches_shipped_example_1():
    out = format_clip_txt(
        caption="It's finally over",
        image="Deku.png",
        timestamps=[0.13],
        characters=["Deku"],
    )
    assert out.encode("utf-8") == EXPECTED_CLIP_1


def test_clip_txt_matches_shipped_example_2():
    out = format_clip_txt(
        caption="I'll always be... Tung Tung... Sa-Here",
        image="TripleT.png",
        timestamps=[11.405],
        characters=["Tung Tung"],
    )
    assert out.encode("utf-8") == EXPECTED_CLIP_2


def test_pack_info_matches_shipped_example():
    out = format_pack_info(
        title="Popped the AI Bubble",
        icon="TungTung.png",
        authors=["Squidge"],
        readme="We did it, we finally popped the AI Bubble",
    )
    assert out.encode("utf-8") == EXPECTED_PACK_INFO


def test_pack_info_omits_unset_optional_keys():
    out = format_pack_info(title="T")
    assert out == '[data]\r\n\r\ntitle="T"\r\n'


def test_timestamp_formatting():
    assert format_timestamp(0.13) == "00.130"
    assert format_timestamp(11.405) == "11.405"
    assert format_timestamp(2.0) == "02.000"
    assert format_timestamp(112.5) == "112.500"


def test_timestamps_sorted_and_multi():
    out = format_clip_txt("x", "X.png", [44.048, 0.13], ["X"])
    assert "dub_timestamps=[00.130, 44.048]" in out


def test_multiple_characters():
    out = format_clip_txt("x", "X.png", [1.0], ["Deku", "TripleT"])
    assert 'dub_characters=["Deku", "TripleT"]' in out


def test_smart_quote_converts_embedded_straight_quotes():
    assert smart_quote('he said "hi" ok') == "“he said “hi” ok”"


def test_roundtrip_parse():
    text = format_clip_txt("It's over", "Deku.png", [0.13, 44.048], ["Deku"])
    data = parse_ini_like(text)
    assert data["caption"] == "“It's over”"
    assert data["image"] == "Deku.png"
    assert data["dub_timestamps"] == [0.13, 44.048]
    assert data["dub_characters"] == ["Deku"]


def test_parse_shipped_pack_info():
    data = parse_ini_like(EXPECTED_PACK_INFO.decode("utf-8"))
    assert data["title"] == "Popped the AI Bubble"
    assert data["authors"] == ["Squidge"]
