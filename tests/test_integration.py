"""End-to-end test on a synthesized fixture MP4 (generated at test time so
no binaries live in the repo). Whisper/demucs/pyannote are bypassed via
--transcript-json and --single-speaker; every ffmpeg-backed stage runs for
real: audio extraction, OGV conversion, clip export with loudnorm,
metadata writing, portrait auto-crop, and validation."""

import json
import shutil
import subprocess

import pytest

from dubpack.cli import main
from dubpack.ffmpeg_utils import probe_duration
from dubpack.ini_format import parse_ini_like

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed",
)

CAST_YAML = """\
pack:
  title: "Fixture Pack"
  authors: ["Test"]
  readme: "integration fixture"
characters:
  Solo: {}
"""

TRANSCRIPT = {
    "segments": [
        {
            "start": 0.5,
            "end": 2.2,
            "text": "First test line.",
            "words": [
                {"start": 0.5, "end": 1.0, "text": "First"},
                {"start": 1.1, "end": 1.6, "text": "test"},
                {"start": 1.7, "end": 2.2, "text": "line."},
            ],
        },
        {
            "start": 4.0,
            "end": 5.5,
            "text": "Second test line.",
            "words": [
                {"start": 4.0, "end": 4.5, "text": "Second"},
                {"start": 4.6, "end": 5.0, "text": "test"},
                {"start": 5.1, "end": 5.5, "text": "line."},
            ],
        },
    ]
}


@pytest.fixture(scope="module")
def fixture_mp4(tmp_path_factory):
    """~8s 2-tone test video: color bars + audible sine, like a tiny meme clip."""
    path = tmp_path_factory.mktemp("fixtures") / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=8:size=320x240:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_full_build_and_validate(fixture_mp4, tmp_path):
    cast = tmp_path / "cast.yaml"
    cast.write_text(CAST_YAML, encoding="utf-8")
    transcript = tmp_path / "transcript.json"
    transcript.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
    pack = tmp_path / "pack"

    rc = main(
        [
            "build", str(fixture_mp4),
            "--cast", str(cast),
            "--out", str(pack),
            "--transcript-json", str(transcript),
            "--single-speaker",
        ]
    )
    assert rc == 0

    # Required files with exact names
    assert (pack / "dub_video.ogv").is_file()
    assert (pack / "_pack_info.ini").is_file()
    assert (pack / "01_Solo.mp3").is_file()
    assert (pack / "01_Solo.txt").is_file()
    assert (pack / "02_Solo.mp3").is_file()
    assert (pack / "02_Solo.txt").is_file()
    assert (pack / "Solo.png").is_file()  # auto-cropped portrait
    assert not (pack / ".dubpack_work").exists()  # cleaned up by default

    # OGV really is Theora/Vorbis and roughly source length
    ogv_dur = probe_duration(pack / "dub_video.ogv")
    assert 7.0 <= ogv_dur <= 9.0

    # Clip metadata is sane and CRLF-formatted
    raw = (pack / "01_Solo.txt").read_bytes()
    assert b"\r\n" in raw
    data = parse_ini_like(raw.decode("utf-8"))
    assert data["caption"] == "“First test line.”"
    assert data["image"] == "Solo.png"
    assert data["dub_characters"] == ["Solo"]
    assert len(data["dub_timestamps"]) == 1
    assert 0.0 <= data["dub_timestamps"][0] <= ogv_dur

    # Clip audio stays near the source cut length
    clip_dur = probe_duration(pack / "01_Solo.mp3")
    assert clip_dur < 6.0

    # validate subcommand agrees
    assert main(["validate", str(pack)]) == 0


def test_rerun_is_idempotent(fixture_mp4, tmp_path):
    cast = tmp_path / "cast.yaml"
    cast.write_text(CAST_YAML, encoding="utf-8")
    transcript = tmp_path / "transcript.json"
    transcript.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
    pack = tmp_path / "pack"

    args = [
        "build", str(fixture_mp4),
        "--cast", str(cast),
        "--out", str(pack),
        "--transcript-json", str(transcript),
        "--single-speaker",
    ]
    assert main(args) == 0
    first_txt = (pack / "01_Solo.txt").read_bytes()
    first_mp3_mtime = (pack / "01_Solo.mp3").stat().st_mtime_ns

    assert main(args + ["--skip-video"]) == 0
    assert (pack / "01_Solo.txt").read_bytes() == first_txt
    assert (pack / "01_Solo.mp3").stat().st_mtime_ns == first_mp3_mtime
    # No duplicate clips appeared
    clips = sorted(p.name for p in pack.glob("*_Solo.mp3"))
    assert clips == ["01_Solo.mp3", "02_Solo.mp3"]


def test_validate_catches_missing_video(fixture_mp4, tmp_path):
    cast = tmp_path / "cast.yaml"
    cast.write_text(CAST_YAML, encoding="utf-8")
    transcript = tmp_path / "transcript.json"
    transcript.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
    pack = tmp_path / "pack"

    assert main(
        [
            "build", str(fixture_mp4),
            "--cast", str(cast),
            "--out", str(pack),
            "--transcript-json", str(transcript),
            "--single-speaker",
        ]
    ) == 0
    (pack / "dub_video.ogv").unlink()
    assert main(["validate", str(pack)]) == 1
