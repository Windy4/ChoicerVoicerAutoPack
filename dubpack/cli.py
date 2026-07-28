"""dubpack CLI — orchestrates the staged pipeline.

Every stage reads/writes plain files under ``<out>/.dubpack_work`` so any
single stage can be inspected and re-run without redoing the rest.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

from . import DubpackError, __version__
from .config import CastConfig
from .ffmpeg_utils import require_ffmpeg
from . import stage_diarize, stage_extract, stage_images, stage_normalize
from . import stage_segment, stage_separate, stage_write
from .stage_transcribe import Transcript, transcribe
from .validate import print_report, validate_pack


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return cmd_build(args)
        if args.command == "validate":
            return cmd_validate(args)
    except DubpackError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dubpack",
        description="Build dub content packs for The Choicer Voicer from MP4 videos.",
    )
    parser.add_argument("--version", action="version", version=f"dubpack {__version__}")
    sub = parser.add_subparsers(dest="command")

    b = sub.add_parser("build", help="build a pack from one or more MP4s")
    b.add_argument("videos", nargs="+", type=Path, metavar="video.mp4")
    b.add_argument("--cast", required=True, type=Path, help="cast.yaml config")
    b.add_argument(
        "--out", required=True, type=Path,
        help="output pack folder (with multiple videos: parent folder, one pack per video)",
    )
    b.add_argument("--pack-title", help="override pack title from cast.yaml")
    b.add_argument("--pack-author", help="override pack authors from cast.yaml")
    b.add_argument(
        "--separate-vocals", action="store_true",
        help="run Demucs vocal separation and emit _backing_track.mp3",
    )
    b.add_argument(
        "--max-clip-seconds", type=float, default=stage_segment.DEFAULT_MAX_SECONDS,
        help="target maximum clip length (default: 6)",
    )
    b.add_argument(
        "--pause-gap", type=float, default=stage_segment.DEFAULT_PAUSE_GAP,
        help="minimum silence gap in seconds treated as a phrase boundary (default: 0.3)",
    )
    b.add_argument("--whisper-model", default="small", help="faster-whisper model size")
    b.add_argument("--language", help="force transcription language (default: autodetect)")
    b.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"],
        help="faster-whisper device (default: auto, falls back to CPU on failure)",
    )
    b.add_argument(
        "--compute-type", default="auto",
        help="faster-whisper compute type, e.g. int8/float16 (default: auto)",
    )
    b.add_argument(
        "--transcript-json", type=Path,
        help="reuse an existing transcript JSON instead of running Whisper",
    )
    b.add_argument(
        "--single-speaker", action="store_true",
        help="skip diarization; assign every clip to the cast's one character",
    )
    b.add_argument("--hf-token", help="Hugging Face token for pyannote (or set HF_TOKEN)")
    b.add_argument(
        "--skip-video", action="store_true",
        help="skip OGV conversion (reuse an existing dub_video.ogv in the pack folder)",
    )
    b.add_argument("--zip", action="store_true", help="also zip the finished pack")
    b.add_argument(
        "--keep-workdir", action="store_true",
        help="keep intermediate files in <out>/.dubpack_work for inspection",
    )

    v = sub.add_parser("validate", help="run the pack checklist on a folder")
    v.add_argument("pack_dir", type=Path)
    return parser


def cmd_build(args: argparse.Namespace) -> int:
    require_ffmpeg()
    cast = CastConfig.load(args.cast)
    if args.pack_title:
        cast.pack.title = args.pack_title
    if args.pack_author:
        cast.pack.authors = [args.pack_author]
    if not cast.pack.title:
        raise DubpackError("pack title missing — set pack.title in cast.yaml or --pack-title")

    if not args.single_speaker and len(cast.characters) == 1:
        args.single_speaker = True

    multiple = len(args.videos) > 1
    rc = 0
    for video in args.videos:
        if not video.is_file():
            raise DubpackError(f"input video not found: {video}")
        pack_dir = (args.out / video.stem) if multiple else args.out
        print(f"== building pack: {pack_dir} (from {video.name})")
        rc = max(rc, build_one(video, pack_dir, cast, args))
    return rc


def build_one(video: Path, pack_dir: Path, cast: CastConfig, args: argparse.Namespace) -> int:
    pack_dir.mkdir(parents=True, exist_ok=True)
    workdir = pack_dir / ".dubpack_work"
    workdir.mkdir(exist_ok=True)

    print("[1/8] probing source & extracting audio")
    stage_extract.probe_source(video)
    audio_wav = workdir / "audio_raw.wav"
    if not audio_wav.is_file():
        stage_extract.extract_audio(video, audio_wav)

    if args.skip_video and (pack_dir / stage_extract.DUB_VIDEO_NAME).is_file():
        print("[2/8] dub_video.ogv already present — skipping conversion")
    else:
        print("[2/8] converting video -> dub_video.ogv (libtheora/libvorbis)")
        stage_extract.convert_video(video, pack_dir)

    speech_wav = audio_wav
    if args.separate_vocals:
        print("[3/8] separating vocals (demucs htdemucs — model download on first run)")
        vocals, accompaniment = stage_separate.separate(audio_wav, workdir)
        stage_separate.export_backing_track(accompaniment, pack_dir)
        speech_wav = vocals
    else:
        print("[3/8] vocal separation skipped (no --separate-vocals)")

    transcript_path = workdir / "transcript.json"
    if args.transcript_json:
        print(f"[4/8] loading transcript from {args.transcript_json}")
        transcript = Transcript.load(args.transcript_json)
    elif transcript_path.is_file():
        print(f"[4/8] reusing cached transcript {transcript_path}")
        transcript = Transcript.load(transcript_path)
    else:
        print(f"[4/8] transcribing with faster-whisper ({args.whisper_model}) — "
              "model download on first run")
        transcript = transcribe(
            speech_wav, args.whisper_model, args.language, args.device, args.compute_type
        )
    transcript.save(transcript_path)

    print("[5/8] segmenting into clips")
    clips = stage_segment.segment(transcript, args.max_clip_seconds, args.pause_gap)
    if not clips:
        raise DubpackError("no speech found — transcript produced zero clips")

    if args.single_speaker:
        print("[6/8] single-speaker mode — assigning all clips to the one cast character")
        stage_diarize.assign_single_speaker(clips, cast)
    else:
        print("[6/8] diarizing speakers (pyannote — model download on first run)")
        turns = stage_diarize.diarize(speech_wav, args.hf_token)
        stage_diarize.assign_speakers(clips, turns, cast)
    clips = stage_segment.merge_duplicates(clips)
    print(f"      {len(clips)} clips after duplicate merge")

    print("[7/8] exporting normalized clips + metadata")
    stage_write.write_pack_info(pack_dir, cast)
    planned = stage_write.plan_clip_names(pack_dir, clips)
    skipped = len(clips) - len(planned)
    if skipped:
        print(f"      keeping {skipped} clips from a previous run (idempotent numbering)")
    for clip, basename in planned:
        stage_normalize.export_clip(
            speech_wav, clip.start, clip.end, pack_dir / f"{basename}.mp3"
        )
        stage_write.write_clip_txt(pack_dir, basename, clip, cast)
        print(f"      {basename}.mp3  {clip.duration:.1f}s  {clip.text[:60]!r}")

    print("[8/8] portraits + validation")
    for warning in stage_images.ensure_portraits(cast, clips, pack_dir, video):
        print(f"      warning: {warning}")

    if not args.keep_workdir:
        shutil.rmtree(workdir, ignore_errors=True)

    ok = print_report(validate_pack(pack_dir))
    if ok and args.zip:
        zip_path = zip_pack(pack_dir)
        print(f"  zipped: {zip_path}")
    return 0 if ok else 1


def zip_pack(pack_dir: Path) -> Path:
    zip_path = pack_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(pack_dir.rglob("*")):
            if path.is_file() and ".dubpack_work" not in path.parts:
                zf.write(path, Path(pack_dir.name) / path.relative_to(pack_dir))
    return zip_path


def cmd_validate(args: argparse.Namespace) -> int:
    require_ffmpeg()
    print(f"== validating {args.pack_dir}")
    return 0 if print_report(validate_pack(args.pack_dir)) else 1


if __name__ == "__main__":
    sys.exit(main())
