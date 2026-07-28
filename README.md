# dubpack — Choicer Voicer Dub Pack Automator

A CLI that takes an MP4 (or several) and produces a ready-to-drop-in **dub content
pack** for [*The Choicer Voicer*](https://thechoicervoicer.neocities.org/) (packs go in
the game's `packs_voice` folder).

The on-disk pack format was reverse-engineered from the official content guide and a
real shipped pack ("Popped the AI Bubble"); the writers in this repo are unit-tested
byte-for-byte against those confirmed examples.

## What it produces

```
MyPack/
├── _pack_info.ini        # pack metadata (title, icon, authors, readme)
├── dub_video.ogv         # the video, Ogg Theora/Vorbis (Godot requirement, exact name)
├── 01_Deku.mp3           # per-line audio clips, loudness-normalized, ≤6s
├── 01_Deku.txt           # per-clip metadata (caption, image, dub_timestamps, dub_characters)
├── Deku.png              # character portraits
└── _backing_track.mp3    # optional vocal-removed music bed (--separate-vocals)
```

## Install

```bash
pip install -e .            # core: needs ffmpeg/ffprobe on PATH (with libtheora, libvorbis, libmp3lame)
pip install -e '.[full]'    # + faster-whisper, demucs, pyannote.audio, opencv
```

The heavy stages are optional extras with graceful fallbacks:

| Stage | Extra | Fallback without it |
|---|---|---|
| Transcription (faster-whisper) | `[transcribe]` | supply `--transcript-json` |
| Vocal separation (demucs) | `[separate]` | skip `--separate-vocals`; full mix is used, no backing track |
| Diarization (pyannote, needs `HF_TOKEN`) | `[diarize]` | `--single-speaker` with a one-character cast |
| Face-centered portrait crops (opencv) | `[faces]` | plain frame grab |

Whisper/Demucs/pyannote download model weights on first run — these can be large.

## Usage

```bash
dubpack build video.mp4 \
  --cast cast.yaml \
  --out packs_voice/MyPack \
  --separate-vocals \
  --max-clip-seconds 6
```

`cast.yaml` is the one piece of human input the tool can't infer — who each voice
belongs to and which portrait goes with it (see `cast.example.yaml`):

```yaml
pack:
  title: "My Pack"
  authors: ["YourName"]
  readme: "Optional description"
  icon: TungTung.png

characters:
  Deku:
    image: Deku.png
    aliases: ["deku", "SPEAKER_00"]   # diarization labels to map onto this character
  Tung Tung:
    image: TripleT.png
    aliases: ["tung tung", "SPEAKER_01"]
```

Unmapped diarization labels **fail loud** with a list of the offending segments —
a wrong `dub_characters` tag is the one place bad output actively breaks a pack.

Validate any pack folder (freshly built or hand-edited):

```bash
dubpack validate packs_voice/MyPack
```

### Useful flags

- `--transcript-json path` — reuse/hand-edit a transcript instead of running Whisper
  (the build also caches its own transcript in `<out>/.dubpack_work/transcript.json`
  when `--keep-workdir` is set)
- `--single-speaker` — skip diarization (automatic when the cast has one character)
- `--skip-video` — keep an existing `dub_video.ogv` instead of re-encoding
- `--zip` — zip the finished pack
- `--pack-title` / `--pack-author` — override `cast.yaml`
- Multiple input videos build one pack per video under `--out`

### Idempotent re-runs

Re-running `build` on an existing pack folder keeps every clip already on disk
(matched by character + first timestamp) and appends new clips after the highest
existing index — it never renumbers or clobbers a human's hand edits, and it
respects gapped numbering runs like the shipped pack's `01–08` / `201–202`.

## Pipeline

1. Probe + extract mono 48kHz working audio (ffmpeg)
2. Video → `dub_video.ogv` (libtheora q7 / libvorbis q4, ≤720p, yuv420p)
3. Optional Demucs vocal separation → `_backing_track.mp3`
4. faster-whisper transcription with word-level timestamps
5. Segmentation at sentence/pause boundaries, ≤6s per clip, split at widest internal
   pause; fuzzy-repeated lines merge into one clip with multiple `dub_timestamps`
6. pyannote diarization → `cast.yaml` alias mapping (hard failure on unmapped labels)
7. Per-clip loudness normalization (`loudnorm I=-14:TP=-1.5:LRA=11` — "loud is better
   than quiet")
8. `NN_Character.mp3`/`.txt` naming + exact-format metadata writing (CRLF, smart-quoted
   captions, `00.130`-style timestamps)
9. Portraits: copy from cast config, else auto-crop a frame from the character's
   longest clip (face-centered when OpenCV is available)
10. Validation: the content-guide checklist as a pass/warn/fail table

## Known unknowns (deliberately not emitted)

These keys are mentioned in the content guide but were absent from the inspected
pack, so the writer never fabricates them — confirm their spelling against the
in-game editor's export before relying on them:

1. The on-disk key for the "dub only" toggle
2. The tag key for sample sorting tags
3. The pack-level subtitle key
4. Whether `dub_timestamps` must be sorted ascending (we sort ascending to be safe)
5. Max total pack size / clip count (keep packs near the ~10-clip example)

## Final manual step

Automated checks can't substitute for the real thing: drop the finished folder into
the game's `packs_voice` directory and confirm it appears in-game and plays.

## Development

```bash
pip install -e '.[dev]'
python -m pytest
```

The test suite includes byte-for-byte serializer tests against the confirmed shipped
examples and a full end-to-end build on an ffmpeg-synthesized fixture MP4 (no
binaries in the repo; ffmpeg-dependent tests skip when ffmpeg is absent).
