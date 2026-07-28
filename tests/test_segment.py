from dubpack.stage_segment import Clip, merge_duplicates, segment
from dubpack.stage_transcribe import Segment, Transcript, Word


def make_words(spec):
    """spec: list of (start, end, text)."""
    return [Word(start=s, end=e, text=t) for s, e, t in spec]


def transcript_of(words):
    return Transcript(
        segments=[
            Segment(
                start=words[0].start,
                end=words[-1].end,
                text=" ".join(w.text for w in words),
                words=words,
            )
        ]
    )


def test_splits_on_sentence_punctuation():
    words = make_words(
        [(0.0, 0.4, "Hello"), (0.45, 0.9, "there."), (1.0, 1.4, "Bye"), (1.45, 1.8, "now.")]
    )
    clips = segment(transcript_of(words))
    assert len(clips) == 2
    assert clips[0].text == "Hello there."
    assert clips[1].text == "Bye now."


def test_splits_on_pause_gap():
    words = make_words([(0.0, 0.4, "one"), (0.9, 1.3, "two")])  # 0.5s gap
    clips = segment(transcript_of(words))
    assert len(clips) == 2


def test_no_split_below_pause_gap():
    words = make_words([(0.0, 0.4, "one"), (0.5, 0.9, "two")])
    clips = segment(transcript_of(words))
    assert len(clips) == 1
    assert clips[0].text == "one two"


def test_long_run_split_at_widest_pause_under_max():
    # 10 seconds of speech with the widest pause at 4.0-4.5s.
    words = make_words(
        [(0.0, 2.0, "aaa"), (2.1, 4.0, "bbb"), (4.5, 7.0, "ccc"), (7.1, 10.0, "ddd.")]
    )
    clips = segment(transcript_of(words), max_seconds=6.0)
    assert len(clips) == 2
    assert all(c.duration <= 6.0 + 0.2 for c in clips)  # + edge padding
    assert clips[0].text == "aaa bbb"
    assert clips[1].text == "ccc ddd."


def test_clip_timestamps_start_at_clip_start():
    words = make_words([(1.0, 1.5, "hi.")])
    (clip,) = segment(transcript_of(words))
    assert clip.timestamps == [clip.start]


def test_segment_level_fallback_without_word_timing():
    t = Transcript(segments=[Segment(start=0.0, end=2.0, text="whole line.", words=[])])
    clips = segment(t)
    assert len(clips) == 1
    assert clips[0].text == "whole line."


def test_merge_duplicates_same_line_reuse():
    clips = [
        Clip(0.1, 1.0, "It's finally over.", [0.1], ["Deku"]),
        Clip(5.0, 6.0, "Something else.", [5.0], ["Deku"]),
        Clip(9.0, 9.9, "Its finally over", [9.0], ["Deku"]),
    ]
    merged = merge_duplicates(clips)
    assert len(merged) == 2
    assert merged[0].timestamps == [0.1, 9.0]


def test_merge_respects_characters():
    clips = [
        Clip(0.1, 1.0, "hello there", [0.1], ["Deku"]),
        Clip(9.0, 9.9, "hello there", [9.0], ["Tung Tung"]),
    ]
    assert len(merge_duplicates(clips)) == 2
