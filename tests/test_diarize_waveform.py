"""_load_waveform is only exercised when pyannote.audio (and therefore
torch) is installed, so this test skips in lighter dev environments."""

import wave

import pytest

torch = pytest.importorskip("torch")

from dubpack.stage_diarize import _load_waveform  # noqa: E402


def write_wav(path, n_channels=1, sample_rate=48000, n_frames=4800):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = bytes(2 * n_channels * n_frames)  # silence
        wf.writeframes(samples)


def test_mono_wav_shape_and_dtype(tmp_path):
    path = tmp_path / "mono.wav"
    write_wav(path, n_channels=1, sample_rate=48000, n_frames=4800)
    result = _load_waveform(path)
    assert result["sample_rate"] == 48000
    assert result["waveform"].dtype == torch.float32
    assert result["waveform"].shape == (1, 4800)


def test_stereo_wav_shape(tmp_path):
    path = tmp_path / "stereo.wav"
    write_wav(path, n_channels=2, sample_rate=16000, n_frames=1000)
    result = _load_waveform(path)
    assert result["waveform"].shape == (2, 1000)
