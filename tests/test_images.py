"""_try_face_crop must never raise: the plain frame grab is already on
disk by the time it runs, so any OpenCV failure should just leave that
grab in place rather than aborting the whole build."""

import sys
import types

import pytest

from dubpack.stage_images import _try_face_crop


class _DataMissingCv2:
    """Simulates opencv-python-headless builds where cv2.data isn't
    available (no bundled Haar cascade XML) — this crashed the real
    build with an AttributeError before the fix."""

    def imread(self, path):
        return object()

    def cvtColor(self, img, code):
        return img

    COLOR_BGR2GRAY = 0


def test_missing_cv2_data_does_not_raise(tmp_path, monkeypatch):
    fake_cv2 = _DataMissingCv2()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    image_path = tmp_path / "Character.png"
    image_path.write_bytes(b"not a real png, just a placeholder")

    _try_face_crop(image_path)  # must not raise

    assert image_path.read_bytes() == b"not a real png, just a placeholder"


def test_cv2_not_installed_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)  # simulates ImportError
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("no module named cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    image_path = tmp_path / "Character.png"
    image_path.write_bytes(b"placeholder")

    _try_face_crop(image_path)  # must not raise
