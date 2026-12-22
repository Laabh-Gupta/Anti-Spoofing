"""Public queue contract. Install Gradio to run these adapter tests."""
import base64
from types import SimpleNamespace

import pytest

pytest.importorskip("gradio")
import space_app as space


def test_validation_without_inference():
    assert "error" in space.check("paste", "short")
    assert "error" in space.check("link", "http://example.com")
    assert "error" in space.check("file", "not base64!", "a.wav")
    assert "error" in space.check("file", "YQ==", "movie.mp4")


def test_text_and_voice_use_cpu_path(monkeypatch):
    monkeypatch.setattr(space, "run_image", lambda *_: pytest.fail("GPU requested"))
    monkeypatch.setattr(space, "classify", lambda name, data, link: (name, data, link))
    assert space.check("paste", "passage") == ("Pasted text.txt", b"passage", False)
    assert space.check("file", "YQ==", "clip.wav") == ("clip.wav", b"a", False)


def test_image_gpu_quota_falls_back_to_cpu(monkeypatch):
    class OutOfQuota(Exception):
        pass

    def exhausted(*args):
        raise OutOfQuota()

    def predict(name, data, *, loader):
        assert loader is space.cpu_image
        assert data == b"image"
        return {"kind": "image"}

    monkeypatch.setattr(space, "GPU_LIMITS", (OutOfQuota,))
    monkeypatch.setattr(space, "run_image", exhausted)
    monkeypatch.setitem(space.DETECTORS, "image", SimpleNamespace(predict=predict))
    assert space.check("file", base64.b64encode(b"image").decode(), "test.JPG") == {
        "filename": "test.JPG", "kind": "image",
    }
