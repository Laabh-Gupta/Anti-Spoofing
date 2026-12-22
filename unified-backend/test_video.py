"""Small locally encoded fixtures. No downloads or private recordings."""
import av, io
import numpy as np
from fractions import Fraction

def clip(audio=True, silent=False, fmt='mp4',seconds=2):
    buf = io.BytesIO()
    with av.open(buf, mode='w', format=fmt) as out:
        video = out.add_stream('libx264' if fmt=='mp4' else 'libvpx-vp9', rate=10)
        video.codec_context.width, video.codec_context.height, video.codec_context.pix_fmt = 160, 96, 'yuv420p'
        if audio:
            track = out.add_stream('aac' if fmt=='mp4' else 'libopus', rate=48000)
            track.codec_context.layout = "mono"
        for i in range(10*seconds):
            pixels = np.full((96,160,3), (i*8%255,40,80),dtype='uint8')
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = i
            out.mux(video.encode(frame))
            if audio:
                values = np.sin(.03*(np.arange(4800)+4800*i)).astype('float32')*(0 if silent else .1)
                wave = av.AudioFrame.from_ndarray(values[None,:], format="fltp", layout="mono")
                wave.sample_rate = 48000
                wave.pts = i*4800
                wave.time_base = Fraction(1,48000)
                out.mux(track.encode(wave))
        out.mux(video.encode())
        if audio:
            out.mux(track.encode())
    return buf.getvalue()

import pytest
from fastapi.testclient import TestClient

import main
import video
from core import summarize
from prepare_models import MODELS

client = TestClient(main.app)


def fake_frames(frames):
    return [summarize("image", [n / len(frames)], "test", "1 frame") for n, _ in enumerate(frames)]


@pytest.mark.parametrize("fmt", ["mp4", "webm"])
def test_decode_audio_and_even_timestamps(fmt):
    info, frames, sound = video.unpack_video(clip(fmt=fmt))
    assert info["times"] == pytest.approx([.2, .6, 1., 1.4, 1.8], abs=.11)
    assert len(frames) == len(set(frames)) == 5
    assert sound[:4] == b"RIFF" and info["audio_reason"] is None


@pytest.mark.parametrize("audio,reason", [(False, "No audio"), (True, "silent")])
def test_missing_and_silent_audio_still_get_frames(audio, reason):
    result = main.classify("clip.mp4", clip(audio=audio, silent=True), frame_scorer=fake_frames)
    assert result["kind"] == "video" and result["audio"] is None
    assert reason in result["audio_reason"]
    assert result["visual"]["verdict"] == "inconclusive"
    assert "conflicting" in result["visual"]["reason"]
    assert "ai_score" not in result


def test_rejects_long_corrupt_or_mismatched_video():
    assert "video" in client.get("/health").json()["modalities"]
    assert client.post("/predict/video", files={"file": ("bad.webm", b"bad")}).status_code == 422
    assert client.post("/predict/video", files={"file": ("bad.jpg", b"bad")}).status_code == 415
    response = client.post("/predict/", files={"file": ("long.mp4", clip(False, seconds=61))})
    assert response.status_code == 422 and "60 seconds" in response.json()["detail"]


@pytest.mark.skipif(not (MODELS / "smaug").exists(), reason="Requires staged Smaug weights")
def test_real_models_on_uploaded_video():
    response = client.post("/predict/video", files={"file": ("clip.mp4", clip())})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["audio"]["kind"] == "voice"
    assert len(result["visual"]["samples"]) == 5
    assert result["visual"]["kind"] == "image"
    assert result["audio_reason"] is None
