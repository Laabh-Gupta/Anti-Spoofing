import asyncio
import io
import socket
from unittest.mock import AsyncMock

import httpx
import pytest
import soundfile as sf
import torch
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image

import inference
import links
import main
from inference import summarize
from prepare_models import MODELS
from voice.audio import RATE, windows

client = TestClient(main.app)
PASSAGE = "The rainy weather kept the children indoors all morning so we decided to spend the afternoon making soup and bread. "


def upload(name, content, path="/predict/"):
    return client.post(path, files={"file": (name, content)})


def test_voice_class_order_and_abstention():
    assert summarize("voice", [0.8], "", "")["predicted_class"] == "fake"
    assert summarize("text", [0.1], "", "")["predicted_class"] == "HUMAN"
    assert summarize("image", [0.55], "", "")["verdict"] == "inconclusive"
    assert summarize("voice", [0.01, 0.99, 0.99, 0.99], "", "")["verdict"] == "inconclusive"


def test_windows_cover_whole_recording():
    wave = torch.arange(9 * RATE)
    parts = windows(wave, 4)
    assert parts.shape == (3, RATE * 4)
    assert torch.equal(parts.unique(), wave)
    assert windows(torch.ones(RATE), 2, repeat=True).min() == 1
    assert windows(torch.ones(RATE), 4)[0, -1] == 0


def test_invalid_input_precedes_loading(monkeypatch):
    for module in inference.DETECTORS.values():
        monkeypatch.setattr(module, "get_model", lambda: pytest.fail("model loaded"))
    assert upload("movie.mp4", b"data").status_code == 422
    assert upload("file.txt", b"x", "/predict/voice").status_code == 415
    assert upload("file.png", b"bad").status_code == 422
    assert upload("file.mp3", b"bad").status_code == 422
    assert upload("file.docx", b"bad").status_code == 422
    assert upload("a.txt", b"x" * (links.MAX_BYTES + 1)).status_code == 413
    assert client.post("/predict/paste", json={"text": "Hello world"}).status_code == 422
    silence = io.BytesIO()
    sf.write(silence, torch.zeros(RATE).numpy(), RATE, format="WAV")
    assert upload("silence.wav", silence.getvalue()).status_code == 422


@pytest.mark.parametrize("url", [
    "file:///private.txt", "http://example.com", "https://user:secret@example.org",
    "https://127.0.0.1", "https://10.0.0.1", "https://example.com:5000/test",
    "https://[::1]/", "https://169.254.169.254", "https://224.0.0.1/",
])
def test_rejects_non_public_links(url):
    response = client.post("/predict/link", json={"url": url})
    assert response.status_code == 400


def test_rejects_mixed_dns_answers(monkeypatch):
    async def check():
        loop = asyncio.get_running_loop()
        addresses = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, 443))
                     for host in ("8.8.8.8", "192.168.0.1")]
        monkeypatch.setattr(loop, "getaddrinfo", AsyncMock(return_value=addresses))
        await links.public_address("example.com")
    with pytest.raises(links.HTTPException) as error:
        asyncio.run(check())
    assert error.value.status_code == 400


def test_link_pins_address_and_rejects_redirects(monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(302, headers={"location": "https://127.0.0.1"})

    original = httpx.AsyncClient
    monkeypatch.setattr(links, "public_address", AsyncMock(return_value="8.8.8.8"))
    monkeypatch.setattr(links.httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    assert client.post("/predict/link", json={"url": "https://example.org/story"}).status_code == 400
    assert len(calls) == 1
    assert calls[0].url.host == "8.8.8.8"
    assert calls[0].headers["host"] == calls[0].extensions["sni_hostname"] == "example.org"


def test_article_text_ignores_script_and_navigation(monkeypatch):
    html = f"<nav>Menu</nav><article><p>{PASSAGE}</p><script>hidden</script></article>"
    monkeypatch.setattr(main, "fetch_public_url", AsyncMock(return_value=("site.html", html.encode())))
    monkeypatch.setattr(inference.DETECTORS["text"], "analyze_text", lambda text: {"checked": text})
    result = client.post("/predict/link", json={"url": "https://example.org"}).json()
    assert result["checked"] == PASSAGE.strip()


@pytest.mark.skipif(not (MODELS / "model.safetensors").exists(), reason="Run prepare_models.py")
def test_local_checkpoints():
    torch.set_num_threads(2)
    response = client.post("/predict/paste", json={"text": PASSAGE * 30})
    assert response.status_code == 200, response.text
    assert response.json()["segments"] > 1
    doc = Document()
    doc.add_paragraph(PASSAGE)
    stream = io.BytesIO()
    doc.save(stream)
    assert upload("essay.docx", stream.getvalue(), "/predict/text").json()["verdict"] == "inconclusive"
    image = io.BytesIO()
    Image.new("RGB", (96, 96)).save(image, format="JPEG")
    assert upload("sample.JPG", image.getvalue()).json()["kind"] == "image"
    audio = io.BytesIO()
    sf.write(audio, torch.sin(torch.arange(9 * RATE) * 0.08).numpy(), RATE, format="WAV")
    voice = upload("clip.wav", audio.getvalue(), "/predict/voice").json()
    assert voice["kind"] == "voice" and voice["segments"] >= 3
