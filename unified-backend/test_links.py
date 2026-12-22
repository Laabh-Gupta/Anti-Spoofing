import asyncio
import gzip
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

import links
import main

client = TestClient(main.app)
BASE = "https://example.org/page"
ARTICLE = "A river flows around the mountain and across the valley before meeting a larger stream at the foot of a hill."
PAGE = f"""<nav><img src="/logo.png"></nav><article>
    <p>{ARTICLE}</p><img width="1" src="pixel.png"><img src="./photo">
    <audio><source src="//media.example.org/sound" type="audio/mpeg"></audio>
    <video src="/movie"></video></article>""".encode()


def response(mime, body, **headers):
    return httpx.Response(200, stream=httpx.ByteStream(body), headers={"content-type": mime, **headers})


def mock_web(monkeypatch, routes):
    calls = []
    original = httpx.AsyncClient

    def respond(request):
        assert request.url.host == "8.8.8.8"
        assert request.headers["host"] == request.extensions["sni_hostname"]
        calls.append((request.headers["host"], request.url.path))
        return routes[request.url.path]

    monkeypatch.setattr(links, "public_address", AsyncMock(return_value="8.8.8.8"))
    monkeypatch.setattr(links.httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    return calls


@pytest.mark.parametrize("target,path,name,mime", [
    ("auto", "/page", "example.org.html", "text/html"),
    ("text", "/page", "example.org.html", "text/html"),
    ("image", "/photo", "example.org.png", "image/png"),
    ("audio", "/sound", "media.example.org.mp3", "audio/mp3"),
    ("voice", "/sound", "media.example.org.mp3", "audio/mpeg"),
    ("video", "/movie", "example.org.mp4", "video/mp4"),
])
def test_page_targets(monkeypatch, target, path, name, mime):
    routes = {"/page": response("text/html", PAGE)}
    if path != "/page":
        routes[path] = response(mime, b"file")
    calls = mock_web(monkeypatch, routes)
    monkeypatch.setattr(main, "classify", lambda filename, *a, **kw: {"file": filename})
    result = client.post("/predict/link", json={"target": target, "url": BASE})
    assert result.json() == {"file": name}, result.text
    assert calls[-1][1] == path and len(calls) <= 2


@pytest.mark.parametrize("mime,body,ext", [
    ("application/octet-stream", b"RIFF0000WAVE", "wav"),
    ("application/octet-stream", b"\x89PNG\r\n\x1a\n", "png"),
    ("application/octet-stream", b"0000ftyp", "mp4"),
    ("audio/x-flac", b"fLaC", "flac"),
    ("text/plain; charset=UTF-8", ARTICLE.encode(), "txt"),
])
def test_direct_content_after_public_redirect(monkeypatch, mime, body, ext):
    calls = mock_web(monkeypatch, {
        "/page": httpx.Response(302, headers={"location": "https://example.net/resource"}),
        "/resource": response(mime, body),
    })
    assert asyncio.run(links.fetch_public_url(BASE)) == ("example.net." + ext, body)
    assert calls == [("example.org", "/page"), ("example.net", "/resource")]


@pytest.mark.parametrize("uri", ["http://example.net/audio", "https://127.0.0.1/x", "file:///private"])
def test_embeds_cannot_bypass_address_checks(monkeypatch, uri):
    calls = mock_web(monkeypatch, {"/page": response("text/html", f'<audio src="{uri}">'.encode())})
    r = client.post("/predict/link", json={"url": BASE, "target": "voice"})
    assert r.status_code == 400 and len(calls) == 1


def test_bounded_gzip_and_missing_media(monkeypatch):
    mock_web(monkeypatch, {"/page": response("text/html", gzip.compress(b"x" * (links.MAX_HTML + 1)),
                                             **{"content-encoding": "gzip"})})
    assert client.post("/predict/link", json={"url": BASE}).status_code == 413


def test_no_wrong_modality_fallback(monkeypatch):
    mock_web(monkeypatch, {"/page": response("text/html", f"<p>{ARTICLE}</p>".encode())})
    r = client.post("/predict/link", json={"url": BASE, "target": "image"})
    assert r.status_code == 422 and "image" in r.json()["detail"]
