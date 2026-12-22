import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from inference import DETECTORS, MAX_CHARACTERS, analyze
from links import MAX_BYTES, fetch_public_url
from prepare_models import ROOT

app = FastAPI(title="Anti-Spoofing API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[s.strip().rstrip("/") for s in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if s.strip()],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)
EXTENSIONS = {
    "image": {"jpg", "jpeg", "png", "webp", "bmp"},
    "voice": {"wav", "mp3", "flac"},
    "text": {"txt", "docx", "pdf"},
}


class Passage(BaseModel):
    text: str = Field(max_length=MAX_CHARACTERS)


class Link(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


@app.middleware("http")
async def check_body_size(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal():
            return JSONResponse({"detail": "Content-Length required."}, status_code=411)
        if int(length) > MAX_BYTES + 65536:
            return JSONResponse({"detail": "Upload a file up to 12 MB."}, status_code=413)
    return await call_next(request)


@app.get("/health")
def health():
    return {"message": "Anti-Spoofing API running", "modalities": list(DETECTORS)}


def classify(filename, data, expected=None, *, link=False):
    ext = Path(filename).suffix.lower().lstrip(".")
    kind = next((k for k, suffixes in EXTENSIONS.items() if ext in suffixes), None)
    if link and ext == "html":
        kind = "text"
    if kind not in DETECTORS or (expected and kind != expected):
        raise HTTPException(415, "Choose a supported image, voice recording or document.")
    if not data:
        raise HTTPException(422, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Upload a file up to 12 MB.")
    return analyze(kind, filename, data)


@app.post("/predict/paste")
def paste(body: Passage):
    return classify("Pasted text.txt", body.text.encode("utf-8"))


@app.post("/predict/link")
async def link(body: Link):
    filename, data = await fetch_public_url(body.url)
    return await run_in_threadpool(classify, filename, data, link=True)


@app.post("/predict/")
def predict_auto(file: UploadFile = File(...)):
    return classify(file.filename or "", file.file.read(MAX_BYTES + 1))


@app.post("/predict/{kind}")
def predict_kind(kind: Literal["image", "voice", "text"], file: UploadFile = File(...)):
    return classify(file.filename or "", file.file.read(MAX_BYTES + 1), kind)


# Serve the compiled React app on the same origin when present.
build = ROOT / "unified-frontend" / "build"
if (build / "index.html").exists():
    app.mount("/", StaticFiles(directory=build, html=True), name="frontend")
else:
    app.get("/")(health)
