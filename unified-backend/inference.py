"""Dispatch only to the detectors packaged with this backend."""
from importlib import import_module
from pathlib import Path
from threading import Lock

import torch
from fastapi import HTTPException

from core import MAX_CHARACTERS, summarize
import video

DETECTORS = {
    kind: import_module(f"{kind}.detector")
    for kind in ("image", "voice", "text")
    if (Path(__file__).parent / kind / "detector.py").is_file()
}
inference_lock = Lock()


@torch.inference_mode()
def analyze(kind, filename, data, *, frame_scorer=None):
    if kind not in DETECTORS and kind != "video":
        raise HTTPException(415, "Unsupported content type for this service.")
    with inference_lock:
        if kind == "video":
            return {"filename": filename, **video.predict(filename, data, frame_scorer=frame_scorer)}
        return {"filename": filename, **DETECTORS[kind].predict(filename, data)}
