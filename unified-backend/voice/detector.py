import os
from pathlib import Path

import torch
from fastapi import HTTPException

from core import DEVICE, checkpoint, summarize
from . import compact
from .audio import RATE, decode, windows

WEIGHTS = Path(os.getenv("VOICE_CHECKPOINT") or Path(__file__).with_name("compact.pth"))


@checkpoint
def get_model():
    model = compact.CompactCNN()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()


def predict(filename, data):
    try:
        wave = decode(data)
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(422, "Use a valid mono or stereo voice clip up to 3 minutes long.") from exc
    if len(wave) < RATE:
        raise HTTPException(422, "Use at least one second of speech.")
    clips = windows(wave, compact.SECONDS, repeat=True)
    clips = clips[clips.square().mean(dim=1) > 1e-8]
    if not len(clips):
        raise HTTPException(422, "The recording is silent or too quiet.")
    model = get_model()
    scores = []
    for batch in clips.split(8):
        scores.extend(model(compact.features(batch).to(DEVICE)).softmax(1)[:, 0].tolist())
    return summarize("voice", scores, "Compact CNN · FoR", f"{len(wave) / RATE:.1f} s recording")
