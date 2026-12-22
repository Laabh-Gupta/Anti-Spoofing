import os

from fastapi import HTTPException

from core import DEVICE, checkpoint, summarize
from prepare_models import MODELS
from . import smaug
from .model import read_image


@checkpoint
def get_model():
    return smaug.load(MODELS / "smaug", os.getenv("IMAGE_DEVICE", DEVICE))


def predict(filename, data, *, loader=None):
    try:
        image = read_image(data)
        if max(image.size) > min(image.size) * 12:
            raise ValueError("Extreme aspect ratio")
    except Exception as exc:
        raise HTTPException(422, "Use a still image between 32 px per side and 48 MP, up to 12:1.") from exc
    score, views = smaug.score((loader or get_model)(), image)
    return summarize("image", [score], "Smaug · Abacus.AI", "1 image · 3 crops",
                     reason=smaug.conflict(views))
