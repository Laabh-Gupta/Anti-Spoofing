"""Local Smaug inference, following Abacus.AI's three-crop recipe.

Reference: https://huggingface.co/abacusai/Smaug-AI-Image-Detector
The Apache-2.0 weights and license are fetched by prepare_models.py.
"""
import math

import torch
from PIL import Image, ImageOps


def crops(image):
    image = ImageOps.exif_transpose(image)
    short = min(image.size)
    if max(image.size) > short * 12:
        raise ValueError("Extreme aspect ratio")
    if short > 576:
        image = image.resize(tuple(round(dim * 576 / short) for dim in image.size),
                             Image.Resampling.LANCZOS)
    elif short < 528:
        image = image.resize(tuple(math.ceil(dim * 528 / short) for dim in image.size),
                             Image.Resampling.BICUBIC)
    extra_x, extra_y = (dim - 528 for dim in image.size)
    for fraction in (0, 0.5, 1):
        x = int(extra_x * (fraction if extra_x >= extra_y else 0.5))
        y = int(extra_y * (fraction if extra_y > extra_x else 0.5))
        yield image.crop((x, y, x + 528, y + 528))


def load(path, device):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(path), device=device, local_files_only=True, trust_remote_code=False,
        config_kwargs={"audio_config": None},
        model_kwargs={"dtype": torch.bfloat16 if device == "cuda" else torch.float32},
    )
    processor = model[0].processor.image_processor
    processor.image_seq_length = processor.max_soft_tokens = 140
    return model.eval()


@torch.inference_mode()
def score(model, image):
    views = [{"image": crop} for crop in crops(image)]
    logits = model.encode(views, batch_size=3, convert_to_tensor=True,
                          show_progress_bar=False).float().flatten()
    return logits.mean().sigmoid().item(), logits.sigmoid().tolist()


def conflict(views):
    if min(views) <= 0.25 and max(views) >= 0.75:
        return "Different regions of the image gave conflicting signals."
    return None
