"""Gradio queue adapter for the public Trace ZeroGPU Space."""
import asyncio
import base64
import binascii
import os
from pathlib import Path

HOSTED = bool(os.getenv("SPACE_ID"))
GPU_LIMITS = ()
if HOSTED:
    import spaces  # Must precede importing torch on ZeroGPU.
    from spaces.zero import ZeroGPUQuotaExceeded
    GPU_LIMITS = (ZeroGPUQuotaExceeded,)
    # Speech and text fit on CPU. Reserve the shared accelerator for vision.
    os.environ["IMAGE_DEVICE"] = "cuda"
    os.environ["DETECTOR_DEVICE"] = "cpu"

import gradio as gr
from fastapi import HTTPException

from inference import DETECTORS, MAX_CHARACTERS
from links import MAX_BYTES, fetch_public_url
from core import checkpoint
from main import EXTENSIONS, classify
from prepare_models import MODELS, prepare
from video import score_frames


def run_image(filename, data):
    try:
        return classify(filename, data, expected="image")
    except HTTPException as exc:
        return {"error": exc.detail}


@checkpoint
def cpu_image():
    return DETECTORS["image"].smaug.load(MODELS / "smaug", "cpu")


def run_frames(frames):
    return score_frames(frames)


def check_frames(frames):
    try:
        return run_frames(frames)
    except GPU_LIMITS:
        return score_frames(frames, loader=cpu_image)


if HOSTED:
    prepare()
    for detector in DETECTORS.values():
        detector.get_model()
    run_image = spaces.GPU(duration=15)(run_image)
    run_frames = spaces.GPU(duration=25)(run_frames)


def check(mode, content, filename=""):
    """Netlify sends a passage, public URL or base64 file without using shared file URLs."""
    try:
        if mode == "paste":
            if len(content) > MAX_CHARACTERS:
                raise HTTPException(413, "Use up to 40,000 characters.")
            name, data = "Pasted text.txt", content.encode("utf-8")
        elif mode in ("link", "link-text", "link-image", "link-voice", "link-video"):
            if len(content) > 2048:
                raise HTTPException(400, "Use a shorter public link.")
            name, data = asyncio.run(fetch_public_url(content, mode.partition("-")[2] or "auto"))
        elif mode == "file":
            if len(content) > 4 * ((MAX_BYTES + 2) // 3):
                raise HTTPException(413, "Use a file up to 12 MB.")
            name = Path(filename).name[:255]
            data = base64.b64decode(content, validate=True)
        else:
            raise HTTPException(400, "Choose file, paste or link.")
        ext = Path(name).suffix.lower().lstrip(".")
        if ext in EXTENSIONS["video"]:
            return classify(name, data, expected="video", frame_scorer=check_frames)
        if ext in EXTENSIONS["image"]:
            try:
                return run_image(name, data)
            except GPU_LIMITS:
                # No additional GPU request or paid inference after quota runs out.
                if not data or len(data) > MAX_BYTES:
                    return {"error": "Choose a nonempty image up to 12 MB."}
                return {"filename": name, **DETECTORS["image"].predict(name, data, loader=cpu_image)}
        return classify(name, data, link=mode.startswith("link"))
    except HTTPException as exc:
        return {"error": exc.detail}
    except (binascii.Error, ValueError):
        return {"error": "Invalid content. Use a supported file, English prose or a public link."}


with gr.Blocks(title="Trace · AI content detector", analytics_enabled=False) as demo:
    gr.Markdown("# Trace\nCheck English prose or a public HTTPS link. Scores cannot prove authorship. "
                "Use [Trace](https://anti-spoofing.netlify.app/) for file uploads and separate video and speech results. "
                "Submitted content is processed on this public Space. Avoid sensitive data.")
    mode = gr.Radio(["paste", "link", "link-text", "link-image", "link-voice", "link-video", "file"],
                    value="paste", label="Input")
    content = gr.Textbox(label="English text, HTTPS link or base64 file", lines=5)
    filename = gr.Textbox(label="File name with extension (files only)", value="")
    submit = gr.Button("Analyze content")
    output = gr.JSON(label="Result")
    submit.click(check, [mode, content, filename], output, api_name="analyze", concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=8).launch(show_error=False, max_file_size="12mb")
