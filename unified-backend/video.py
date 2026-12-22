"""Run separate frame and speech checks without inventing a video probability."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

import torch
from fastapi import HTTPException

from core import summarize
from image import detector as image
from voice import detector as speech


def unpack_video(data):
    # Keep native codecs outside the model server, without its environment secrets.
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH",
                                     "LD_LIBRARY_PATH") if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).with_name("video_decode.py"))],
            input=data, capture_output=True, timeout=25, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            error = result.stderr.decode("utf-8", "replace").splitlines()
            if error and error[-1].startswith("TRACE:"):
                raise HTTPException(422, error[-1][6:200])
            raise HTTPException(422, "Could not decode the video. Try a shorter H.264 MP4.")
        with ZipFile(io.BytesIO(result.stdout)) as archive:
            info = json.loads(archive.read("info.json"))
            frames = [archive.read(f"{i}.png") for i in range(len(info["times"]))]
            sound = archive.read("track.wav") if not info["audio_reason"] else None
            return info, frames, sound
    except subprocess.TimeoutExpired:
        raise HTTPException(422, "Video took too long to decode. Try a shorter clip.") from None
    except (BadZipFile, ValueError, KeyError):
        raise HTTPException(422, "Could not read this video.") from None


@torch.inference_mode()
def score_frames(frames, *, loader=None):
    return [image.predict("frame.png", frame, loader=loader) for frame in frames]


def predict(filename, data, *, frame_scorer=None):
    info, frames, sound = unpack_video(data)
    checks = (frame_scorer or score_frames)(frames)
    scores = [item["ai_score"] for item in checks]
    reason = None
    if any(item["verdict"] == "inconclusive" for item in checks):
        reason = "One or more sampled frames gave an uncertain result."
    if min(scores) <= .30 and max(scores) >= .70:
        reason = "Different frames gave conflicting signals."
    visual = summarize("image", scores, checks[0]["model"], f"{len(frames)} sampled frames",
                       reason=reason)
    visual["samples"] = [
        {"seconds": t, "ai_score": check["ai_score"], "verdict": check["verdict"]}
        for t, check in zip(info["times"], checks, strict=True)
    ]
    audio = None
    if sound:
        try:
            audio = speech.predict("track.wav", sound)
        except HTTPException as exc:
            if exc.status_code != 422:
                raise
            info["audio_reason"] = exc.detail
    return {
        "kind": "video", "coverage": f'{info["seconds"]:g} s video',
        "visual": visual, "audio": audio, "audio_reason": info["audio_reason"],
    }
