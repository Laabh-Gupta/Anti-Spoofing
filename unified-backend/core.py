"""Shared verdict rules and model runtime."""
import math
import os
from functools import cache

import torch
from fastapi import HTTPException

DEVICE = os.getenv("DETECTOR_DEVICE") or (
    "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
)
torch.set_num_threads(min(torch.get_num_threads(), 4))
MAX_CHARACTERS = 40000
MAX_SEGMENTS = 32
CLASS_NAMES = {"voice": ("real", "fake"), "image": ("REAL", "FAKE"), "text": ("HUMAN", "AI")}


def checkpoint(loader):
    """Cache a successful load, and allow a retry when model setup fails."""
    @cache
    def get_model():
        try:
            return loader()
        except Exception as exc:
            raise HTTPException(503, "Model unavailable. Check the weights and device setting.") from exc
    return get_model


def summarize(kind, scores, model, coverage, *, reason=None):
    if not scores or not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
        raise HTTPException(503, "The model could not produce a valid score.")
    score = sum(scores) / len(scores)
    # These are conservative UI rules, not a fitted probability calibration.
    if not reason and min(scores) <= 0.25 and max(scores) >= 0.75:
        reason = "Different sections gave conflicting signals."
    if not reason and 0.3 < score < 0.7:
        reason = "The model did not clearly favor either class."
    return {
        "kind": kind,
        "model": model,
        "coverage": coverage,
        "segments": len(scores),
        "ai_score": score,
        "verdict": "inconclusive" if reason else ("synthetic" if score >= 0.5 else "authentic"),
        "reason": reason,
        # Raw top class and score for compatibility with the previous upload API.
        "predicted_class": CLASS_NAMES[kind][int(score >= 0.5)],
        "confidence": max(score, 1 - score),
    }
