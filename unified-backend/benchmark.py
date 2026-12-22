"""Run the cross-dataset checks. First run benchmark_samples.py."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from benchmark_samples import OUT
from image.model import load_model, preprocess_image, read_image
from image import smaug
from core import summarize
from text.detector import analyze_text
from prepare_models import MODELS


def summarize_pairs(entries):
    report = {}
    for key in ("human", "synthetic"):
        items = entries[key]
        actual = "authentic" if key == "human" else "synthetic"
        report[key] = {
            "n": len(items),
            "raw_correct": sum((r["ai_score"] >= 0.5) == (key == "synthetic") for r in items),
            "inconclusive": sum(r["verdict"] == "inconclusive" for r in items),
            "correct": sum(r["verdict"] == actual for r in items),
        }
    return report


def images():
    legacy = load_model("deeper", MODELS / "deeper_cnn_model.pth")
    processor = AutoImageProcessor.from_pretrained(MODELS / "siglip", local_files_only=True, use_fast=False)
    candidate = AutoModelForImageClassification.from_pretrained(
        MODELS / "siglip", local_files_only=True, use_safetensors=True).eval()
    assert candidate.config.id2label == {0: "Real", 1: "Fake"}
    results = {name: {"human": [], "synthetic": []} for name in ("cnn", "siglip")}
    for name in json.loads((OUT / "mirage.json").read_text()):
        path = OUT / "mirage" / name
        key = "human" if Path(name).parts[1] == "0_real" else "synthetic"
        pixels = processor(images=read_image(path), return_tensors="pt")
        scores = {"cnn": legacy(preprocess_image(path)), "siglip": candidate(**pixels).logits}
        for model, logits in scores.items():
            results[model][key].append(summarize("image", [logits.softmax(1)[0, 1].item()], model, ""))
    return {k: summarize_pairs(v) for k, v in results.items()}


def smaug_images():
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = smaug.load(MODELS / "smaug", device)
    results = {"human": [], "synthetic": []}
    for i, name in enumerate(json.loads((OUT / "mirage.json").read_text()), 1):
        key = "human" if Path(name).parts[1] == "0_real" else "synthetic"
        score, views = smaug.score(model, read_image(OUT / "mirage" / name))
        results[key].append(summarize("image", [score], "Smaug", "", reason=smaug.conflict(views)))
        if i % 16 == 0:
            print("Analyzed", i, flush=True)
    if device == "cuda":
        print("Peak tensor memory (MiB)", torch.cuda.max_memory_allocated() // 1024**2)
    return summarize_pairs(results)


def abstracts():
    samples = json.loads((OUT / "raid.json").read_text(encoding="utf8"))
    return summarize_pairs({"human": [analyze_text(s) for s in samples["human"]],
                            "synthetic": [analyze_text(s) for s in samples["mistral"]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    checks = {"image": images, "text": abstracts, "smaug": smaug_images}
    parser.add_argument("domain", choices=checks)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with torch.inference_mode():
        report = checks[args.domain]()
    print(json.dumps(report, indent=2))
    (OUT / f"{args.domain}.json").write_text(json.dumps(report, indent=2))
