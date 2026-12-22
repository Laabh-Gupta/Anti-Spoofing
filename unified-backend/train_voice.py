"""Reproducible small-GPU experiment on the local FoR splits."""
import argparse
import hashlib
import json
import random
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torchaudio import transforms as T

from prepare_models import MODELS, ROOT, VOICE
from voice.audio import RATE, decode, windows
from voice.compact import CompactCNN, SECONDS, features
from voice.model import load_model, _mel_spectrogram_transform

DOMAINS = ("original", "rerecorded")
LABELS = ("fake", "real")


def batched(records, size):
    it = iter(records)
    while batch := tuple(islice(it, size)):
        yield batch


def collect(data, split, limit, rng, excluded):
    records = []
    duplicates = invalid = 0
    for domain, root in data.items():
        for label, name in enumerate(LABELS):
            files = sorted(p for p in (root / split / name).iterdir()
                           if p.suffix.lower() in {".wav", ".mp3"})
            if not files:
                raise ValueError(f"Empty split {root / split / name}")
            if limit:
                rng.shuffle(files)
            kept = 0
            for path in files:
                raw = path.read_bytes()
                if not raw:
                    invalid += 1
                    continue
                digest = hashlib.sha256(raw).digest()
                if digest in excluded:
                    duplicates += 1
                    continue
                if path.suffix.lower() == ".mp3":
                    try:
                        decode(raw)
                    except (ValueError, RuntimeError, OSError):
                        invalid += 1
                        continue
                excluded.add(digest)
                records.append((path, label, domain))
                kept += 1
                if kept == limit:
                    break
    print(f"{split}: {len(records)} clips, skipped {duplicates} exact duplicates and {invalid} invalid files", flush=True)
    return records


def cache_features(records):
    # A single central crop per clip keeps feature caching small on Windows.
    size = SECONDS * RATE
    cache = []
    for i, batch in enumerate(batched(records, 64)):
        waves = []
        for path, _, _ in batch:
            wave = decode(path)
            start = max(0, (wave.numel() - size) // 2)
            waves.append(windows(wave[start:start+size], SECONDS, repeat=True)[0])
        cache.append(features(torch.stack(waves)).half())
        if i % 32 == 0:
            print("Cached", i * 64 + len(batch), "of", len(records), flush=True)
    return torch.cat(cache), torch.tensor([y for _, y, _ in records])


def metrics(records, predictions):
    report = {}
    for domain in DOMAINS:
        cm = [[0, 0], [0, 0]]
        for (_, y, source), pred in zip(records, predictions, strict=True):
            if source == domain:
                cm[y][pred] += 1
        fake_recall, real_recall = (row[i] / sum(row) for i, row in enumerate(cm))
        report[domain] = {
            "count": sum(map(sum, cm)),
            "balanced_accuracy": round((fake_recall + real_recall) / 2, 5),
            "real_flagged_fake": round(1 - real_recall, 5),
            "fake_missed": round(1 - fake_recall, 5),
            "confusion_fake_real": cm,
        }
    return report


def fit(args, train, val, device):
    x, y = cache_features(train)
    vx, _ = cache_features(val)
    model = CompactCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    augment = nn.Sequential(T.FrequencyMasking(7, iid_masks=True),
                            T.TimeMasking(20, iid_masks=True)).to(device)
    best = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(args.batch):
            inputs = x[idx].to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(augment(inputs)), y[idx].to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([model(b.to(device, dtype=torch.float32)).argmax(1)
                                     for b in vx.split(args.batch)]).tolist()
        report = metrics(val, predictions)
        history.append(report)
        scores = [v["balanced_accuracy"] for v in report.values()]
        print(f"Epoch {epoch}: validation balanced accuracy {scores}", flush=True)
        # Never pick a checkpoint by looking at test results.
        if min(scores) > best:
            best, best_epoch = min(scores), epoch
            torch.save(model.state_dict(), args.out / "compact.pth")
    return {"selected_epoch": best_epoch, "validation": history}


@torch.inference_mode()
def evaluate(test, checkpoint, device):
    baseline = load_model("baseline", MODELS / "baseline_cnn_finetuned.pth", device)
    candidate = CompactCNN()
    candidate.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    candidate.to(device).eval()
    predictions = {"legacy_first_4s": [], "baseline_windows": [], "compact_windows": []}
    for batch in batched(test, 16):
        clips = [decode(path) for path, _, _ in batch]
        for model, size, transform, name in [
            (baseline, 4, _mel_spectrogram_transform, "baseline_windows"),
            (candidate, SECONDS, features, "compact_windows"),
        ]:
            segments = [windows(w, size, repeat=model is candidate) for w in clips]
            x = transform(torch.cat(segments))
            if model is baseline:
                x = x.unsqueeze(1)
            probs = model(x.to(device)).softmax(1).cpu()
            if not probs.isfinite().all():
                raise ValueError("Non-finite predictions")
            for p in probs.split(list(map(len, segments))):
                predictions[name].append(p.mean(0).argmax().item())
                if model is baseline:
                    predictions["legacy_first_4s"].append(p[0].argmax().item())
    return {key: metrics(test, values) for key, values in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=VOICE / "FakeVsRealDataset(for-original)")
    parser.add_argument("--rerecorded", type=Path,
                        default=VOICE / "FakeVsRealDataset(for-rerec)" / "for-rerecorded")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "voice")
    parser.add_argument("--per-class", type=int, default=3000, help="per domain, 0 uses all")
    parser.add_argument("--val-per-class", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using", torch.cuda.get_device_name() if device == "cuda" else device, flush=True)
    data = {"original": args.original, "rerecorded": args.rerecorded}
    seen = set()
    test = collect(data, "testing", 0, rng, seen)
    report = {}
    if not args.evaluate_only:
        val = collect(data, "validation", args.val_per_class, rng, seen)
        train = collect(data, "training", args.per_class, rng, seen)
        report = fit(args, train, val, device)
        report.update(seed=args.seed, epochs=args.epochs, train=len(train), val=len(val),
                      batch=args.batch, per_class=args.per_class, val_per_class=args.val_per_class)
        (args.out / "training.json").write_text(json.dumps(report, indent=2))
    weights = args.out / "compact.pth"
    if args.evaluate_only and not weights.is_file():
        weights = Path(__file__).resolve().parent / "voice" / "compact.pth"
    print("Evaluating", weights, flush=True)
    results = evaluate(test, weights, device)
    print(json.dumps(results, indent=2))
    (args.out / "test.json").write_text(json.dumps(results, indent=2))
    if device == "cuda":
        print("Peak tensor memory (MiB)", torch.cuda.max_memory_allocated() // (1024 ** 2))


if __name__ == "__main__":
    main()
