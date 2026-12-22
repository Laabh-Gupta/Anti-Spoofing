"""Download small, deterministic samples for evaluation only. No uploads."""
import csv
import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from prepare_models import ROOT

OUT = ROOT / "runs"
MIRAGE = "Yunncheng/Mirage-Test"
REVISION = "820a191bb0844ae74a1bd9eb57b28268257a4053"
RAID = "https://huggingface.co/datasets/liamdugan/raid/resolve/865cac74188466cb0c3b7574a10204007b57a459/train.csv"


def get_image(name):
    dest = OUT / "mirage" / name
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{MIRAGE}/resolve/{REVISION}/{name}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as response:
                data = response.read(12 * 1024 * 1024 + 1)
            if len(data) > 12 * 1024 * 1024:
                raise ValueError(f"Too large for the API: {name}")
            dest.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise


def mirage():
    with urlopen(f"https://huggingface.co/api/datasets/{MIRAGE}/revision/{REVISION}", timeout=30) as res:
        files = sorted(item["rfilename"] for item in json.load(res)["siblings"])
    rng = random.Random(42)
    selected = []
    for category in ("Animal", "Human", "Object", "Scene"):
        for label in ("0_real", "1_fake"):
            options = [name for name in files if name.startswith(f"{category}/{label}/")
                       and Path(name).suffix.lower() in {".jpg", ".jpeg", ".webp", ".png"}
                       and len(Path(name).parts) in (3, 4) and ".." not in name and "\\" not in name and ":" not in name]
            selected.extend(rng.sample(options, 16))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(get_image, selected), 1):
            if i % 16 == 0:
                print(f"{i}/{len(selected)} images downloaded", flush=True)
    return selected


def raid():
    # The full CSV is over 11 GB. Only take complete rows inside two fixed ranges.
    pairs = {"human": {}, "mistral": {}}
    for start, end in [(0, 2300000), (9500000, 11400000)]:
        req = Request(RAID, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(req, timeout=30) as res:
            if res.status != 206:
                raise RuntimeError("Server did not honor the byte range")
            data = res.read(end - start + 1).decode(errors="ignore")
        matches = list(re.finditer(r"(?m)^[a-f0-9-]{36},[a-f0-9-]{36},[a-f0-9-]{36},", data))
        rows = csv.reader(io.StringIO(data[matches[0].start():matches[-1].start()]))
        for row in rows:
            if len(row) == 11 and row[3] in pairs and row[6:8] == ["none", "abstracts"]:
                if 50 <= len(row[10].split()) <= 500:
                    pairs[row[3]].setdefault(row[2], row[10])
    ids = random.Random(42).sample(sorted(pairs["human"].keys() & pairs["mistral"].keys()), 100)
    return {source: [texts[i] for i in ids] for source, texts in pairs.items()}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "raid.json").write_text(json.dumps(raid()), encoding="utf8")
    print("Downloaded 100 pairs of abstracts", flush=True)
    (OUT / "mirage.json").write_text(json.dumps(mirage()), encoding="utf8")
