"""Stage pinned weights once. Inference never needs a Hub connection."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("MODEL_DIR") or ROOT / "models")
VOICE = ROOT.parent / "Voice Anti Spoofing System"
TEXT = ROOT.parent / "Text Anti Spoofing"
FILES = [
    ("LaabhGupta/image-antispoofing", "2c43f5e2dca84880aca07e32ac04f290d08c2118",
     "deeper_cnn_model.pth", None, "654b5b75a4b27877adf10209db21238a94dab3dbe4d349766a7e720bf274ff47"),
    ("LaabhGupta/voice-antispoofing", "12d03948ff14100720ff1d8d9101922c7c557703",
     "baseline_cnn_finetuned.pth", VOICE, "579c8a6f63e83030c8e60b090d7db560ae60dfe009c8a6478bae4799ef462a12"),
    *[("LaabhGupta/Text-Anti-Spoofing", "2d201f5975d67e50b64f3765d3d367f9529d1c83", name, TEXT, digest)
      for name, digest in {
          "model.safetensors": "d3a677ced27b0f0c21fc2868ee86a92d777b06a1be32041f4252b3861cefa6c6",
          "config.json": "2b15b2e5374244ecc1fbeac4e4d30d0713c9f241c31ab901b6b82e2b9040b8ab",
          "tokenizer_config.json": "e1c2a61a99bda00f6c55303a210b30e2f92dcf8b555e215812e2eb583e177ffd",
          "tokenizer.json": "851ca67100d372ca3ae031a6abd168f53489eebfd7d89523f35c5c9b4d372c3c",
      }.items()],
]


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def stage(directory, files):
    for repo, revision, name, source, digest in files:
        output = directory / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if valid(output, digest):
            continue
        temp = output.with_suffix(output.suffix + ".part")
        if source and valid(source / name, digest):
            print("Copying", name)
            shutil.copyfile(source / name, temp)
        else:
            print("Downloading", name)
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with urlopen(url, timeout=60) as response, temp.open("wb") as f:
                shutil.copyfileobj(response, f)
        if not valid(temp, digest):
            raise ValueError(f"Checksum mismatch for {name}")
        temp.replace(output)


def prepare(comparisons=False):
    available = {p.parent.name for p in Path(__file__).parent.glob("*/detector.py")}
    if "text" in available:
        stage(MODELS, FILES[2:])
    if comparisons:
        stage(MODELS, FILES[:2])
    if "image" not in available:
        return
    manifest = Path(__file__).parent / "image" / "smaug_files.json"
    stage(MODELS / "smaug", [
        ("abacusai/Smaug-AI-Image-Detector", "c7c95951e04a87b884a4ad479401b1128c3903bd",
         name, None, digest) for name, digest in json.loads(manifest.read_text()).items()
    ])
    if comparisons:
        stage(MODELS / "siglip", [
            ("king1oo1/deepfake-model", "d0bb73205003d6b4c5a312d071e12304ef819111",
             name, None, digest) for name, digest in {
                "config.json": "d93d51427d5e7b0e5b84a3a5a8ad53fdfa17652ad241334b0bf444cea3a90574",
                "preprocessor_config.json": "1e233158a2bc44adf98ee50e3c481b9a035467a3a5092ea19c54a439a4b69909",
                "model.safetensors": "e5492f124afb0487afbc0d989dcd0f6f65933044a4b69b09bb95cddc121137f4",
            }.items()
        ])
    print("Models ready in", MODELS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparisons", action="store_true", help="Include the original image and speech baselines and SigLIP")
    prepare(parser.parse_args().comparisons)
