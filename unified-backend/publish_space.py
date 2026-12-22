"""Publish an explicit set of application files to the existing free Trace Space."""
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, SpaceHardware

SPACE = "LaabhGupta/trace-anti-spoofing"
BACKEND = Path(__file__).resolve().parent


def publish():
    api = HfApi()
    if api.whoami()["name"] != SPACE.split("/")[0]:
        raise SystemExit("Sign in as the Space owner.")
    runtime = api.get_space_runtime(SPACE)
    if runtime.requested_hardware != SpaceHardware.ZERO_A10G:
        raise SystemExit("Only the existing ZeroGPU hardware is allowed.")
    files = ["core.py", "links.py", "inference.py", "prepare_models.py", "main.py",
             "video.py", "video_decode.py", "space_app.py", "voice/compact.pth", "image/smaug_files.json"]
    for directory in ("image", "voice", "text"):
        files.extend(p.relative_to(BACKEND).as_posix() for p in (BACKEND / directory).glob("*.py"))
    operations = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=BACKEND / f) for f in files]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=BACKEND / "SPACE.md"))
    requirements = (BACKEND / "requirements.txt").read_text()
    operations.append(CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=requirements.encode()))
    print(api.create_commit(repo_id=SPACE, repo_type="space", operations=operations,
                            commit_message="Check public media links and analyze video frames and speech separately").commit_url)


if __name__ == "__main__":
    publish()
