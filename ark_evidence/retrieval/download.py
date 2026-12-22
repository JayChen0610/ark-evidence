"""Download the model artifacts pinned in the local manifest."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ark_evidence.paths import MODELS

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
DEFAULT_ENCODER = "Qwen/Qwen3-Embedding-0.6B"


def verify_file(path: Path, spec: dict) -> bool:
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]


def download_model_file(job: tuple[str, str, dict]) -> None:
    repo, name, spec = job
    path = MODELS / repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if verify_file(path, spec):
        return
    partial = path.with_suffix(path.suffix + ".part")
    url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{name}"
    if partial.exists() and partial.stat().st_size >= spec["size"]:
        if verify_file(partial, spec):
            partial.replace(path)
            return
        raise ValueError(f"Check incomplete or changed file {partial}")
    subprocess.run(
        [
            "curl",
            "--proto",
            "=https",
            "-fLsS",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "2048",
            "--speed-time",
            "90",
            "--retry",
            "4",
            "-C",
            "-",
            "-o",
            str(partial),
            url,
        ],
        check=True,
    )
    if not verify_file(partial, spec):
        raise ValueError(f"Size or SHA-256 mismatch: {name}")
    partial.replace(path)
    print(repo, name, spec["size"], flush=True)


def download_models(runtime: bool) -> None:
    repositories = [DEFAULT_ENCODER] if runtime else LOCK
    jobs = [(repo, name, spec) for repo in repositories for name, spec in LOCK[repo].items()]
    jobs.sort(key=lambda job: -job[2]["size"])
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download_model_file, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime", action="store_true", help="Only download the default embedding model."
    )
    download_models(parser.parse_args().runtime)
