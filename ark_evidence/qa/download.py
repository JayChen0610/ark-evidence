"""Local generation is optional on Apple Silicon. Fetch data, not repository code."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ark_evidence.retrieval.download import MODELS, download_model_file, verify_file

REPO, FILES = next(iter(json.loads(Path(__file__).with_name("generator.json").read_text()).items()))


def verified_generator_path():
    folder = MODELS / REPO
    if not all(verify_file(folder / name, spec) for name, spec in FILES.items()):
        raise ValueError(
            "Model unavailable or checksum mismatch. Run python -m ark_evidence.qa.download"
        )
    return folder


if __name__ == "__main__":
    jobs = sorted(FILES.items(), key=lambda t: -t[1]["size"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download_model_file, [(REPO, name, spec) for name, spec in jobs]))
