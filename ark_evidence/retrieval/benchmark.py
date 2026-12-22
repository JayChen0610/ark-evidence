"""Run the benchmark in separate processes to isolate model memory and device caches."""

import argparse
import subprocess
import sys

from .metrics import CONFIG, load_verified_corpus


def run_stage(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", f"{__package__}.{module}", *args], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    load_verified_corpus()
    for index, repo in enumerate(CONFIG["models"]):
        print("Encoder selection", repo, flush=True)
        run_stage("encoder", str(index), "--device", args.device)
    run_stage("comparison", "--device", args.device)
    run_stage("fusion_latency")
    run_stage("retrieval_report")


if __name__ == "__main__":
    main()
