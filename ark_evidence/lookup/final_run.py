"""Reproduce final results with the frozen policy and a fresh replay of the actual tools."""

import argparse

from .experiment import run
from .judge import batch
from .quality import settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=["dev", "test", "blind", "acceptance"])
    policy = settings()
    for split in p.parse_args().splits:
        run(split, policy["prompt"], policy["depth"], False, final=True)
        batch(f"{split}-{policy['prompt']}-{policy['depth']}-final", policy["threshold"])


if __name__ == "__main__":
    main()
