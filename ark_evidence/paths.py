"""Project-relative paths shared by the runtime and experiment scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BENCHMARKS = DATA / "benchmarks"
RESULTS = ROOT / "results"
CACHE = ROOT / ".bench-cache"
MODELS = ROOT / ".models"
