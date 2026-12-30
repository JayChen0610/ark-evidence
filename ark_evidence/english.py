"""Display-only translations of the frozen benchmark, independent of scoring and retrieval."""

import json
import re
from functools import lru_cache

from ark_evidence.paths import BENCHMARKS

SOURCE = re.compile(r"[\u3400-\u9fff]")
JUDGMENT = re.compile(r"^([01]{2})\s*(.+)$")
# A path may have several sections, a line number, and multiple citations.
SEPARATOR = re.compile(r"( \u2192 | L[0-9]+(?: / |$))")


@lru_cache(maxsize=1)
def glossary():
    return json.loads((BENCHMARKS / "english.json").read_text(encoding="utf-8"))


def gloss(value):
    """Return a presentation copy. Keep unfamiliar strings intact for new experiments."""
    if isinstance(value, list):
        return [gloss(item) for item in value]
    if isinstance(value, dict):
        return {key: gloss(item) for key, item in value.items()}
    if not isinstance(value, str):
        return value
    if not SOURCE.search(value):
        return value.replace("\u3002", ".").replace("\uff1a", ": ")
    terms = glossary()
    if value in terms:
        return terms[value]
    if match := JUDGMENT.fullmatch(value):
        return match[1] + " " + terms.get(match[2], match[2])
    if " / " in value and not re.search(r" L[0-9]+", value):
        return " / ".join(terms.get(part, part) for part in value.split(" / "))
    return "".join(terms.get(part, part) for part in SEPARATOR.split(value))
