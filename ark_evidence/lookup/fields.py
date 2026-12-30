"""Reviewed lookup cards. Line numbers refer only to the pinned source revisions.

The first line is the navigation target. Other lines support the value, its
conditions and the setup note. A blank default in the source is never read as null.
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Field:
    default: str
    hint: str
    lines: tuple[int, ...]
    doc: str = "chat-api"


# Identifiers, source line numbers and localized hints share a single versioned catalog.
CATALOG = json.loads(Path(__file__).with_name("catalog-zh.json").read_text(encoding="utf-8"))
MISSING = CATALOG["defaults"]["missing"]
REQUIRED = CATALOG["defaults"]["required"]
MODEL = CATALOG["defaults"]["model"]
FLOW = "function-calling"
AUTH = "base-url-and-authentication"
BURST = "traffic-burst-handling-best-practices"
ENV = "environment-variable-configuration-guide"
KEYS = "manage-api-keys"

FIELDS = {
    name: Field(card["default"], card["hint"], tuple(card["lines"]), card["doc"])
    for name, card in CATALOG["fields"].items()
}
