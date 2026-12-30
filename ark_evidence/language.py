"""Source-language model instructions and scenarios used by the frozen benchmark.

The model sees the original strings. English report translations never enter a prompt.
"""

import json
from pathlib import Path

SOURCE_TEXT = json.loads(Path(__file__).with_name("source-text.json").read_text(encoding="utf-8"))
