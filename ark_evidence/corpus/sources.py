"""Fetch Ark Markdown and record the source update and acquisition times."""

import hashlib
import html
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from ark_evidence.paths import DATA

RAW = DATA / "raw"
BASE = "https://docs.volcengine.com/docs"
SLUGS = (
    "quick-start",
    "environment-variable-configuration-guide",
    "api-key",
    "manage-api-keys",
    "base-url-and-authentication",
    "text-generation",
    "chat-api",
    "function-calling",
    "error-codes",
    "traffic-burst-handling-best-practices",
)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "ArkEvidence/0.1"})
    with urlopen(request, timeout=35) as response:
        return response.read()


def source_urls(slug: str) -> tuple[str, str]:
    return f"{BASE}/ark/{slug}?lang=zh", f"{BASE}/zh/ark/{slug}.md"


def save_source(slug: str, page: str, body: bytes, fetched_at: str, folder: Path = RAW) -> dict:
    url, markdown_url = source_urls(slug)
    title = re.search(
        r"<title[^>]*>(.*?) - \u706b\u5c71\u65b9\u821f - \u706b\u5c71\u5f15\u64ce</title>", page
    )
    updated = re.search(
        r"\u6700\u8fd1\u66f4\u65b0\u65f6\u95f4[\uff1a:]\s*(?:<!-- -->)?([0-9.]+ [0-9:]+)", page
    )
    text = body.decode("utf-8-sig")
    if not title or markdown_url not in page or len(text) < 100 or text.lstrip().startswith("<!"):
        raise ValueError(f"Unexpected title or Markdown content for {slug}")
    metadata = {
        "doc_id": slug,
        "title": html.unescape(title[1]).strip(),
        "url": url,
        "markdown_url": markdown_url,
        "updated_at": updated[1] if updated else None,
        "fetched_at": fetched_at,
        "sha256": sha256_hex(body),
        "lines": len(text.splitlines()),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{slug}.md").write_bytes(body)
    write_json(folder / f"{slug}.json", metadata)
    return metadata


def load_source(slug: str, folder: Path = RAW) -> tuple[dict, list[str]]:
    metadata = json.loads((folder / f"{slug}.json").read_text(encoding="utf-8"))
    raw = (folder / f"{slug}.md").read_bytes()
    if metadata["doc_id"] != slug or sha256_hex(raw) != metadata["sha256"]:
        raise ValueError(f"Snapshot ID or checksum mismatch for {slug}")
    return metadata, raw.decode("utf-8-sig").splitlines()


def fetch_sources(refresh: bool = False) -> None:
    for slug in SLUGS:
        if not refresh and all((RAW / f"{slug}{ext}").exists() for ext in (".md", ".json")):
            load_source(slug)
            continue
        url, markdown_url = source_urls(slug)
        page = fetch_bytes(url).decode("utf-8")
        body = fetch_bytes(markdown_url)
        fetched_at = datetime.now().astimezone().isoformat(timespec="seconds")
        metadata = save_source(slug, page, body, fetched_at)
        print(slug, metadata["updated_at"], metadata["lines"], flush=True)
