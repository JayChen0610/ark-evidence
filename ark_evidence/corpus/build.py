"""Build the document corpus and verify each chunk against its source spans."""

import json
from collections import Counter
from collections.abc import Iterator
from statistics import median

from .chunking import iter_blocks, split_cells, split_document, strip_markup
from .sources import DATA, SLUGS, load_source, sha256_hex, write_json

CHUNKS = DATA / "processed" / "chunks.jsonl"
MANIFEST = CHUNKS.with_name("manifest.json")


def iter_source_lines(lines: list[str], spans: list[list[int]]) -> Iterator[str]:
    for start, end in spans:
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"Source lines out of range: {start}–{end}")
        yield from lines[start - 1 : end]


def validate_chunk(chunk: dict, metadata: dict, lines: list[str]) -> None:
    """Independently verify the section hierarchy, source spans, and rendered content."""

    def require(condition, reason):
        if not condition:
            raise ValueError(f"{chunk['chunk_id']}: {reason}")

    titles = chunk["title_path"]
    require(metadata["url"] == chunk["source_url"], "source URL mismatch")
    require(metadata["title"] == titles[0], "document title mismatch")
    require(len(titles) == len(chunk["title_lines"]) + 1, "missing heading level")
    for number, title in zip(chunk["title_lines"], titles[1:], strict=True):
        require(
            0 < number <= len(lines) and title in strip_markup(lines[number - 1]),
            "heading missing from source line",
        )

    spans = chunk["source_spans"]
    require(
        all(end < start for (_, end), (start, _) in zip(spans[:-1], spans[1:], strict=True)),
        "overlapping source spans",
    )
    source = list(iter_source_lines(lines, spans))
    prefix = " > ".join(titles) + "\n"
    require(chunk["text"].startswith(prefix), "missing retrieval title")
    body = chunk["text"][len(prefix) :]

    if chunk["kind"] == "table":
        table_rows = chunk["rows"]
        require(
            len(source) >= 3
            and len(spans) >= 2
            and len(table_rows) == spans[1][1] - spans[1][0] + 1,
            "invalid table header or row count",
        )
        header = [strip_markup(key) for key in split_cells(source[0])]
        rendered = []
        for fields, raw in zip(table_rows, source[2 : 2 + len(table_rows)], strict=True):
            values = split_cells(raw)
            require(len(header) == len(values) and list(fields) == header, "table columns differ")
            for key, cell in zip(header, values, strict=True):
                if cell.startswith("```"):
                    value = cell.replace("```", "").replace("<br>", "\n").strip()
                else:
                    value = strip_markup(cell)
                require(fields[key] == value, "table cell mismatch")
            rendered.append("\n".join(f"{key}  {value}" for key, value in fields.items() if value))
        expected = "\n\n".join(rendered)
        for note in source[2 + len(table_rows) :]:
            expected += "\n" + strip_markup(note)
        require(body == expected, "rendered table differs from source")
    else:
        blocks = list(iter_blocks(source))
        require(
            all(block.kind in {"paragraph", "code"} for block in blocks),
            "unexpected heading or table",
        )
        require("\n".join(block.text for block in blocks) == body, "text differs from source")
    controls = (
        "\u590d\u5236\u5168\u6587",
        "\u8fd9\u4e2a\u9875\u9762\u5bf9\u60a8\u6709\u5e2e\u52a9\u5417",
        "\u95ee\u95ee\u52a9\u624b",
    )
    require(not any(label in chunk["text"] for label in controls), "page control found in text")


def assemble_corpus() -> tuple[list[dict], dict]:
    chunks, sources = [], []
    chunk_ids = set()
    stats = Counter()
    for slug in SLUGS:
        metadata, lines = load_source(slug)
        before = len(chunks)
        for chunk in split_document(metadata, lines, stats):
            validate_chunk(chunk, metadata, lines)
            if chunk["chunk_id"] in chunk_ids:
                stats["duplicates"] += 1
                continue
            chunk_ids.add(chunk["chunk_id"])
            chunks.append(chunk)
        if before == len(chunks):
            raise ValueError(f"No usable chunks in {slug}. Check the document structure.")
        sources.append(dict(metadata, chunks=len(chunks) - before))

    lengths = sorted(len(chunk["text"]) for chunk in chunks)
    manifest = {
        "total": len(chunks),
        "fingerprint": sha256_hex("\n".join(sorted(chunk_ids)).encode("utf-8")),
        "sources": sources,
        "kinds": dict(Counter(chunk["kind"] for chunk in chunks)),
        "length_chars": {
            "min": lengths[0],
            "median": median(lengths),
            "p95": lengths[(95 * len(lengths) - 1) // 100],
            "max": lengths[-1],
        },
        "cleaning": dict(stats, duplicates=stats["duplicates"]),
    }
    return chunks, manifest


def read_chunks() -> Iterator[dict]:
    with CHUNKS.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def build_corpus(check_only: bool = False) -> None:
    chunks, manifest = assemble_corpus()
    if check_only:
        saved_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if list(read_chunks()) != chunks or saved_manifest != manifest:
            raise ValueError("Cached chunks or manifest differ from the source snapshots.")
        if not 200 <= len(chunks) <= 500:
            raise ValueError("Expected 200–500 chunks for the reference corpus.")
    else:
        CHUNKS.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chunks)
        temporary = CHUNKS.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(CHUNKS)
        write_json(MANIFEST, manifest)
    action = "Verified" if check_only else "Built"
    print(
        f"{action} {len(manifest['sources'])} documents, {len(chunks)} chunks, "
        f"fingerprint {manifest['fingerprint'][:12]}"
    )
    print(manifest["kinds"], manifest["length_chars"])
