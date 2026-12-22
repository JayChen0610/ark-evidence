"""Command-line interface for corpus construction and source inspection."""

import argparse
import sys

from .build import build_corpus, iter_source_lines, read_chunks
from .sources import fetch_sources, load_source


def find_chunks(terms: list[str], doc_id: str | None) -> None:
    keywords = [term.casefold() for term in terms]
    count = 0
    for chunk in read_chunks():
        if doc_id and chunk["doc_id"] != doc_id:
            continue
        text = chunk["text"].casefold()
        if all(term in text for term in keywords):
            count += 1
            print(chunk["chunk_id"], " / ".join(chunk["title_path"]), chunk["source_spans"])
    print(f"Matching chunks: {count}")


def show_chunk(chunk_id: str) -> None:
    chunk = next((item for item in read_chunks() if item["chunk_id"] == chunk_id), None)
    if not chunk:
        raise ValueError(f"Unknown chunk ID: {chunk_id}")
    metadata, lines = load_source(chunk["doc_id"])
    if chunk["fetched_at"] != metadata["fetched_at"]:
        raise ValueError("Snapshot changed. Rebuild the corpus before inspecting this chunk.")
    print(" / ".join(chunk["title_path"]), chunk["updated_at"] or "Update date unavailable")
    print(metadata["url"])
    for span in chunk["source_spans"]:
        for number, line in enumerate(iter_source_lines(lines, [span]), start=span[0]):
            print(f"{number:4}  {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the Ark documentation corpus.")
    commands = parser.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("fetch", help="Download missing source snapshots.")
    fetch.add_argument("--refresh", action="store_true", help="Replace existing snapshots.")
    commands.add_parser("build", help="Rebuild the corpus and manifest.")
    commands.add_parser("check", help="Verify the corpus against source snapshots.")
    find = commands.add_parser("find", help="Find chunks containing all search terms.")
    find.add_argument("terms", nargs="+")
    find.add_argument("--doc", help="Restrict the search to one document ID.")
    show = commands.add_parser("show", help="Show source lines for one chunk.")
    show.add_argument("chunk_id")
    args = parser.parse_args()
    if args.action == "fetch":
        fetch_sources(args.refresh)
    elif args.action in ("build", "check"):
        build_corpus(check_only=args.action == "check")
    elif args.action == "find":
        find_chunks(args.terms, args.doc)
    else:
        show_chunk(args.chunk_id)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        sys.exit(f"Missing {exc.filename}. Fetch the sources and build the corpus first.")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
