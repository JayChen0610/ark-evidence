"""Query the Ark assistant or inspect local anonymous operational counters."""

import argparse
import json
from uuid import uuid4

from ark_evidence.lookup.runtime import LOG, statistics, turn
from ark_evidence.qa.configuration import preview_configuration
from ark_evidence.qa.generation import generate_draft, render_markdown
from ark_evidence.qa.providers import ArkGenerator
from ark_evidence.qa.validation import check_support


def render(result):
    if result["action"] == "search":
        return "\n".join(
            [
                result["message"],
                *[
                    f"- [{' → '.join(e['path'])}]({e['url']}) · L{e['line']}\n  {e['quote']}"
                    for e in result["evidence"]
                ],
            ]
        )
    lines = [render_markdown(result)]
    for i, item in enumerate(result.get("choices", []), 1):
        lines.append(f"{i}. {item['label']}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], default="hybrid")
    parser.add_argument(
        "--backend",
        choices=["local", "ark"],
        default="local",
        help="ark explicitly uses the legacy remote model and can incur fees.",
    )
    parser.add_argument("--platform", default="")
    parser.add_argument("--scope", default="")
    parser.add_argument("--shell", default="")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--preview", action="store_true")
    choice.add_argument("--stats", action="store_true")
    choice.add_argument(
        "--chat", action="store_true", help="Follow up or select options by number."
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.stats:
        events = [json.loads(s) for s in LOG.read_text().splitlines()] if LOG.exists() else []
        print(json.dumps(statistics(events), indent=2))
        return
    if args.preview:
        if args.question:
            parser.error("Supply only platform, shell and scope for preview.")
        result = preview_configuration(args.platform, args.shell, args.scope)
        print(json.dumps(result, ensure_ascii=False) if args.json else render(result))
        return
    q = args.question
    if not q and not args.chat:
        parser.error("Enter a question or use --chat.")
    session = None
    user = uuid4().hex
    while True:
        if not q:
            try:
                q = input("Ask a question or enter a choice number. Press Enter to exit > ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not q:
                return
        if args.backend == "ark":
            from ark_evidence.qa.routing import route_request
            from ark_evidence.retrieval.search import SearchIndex

            result = route_request(q) or check_support(
                q, generate_draft(q, SearchIndex(args.mode, args.device), ArkGenerator())
            )
        else:
            result = turn(q, session=session, user=user, mode=args.mode, device=args.device)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
        if not args.chat:
            break
        session = result.get("session")
        q = None


if __name__ == "__main__":
    main()
