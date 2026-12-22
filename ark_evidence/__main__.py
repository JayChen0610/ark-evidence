"""Run the local QA assistant, optional Ark adapter, or a configuration preview."""

import argparse
import json

from ark_evidence.qa.configuration import preview_configuration
from ark_evidence.qa.generation import generate_draft, render_markdown
from ark_evidence.qa.providers import ArkGenerator, MLXGenerator
from ark_evidence.qa.routing import route_request
from ark_evidence.qa.validation import check_support


def main():
    parser = argparse.ArgumentParser(
        prog="ark_evidence", description="Ask about Volcengine Ark or preview a configuration."
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument(
        "--backend",
        choices=["local", "ark"],
        default="local",
        help="Local MLX by default. Ark sends a remote request and may incur fees.",
    )
    parser.add_argument(
        "--device", choices=["cpu", "mps"], default="cpu", help="Device for the retriever"
    )
    parser.add_argument("--mode", choices=["hybrid", "rerank", "dense"], default="hybrid")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--platform", default="")
    parser.add_argument("--shell", default="")
    parser.add_argument("--scope", default="", help="session, user, or machine (Windows only)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        if args.preview:
            if args.question:
                parser.error("Supply only platform, shell and scope for preview.")
            result = preview_configuration(args.platform, args.shell, args.scope)
        elif args.question:
            result = route_request(args.question)
            if not result:
                from ark_evidence.retrieval.search import SearchIndex

                model = MLXGenerator() if args.backend == "local" else ArkGenerator()
                result = check_support(
                    args.question,
                    generate_draft(args.question, SearchIndex(args.mode, args.device), model),
                )
        else:
            parser.error("Enter a question or use --preview.")
        print(
            json.dumps(result, ensure_ascii=False, indent=2)
            if args.json
            else render_markdown(result)
        )
    except (OSError, ValueError, ImportError, RuntimeError) as e:
        parser.exit(1, str(e) + "\n")


if __name__ == "__main__":
    main()
