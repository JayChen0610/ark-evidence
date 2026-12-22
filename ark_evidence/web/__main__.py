"""Serve the local MLX application and the two offline experiment reports."""

import argparse
import json
import os
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

from ark_evidence.corpus.build import MANIFEST
from ark_evidence.paths import RESULTS
from ark_evidence.qa.configuration import preview_configuration
from ark_evidence.qa.generation import generate_draft
from ark_evidence.qa.routing import route_request
from ark_evidence.qa.validation import check_support

HOST, PORT = "127.0.0.1", 18746
URL = f"http://{HOST}:{PORT}"
ASSETS = Path(__file__).resolve().parent
ROUTES = {
    "/": (ASSETS / "index.html", "text/html"),
    "/mark.svg": (ASSETS / "mark.svg", "image/svg+xml"),
    "/folio.svg": (ASSETS / "folio.svg", "image/svg+xml"),
    "/style.css": (ASSETS / "style.css", "text/css"),
    "/workspace.js": (ASSETS / "workspace.js", "text/javascript"),
    "/retrieval": (RESULTS / "retrieval.html", "text/html"),
    "/citations": (RESULTS / "citations.html", "text/html"),
}


@lru_cache(maxsize=1)
def load_pipeline():
    from ark_evidence.qa.providers import MLXGenerator
    from ark_evidence.retrieval.search import SearchIndex

    return SearchIndex("hybrid", "mps"), MLXGenerator()


def runtime_status() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    sources = manifest.get("sources", [])
    return dict(
        app="ark-evidence",
        pid=os.getpid(),
        loaded=bool(load_pipeline.cache_info().currsize),
        documents=len(sources),
        chunks=manifest.get("total"),
        snapshot=max((s["fetched_at"][:10] for s in sources), default=None),
    )


def process_request(payload: dict[str, str]) -> dict:
    start = perf_counter()
    if payload.get("tool") == "preview":
        result = preview_configuration(
            payload.get("platform", ""), payload.get("shell", ""), payload.get("scope", "")
        )
        label = "Local preview"
    else:
        question = payload.get("question", "").strip()
        if not question or "tool" in payload:
            raise ValueError("Invalid request")
        result = route_request(question)
        if result is None:
            result = check_support(question, generate_draft(question, *load_pipeline()))
            label = "Hybrid · Qwen3-4B"
        else:
            label = "Configuration tool" if "trace" in result else "Local rule"
    return dict(result, route=label, ms=round((perf_counter() - start) * 1000, 1))


class WorkspaceHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        """Do not retain user input or request paths."""

    def respond(self, status, payload, mime="application/json"):
        body = (
            payload
            if isinstance(payload, bytes)
            else json.dumps(payload, ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
            "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != f"{HOST}:{PORT}":
            return self.respond(403, {})
        if self.path == "/health":
            return self.respond(200, runtime_status())
        if self.path not in ROUTES:
            return self.respond(404, {})
        path, mime = ROUTES[self.path]
        if not path.is_file():
            return self.respond(404, {"error": "Report not built."})
        page = path.read_bytes()
        if self.path in {"/retrieval", "/citations"}:
            page = page.replace(
                b'<span class="brand">',
                b'<span class="brand"><a href="/" aria-label="Back to workspace">&#8592; Workspace</a> &nbsp; ',
            )
        self.respond(200, page, mime)

    def do_POST(self):
        if (
            self.path != "/ask"
            or self.headers.get("Host") != f"{HOST}:{PORT}"
            or self.headers.get("Origin") != URL
            or self.headers.get_content_type() != "application/json"
        ):
            return self.respond(403, {})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                return self.respond(413, {})
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not all(
                isinstance(v, str) for v in payload.values()
            ):
                return self.respond(400, {})
            result = self.server.worker.submit(process_request, payload).result(timeout=240)
        except (ValueError, FileNotFoundError):
            return self.respond(
                400, {"error": "Check the question, local corpus and pinned model files."}
            )
        except (ImportError, RuntimeError, OSError):
            return self.respond(
                503, {"error": "Local inference unavailable. Check MLX, PyTorch and Metal."}
            )
        self.respond(200, result)


class LocalServer(ThreadingHTTPServer):
    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(10)
        return conn, addr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--open", action="store_true", help="Open the workspace in your default browser."
    )
    args = parser.parse_args()
    try:
        server = LocalServer((HOST, PORT), WorkspaceHandler)
    except OSError:
        with urlopen(URL + "/health", timeout=3) as response:
            if json.load(response).get("app") != "ark-evidence":
                parser.error("The local port is already in use.")
        if args.open:
            webbrowser.open(URL)
        print("Already running at", URL)
        return
    print("Ark Evidence ·", URL, "· Ctrl+C to stop", flush=True)
    if args.open:
        webbrowser.open(URL)
    with server, ThreadPoolExecutor(max_workers=1) as server.worker:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
