"""Search the local corpus with a reusable index and optional reranker."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from ark_evidence.corpus.build import read_chunks
from ark_evidence.paths import CACHE

from .download import DEFAULT_ENCODER, LOCK
from .encoder import RetrievalModel, rank_dense
from .lexical import BM25, reciprocal_rank_fusion
from .metrics import CONFIG

MODES = ("dense", "hybrid", "rerank")


@dataclass
class Ranking:
    indices: list[int]
    scores: np.ndarray | dict[int, float]
    lexical_indices: list[int]
    elapsed_ms: float
    rerank_ms: float


def runtime_embeddings(encoder: RetrievalModel, chunks: list[dict], path: Path) -> np.ndarray:
    """Reuse only embeddings computed from these ordered inputs and pinned model files."""
    inputs = [(chunk["chunk_id"], chunk["text"]) for chunk in chunks]
    signature = hashlib.sha256(
        json.dumps(
            [encoder.repo, LOCK[encoder.repo], inputs], sort_keys=True, ensure_ascii=False
        ).encode()
    ).hexdigest()
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as cache:
                if str(cache["signature"]) == signature:
                    matrix = cache["values"]
                    if (
                        matrix.ndim == 2
                        and len(matrix) == len(chunks)
                        and hashlib.sha256(matrix.tobytes()).hexdigest()
                        == str(cache["matrix_sha256"])
                    ):
                        return matrix
        except (BadZipFile, EOFError, KeyError, ValueError, OSError):
            # A partial cache can be regenerated from the local corpus.
            pass
    matrix, _, _ = encoder.encode_documents([text for _, text in inputs])
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        np.savez(
            temporary,
            signature=signature,
            values=matrix,
            matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
        )
    Path(temporary.name).replace(path)
    return matrix


class SearchIndex:
    """Runtime search uses document text only. Experiments can supply a frozen matrix."""

    def __init__(
        self, mode="hybrid", device="cpu", *, chunks=None, matrix=None, repo=DEFAULT_ENCODER
    ):
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        self.mode, self.name = mode, repo
        self.rows = list(read_chunks()) if chunks is None else chunks
        if not self.rows:
            raise ValueError("The local corpus is empty.")
        self.documents = [chunk["text"] for chunk in self.rows]
        self.encoder = RetrievalModel(repo, device)
        self.matrix = (
            runtime_embeddings(self.encoder, self.rows, CACHE / "runtime.npz")
            if matrix is None
            else matrix
        )
        self.bm25 = BM25(self.documents) if mode != "dense" else None
        self.reranker = RetrievalModel(CONFIG["reranker"], device) if mode == "rerank" else None

    def rank(self, question: str, mode: str | None = None) -> Ranking:
        mode = self.mode if mode is None else mode
        if (
            mode not in MODES
            or (mode != "dense" and self.bm25 is None)
            or (mode == "rerank" and self.reranker is None)
        ):
            raise ValueError(f"Retrieval mode {mode} is not enabled on this index.")
        start = perf_counter()
        indices, scores = rank_dense(self.encoder, self.matrix, question)
        lexical_indices, rerank_ms = [], 0.0
        if mode != "dense":
            lexical_indices, _ = self.bm25.rank(question)
            indices, scores = reciprocal_rank_fusion(indices, lexical_indices)
        if mode == "rerank":
            rerank_start = perf_counter()
            shortlist = indices[: CONFIG["rerank_depth"]]
            pairs = [(question, self.documents[i]) for i in shortlist]
            logits = self.reranker.forward(pairs, multiple=64)
            scores = dict(zip(shortlist, logits.tolist(), strict=True))
            indices = sorted(shortlist, key=scores.get, reverse=True)
            rerank_ms = (perf_counter() - rerank_start) * 1000
        elapsed_ms = (perf_counter() - start) * 1000
        return Ranking(indices, scores, lexical_indices, elapsed_ms, rerank_ms)

    def retrieve(self, question: str, k: int = 3) -> list[dict]:
        if k < 1:
            raise ValueError("k must be positive.")
        ranking = self.rank(question)
        return [self.rows[index] for index in ranking.indices[:k]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Provide a non-empty question.")
    index = SearchIndex(args.mode, args.device)
    print(index.name, args.mode)
    for rank, chunk in enumerate(index.retrieve(args.question), 1):
        print(f"\n{rank}. {chunk['chunk_id']}  {chunk['source_spans']}")
        print(chunk["source_url"])
        print(chunk["text"])


if __name__ == "__main__":
    main()
