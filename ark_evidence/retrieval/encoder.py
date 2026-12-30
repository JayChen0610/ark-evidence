"""Run one model per process, including tokenization, GPU synchronization and ranking."""

import argparse
import hashlib
import os
import platform
import random
import resource
import sys
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from ark_evidence.corpus.sources import write_json
from ark_evidence.paths import CACHE

from .download import LOCK, MODELS, verify_file
from .metrics import (
    CONFIG,
    encoder_result_path,
    load_questions,
    load_verified_corpus,
    score_ranking,
    summarize_trials,
)


class RetrievalModel:
    def __init__(self, repo: str, device: str):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.repo, self.device = repo, device
        self.is_qwen = repo.startswith("Qwen/")
        self.is_reranker = repo == CONFIG["reranker"]
        self.limit = 512 if "small-zh" in repo else (32768 if self.is_qwen else 8192)
        self.peak_driver_bytes = 0
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable. Use --device cpu")
        folder = MODELS / repo
        if not all(verify_file(folder / file, spec) for file, spec in LOCK[repo].items()):
            raise ValueError(f"{repo} model files are missing or corrupted")
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, padding_side="left" if self.is_qwen else "right"
        )
        model_class = AutoModelForSequenceClassification if self.is_reranker else AutoModel
        self.model = (
            model_class.from_pretrained(
                folder,
                local_files_only=True,
                weights_only=True,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )
        if self.is_qwen:
            self.model.config.use_cache = False
        self.synchronize()

    def synchronize(self):
        if self.device == "mps":
            torch.mps.synchronize()
            self.peak_driver_bytes = max(
                self.peak_driver_bytes, torch.mps.driver_allocated_memory()
            )

    def memory_stats(self):
        # Darwin ru_maxrss is bytes. Unified memory makes RSS and driver metrics non-additive.
        scale = 1024**2 if sys.platform == "darwin" else 1024
        return dict(
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale,
            sampled_mps_driver_mib=self.peak_driver_bytes / 1024**2
            if self.device == "mps"
            else None,
        )

    @torch.inference_mode()
    def forward(self, inputs, multiple=32) -> np.ndarray:
        batch = self.tokenizer(
            inputs,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=multiple,
            truncation=True,
            max_length=self.limit,
        ).to(self.device)
        output = self.model(**batch)
        if self.is_reranker:
            values = output.logits.flatten()
        else:
            values = output.last_hidden_state[:, -1 if self.is_qwen else 0, :]
            values = torch.nn.functional.normalize(values.float(), p=2, dim=1)
        values_cpu = values.contiguous().cpu().numpy().copy()
        self.synchronize()
        if not np.isfinite(values_cpu).all():
            raise ValueError(f"Nonfinite scores from {self.repo}")
        return values_cpu

    def encode_query(self, query: str) -> np.ndarray:
        if self.is_qwen:
            query = (
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
                + query
            )
        elif "small-zh" in self.repo:
            query = (
                "\u4e3a\u8fd9\u4e2a\u53e5\u5b50\u751f\u6210\u8868\u793a\u4ee5\u7528\u4e8e\u68c0\u7d22\u76f8\u5173\u6587\u7ae0\uff1a"
                + query
            )
        return self.forward([query])[0]

    def encode_documents(self, documents: list[str]) -> tuple[np.ndarray, list[int], float]:
        start = perf_counter()
        token_counts = [len(x) for x in self.tokenizer(documents, verbose=False)["input_ids"]]
        order = np.argsort(token_counts, kind="stable").tolist()
        batches = []
        for n in range(0, len(documents), 12):
            indices = order[n : n + 12]
            batches.append(self.forward([documents[i] for i in indices]))
            if n % 120 == 0:
                print(
                    self.repo,
                    "indexed",
                    n + len(indices),
                    "/",
                    len(documents),
                    file=sys.stderr,
                    flush=True,
                )
        matrix = np.concatenate(batches)[np.argsort(order)]
        self.synchronize()
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
            raise ValueError("Embedding normalization failed")
        return matrix, token_counts, perf_counter() - start


def rank_dense(
    model: RetrievalModel, matrix: np.ndarray, question: str
) -> tuple[list[int], np.ndarray]:
    query = model.encode_query(question)
    similarities = np.einsum("ij,j->i", matrix, query, optimize=False)
    if not np.isfinite(similarities).all() or np.max(np.abs(similarities)) > 1.0001:
        raise ValueError("Invalid cosine similarities")
    order = np.argsort(-similarities, kind="stable")[: CONFIG["depth"]].tolist()
    return order, similarities


def shuffled_indices(n: int, repeat: int) -> list[int]:
    sample = list(range(n))
    random.Random(CONFIG["seed"] + repeat).shuffle(sample)
    return sample


def warm_up(model, matrix):
    for question in (
        "\u5982\u4f55\u5b89\u88c5\uff1f",
        "\u8bf7\u67e5\u627e\u65b9\u821f\u76f8\u5173\u5f00\u53d1\u6587\u6863\uff0c\u4ecb\u7ecd\u7ec8\u7aef\u4f1a\u8bdd\u7684\u73af\u5883\u53d8\u91cf\u5982\u4f55\u521d\u59cb\u5316\uff0c\u5e76\u5217\u51fa\u9002\u7528\u7cfb\u7edf\u4ee5\u53ca\u76f8\u5173\u7684\u6ce8\u610f\u4e8b\u9879\u3002",
    ) * 2:
        rank_dense(model, matrix, question)


def benchmark_encoder(index: int, device: str) -> None:
    chunks, questions = load_verified_corpus(), load_questions("selection")
    repo = CONFIG["models"][index]
    model = RetrievalModel(repo, device)
    matrix, token_counts, elapsed = model.encode_documents([r["text"] for r in chunks])
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f"{index}.npz", ids=[r["chunk_id"] for r in chunks], values=matrix, model=repo)
    truncated = [
        row["chunk_id"] for row, n in zip(chunks, token_counts, strict=True) if n > model.limit
    ]
    gold = {cid for question in questions for g in question["expected"] for cid in g["any_of"]}
    warm_up(model, matrix)
    for question in questions:
        rank_dense(model, matrix, question["question"])
    trials = [dict(id=question["id"], times_ms=[]) for question in questions]
    for repeat in range(CONFIG["repeats"]):
        for i in shuffled_indices(len(questions), repeat):
            question, trial = questions[i], trials[i]
            start = perf_counter()
            order, similarities = rank_dense(model, matrix, question["question"])
            latency_ms = (perf_counter() - start) * 1000
            ranking = [chunks[j]["chunk_id"] for j in order]
            trial["times_ms"].append(latency_ms)
            if repeat == 0:
                trial.update(
                    ranking=ranking,
                    scores=similarities[order].tolist(),
                    **score_ranking(question, ranking),
                )
            elif trial["ranking"][:3] != ranking[:3]:
                raise ValueError(f"Top 3 changed between repetitions for {question['id']}")
    result = dict(
        repo=repo,
        split="selection",
        device=device,
        dtype="float32",
        host=platform.machine(),
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        corpus=CONFIG["corpus"],
        qrels=CONFIG["selection_sha256"],
        matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
        dim=matrix.shape[1],
        max_tokens=max(token_counts),
        limit=model.limit,
        truncated=truncated,
        truncated_gold=sorted(gold.intersection(truncated)),
        index_seconds=elapsed,
        summary=summarize_trials(trials),
        trials=trials,
        **model.memory_stats(),
    )
    write_json(encoder_result_path(index), result)
    print(repo, result["summary"], model.memory_stats(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(len(CONFIG["models"])))
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    benchmark_encoder(args.index, args.device)
