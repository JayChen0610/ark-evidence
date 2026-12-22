"""BM25 over Chinese character n-grams and API identifiers."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator

import numpy as np

from .metrics import CONFIG

WORDS = re.compile(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> Iterator[str]:
    for word in WORDS.findall(unicodedata.normalize("NFKC", text)):
        if "\u3400" <= word[0] <= "\u9fff":
            yield from word
            yield from (word[i : i + 2] for i in range(len(word) - 1))
        else:
            yield word.casefold()
            for part in PARTS.findall(word):
                if part.casefold() != word.casefold():
                    yield part.casefold()


class BM25:
    def __init__(self, documents: list[str]):
        self.size = len(documents)
        k1, b = CONFIG["bm25_k1"], CONFIG["bm25_b"]
        counts = [Counter(tokenize(doc)) for doc in documents]
        average_length = sum(frequencies.total() for frequencies in counts) / self.size
        postings = defaultdict(list)
        for index, frequencies in enumerate(counts):
            norm = k1 * (1 - b + b * frequencies.total() / average_length)
            for token, frequency in frequencies.items():
                weight = frequency * (k1 + 1) / (frequency + norm)
                postings[token].append((index, weight))

        self.index = {}
        for token, matches in postings.items():
            indices, weights = zip(*matches, strict=True)
            df = len(indices)
            idf = math.log1p((self.size - df + 0.5) / (df + 0.5))
            self.index[token] = np.array(indices), np.array(weights) * idf

    def rank(self, question: str) -> tuple[list[int], np.ndarray]:
        scores = np.zeros(self.size)
        for term in dict.fromkeys(tokenize(question)):
            if term in self.index:
                indices, weights = self.index[term]
                scores[indices] += weights
        order = np.argsort(-scores, kind="stable")
        return order[scores[order] > 0][: CONFIG["depth"]].tolist(), scores


def reciprocal_rank_fusion(
    dense: list[int], lexical: list[int]
) -> tuple[list[int], dict[int, float]]:
    """Fuse rankings with equal weight. Stable ties prefer earlier dense ranks."""
    scores = defaultdict(float)
    for order in (dense, lexical):
        for rank, index in enumerate(order, start=1):
            scores[index] += 1.0 / (CONFIG["rrf_k"] + rank)
    return sorted(scores, key=scores.get, reverse=True), scores
