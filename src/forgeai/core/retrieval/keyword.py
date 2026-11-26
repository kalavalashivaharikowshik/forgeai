"""BM25 keyword search, written from scratch (it is short!).

BM25 scores a text higher when it contains the query words, especially
RARE words, while not over-rewarding very long texts.
"""

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "for", "with", "at", "by", "from", "as", "it", "this", "that",
    "can", "do", "does", "i", "my", "me", "you", "your", "what", "how", "many", "much",
}  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without common filler words."""
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._term_counts = [Counter(tokenize(text)) for text in texts]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if texts else 1.0
        self._avg_length = self._avg_length or 1.0

        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        total = len(texts)
        # Rare words get a high IDF ("inverse document frequency"), common words a low one
        self._idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        """One score per text. 0.0 means no query word matched."""
        terms = tokenize(query)
        results: list[float] = []
        for counts, length in zip(self._term_counts, self._lengths, strict=True):
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency:
                    normalizer = self._k1 * (1 - self._b + self._b * length / self._avg_length)
                    score += self._idf[term] * frequency * (self._k1 + 1) / (frequency + normalizer)
            results.append(score)
        return results
