"""Keyword search with the BM25 formula, the classic method behind most search engines.

It rewards rare words and repeated words, and it is the best tool for exact terms such as
"ERR-4012", where embeddings often fail.
"""

import math
import re
from collections import Counter

STOP_WORDS = frozenset(
    "a an and are as at be been but by can could do does for from had has have how i if in into is it its me my "
    "of on or our should so than that the their them then there these they this to was we were what when where "
    "which who why will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower())
    return [_stem(w) for w in words if w not in STOP_WORDS]


def _stem(word: str) -> str:
    """Very light stemming: "refunds" and "refund" should match."""
    for ending, minimum in (("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if word.endswith(ending) and len(word) >= minimum and not word.endswith("ss"):
            return word[: -len(ending)] + ("y" if ending == "ies" else "")
    return word


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [c.total() for c in self.counts]
        self.average = sum(self.lengths) / len(texts) if texts else 0.0
        found_in = Counter(word for c in self.counts for word in c)
        self.rarity = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in found_in.items()}

    def search(self, question: str, limit: int) -> list[int]:
        """Positions of the best matching texts, best first."""
        words = set(tokenize(question))
        scores = []
        for i, count in enumerate(self.counts):
            score = sum(
                self.rarity[w] * count[w] * (self.k1 + 1)
                / (count[w] + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average))
                for w in words if count[w]
            )
            if score > 0:
                scores.append((score, i))
        return [i for _, i in sorted(scores, key=lambda s: (-s[0], s[1]))[:limit]]
