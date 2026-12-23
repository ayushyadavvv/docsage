"""The two small AI models used for search. Both run on a normal CPU, with no API key.

* The embedder turns text into 384 numbers, so that texts with similar meaning get
  similar numbers. It reads the question and the chunk separately, which is fast.
* The reranker reads the question and a chunk together, which is slower but much more
  accurate. So it only checks the best candidates.
"""

import hashlib
import math

from . import config
from .bm25 import tokenize


class Models:
    size = 384

    def __init__(self):
        from fastembed import TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._embedder = TextEmbedding(config.EMBED_MODEL)
        self._reranker = TextCrossEncoder(config.RERANK_MODEL)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._embedder.embed(texts)]

    def embed_question(self, text: str) -> list[float]:
        return next(iter(self._embedder.query_embed(text))).tolist()

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._reranker.rerank(question, texts)]


class FakeModels(Models):
    """Word-overlap stand-ins, so unit tests need no downloads. They do not understand meaning."""

    def __init__(self):
        pass

    def embed(self, texts):
        return [self.embed_question(t) for t in texts]

    def embed_question(self, text):
        vector = [0.0] * self.size
        for word in tokenize(text):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1
        length = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / length for x in vector]

    def rerank(self, question, texts):
        words = set(tokenize(question))
        return [10 * len(words & set(tokenize(t))) / (len(words) or 1) - 7 for t in texts]


def load_models() -> Models:
    return FakeModels() if config.FAKE_MODELS else Models()
