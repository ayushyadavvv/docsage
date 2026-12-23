"""Cuts sections into overlapping chunks without breaking sentences.

Small chunks are easier to match exactly; the overlap stops an answer that sits on a
border from being cut in half. The document name and heading are added to the text that
gets searched, because "You get 12 days" means little without "Leave > Sick leave".
"""

import re
from dataclasses import dataclass

from . import config
from .loaders import Section


@dataclass
class Chunk:
    document: str
    place: str
    text: str

    @property
    def searchable(self) -> str:
        return f"{self.document} | {self.place}\n{self.text}"


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n\s*\n|\n(?=\s*[-*|\d])", text)
    return [" ".join(p.split()) for p in parts if p and p.strip()]


def make_chunks(document: str, sections: list[Section]) -> list[Chunk]:
    chunks = []
    for section in sections:
        current: list[str] = []
        fresh = False  # does `current` hold anything beyond the overlap?
        for sentence in _limit_length(split_sentences(section.text)):
            if fresh and _words(current) + len(sentence.split()) > config.CHUNK_WORDS:
                chunks.append(Chunk(document, section.place, " ".join(current)))
                current, fresh = _tail(current), False
            current.append(sentence)
            fresh = True
        if fresh:
            chunks.append(Chunk(document, section.place, " ".join(current)))
    return chunks


def _words(sentences: list[str]) -> int:
    return sum(len(s.split()) for s in sentences)


def _tail(sentences: list[str]) -> list[str]:
    """The last few whole sentences, up to OVERLAP_WORDS."""
    tail: list[str] = []
    for sentence in reversed(sentences):
        if _words([sentence, *tail]) > config.OVERLAP_WORDS:
            break
        tail.insert(0, sentence)
    return tail


def _limit_length(sentences: list[str]):
    """Tables and bad PDF text can produce endless "sentences": cut those by force."""
    for sentence in sentences:
        words = sentence.split()
        for i in range(0, len(words), config.CHUNK_WORDS):
            yield " ".join(words[i : i + config.CHUNK_WORDS])
