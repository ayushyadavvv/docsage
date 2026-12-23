"""Reads PDF, Word, Markdown and text files into sections that remember where they came from."""

import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError


class UnreadableFile(Exception):
    """The file can't be used. The message is safe to show to the person who uploaded it."""


@dataclass
class Section:
    text: str
    place: str  # a heading such as "Leave > Sick leave", or "page 3"


def load(name: str, data: bytes) -> list[Section]:
    kind = Path(name).suffix.lower()
    if kind == ".pdf":
        sections = _pdf(data)
    elif kind == ".docx":
        sections = _docx(data)
    elif kind in (".md", ".txt"):
        sections = _markdown(data.decode("utf-8", errors="replace"))
    else:
        raise UnreadableFile("Only PDF, DOCX, MD and TXT files are supported.")
    sections = [s for s in sections if s.text.strip()]
    if not sections:
        raise UnreadableFile("No text found. If this is a scanned PDF, run OCR on it first.")
    return sections


def _pdf(data: bytes) -> list[Section]:
    try:
        pages = PdfReader(io.BytesIO(data)).pages
        return [Section(page.extract_text() or "", f"page {n}") for n, page in enumerate(pages, 1)]
    except (PyPdfError, ValueError, KeyError) as exc:
        raise UnreadableFile("This PDF is damaged or password-protected.") from exc


def _docx(data: bytes) -> list[Section]:
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises many different types for a bad file
        raise UnreadableFile("This Word file is damaged.") from exc
    lines = []
    for block in document.iter_inner_content():
        if hasattr(block, "rows"):  # a table: keep each row on one line
            lines += [" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows] + [""]
        else:
            level = re.fullmatch(r"Heading (\d)", block.style.name or "")
            lines += [("#" * int(level[1]) + " " if level else "") + block.text, ""]
    return _markdown("\n".join(lines))


def _markdown(text: str) -> list[Section]:
    """Split at headings and keep the full path of headings above each piece."""
    sections, path, lines = [], [], []

    def close():
        sections.append(Section("\n".join(lines).strip(), " > ".join(title for _, title in path)))
        lines.clear()

    for line in text.splitlines():
        heading = re.match(r"(#{1,6})\s+(.+)", line)
        if heading:
            close()
            level = len(heading[1])
            path = [p for p in path if p[0] < level] + [(level, heading[2].strip())]
        else:
            lines.append(line)
    close()
    return sections
