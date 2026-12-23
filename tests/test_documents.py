import io

import pytest
from docx import Document

from docsage import config
from docsage.chunker import make_chunks, split_sentences
from docsage.loaders import Section, UnreadableFile, load


def tiny_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, places = b"%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj%s\nendobj\n" % (n, body)
    table = b"".join(b"%010d 00000 n \n" % p for p in places)
    return out + b"xref\n0 6\n0000000000 65535 f \n%strailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (
        table, len(out))


def test_markdown_keeps_the_path_of_headings():
    sections = load("a.md", b"# Leave\nIntro\n## Sick\nTen days\n# Pay\nMonthly")
    assert [(s.place, s.text) for s in sections] == [
        ("Leave", "Intro"), ("Leave > Sick", "Ten days"), ("Pay", "Monthly")]


def test_pdf_remembers_the_page():
    assert load("a.pdf", tiny_pdf("Hello from page one")) == [Section("Hello from page one", "page 1")]


def test_word_headings_and_tables():
    document = Document()
    document.add_heading("Prices", 1)
    table = document.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Starter", "499"
    data = io.BytesIO()
    document.save(data)
    assert load("a.docx", data.getvalue()) == [Section("Starter | 499", "Prices")]


@pytest.mark.parametrize(("name", "data"), [
    ("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.docx", b"not a docx"), ("a.txt", b"   ")])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(UnreadableFile):
        load(name, data)


def test_chunks_overlap_and_never_cut_a_sentence():
    sentences = [f"Sentence number {i} has exactly eight words here." for i in range(60)]
    chunks = make_chunks("a.md", [Section(" ".join(sentences), "Top")])
    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk.text.split()) <= config.CHUNK_WORDS + config.OVERLAP_WORDS
        assert all(s in sentences for s in split_sentences(chunk.text))
    assert split_sentences(chunks[0].text)[-1] in chunks[1].text
    assert all(any(s in c.text for c in chunks) for s in sentences)


def test_text_without_sentences_is_still_split():
    chunks = make_chunks("a.txt", [Section("word " * 1000, "")])
    assert all(len(c.text.split()) <= config.CHUNK_WORDS + config.OVERLAP_WORDS for c in chunks)
