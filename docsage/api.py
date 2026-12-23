"""HTTP API and web page. Start it with: uvicorn docsage.api:app"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import config, llm
from .chunker import make_chunks
from .loaders import UnreadableFile, load
from .models import load_models
from .pipeline import ask
from .store import Store

MAX_BYTES = 20 * 1024 * 1024
SAMPLES = Path(__file__).parent.parent / "sample_docs"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = Store(load_models(), f"{config.DATA_DIR}/qdrant")
    yield
    app.state.store.db.close()


app = FastAPI(title="DocSage", lifespan=lifespan)


class Turn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=8000)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    history: list[Turn] = Field(default=[], max_length=20)


def index(name: str, data: bytes) -> int:
    chunks = make_chunks(name, load(name, data))
    app.state.store.add(name, chunks)
    return len(chunks)


@app.post("/ask")
def ask_question(body: Question):
    try:
        answer = ask(app.state.store, body.question, [(t.question, t.answer) for t in body.history])
    except llm.LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {
        "answer": answer.text,
        "found": answer.found,
        "warnings": answer.warnings,
        "searched_for": answer.searched_for,
        "written_by": answer.written_by,
        "sources": [
            {"number": n, "document": h.chunk.document, "place": h.chunk.place, "text": h.chunk.text,
             "score": round(h.score, 2)}
            for n, h in enumerate(answer.sources, 1)
        ],
    }


@app.get("/documents")
def list_documents():
    return [{"name": name, "chunks": n} for name, n in app.state.store.documents().items()]


@app.post("/documents", status_code=201)
def upload_document(file: UploadFile):
    name = Path((file.filename or "").replace("\\", "/")).name[:200]
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB.")
    try:
        return {"name": name, "chunks": index(name, data)}
    except UnreadableFile as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/documents/samples", status_code=201)
def add_samples():
    return {"added": [p.name for p in sorted(SAMPLES.glob("*.md")) if index(p.name, p.read_bytes())]}


@app.delete("/documents/{name}")
def delete_document(name: str):
    if not app.state.store.delete(name):
        raise HTTPException(404, "There is no document with this name.")
    return {"deleted": name}


@app.get("/health")
def health():
    return {"ok": True, "llm": config.LLM_MODEL or None}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def page():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
