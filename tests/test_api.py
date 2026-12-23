import pytest
from fastapi.testclient import TestClient

from docsage import api, config, llm


@pytest.fixture(scope="module")
def http():
    with TestClient(api.app) as client:
        yield client


def test_upload_ask_delete(http):
    reply = http.post("/documents", files={"file": ("../../secret.txt", b"The launch code is falcon seven.")})
    assert reply.json() == {"name": "secret.txt", "chunks": 1}  # folders in the name are dropped
    answer = http.post("/ask", json={"question": "What is the launch code?"}).json()
    assert "falcon" in answer["answer"]
    assert answer["sources"][0]["document"] == "secret.txt"
    assert http.delete("/documents/secret.txt").status_code == 200
    assert http.delete("/documents/secret.txt").status_code == 404


def test_samples(http):
    assert len(http.post("/documents/samples").json()["added"]) == 8
    assert len(http.get("/documents").json()) == 8


def test_bad_uploads(http, monkeypatch):
    assert http.post("/documents", files={"file": ("a.exe", b"x")}).status_code == 422
    monkeypatch.setattr(api, "MAX_BYTES", 3)
    assert http.post("/documents", files={"file": ("a.txt", b"too big")}).status_code == 413


def test_llm_outage_gives_a_clear_error(http, monkeypatch):
    http.post("/documents/samples")
    monkeypatch.setattr(config, "LLM_MODEL", "x")
    monkeypatch.setattr(config, "LLM_BASE_URL", "http://127.0.0.1:1")
    reply = http.post("/ask", json={"question": "What does ERR-4290 mean?"})
    assert reply.status_code == 502
    assert "could not be reached" in reply.json()["detail"]
    assert llm.available()


def test_page_loads(http):
    assert "DocSage" in http.get("/").text
