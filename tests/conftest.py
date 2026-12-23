import os
import tempfile

os.environ["DOCSAGE_FAKE_MODELS"] = "1"  # must be set before docsage is imported
os.environ["DOCSAGE_DATA"] = tempfile.mkdtemp()
os.environ["LLM_MODEL"] = ""

import pytest

from docsage import config, llm
from docsage.evaluate import build_store


@pytest.fixture(scope="session")
def store():
    return build_store()


@pytest.fixture
def fake_llm(monkeypatch):
    """Replaces the language model with a scripted one and records what it was asked."""
    calls, replies = [], []

    def chat(system, user, max_tokens=400):
        calls.append(user)
        return replies.pop(0)

    monkeypatch.setattr(config, "LLM_MODEL", "scripted")
    monkeypatch.setattr(llm, "chat", chat)
    return calls, replies
