"""All settings. Every value can be changed with an environment variable."""

import os

DATA_DIR = os.getenv("DOCSAGE_DATA", "data")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
FAKE_MODELS = os.getenv("DOCSAGE_FAKE_MODELS") == "1"  # tiny stand-ins for fast unit tests

# Any OpenAI-compatible service works: Groq, Gemini, OpenAI, Ollama and others.
# With no LLM_MODEL set, DocSage quotes the best sentences instead of writing an answer.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "160"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
CANDIDATES = int(os.getenv("CANDIDATES", "20"))  # how many chunks each search returns
CONTEXT_CHUNKS = int(os.getenv("CONTEXT_CHUNKS", "4"))  # how many chunks the LLM reads

# If even the best chunk scores below this, DocSage says "I don't know".
# Chosen on the "dev" questions only: python -m docsage.evaluate --tune
MIN_SCORE = float(os.getenv("MIN_SCORE", "-10.0"))
