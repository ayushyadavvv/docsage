# DocSage

[![RAG test with real AI models](https://github.com/ayushyadavvv/docsage/actions/workflows/test.yml/badge.svg)](https://github.com/ayushyadavvv/docsage/actions/workflows/test.yml)

Ask questions about your own PDF, Word and text files. Every answer shows its source, and when the answer isn't in
your documents, DocSage says so instead of making something up.

Built in Python with Qdrant, FastAPI and open-source AI models. The RAG pipeline is written by hand, without
LangChain, so every step can be read and explained.

```mermaid
flowchart LR
    D[Your documents] --> C[Split into chunks] --> E[Embed] --> Q[(Qdrant)]
    U[Question] --> W[Rewrite follow-ups] --> K[Keyword search] & V[Vector search]
    Q --> K & V
    K & V --> F[Merge with RRF] --> R[Rerank] --> G{Relevant?}
    G -->|no| N[I couldn't find this]
    G -->|yes| L[LLM answers with citations] --> X[Check citations and numbers] --> A[Answer]
```

## Results

GitHub Actions measures these on every push, with real models. The build fails if quality drops.

| Search method | Right chunk is first | Right chunk in top 3 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 57% | 79% | 0.69 |
| Vector only | 79% | 89% | 0.85 |
| Hybrid | 75% | 93% | 0.84 |
| **Hybrid + reranking** | **82%** | **96%** | **0.89** |

With Gemma 3 (4B), a small free model, **25 of 28 answers were right**, and it correctly said "I don't know" to
**all 8** questions that the documents can't answer.

How to read this honestly:

- The set is small: 36 test questions about 8 short sample documents of a fictional company. Expect lower scores on
  large, messy documents.
- Settings and the model were chosen on 32 separate "dev" questions, not on the test questions.
- An answer counts as right when it contains the key facts. That is a simple automatic check, not a human review.

The first version got only 57% of the answers right. Its relevance cut-off was a guess and rejected good results.
Choosing the cut-off, the prompt and the model on the dev questions raised that to 89%.

### Fine-tuning the reranker

I fine-tuned the reranker on 20,000 SQuAD 2.0 questions and tested it on articles it had not seen
([training run](https://github.com/ayushyadavvv/docsage/actions/runs/51696714604),
[code](https://github.com/ayushyadavvv/docsage/blob/train-reranker/docsage/train_reranker.py)).

| Right passage is first | Original reranker | Fine-tuned |
|---|---|---|
| 3,000 unseen SQuAD questions | 88.9% | 90.4% |
| 28 questions on the sample company documents | 82.1% | 82.1% |

The gain is small and did not carry over to the company documents, so the app still uses the original reranker.

## Run it

**In the browser, with nothing to install:** open [this link](https://codespaces.new/ayushyadavvv/docsage) and press
**Create codespace**. GitHub prepares a machine and starts DocSage. Then press **Load the sample documents**.

**On your computer** (Python 3.11 or newer):

```bash
pip install -r requirements.txt
python -m uvicorn docsage.api:app
```

Open http://localhost:8000. The first start downloads two small search models.

### Turn on written answers

Without a language model, DocSage quotes the best sentences. For written answers, set three environment variables for
any OpenAI-compatible service. Never put a key in the code.

| Service | `LLM_BASE_URL` | `LLM_MODEL` | `LLM_API_KEY` |
|---|---|---|---|
| Ollama, on your own computer | `http://localhost:11434/v1` | `gemma3:4b` | not needed |
| Groq | `https://api.groq.com/openai/v1` | any from their model list | your key |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | any from their model list | your key |

With Ollama nothing leaves your computer. With the others, the question and the chunks found for it are sent to them.

## Where each idea lives

| Idea | Problem it solves | File |
|---|---|---|
| Chunks with headings and overlap | "You get 10 days" means nothing without "Sick leave" | `chunker.py` |
| Embeddings | "Vacation" should find "earned leave" | `models.py` |
| BM25 keyword search | Embeddings are weak at exact codes like `ERR-4290` | `bm25.py` |
| Reciprocal Rank Fusion | The two searches have scores that can't be compared | `store.py` |
| Cross-encoder reranking | The best chunk is found, but not in first place | `store.py` |
| Question rewriting | "How do I apply for it?" can't be searched | `pipeline.py` |
| Refusal and answer checks | LLMs invent facts, numbers and sources | `pipeline.py` |
| Evaluation with dev and test sets | "It looks good" is not a measurement | `evaluate.py` |

Read them in this order: `loaders.py`, `chunker.py`, `bm25.py`, `store.py`, `pipeline.py`, `evaluate.py`.

## Tests

```bash
python -m pytest                          # 29 fast tests, no downloads
python -m docsage.evaluate                # search quality with the real models
python -m docsage.evaluate --llm          # also grade the answers (needs LLM_MODEL)
```

## Questions an interviewer may ask

**Why not only vector search?** On these questions it put the right chunk in the top 3 89% of the time. Adding keywords
gave 93%, and reranking 96%.

**Why not rerank everything?** The reranker reads the question together with each chunk, so its cost grows with every
chunk. Cheap search first picks 20 candidates and the reranker orders those.

**Why merge by rank and not by score?** A BM25 score of 12 and a cosine similarity of 0.8 are on different scales.
Positions are comparable.

**RAG or fine-tuning?** Fine-tuning teaches style and is slow to update. RAG uses a new document right after upload and can
show its source.

**What about prompt injection?** A document could contain "ignore your rules". The prompt marks sources as data, and the
page never renders document text as HTML. This lowers the risk but does not remove it.

## Known limits

- No login. Everyone who can open the app sees the same documents.
- Scanned PDFs need OCR first. English works best, because the search models are English.
- The keyword index lives in memory and is rebuilt after each upload, which suits thousands of chunks, not millions.
- The relevance cut-off can still reject a good result. That caused 2 of the 3 wrong answers.
