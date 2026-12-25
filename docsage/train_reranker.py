"""Fine-tunes the reranker on SQuAD 2.0 questions and checks on unseen ones whether it got better.

    python -m docsage.train_reranker --questions 20000

Training uses SQuAD's "train" articles and the test uses its "dev" articles, so no test text
is seen in training. The 28 answerable questions about the sample documents are a second test,
on writing that looks nothing like Wikipedia.

Needs: pip install -r requirements.txt torch transformers
"""

import argparse
import json
import os
import random
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config
from .bm25 import BM25
from .chunker import make_chunks
from .evaluate import questions, right_place
from .loaders import load
from .models import Models
from .store import Hit, fuse

ROOT = Path(__file__).parent.parent
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/{}-v2.0.json"
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def squad(split: str) -> tuple[list[str], list[list[int]], list[tuple[str, int]]]:
    """Returns (paragraphs, paragraph numbers per article, answerable (question, paragraph) pairs)."""
    path = ROOT / "data" / f"squad-{split}.json"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(SQUAD.format(split), path)
    texts, articles, asked = [], [], []
    for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
        numbers = []
        for paragraph in article["paragraphs"]:
            numbers.append(len(texts))
            asked += [(q["question"], len(texts)) for q in paragraph["qas"] if not q["is_impossible"]]
            texts.append(f"{article['title'].replace('_', ' ')}\n{paragraph['context']}")
        articles.append(numbers)
    return texts, articles, asked


def logits(model, tokenizer, pairs: list[tuple[str, str]]):
    batch = tokenizer([q for q, _ in pairs], [t for _, t in pairs], padding=True, truncation="only_second",
                      max_length=256, return_tensors="pt")
    return model(**batch).logits[:, 0]


@torch.inference_mode()
def scores(model, tokenizer, pairs: list[tuple[str, str]]) -> list[float]:
    model.eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))  # similar lengths need less padding
    out = [0.0] * len(pairs)
    for start in range(0, len(order), 64):
        part = order[start : start + 64]
        for i, value in zip(part, logits(model, tokenizer, [pairs[i] for i in part]).tolist(), strict=True):
            out[i] = value
    return out


def train(model, tokenizer, count: int, epochs: int, seed: int) -> int:
    """Each question: its own paragraph (yes) and another from the same article (no), which is hard to tell apart."""
    rng = random.Random(seed)
    texts, articles, asked = squad("train")
    article_of = {p: numbers for numbers in articles for p in numbers}
    chosen = rng.sample(asked, min(count, len(asked)))
    pairs = []
    for question, right in chosen:
        near = [p for p in article_of[right] if p != right]
        wrong = [rng.choice(near)] if near else [rng.choice([p for p in range(len(texts)) if p != right])]
        pairs += [(question, texts[right], 1.0)] + [(question, texts[p], 0.0) for p in wrong]
    size = 32
    # Batches of similar length waste less time on padding; the batches themselves are in random order
    pairs.sort(key=lambda p: len(p[0]) + len(p[1]))
    batches = [pairs[start : start + size] for start in range(0, len(pairs), size)]
    rng.shuffle(batches)
    steps = epochs * len(batches)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-5, total_steps=steps, pct_start=0.1,
                                                   anneal_strategy="linear", cycle_momentum=False)
    model.train()
    step = 0
    for _ in range(epochs):
        for part in batches:
            output = logits(model, tokenizer, [(q, t) for q, t, _ in part])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(output, torch.tensor([y for *_, y in part]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{steps}  loss {loss.item():.3f}", flush=True)
    return len(chosen)


def candidates(embedder, chunks: list[str], asked: list[str]) -> list[list[int]]:
    """The app's hybrid search: keyword + vector, merged by rank."""
    keywords = BM25(chunks)
    matrix = np.array(list(embedder.embed(chunks)))
    vectors = np.array(list(embedder.query_embed(asked)))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    found = []
    for question, vector in zip(asked, vectors, strict=True):
        near = np.argsort(-(matrix @ vector))[: config.CANDIDATES].tolist()
        merged = fuse([keywords.search(question, config.CANDIDATES), near])
        found.append([i for i, _ in merged[: config.CANDIDATES]])
    return found


def measure(ranked: list[list[int]], right: list[set[int]]) -> tuple[float, float, float]:
    first = top3 = reciprocal = 0.0
    for order, good in zip(ranked, right, strict=True):
        rank = next((n for n, i in enumerate(order[:10], 1) if i in good), None)
        if rank:
            first += rank == 1
            top3 += rank <= 3
            reciprocal += 1 / rank
    return first / len(ranked), top3 / len(ranked), reciprocal / len(ranked)


def rerank(model, tokenizer, asked, chunks, found) -> list[list[int]]:
    values = iter(scores(model, tokenizer, [(q, chunks[i]) for q, c in zip(asked, found, strict=True) for i in c]))
    return [sorted(c, key=dict(zip(c, [next(values) for _ in c], strict=True)).get, reverse=True) for c in found]


def test_sets(embedder, limit: int):
    """(name, questions, chunks, search candidates, right chunks) for both tests."""
    texts, _, asked = squad("dev")
    asked = random.Random(0).sample(asked, limit) if limit else asked
    words = [q for q, _ in asked]
    yield "SQuAD (unseen articles)", words, texts, candidates(embedder, texts, words), [{p} for _, p in asked]

    chunks = [c for path in sorted((ROOT / "sample_docs").glob("*.md"))
              for c in make_chunks(path.name, load(path.name, path.read_bytes()))]
    items = [i for i in questions("test") if i["document"]]
    words = [i["question"] for i in items]
    right = [{n for n, c in enumerate(chunks) if right_place(Hit(c, 0), item)} for item in items]
    texts = [c.searchable for c in chunks]
    yield "Sample company documents", words, texts, candidates(embedder, texts, words), right


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--questions", type=int, default=20000)
    args.add_argument("--epochs", type=int, default=1)
    args.add_argument("--test-limit", type=int, default=3000, help="SQuAD dev questions to test on, 0 = all")
    args.add_argument("--seed", type=int, default=7)
    args.add_argument("--out", default="data/reranker")
    a = args.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count())

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    embedder = Models()._embedder
    tests = list(test_sets(embedder, a.test_limit))
    before = [rerank(model, tokenizer, q, texts, found) for _, q, texts, found, _ in tests]
    print("scored the original reranker; training now", flush=True)
    used = train(model, tokenizer, a.questions, a.epochs, a.seed)
    after = [rerank(model, tokenizer, q, texts, found) for _, q, texts, found, _ in tests]
    model.save_pretrained(a.out)
    tokenizer.save_pretrained(a.out)

    lines = [f"## Reranker fine-tuned on {used:,} questions", "",
             "| Test | Search method | Right chunk is first | Right chunk in top 3 | MRR |", "|---|---|---|---|---|"]
    for (name, words, _, found, right), old, new in zip(tests, before, after, strict=True):
        for method, ranked in (("Hybrid, no reranking", found), ("Original reranker", old), ("Fine-tuned", new)):
            first, top3, mrr = measure(ranked, right)
            lines.append(f"| {name}, {len(words):,} questions | {method} | {first:.1%} | {top3:.1%} | {mrr:.3f} |")
    text = "\n".join(lines)
    print("\n" + text)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
