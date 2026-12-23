"""Measures how good the system really is, on questions with known answers.

    python -m docsage.evaluate            compare the four search methods
    python -m docsage.evaluate --llm      also grade the written answers
    python -m docsage.evaluate --tune     suggest MIN_SCORE from the "dev" questions

Settings are chosen on the "dev" questions and scores are reported on the "test" questions,
which were not used for any choice. Otherwise we would be marking our own homework.
"""

import argparse
import json
import re
import sys
import time
from itertools import pairwise
from pathlib import Path

from . import config
from .chunker import make_chunks
from .loaders import load
from .models import load_models
from .pipeline import ask
from .store import MODES, Store

ROOT = Path(__file__).parent.parent


def build_store() -> Store:
    store = Store(load_models())
    for path in sorted((ROOT / "sample_docs").glob("*.md")):
        store.add(path.name, make_chunks(path.name, load(path.name, path.read_bytes())))
    return store


def questions(split: str) -> list[dict]:
    everything = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    return [item for item in everything if item["split"] == split]


def right_place(hit, item) -> bool:
    return hit.chunk.document == item["document"] and item["heading"].lower() in hit.chunk.place.lower()


def score_search(store: Store, items: list[dict], mode: str) -> dict:
    first = top3 = reciprocal = 0.0
    start = time.perf_counter()
    for item in items:
        hits = store.search(item["question"], limit=10, mode=mode)
        rank = next((n for n, h in enumerate(hits, 1) if right_place(h, item)), None)
        if rank:
            first += rank == 1
            top3 += rank <= 3
            reciprocal += 1 / rank
    n = len(items)
    return {"first": first / n, "top3": top3 / n, "mrr": reciprocal / n,
            "ms": (time.perf_counter() - start) * 1000 / n}


def tune(store: Store) -> float:
    """The cut-off that best separates answerable from unanswerable dev questions."""
    scored = [(store.search(i["question"], limit=1)[0].score, i["document"] is not None) for i in questions("dev")]
    values = sorted(s for s, _ in scored)
    options = [values[0] - 1, *((a + b) / 2 for a, b in pairwise(values))]

    def balanced(cut: float) -> float:
        yes = [s >= cut for s, answerable in scored if answerable]
        no = [s < cut for s, answerable in scored if not answerable]
        return sum(yes) / len(yes) + sum(no) / len(no)

    # On a tie, prefer the lower cut-off: the LLM can still refuse later.
    return min(options, key=lambda c: (-balanced(c), c))


def has_facts(text: str, facts: list[str]) -> bool:
    """Every fact must appear as a whole word. Citation numbers such as [3] don't count."""
    text = re.sub(r"\[\d+\]", "", text)
    return all(
        any(re.search(rf"(?<![\w,]){re.escape(option)}(?![\w])", text, re.IGNORECASE) for option in fact.split("|"))
        for fact in facts)


def grade_answers(store: Store, items: list[dict]) -> tuple[float, float]:
    right = refused = 0
    answerable = [i for i in items if i["document"]]
    unanswerable = [i for i in items if not i["document"]]
    for item in answerable:
        answer = ask(store, item["question"])
        good = answer.found and has_facts(answer.text, item["facts"])
        right += good
        print(f"  {'ok  ' if good else 'MISS'} {item['question']}\n       -> {answer.text[:230]}"
              + (f"\n       warnings: {answer.warnings}" if answer.warnings else "")
              + ("" if answer.found else f"\n       stopped by: {answer.written_by}"))
    for item in unanswerable:
        answer = ask(store, item["question"])
        refused += not answer.found
        print(f"  {'ok  ' if not answer.found else 'MISS'} (no answer exists) {item['question']}\n"
              f"       -> {answer.text[:230]}")
    return right / len(answerable), refused / len(unanswerable)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--llm", action="store_true")
    args.add_argument("--tune", action="store_true")
    args.add_argument("--split", choices=["dev", "test"], default="test", help="use dev while changing things")
    args.add_argument("--min-top3", type=float, default=0.0, help="fail if the best search is worse than this")
    args.add_argument("--min-right", type=float, default=0.0, help="fail if fewer answers are right")
    args.add_argument("--min-refused", type=float, default=0.0, help="fail if it makes up answers too often")
    a = args.parse_args()
    store = build_store()
    print(f"{len(store.documents())} documents, {len(store.ids)} chunks\n")
    if a.tune:
        print(f"suggested MIN_SCORE from the dev questions: {tune(store):.1f} (now {config.MIN_SCORE})\n")

    test = questions(a.split)
    answerable = [i for i in test if i["document"]]
    print(f"Search, on {len(answerable)} {a.split} questions:\n")
    print("| Method | Right chunk is first | Right chunk in top 3 | MRR | Time per question |\n|---|---|---|---|---|")
    results = {}
    for mode in MODES:
        r = results[mode] = score_search(store, answerable, mode)
        print(f"| {mode} | {r['first']:.0%} | {r['top3']:.0%} | {r['mrr']:.2f} | {r['ms']:.0f} ms |")
    failed = results["hybrid+rerank"]["top3"] < a.min_top3

    if a.llm:
        print(f"\nAnswers written by {config.LLM_MODEL or 'quoting (no LLM set)'}:\n")
        right, refused = grade_answers(store, test)
        print(f"\nRight answers: {right:.0%} of {len(answerable)}")
        print(f"Correctly said \"I don't know\": {refused:.0%} of {len(test) - len(answerable)}")
        failed |= right < a.min_right or refused < a.min_refused
    sys.exit(failed)


if __name__ == "__main__":
    main()
