from docsage.bm25 import BM25, tokenize
from docsage.chunker import make_chunks
from docsage.loaders import load
from docsage.models import FakeModels
from docsage.store import Store, fuse


def test_tokenize_keeps_codes_and_matches_plurals():
    assert tokenize("What does ERR-4290 mean?") == ["err-4290", "mean"]
    assert tokenize("refunds policies") == tokenize("refund policy")


def test_bm25_prefers_rare_words():
    index = BM25(["leave leave leave", "leave parental", "leave sick"])
    assert index.search("parental leave", 3)[0] == 1
    assert index.search("bitcoin", 3) == []


def test_fusion_rewards_agreement():
    ranked = [item for item, _ in fuse([["a", "b", "c"], ["b", "d"]])]
    assert ranked[0] == "b"
    assert set(ranked) == {"a", "b", "c", "d"}


def test_exact_error_code_is_found(store):
    hit = store.search("What does ERR-4290 mean?")[0]
    assert "ERR-4290" in hit.chunk.place


def test_uploading_again_replaces_and_delete_removes():
    store = Store(FakeModels())
    for text in (b"Old text about cats.", b"New text about dogs."):
        store.add("a.txt", make_chunks("a.txt", load("a.txt", text)))
    assert store.documents() == {"a.txt": 1}
    assert "dogs" in store.search("dogs")[0].chunk.text
    assert store.delete("a.txt")
    assert not store.delete("a.txt")
    assert store.search("dogs") == []


def test_documents_survive_a_restart(tmp_path):
    first = Store(FakeModels(), str(tmp_path))
    first.add("a.txt", make_chunks("a.txt", load("a.txt", b"The code word is falcon.")))
    first.db.close()
    second = Store(FakeModels(), str(tmp_path))
    assert "falcon" in second.search("code word")[0].chunk.text
    second.db.close()
