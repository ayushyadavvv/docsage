from docsage import config
from docsage.evaluate import has_facts
from docsage.pipeline import NOT_FOUND, ask, check, standalone_question


def test_irrelevant_question_never_reaches_the_llm(store, fake_llm, monkeypatch):
    calls, _ = fake_llm
    monkeypatch.setattr(config, "MIN_SCORE", -4.0)
    answer = ask(store, "zebra quantum pizza")
    assert (answer.text, answer.found, calls) == (NOT_FOUND, False, [])


def test_llm_sees_numbered_sources(store, fake_llm):
    calls, replies = fake_llm
    replies.append("It means over 100 calls a minute [1].")
    answer = ask(store, "What does ERR-4290 mean?")
    assert "[1] (error-codes.md" in calls[0]
    assert answer.found
    assert answer.warnings == []


def test_llm_can_say_it_does_not_know(store, fake_llm):
    fake_llm[1].append("I couldn’t find this in your documents.")
    answer = ask(store, "What does ERR-4290 mean?")
    assert not answer.found
    assert answer.sources == []


def test_invented_source_is_removed(store):
    hits = store.search("What does ERR-4290 mean?")
    text, warnings = check("More than 100 calls [1] [9].", hits)
    assert text == "More than 100 calls [1]."
    assert len(warnings) == 1


def test_invented_number_and_missing_citation_are_flagged(store):
    hits = store.search("What does ERR-4290 mean?")
    assert "777" in check("The limit is 777 calls [1].", hits)[1][0]
    assert "no citation" in check("The limit is 100 calls.", hits)[1][0]


def test_follow_up_is_rewritten_before_searching(store, fake_llm):
    calls, replies = fake_llm
    replies += ["How do I fix ERR-4290?", "Wait for the Retry-After time [1]."]
    answer = ask(store, "How do I fix it?", [("What does ERR-4290 mean?", "Too many calls [1].")])
    assert answer.searched_for == "How do I fix ERR-4290?"
    assert "ERR-4290" in answer.sources[0].chunk.place
    assert len(calls) == 2


def test_works_without_any_llm(store):
    assert not config.LLM_MODEL
    answer = ask(store, "How many days of sick leave can I take?")
    assert "10 days of sick leave" in answer.text
    assert answer.written_by == "quotes"


def test_grading_ignores_citation_numbers():
    assert has_facts("You get 3 days [1].", ["3|three"])
    assert not has_facts("You get 5 days [3].", ["3|three"])
    assert not has_facts("You get 25 days.", ["5"])


def test_without_llm_only_dependent_questions_use_the_last_one():
    history = [("What is sick leave?", "Ten days [1].")]
    assert standalone_question("How do I apply for it?", history) == "What is sick leave? How do I apply for it?"
    assert standalone_question("zebra quantum pizza", history) == "zebra quantum pizza"
