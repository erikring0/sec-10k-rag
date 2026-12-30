import json

import pytest

from eval import evaluate, questions
from src import config


def test_scoring():
    assert [evaluate.hit(r) for r in (1, 5, 6)] == [1, 1, 0]
    assert [evaluate.reciprocal(r) for r in (1, 4, 6)] == [1, 0.25, 0]


def test_a_comparison_scores_the_average_of_its_companies():
    answers = [{"number": 1, "ranks": {"app": 1}}, {"number": 1, "ranks": {"app": 9}},
               {"number": 2, "ranks": {"app": 2}}]
    assert evaluate.per_question(answers, "app", evaluate.hit) == {1: 0.5, 2: 1}


@pytest.mark.skipif(not config.CHUNKS_PATH.exists(), reason="the filings haven't been downloaded")
def test_questions_and_chunks_match_the_lock():
    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    questions.check(chunks)
    assert questions.LOCK_PATH.read_text(encoding="utf-8").strip() == questions.fingerprint(chunks)
