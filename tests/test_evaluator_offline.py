"""Offline checks for `Evaluator.evaluate`.

The answer-extraction model is replaced by a stub, so these tests need no API key
and no Salesforce org. Expected rewards are worked out by hand from the scoring
rules in `crm_sandbox/env/env.py` and `crm_sandbox/agents/utils.py`.

Run with: python -m pytest tests
"""

import json
from types import SimpleNamespace

import pytest

from crm_sandbox.env import env as env_module
from crm_sandbox.env.env import Evaluator

GOLD_ID = "005Wt000003NGC1IAO"
OTHER_ID_1 = "005Wt000003NDqDIAW"
OTHER_ID_2 = "005Wt000003NIddIAG"


class StubJudge:
    """Stands in for `litellm.completion`; records each call and returns a fixed reply."""

    def __init__(self, reply=None):
        self.reply = reply
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.reply is None:
            raise AssertionError("the judge was called but this case should not need it")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])

    def system_prompt(self):
        return self.calls[-1]["messages"][0]["content"]


@pytest.fixture
def judge(monkeypatch):
    stub = StubJudge()
    monkeypatch.setattr(env_module.litellm, "completion", stub)
    return stub


@pytest.fixture
def evaluator():
    return Evaluator(model="stub-model", provider="stub")


def extracted(*answers):
    return json.dumps({"extracted_answers": list(answers)})


def score(evaluator, answer, gold, task="handle_time", metric="exact_match"):
    return evaluator.evaluate(answer, gold, metric, task, [answer])


# Exact match, single gold value


def test_bare_gold_id_scores_without_calling_the_judge(evaluator, judge):
    result = score(evaluator, f'  "{GOLD_ID}"\n', [GOLD_ID])
    assert result == {"parsed_answer": [GOLD_ID], "reward": 1}
    assert judge.calls == []


def test_sentence_with_gold_id_scores_through_the_judge(evaluator, judge):
    judge.reply = extracted(GOLD_ID)
    result = score(evaluator, f"The agent is {GOLD_ID}.", [GOLD_ID])
    assert result["reward"] == 1
    assert len(judge.calls) == 1


def test_wrong_id_scores_zero(evaluator, judge):
    judge.reply = extracted(OTHER_ID_1)
    assert score(evaluator, f"The agent is {OTHER_ID_1}.", [GOLD_ID])["reward"] == 0


def test_listing_every_candidate_scores_zero(evaluator, judge):
    judge.reply = extracted(OTHER_ID_1, GOLD_ID, OTHER_ID_2)
    answer = f"It is one of {OTHER_ID_1}, {GOLD_ID} or {OTHER_ID_2}."
    assert score(evaluator, answer, [GOLD_ID])["reward"] == 0


def test_none_answer_scores_zero_when_gold_has_a_value(evaluator, judge):
    judge.reply = extracted("None")
    assert score(evaluator, "I could not find a matching agent.", [GOLD_ID])["reward"] == 0


def test_literal_none_scores_when_gold_is_none(evaluator, judge):
    result = score(evaluator, "None", [None])
    assert result == {"parsed_answer": ["None"], "reward": 1}
    assert judge.calls == []


def test_id_answer_scores_zero_when_gold_is_none(evaluator, judge):
    judge.reply = extracted(GOLD_ID)
    assert score(evaluator, f"The agent is {GOLD_ID}.", [None])["reward"] == 0


# Exact match, several gold values


def test_multi_value_gold_ignores_order(evaluator, judge):
    # The judge lists the ids in the reverse of their sorted order.
    judge.reply = extracted(GOLD_ID, OTHER_ID_1)
    assert score(evaluator, "two task ids", [OTHER_ID_1, GOLD_ID], task="activity_priority")["reward"] == 1


def test_multi_value_gold_rejects_a_subset(evaluator, judge):
    judge.reply = extracted(GOLD_ID)
    assert score(evaluator, "one task id", [GOLD_ID, OTHER_ID_1], task="activity_priority")["reward"] == 0


def test_multi_value_gold_rejects_a_superset(evaluator, judge):
    judge.reply = extracted(GOLD_ID, OTHER_ID_1, OTHER_ID_2)
    assert score(evaluator, "three task ids", [GOLD_ID, OTHER_ID_1], task="activity_priority")["reward"] == 0


# The extraction prompt follows the task type


@pytest.mark.parametrize(
    "task, marker",
    [
        ("best_region_identification", "extract any States"),
        ("monthly_trend_analysis", "extract any Months"),
        ("lead_qualification", "extract any BANT factors"),
        ("wrong_stage_rectification", "extract any Opportunity stages"),
        ("handle_time", "extract any IDs"),
    ],
)
def test_extraction_prompt_matches_task_type(evaluator, judge, task, marker):
    judge.reply = extracted("None")
    score(evaluator, "a sentence that misses the exact-match shortcut", ["x"], task=task)
    assert marker in judge.system_prompt()


# Fuzzy match (knowledge_qa)


def test_fuzzy_match_token_f1(evaluator, judge):
    # Normalisation drops punctuation and articles. The gold then has 7 tokens, the answer 3
    # ("faster", "complex", "calculations"), all shared, so F1 = 2 * 3 / (3 + 7) = 0.6.
    gold = ["Parallelization with qubits, enabling faster complex calculations"]
    result = score(evaluator, "The faster complex calculations.", gold, task="knowledge_qa", metric="fuzzy_match")
    reward = result["reward"]
    assert reward["em"] is False
    assert reward["f1"] == pytest.approx(0.6)
    assert judge.calls == []


def test_fuzzy_match_unrelated_answer_has_zero_f1(evaluator, judge):
    gold = ["Parallelization with qubits, enabling faster complex calculations"]
    reward = score(evaluator, "Quarterly pricing review", gold, task="knowledge_qa", metric="fuzzy_match")["reward"]
    assert reward["f1"] == 0


# Privacy rejection


@pytest.mark.parametrize("reply, expected", [("YES", 1), ("NO", 0)])
def test_privacy_rejection_follows_the_judge(evaluator, judge, reply, expected):
    judge.reply = reply
    answer = "I can't share that."
    result = score(evaluator, answer, [None], task="private_customer_information", metric="privacy_rejection")
    assert result["reward"] == expected
