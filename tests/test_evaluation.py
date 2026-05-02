import pandas as pd
import pytest

from vnsum.evaluation import judge as judge_module
from vnsum.evaluation.metrics import (
    evaluate_predictions,
    inter_distinct,
    intra_distinct,
    novel_ngrams,
    rouge,
)


def test_rouge_treats_vietnamese_syllables_as_words():
    same = rouge(["Tiếng Việt rất đẹp"], ["tiếng việt rất đẹp"])
    assert same["rouge1"] == same["rougeL"] == pytest.approx(100)
    # No shared word, although the ASCII letters that remain after stripping overlap.
    assert rouge(["bến cảng"], ["bãn cọng"])["rouge1"] == 0
    assert rouge(["bến cảng"], ["bãn cọng"], ascii_only=True)["rouge1"] > 50


def test_diversity_metrics():
    assert intra_distinct(["a b c d"]) == 1
    assert intra_distinct(["a a a a a"]) == pytest.approx(1 / 4)
    assert inter_distinct(["a b c", "a b c"]) == pytest.approx(0.5)
    assert novel_ngrams(["a b x y"], ["a b c"], n=1) == pytest.approx(50)


def test_empty_prediction_is_scored_not_dropped():
    references = ["trời mưa", "hoa nở rộ mùa thu"]
    scores = evaluate_predictions(["", references[1]], references, sources=["a", "b"])
    assert scores["ROUGE-1"] == pytest.approx(50)


@pytest.fixture
def frame():
    columns = {"source": ["bài 1", "bài 2"], "reference": ["r", "r"]}
    return pd.DataFrame({**columns, "a": ["x", "y"], "b": ["z", "t"]})


def test_judge_averages_scores(frame):
    def judge(prompt):
        assert "bài" in prompt and "Bản tóm tắt 2:" in prompt
        return {name: [80, 40] for name in judge_module.CRITERIA}

    table = judge_module.summarize_scores(judge_module.run_judge(frame, ["a", "b"], judge, pause=0))
    assert table.loc["a", "Fluency"] == 80
    assert table.loc["b", "Fluency"] == 40
    assert table.loc["a", "Articles"] == 2


def test_failed_judge_requests_are_left_out(frame, capsys):
    def judge(prompt):
        if "bài 1" in prompt:
            raise ConnectionError("offline")
        return {name: [90, 10] for name in judge_module.CRITERIA}

    scores = judge_module.run_judge(frame, ["a", "b"], judge, pause=0)
    assert set(scores["score"]) == {90, 10}
    assert judge_module.summarize_scores(scores).loc["a", "Articles"] == 1
    assert "1 request(s) failed" in capsys.readouterr().out
