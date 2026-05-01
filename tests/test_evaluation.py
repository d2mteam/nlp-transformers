import pytest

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
