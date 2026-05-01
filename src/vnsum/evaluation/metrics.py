"""Automatic metrics. Every function takes lists of plain text and returns percentages,
except the diversity and length ratios, which are fractions.
"""

from __future__ import annotations

import re
from statistics import fmean

from rouge_score import rouge_scorer, tokenizers

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]


class UnicodeTokenizer(tokenizers.Tokenizer):
    """Lower-cased words, keeping Vietnamese letters whole."""

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())


def rouge(predictions: list[str], references: list[str], ascii_only: bool = False) -> dict:
    """Mean ROUGE F1.

    The default tokenizer of ``rouge_score`` deletes every non-ASCII letter: "tiếng Việt"
    becomes "ti ng vi t". Unrelated Vietnamese texts then share many one-letter "words", and
    the scores come out far too high. ``ascii_only=True`` reproduces that behaviour, only to
    compare with numbers that were published with it.
    """
    tokenizer = None if ascii_only else UnicodeTokenizer()
    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, tokenizer=tokenizer)
    scores = [scorer.score(r, p) for p, r in zip(predictions, references, strict=True)]
    return {name: 100 * fmean(score[name].fmeasure for score in scores) for name in ROUGE_TYPES}


def bleu(predictions: list[str], references: list[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_bleu(predictions, [references]).score


def bertscore(predictions: list[str], references: list[str], batch_size: int = 16) -> float:
    """Mean BERTScore F1 with bert-base-multilingual-cased. Downloads the model once."""
    from bert_score import score

    _, _, f1 = score(predictions, references, lang="vi", batch_size=batch_size)
    return 100 * f1.mean().item()


def intra_distinct(predictions: list[str], n: int = 2) -> float:
    """Share of distinct n-grams inside each text. Low values mean repetition loops."""
    ratios = [_distinct_ratio(_ngrams(text, n)) for text in predictions]
    return fmean(ratios) if ratios else 0.0


def inter_distinct(predictions: list[str], n: int = 2) -> float:
    """Share of distinct n-grams over all texts. Low values mean the texts look alike."""
    return _distinct_ratio([gram for text in predictions for gram in _ngrams(text, n)])


def length_ratio(predictions: list[str], references: list[str]) -> float:
    pairs = zip(predictions, references, strict=True)
    return fmean(len(p.split()) / max(len(r.split()), 1) for p, r in pairs)


def novel_ngrams(predictions: list[str], sources: list[str], n: int = 1) -> float:
    """Percentage of summary n-grams that do not occur in the article (abstractiveness)."""
    ratios = []
    for prediction, source in zip(predictions, sources, strict=True):
        grams, known = _ngrams(prediction, n), set(_ngrams(source, n))
        ratios.append(sum(g not in known for g in grams) / len(grams) if grams else 0.0)
    return 100 * fmean(ratios)


def evaluate_predictions(
    predictions: list[str],
    references: list[str],
    sources: list[str],
    with_bertscore: bool = False,
    ascii_rouge: bool = False,
) -> dict[str, float]:
    scores = rouge(predictions, references, ascii_only=ascii_rouge)
    result = {
        "ROUGE-1": scores["rouge1"],
        "ROUGE-2": scores["rouge2"],
        "ROUGE-L": scores["rougeL"],
        "BLEU": bleu(predictions, references),
        "Intra-distinct": intra_distinct(predictions),
        "Inter-distinct": inter_distinct(predictions),
        "Novel 1-gram": novel_ngrams(predictions, sources, 1),
        "Novel 2-gram": novel_ngrams(predictions, sources, 2),
        "Length ratio": length_ratio(predictions, references),
    }
    if with_bertscore:
        result["BERTScore F1"] = bertscore(predictions, references)
    return result


def _ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    words = text.split()
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def _distinct_ratio(grams: list[tuple[str, ...]]) -> float:
    return len(set(grams)) / len(grams) if grams else 0.0
