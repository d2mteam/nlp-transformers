"""Vietnamese word segmentation and named-entity spans.

Compound words are joined with "_" ("Hà Nội" -> "Hà_Nội"), so the tokenizer can learn them
as units. The NER tagger works on the same words, which gives entity positions in the
segmented text at no extra alignment cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SegmentedText:
    text: str
    entity_spans: list[tuple[int, int]]  # character ranges [start, end) in `text`


def segment(text: str) -> str:
    from underthesea import word_tokenize  # slow import, only needed for data preparation

    return word_tokenize(text, format="text")


def segment_with_entities(text: str) -> SegmentedText:
    from underthesea import ner

    words, spans, position = [], [], 0
    for word, _pos, _chunk, tag in ner(text):
        word = word.replace(" ", "_")
        if tag != "O":
            spans.append((position, position + len(word)))
        words.append(word)
        position += len(word) + 1
    return SegmentedText(" ".join(words), spans)


def desegment(text: str) -> str:
    return text.replace("_", " ")


def readable(text: str) -> str:
    """Plain text for people: words are separated and punctuation is attached to them."""
    text = re.sub(r"\s+([.,;:!?…)\]}”])", r"\1", desegment(text))
    return re.sub(r"([(\[{“])\s+", r"\1", text)
