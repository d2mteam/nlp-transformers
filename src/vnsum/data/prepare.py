"""Turn the raw parquet files into everything the other commands need.

Files written to ``data.processed_dir``:
    tokenizer.json      BPE tokenizer, trained on the training split only
    {train,val,test}.parquet
                        segmented text, token ids and one entity flag per article token
    token_counts.npy    how often each token occurs in the training batches (GTF-Penalty)
"""

from __future__ import annotations

from collections.abc import Iterable
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer
from tqdm import tqdm

from vnsum.config import DataConfig
from vnsum.data.dataset import SummarizationDataset, make_loader
from vnsum.data.segment import SegmentedText, segment, segment_with_entities
from vnsum.data.tokenizer import load_tokenizer, train_tokenizer

TOKENIZER_FILE = "tokenizer.json"
COUNTS_FILE = "token_counts.npy"
# Counting covers the padding of these batches too, so the size matters for <PAD>.
COUNT_BATCH_SIZE = 16


def split_path(config: DataConfig, split: str) -> Path:
    return Path(config.processed_dir) / f"{split}.parquet"


def prepare(config: DataConfig, workers: int = 2) -> None:
    out_dir = Path(config.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The training split comes first because the tokenizer is trained on it.
    tokenizer = None
    raw_paths = {"train": config.raw_train, "val": config.raw_val, "test": config.raw_test}
    for split, raw_path in raw_paths.items():
        frame = segment_split(raw_path, workers, split)
        if tokenizer is None:
            tokenizer = _get_tokenizer(out_dir / TOKENIZER_FILE, frame, config.vocab_size)
        encode_split(frame, tokenizer).to_parquet(split_path(config, split), index=False)

    counts = count_tokens(config, tokenizer.get_vocab_size())
    np.save(out_dir / COUNTS_FILE, counts.numpy())


def segment_split(raw_path: str | Path, workers: int, name: str) -> pd.DataFrame:
    raw = pd.read_parquet(raw_path, columns=["article", "summary"]).dropna()
    # A few worker processes: each one loads its own copy of the underthesea models.
    with get_context("spawn").Pool(workers) as pool:
        articles: list[SegmentedText] = list(
            _progress(pool.imap(segment_with_entities, raw["article"], 8), len(raw), name)
        )
        summaries = list(
            _progress(pool.imap(segment, raw["summary"], 32), len(raw), f"{name} summaries")
        )
    frame = pd.DataFrame(
        {
            "article": [a.text for a in articles],
            "summary": summaries,
            "entity_spans": [a.entity_spans for a in articles],
        }
    )
    is_empty = (frame["article"] == "") | (frame["summary"] == "")
    return frame[~is_empty].reset_index(drop=True)


def encode_split(frame: pd.DataFrame, tokenizer: Tokenizer) -> pd.DataFrame:
    articles = tokenizer.encode_batch(frame["article"].tolist())
    summaries = tokenizer.encode_batch(frame["summary"].tolist())
    masks = [
        entity_mask(encoding.offsets, spans, len(text))
        for encoding, spans, text in zip(
            articles, frame["entity_spans"], frame["article"], strict=True
        )
    ]
    return pd.DataFrame(
        {
            "article": frame["article"],
            "summary": frame["summary"],
            "article_ids": [encoding.ids for encoding in articles],
            "summary_ids": [encoding.ids for encoding in summaries],
            "entity_mask": masks,
        }
    )


def entity_mask(
    offsets: list[tuple[int, int]], spans: list[tuple[int, int]], text_length: int
) -> list[int]:
    """1 for each token whose characters overlap an entity span, else 0."""
    is_entity = np.zeros(text_length, dtype=bool)
    for start, end in spans:
        is_entity[start:end] = True
    return [int(is_entity[start:end].any()) for start, end in offsets]


def count_tokens(config: DataConfig, vocab_size: int) -> torch.Tensor:
    """Token counts over the padded training batches, as in the original notebooks."""
    dataset = SummarizationDataset(split_path(config, "train"))
    counts = torch.zeros(vocab_size, dtype=torch.long)
    for batch in make_loader(dataset, config, COUNT_BATCH_SIZE):
        for ids in (batch.source, batch.target):
            counts += torch.bincount(ids.flatten(), minlength=vocab_size)
    return counts


def _get_tokenizer(path: Path, frame: pd.DataFrame, vocab_size: int) -> Tokenizer:
    if not path.exists():
        texts = [*frame["article"], *frame["summary"]]
        train_tokenizer(texts, vocab_size).save(str(path))
    return load_tokenizer(path)


def _progress(items: Iterable, total: int, name: str) -> Iterable:
    return tqdm(items, total=total, desc=f"segment {name}")
