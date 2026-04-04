"""Tokenized dataset, batching and data loader."""

from __future__ import annotations

import random
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from vnsum.config import DataConfig
from vnsum.data.tokenizer import BOS_ID, EOS_ID, PAD_ID


@dataclass
class Batch:
    source: Tensor  # (B, S) article ids
    target: Tensor  # (B, T) <BOS> summary <EOS>
    entity_mask: Tensor | None  # (B, S) float, 1 on tokens of a named entity

    def to(self, device: torch.device | str) -> Batch:
        return self._map(lambda t: t.to(device, non_blocking=True))

    def pin_memory(self) -> Batch:  # called by DataLoader(pin_memory=True)
        return self._map(lambda t: t.pin_memory())

    def _map(self, function) -> Batch:
        tensors = (getattr(self, f.name) for f in fields(self))
        return Batch(*(None if t is None else function(t) for t in tensors))


class SummarizationDataset(Dataset):
    """Reads a parquet file written by ``vnsum prepare``."""

    def __init__(self, path: str | Path, limit: int | None = None) -> None:
        frame = pd.read_parquet(path)
        if limit is not None:
            frame = frame.head(limit)
        self.articles = frame["article"].tolist()
        self.summaries = frame["summary"].tolist()
        self.article_ids = frame["article_ids"].tolist()
        self.summary_ids = frame["summary_ids"].tolist()
        has_entities = "entity_mask" in frame.columns
        self.entity_masks = frame["entity_mask"].tolist() if has_entities else None

    def __len__(self) -> int:
        return len(self.article_ids)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        entities = self.entity_masks[index] if self.entity_masks is not None else None
        return self.article_ids[index], self.summary_ids[index], entities


class Collator:
    """Truncates, adds <BOS>/<EOS> to the summary and pads to the longest item."""

    def __init__(self, max_source_len: int, max_summary_len: int) -> None:
        self.max_source_len = max_source_len
        self.max_summary_len = max_summary_len

    def __call__(self, items: list[tuple]) -> Batch:
        sources, targets, entities = [], [], []
        for article, summary, entity_mask in items:
            sources.append(torch.tensor(article[: self.max_source_len], dtype=torch.long))
            body = [int(i) for i in summary[: self.max_summary_len - 2]]
            targets.append(torch.tensor([BOS_ID, *body, EOS_ID], dtype=torch.long))
            if entity_mask is not None:
                kept = entity_mask[: self.max_source_len]
                entities.append(torch.tensor(kept, dtype=torch.float32))
        return Batch(
            source=pad_sequence(sources, batch_first=True, padding_value=PAD_ID),
            target=pad_sequence(targets, batch_first=True, padding_value=PAD_ID),
            entity_mask=pad_sequence(entities, batch_first=True) if entities else None,
        )


def make_loader(
    dataset: SummarizationDataset,
    config: DataConfig,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=Collator(config.max_source_len, config.max_summary_len),
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=_seed_worker,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
