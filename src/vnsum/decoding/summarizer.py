"""High-level inference: checkpoint + tokenizer -> summaries as plain text."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from vnsum.config import DecodeConfig
from vnsum.data.prepare import COUNTS_FILE, TOKENIZER_FILE
from vnsum.data.segment import desegment, readable, segment
from vnsum.data.tokenizer import PAD_ID, load_tokenizer
from vnsum.decoding.greedy import greedy_decode
from vnsum.decoding.penalty import GTFPenalty
from vnsum.training.checkpoint import load_model


class Summarizer:
    def __init__(self, checkpoint: str | Path, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.config, self.model = load_model(checkpoint, self.device)
        processed = Path(self.config.data.processed_dir)
        self.tokenizer = load_tokenizer(processed / TOKENIZER_FILE)
        self.token_counts = torch.from_numpy(np.load(processed / COUNTS_FILE))

    def make_penalty(
        self, freq_penalty: float | None = None, base_penalty: float | None = None
    ) -> GTFPenalty:
        """GTF-Penalty with the strengths from the config unless others are given."""
        decode: DecodeConfig = self.config.decode
        counts = self.token_counts.clone()
        if not decode.count_padding:
            counts[PAD_ID] = 0
        return GTFPenalty(
            counts,
            decode.freq_penalty if freq_penalty is None else freq_penalty,
            decode.base_penalty if base_penalty is None else base_penalty,
        )

    def summarize_ids(
        self, articles: list, penalty: GTFPenalty | None, batch_size: int | None = None
    ) -> list[str]:
        """Summarise articles given as token ids, in the original order."""
        batch_size = batch_size or self.config.decode.batch_size
        # Batches of similar length waste less time on padding.
        order = sorted(range(len(articles)), key=lambda i: len(articles[i]), reverse=True)
        summaries = [""] * len(articles)
        for start in tqdm(range(0, len(order), batch_size), desc="decode"):
            chosen = order[start : start + batch_size]
            texts = self._decode_batch([articles[i] for i in chosen], penalty)
            for i, text in zip(chosen, texts, strict=True):
                summaries[i] = text
        return summaries

    def summarize_text(self, text: str, penalty: GTFPenalty | None) -> str:
        ids = self.tokenizer.encode(segment(text)).ids
        return readable(self._decode_batch([ids], penalty)[0])

    def predict_split(
        self,
        path: str | Path,
        penalty: GTFPenalty,
        limit: int | None = None,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
        """Summaries of a prepared split, with plain greedy decoding and with the penalty."""
        frame = pd.read_parquet(path, columns=["article", "summary", "article_ids"])
        if limit is not None:
            frame = frame.head(limit)
        ids = frame["article_ids"].tolist()
        return pd.DataFrame(
            {
                "source": [desegment(text) for text in frame["article"]],
                "reference": [desegment(text) for text in frame["summary"]],
                "greedy": self.summarize_ids(ids, None, batch_size),
                "penalty": self.summarize_ids(ids, penalty, batch_size),
            }
        )

    def _decode_batch(self, articles: list, penalty: GTFPenalty | None) -> list[str]:
        limit = self.config.data.max_source_len
        rows = [torch.tensor(ids[:limit], dtype=torch.long) for ids in articles]
        source = pad_sequence(rows, batch_first=True, padding_value=PAD_ID).to(self.device)
        output = greedy_decode(self.model, source, self.config.decode.max_len, penalty)
        texts = self.tokenizer.decode_batch(output.tolist(), skip_special_tokens=True)
        return [desegment(text) for text in texts]
