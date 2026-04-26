"""Saving and loading models together with the config that built them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from vnsum.config import Config
from vnsum.model.seq2seq import Seq2SeqTransformer


def save_checkpoint(path: Path, config: Config, model: Seq2SeqTransformer, **extra: Any) -> None:
    """Write to a temporary file first, so an interrupted save cannot destroy the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"config": config.to_dict(), "model": model.state_dict(), **extra}, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(path: str | Path, device: torch.device | str) -> tuple[Config, Seq2SeqTransformer]:
    """Rebuild a trained model for inference."""
    checkpoint = load_checkpoint(path)
    config = Config.from_dict(checkpoint["config"])
    model = Seq2SeqTransformer(config.model)
    model.load_state_dict(checkpoint["model"])
    return config, model.to(device).eval()
