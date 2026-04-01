"""Experiment configuration: typed dataclasses loaded from YAML.

A YAML file may start with ``extends: other.yaml`` to inherit from another file, so
each experiment only lists what makes it different from ``configs/base.yaml``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

BLOCKS = ("classic", "modern")
ENCODER_TOPS = (
    "plain",
    "soft_prompt_mamba",
    "entity_gated_mamba",
    "entity_guided_mamba",
    "entity_guided_attention",
)
OUTPUT_HEADS = ("linear", "hypersphere")


@dataclass
class DataConfig:
    # Raw parquet files with an "article" and a "summary" column.
    raw_train: str = "data/raw/train.parquet"
    raw_val: str = "data/raw/val.parquet"
    raw_test: str = "data/raw/test.parquet"
    # Written by `vnsum prepare`, read by every other command.
    processed_dir: str = "data/processed"
    vocab_size: int = 36_000
    max_source_len: int = 1024
    max_summary_len: int = 360  # includes <BOS> and <EOS>


@dataclass
class ModelConfig:
    vocab_size: int = 36_000
    d_model: int = 512
    num_heads: int = 8
    d_ff: int = 2048
    num_encoder_layers: int = 6  # includes the special top layer, if there is one
    num_decoder_layers: int = 6
    dropout: float = 0.1
    # classic: sinusoidal positions + LayerNorm + ReLU. modern: RoPE + RMSNorm + SwiGLU.
    block: str = "classic"
    # What the last encoder layer is. "plain" means it is the same as the others.
    encoder_top: str = "plain"
    d_ff_top: int | None = None  # feed-forward width of the special top layer
    output_head: str = "linear"
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        _check_choice("model.block", self.block, BLOCKS)
        _check_choice("model.encoder_top", self.encoder_top, ENCODER_TOPS)
        _check_choice("model.output_head", self.output_head, OUTPUT_HEADS)
        if self.d_model % self.num_heads != 0:
            raise ValueError("model.d_model must be divisible by model.num_heads")
        if self.encoder_top != "plain" and self.block != "modern":
            raise ValueError("a special model.encoder_top needs model.block = modern")


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 100
    batch_size: int = 16
    grad_accum_steps: int = 1
    warmup_steps: int = 4000
    patience: int = 10  # epochs without a better validation loss before stopping
    label_smoothing: float = 0.0
    aux_loss_weight: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    amp: bool = True  # float16 mixed precision, only used on CUDA
    num_workers: int = 2


@dataclass
class DecodeConfig:
    batch_size: int = 32
    max_len: int = 360
    # GTF-Penalty, see vnsum/decoding/penalty.py.
    freq_penalty: float = 1.0  # alpha in the report
    base_penalty: float = 1.0  # b in the report
    count_padding: bool = True


@dataclass
class Config:
    name: str = "experiment"
    output_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Config:
        return _build(cls, values, prefix="")


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML file, then apply ``section.key=value`` overrides."""
    values = _read_yaml(Path(path))
    for override in overrides or []:
        key, separator, text = override.partition("=")
        if not separator:
            raise ValueError(f"override must look like section.key=value, got {override!r}")
        node = values
        *parents, leaf = key.strip().split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = yaml.safe_load(text)
    return Config.from_dict(values)


def _read_yaml(path: Path) -> dict[str, Any]:
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = values.pop("extends", None)
    return _merge(_read_yaml(path.parent / parent), values) if parent else values


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        both_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both_dicts else value
    return merged


def _build(cls: type, values: dict[str, Any], prefix: str) -> Any:
    """Fill a (nested) dataclass and reject unknown keys, so typos do not pass silently."""
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(prefix + key for key in unknown)}")
    kwargs = {}
    for key, value in values.items():
        section = known[key].default_factory
        if is_dataclass(section):
            value = _build(section, value or {}, prefix=f"{prefix}{key}.")
        elif known[key].type == "float":
            value = float(value)  # PyYAML reads 1e-2 as a string
        kwargs[key] = value
    return cls(**kwargs)


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}; got {value!r}")
