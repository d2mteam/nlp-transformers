import numpy as np
import pandas as pd
import pytest
import torch

from conftest import tiny_config
from vnsum.cli import main
from vnsum.config import Config, DataConfig, DecodeConfig
from vnsum.data.prepare import encode_split, split_path
from vnsum.data.tokenizer import train_tokenizer
from vnsum.model.seq2seq import Seq2SeqTransformer
from vnsum.training.checkpoint import save_checkpoint

TEXTS = ["Hà_Nội đón khách mùa thu .", "Du_khách đến Hà_Nội ngắm hoa ."] * 3


@pytest.fixture
def checkpoint(tmp_path):
    """An untrained model together with the files `vnsum prepare` would have written."""
    data = DataConfig(processed_dir=str(tmp_path))
    tokenizer = train_tokenizer(TEXTS, vocab_size=60)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    frame = pd.DataFrame({"article": TEXTS, "summary": TEXTS, "entity_spans": [[]] * len(TEXTS)})
    for split in ("val", "test"):
        encode_split(frame, tokenizer).to_parquet(split_path(data, split))

    model_config = tiny_config("improved")
    model_config.vocab_size = tokenizer.get_vocab_size()
    np.save(tmp_path / "token_counts.npy", np.full(model_config.vocab_size, 2))
    torch.manual_seed(0)
    config = Config("run", data=data, model=model_config, decode=DecodeConfig(max_len=8))
    save_checkpoint(tmp_path / "best.pt", config, Seq2SeqTransformer(model_config))
    return tmp_path / "best.pt"


def test_predict_uses_the_penalty_from_the_command_line(checkpoint):
    def penalised(*strengths):
        main(["predict", "--device", "cpu", "--checkpoint", str(checkpoint), *strengths])
        return pd.read_parquet(checkpoint.parent / "predictions_test.parquet")

    off = penalised("--freq-penalty", "0", "--base-penalty", "0")
    assert off["penalty"].tolist() == off["greedy"].tolist()
    strong = penalised("--freq-penalty", "0", "--base-penalty", "1e4")
    assert strong["penalty"].tolist() != strong["greedy"].tolist()


def test_tune_saves_every_combination(checkpoint):
    output = checkpoint.parent / "tuning.csv"
    options = ["--device", "cpu", "--grid", "0.5", "1.0", "--output", str(output)]
    main(["tune", "--checkpoint", str(checkpoint), *options])
    table = pd.read_csv(output)
    pairs = set(zip(table["base_penalty"], table["freq_penalty"], strict=True))
    assert pairs == {(0, 0), (0.5, 0.5), (0.5, 1), (1, 0.5), (1, 1)}
