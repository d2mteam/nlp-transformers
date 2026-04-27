import copy

import pytest
import torch

from conftest import tiny_config
from vnsum.config import Config, TrainConfig
from vnsum.data.dataset import Batch
from vnsum.decoding.greedy import greedy_decode
from vnsum.model.seq2seq import Seq2SeqTransformer
from vnsum.training.checkpoint import load_model
from vnsum.training.schedule import noam_lr
from vnsum.training.trainer import Trainer

CPU = torch.device("cpu")


def make_trainer(tmp_path, variant="entity_guided_attention", **train):
    model_config = tiny_config(variant)
    model_config.dropout = 0.0
    settings = {"warmup_steps": 40, "epochs": 2, **train}
    config = Config("run", str(tmp_path), model=model_config, train=TrainConfig(**settings))
    return Trainer(config, Seq2SeqTransformer(model_config), CPU)


@pytest.fixture
def batches():
    """A copy task: the summary is the start of the article."""
    source = torch.randint(4, 50, (16, 8))
    bos, eos = torch.full((16, 1), 2), torch.full((16, 1), 3)
    target = torch.cat([bos, source[:, :4], eos], dim=1)
    columns = (source, target, (source > 40).float())
    return [Batch(*rows) for rows in zip(*(column.split(4) for column in columns), strict=True)]


def test_noam_peaks_at_the_end_of_warmup():
    rates = [noam_lr(step, 512, 100) for step in range(1, 400)]
    assert rates.index(max(rates)) + 1 == 100


@pytest.mark.parametrize("variant", ["baseline", "entity_guided_attention"])
def test_model_can_memorise_a_small_batch(tmp_path, batches, variant):
    trainer = make_trainer(tmp_path, variant, warmup_steps=200)
    for _ in range(100):
        loss = trainer.train_epoch(batches[:1])
    assert loss < 0.1
    decoded = greedy_decode(trainer.model.eval(), batches[0].source, max_len=6)
    assert torch.equal(decoded, batches[0].target[:, 1:])


def test_gradient_accumulation_equals_one_large_batch(tmp_path, batches):
    small = make_trainer(tmp_path / "a", "improved", grad_accum_steps=2)
    large = make_trainer(tmp_path / "b", "improved")
    large.model.load_state_dict(copy.deepcopy(small.model.state_dict()))
    merged = Batch(
        torch.cat([batches[0].source, batches[1].source]),
        torch.cat([batches[0].target, batches[1].target]),
        None,
    )
    small.train_epoch([Batch(b.source, b.target, None) for b in batches[:2]])
    large.train_epoch([merged])
    for a, b in zip(small.model.parameters(), large.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-3)


def test_resumed_run_equals_uninterrupted_run(tmp_path, batches):
    full = make_trainer(tmp_path / "full")
    split = make_trainer(tmp_path / "split", epochs=1)
    split.model.load_state_dict(copy.deepcopy(full.model.state_dict()))
    full.fit(batches, batches[:1])
    split.fit(batches, batches[:1])

    resumed = make_trainer(tmp_path / "split")
    resumed.resume()
    assert resumed.next_epoch == 1
    resumed.fit(batches, batches[:1])

    assert resumed.best_val_loss == pytest.approx(full.best_val_loss)
    for a, b in zip(resumed.model.parameters(), full.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_early_stopping_and_best_checkpoint(tmp_path, batches):
    trainer = make_trainer(tmp_path, epochs=50, patience=2)
    losses = iter([1.0, 0.5, 0.6, 0.7, 0.1])
    trainer.train_epoch = lambda loader: 0.0
    trainer.validate = lambda loader: next(losses)
    trainer.fit(batches, batches)
    assert trainer.next_epoch == 4

    config, model = load_model(tmp_path / "run" / "best.pt", CPU)
    assert config == trainer.config
    assert not model.training
