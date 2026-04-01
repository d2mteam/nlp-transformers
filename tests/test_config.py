import pytest

from vnsum.config import Config, load_config


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_extends_merges_nested_sections(tmp_path):
    write(tmp_path / "base.yaml", "model: {d_model: 64, num_heads: 4}\ntrain: {epochs: 3}\n")
    child = write(tmp_path / "child.yaml", "extends: base.yaml\nname: a\nmodel: {d_model: 32}\n")

    config = load_config(child)

    assert config.name == "a"
    assert (config.model.d_model, config.model.num_heads) == (32, 4)
    assert config.train.epochs == 3


def test_overrides_are_parsed_as_yaml(tmp_path):
    path = write(tmp_path / "c.yaml", "name: a\n")
    config = load_config(path, ["train.batch_size=4", "train.weight_decay=1e-2", "name=b"])
    assert (config.train.batch_size, config.train.weight_decay, config.name) == (4, 0.01, "b")


@pytest.mark.parametrize(
    "text",
    [
        "model: {d_modle: 3}",
        "model: {block: unknown}",
        "model: {d_model: 30, num_heads: 8}",
        "model: {encoder_top: entity_gated_mamba, block: classic}",
    ],
)
def test_bad_values_are_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(write(tmp_path / "c.yaml", text))


def test_round_trip_through_dict():
    config = Config(name="x")
    assert Config.from_dict(config.to_dict()) == config
