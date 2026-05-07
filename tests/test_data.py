import pandas as pd
import pytest
import torch

from vnsum.config import DataConfig
from vnsum.data.dataset import Collator, SummarizationDataset, make_loader
from vnsum.data.prepare import count_tokens, encode_split, entity_mask, split_path
from vnsum.data.segment import desegment, readable, segment, segment_with_entities
from vnsum.data.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, load_tokenizer, train_tokenizer

TEXTS = [
    "Hà_Nội là thủ_đô của Việt_Nam , nằm bên sông Hồng .",
    "Du_khách đến Hà_Nội ngắm hoa vào mùa thu .",
    "Thủ_đô của Việt_Nam đón nhiều du_khách mùa thu .",
] * 3


@pytest.fixture
def tokenizer():
    return train_tokenizer(TEXTS, vocab_size=300)


def test_tokenizer_round_trip(tokenizer, tmp_path):
    tokenizer.save(str(tmp_path / "t.json"))
    loaded = load_tokenizer(tmp_path / "t.json")
    ids = loaded.encode(TEXTS[0]).ids
    assert UNK_ID not in ids
    assert loaded.decode([BOS_ID, *ids, EOS_ID, PAD_ID], skip_special_tokens=True) == TEXTS[0]


def test_missing_tokenizer_points_to_prepare(tmp_path):
    with pytest.raises(FileNotFoundError, match="vnsum prepare"):
        load_tokenizer(tmp_path / "tokenizer.json")


def test_entity_mask_marks_overlapping_tokens():
    offsets = [(0, 3), (3, 6), (6, 8), (8, 12)]
    assert entity_mask(offsets, [(4, 8)], text_length=12) == [0, 1, 1, 0]


def test_encode_split_aligns_entities_with_tokens(tokenizer):
    text = TEXTS[0]
    start = text.index("Việt_Nam")
    frame = pd.DataFrame(
        {
            "article": [text],
            "summary": [text],
            "entity_spans": [[(0, len("Hà_Nội")), (start, start + len("Việt_Nam"))]],
        }
    )
    row = encode_split(frame, tokenizer).iloc[0]
    marked = [i for i, flag in zip(row["article_ids"], row["entity_mask"], strict=True) if flag]
    assert tokenizer.decode(marked).replace(" ", "") == "Hà_NộiViệt_Nam"


def test_collator_truncates_pads_and_adds_special_tokens():
    batch = Collator(max_source_len=4, max_summary_len=4)(
        [([5, 6, 7, 8, 9], [5, 6, 7], [1, 0, 0, 1, 1]), ([5], [6], [1])]
    )
    assert batch.source.tolist() == [[5, 6, 7, 8], [5, PAD_ID, PAD_ID, PAD_ID]]
    assert batch.target.tolist() == [[BOS_ID, 5, 6, EOS_ID], [BOS_ID, 6, EOS_ID, PAD_ID]]
    assert batch.entity_mask.tolist() == [[1, 0, 0, 1], [1, 0, 0, 0]]


def test_dataset_and_token_counts(tokenizer, tmp_path):
    config = DataConfig(processed_dir=str(tmp_path))
    frame = pd.DataFrame({"article": TEXTS, "summary": TEXTS, "entity_spans": [[]] * len(TEXTS)})
    encode_split(frame, tokenizer).to_parquet(split_path(config, "train"))

    dataset = SummarizationDataset(split_path(config, "train"))
    batches = list(make_loader(dataset, config, batch_size=4, shuffle=True))
    assert sum(len(batch.source) for batch in batches) == len(TEXTS)
    assert batches[0].entity_mask.shape == batches[0].source.shape

    counts = count_tokens(config, tokenizer.get_vocab_size())
    assert counts[BOS_ID] == counts[EOS_ID] == len(TEXTS)
    assert counts.dtype == torch.long


@pytest.mark.parametrize(
    "text",
    [
        "Hà Nội là thủ đô của Việt Nam.",
        "MayTrip khai trương văn phòng mới tại TP. HCM (833 Lê Hồng Phong, quận 10).",
    ],
)
def test_entity_tagging_uses_the_same_words_as_segmentation(text):
    tagged = segment_with_entities(text)
    assert tagged.text == segment(text)
    entities = [desegment(tagged.text[start:end]) for start, end in tagged.entity_spans]
    assert any(name in entities for name in ("Hà Nội", "Việt Nam", "Lê Hồng Phong"))


def test_readable_text_has_normal_punctuation():
    segmented = "Hà_Nội ( Việt_Nam ) đón khách , rất vui ."
    assert readable(segmented) == "Hà Nội (Việt Nam) đón khách, rất vui."
