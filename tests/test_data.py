import pytest

from vnsum.data.dataset import Collator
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


def test_collator_truncates_pads_and_adds_special_tokens():
    batch = Collator(max_source_len=4, max_summary_len=4)(
        [([5, 6, 7, 8, 9], [5, 6, 7], [1, 0, 0, 1, 1]), ([5], [6], [1])]
    )
    assert batch.source.tolist() == [[5, 6, 7, 8], [5, PAD_ID, PAD_ID, PAD_ID]]
    assert batch.target.tolist() == [[BOS_ID, 5, 6, EOS_ID], [BOS_ID, 6, EOS_ID, PAD_ID]]
    assert batch.entity_mask.tolist() == [[1, 0, 0, 1], [1, 0, 0, 0]]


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
