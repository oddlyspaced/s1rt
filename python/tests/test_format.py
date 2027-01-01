import pytest
from transformers import AutoTokenizer

from s1rt.format import BadQuestion, TEXT_WINDOW, encode

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")


def test_a_control_token_in_the_text_stays_plain_text():
    assert tok.eos_token_id not in encode(tok, "a <|endoftext|> b", "Is it?", ["yes", "no"]).ids


def test_the_text_part_does_not_depend_on_the_question_and_keeps_the_last_tokens():
    a, b = encode(tok, "word " * 600 + "end", "Is it?", ["yes", "no"]), encode(tok, "word " * 600 + "end", "What?", ["a", "b", "c"])
    assert a.n_text == b.n_text and a.ids[: a.n_text] == b.ids[: b.n_text]
    assert tok.decode(a.ids[: a.n_text]).endswith("end") and a.n_text <= TEXT_WINDOW + 16


def test_option_ends_point_at_the_last_token_of_each_option():
    e = encode(tok, "x", "Which?", ["fast food", "price"])
    assert [tok.decode(e.ids[i]) for i in e.option_ends] == [" food", " price"]


@pytest.mark.parametrize("q,o", [(" ", ["a", "b"]), ("q", ["a"]), ("q", ["a"] * 11), ("q", ["a", " "])])
def test_bad_questions_are_rejected(q, o):
    with pytest.raises(BadQuestion):
        encode(tok, "x", q, o)
