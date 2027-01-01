import pytest
from transformers import AutoTokenizer

from s1rt.convert import word_ids

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")


def test_words_are_read_as_the_next_word_of_the_sentence():
    want = [tok(" food")["input_ids"][0], tok(" delivery")["input_ids"][0]]
    assert word_ids(tok, ["food", "delivery"]) == want
    assert word_ids(tok, [" food", "delivery "]) == want  # spaces in the command do not matter


@pytest.mark.parametrize("words, message", [
    (["happy", "sarcastic"], "sarcastic"),  # two tokens: only the first part would count
    (["happy", "very angry"], "very angry"),
    (["happy"], "2 to 32"),
    (["happy", "Happy", "happy"], "two times"),
    (["happy", " "], "empty"),
])
def test_words_that_would_give_a_wrong_answer_are_rejected(words, message):
    with pytest.raises(ValueError, match=message):
        word_ids(tok, words)
