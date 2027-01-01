"""Input format of a question. The C++ engine (src/s1core.cpp) must produce the same token ids.

Each segment is tokenized on its own, with no special tokens, then the ids are joined:

    seg0   "[TEXT] "
    seg1   <text>                                  (only its last TEXT_WINDOW tokens)
    seg2   "\\n[QUESTION] " + question + "\\n[OPTIONS]"
    opt_i  " " + option_i                          readout = last token of this segment
    sep    " |"                                    between options, not after the last

The text part is a stable prefix: it does not depend on the question, so a runtime can
keep its memory state and add questions after it.
"""
from typing import NamedTuple

MIN_OPTIONS = 2
MAX_OPTIONS = 10
TEXT_WINDOW = 384

SEG_TEXT = "[TEXT] "
SEG_QUESTION = "\n[QUESTION] {question}\n[OPTIONS]"
SEP = " |"


class BadQuestion(ValueError):
    pass


class Encoded(NamedTuple):
    ids: list[int]
    n_text: int
    option_ends: list[int]


def ids_of(tok, s: str) -> list[int]:
    # A control token such as <|endoftext|> that a user types is plain text, as in the C++ engine.
    return tok(s, add_special_tokens=False, split_special_tokens=True)["input_ids"]


def text_ids(tok, text: str) -> list[int]:
    """Token ids of the text, windowed to the last TEXT_WINDOW tokens."""
    return ids_of(tok, text)[-TEXT_WINDOW:]


def check_question(question: str, options: list[str]) -> None:
    if not question.strip():
        raise BadQuestion("empty question")
    if not MIN_OPTIONS <= len(options) <= MAX_OPTIONS:
        raise BadQuestion(f"need {MIN_OPTIONS} to {MAX_OPTIONS} options, got {len(options)}")
    if any(not o.strip() for o in options):
        raise BadQuestion("empty option")


def question_ids(tok, question: str, options: list[str]) -> tuple[list[int], list[int]]:
    """Suffix ids for one question, and option-end indices relative to the suffix start."""
    check_question(question, options)
    ids = ids_of(tok, SEG_QUESTION.format(question=question))
    ends = []
    for i, opt in enumerate(options):
        if i:
            ids += ids_of(tok, SEP)
        ids += ids_of(tok, " " + opt)
        ends.append(len(ids) - 1)
    return ids, ends


def encode(tok, text: str, question: str, options: list[str]) -> Encoded:
    prefix = ids_of(tok, SEG_TEXT) + text_ids(tok, text)
    suffix, ends = question_ids(tok, question, options)
    return Encoded(prefix + suffix, len(prefix), [len(prefix) + e for e in ends])
