"""The same model in PyTorch, in 32-bit floats. It is the reference for the C++ engine."""
import torch

from s1rt.files import QUESTION_POS
from s1rt.format import SEP, encode, ids_of


def live_tokens(tok, e, options: list[str], arch: str) -> list[int]:
    """Question tokens that see the text. The other question tokens see only each other, so they can be cached."""
    if arch == "joint":
        return list(range(e.n_text, len(e.ids)))
    if arch == "readout":  # the last token of each option
        return e.option_ends
    options_len = sum(len(ids_of(tok, " " + o)) for o in options) + (len(options) - 1) * len(ids_of(tok, SEP))
    return list(range(len(e.ids) - options_len - len(ids_of(tok, "[OPTIONS]")), len(e.ids)))  # tail


@torch.no_grad()
def states(backbone, ids: list[int], n_text: int, live: list[int], arch: str) -> torch.Tensor:
    """Final state of every token."""
    x = torch.tensor([ids])
    if arch == "joint":
        return backbone(input_ids=x).last_hidden_state[0]
    i = torch.arange(len(ids))
    text = i < n_text
    is_live = torch.zeros(len(ids), dtype=torch.bool)
    is_live[live] = True
    body = ~text & ~is_live
    see = text[:, None] & text[None] | body[:, None] & body[None] | is_live[:, None]
    mask = (see & (i[None] <= i[:, None]))[None, None]
    pos = torch.where(text, i, QUESTION_POS + i - n_text)[None]
    h = backbone.embed_tokens(x)
    rope = backbone.rotary_emb(h, pos)
    for layer in backbone.layers:
        h = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=rope)
    return backbone.norm(h)[0]


def option_states(backbone, tok, text: str, question: str, options: list[str], arch: str) -> torch.Tensor:
    e = encode(tok, text, question, options)
    return states(backbone, e.ids, e.n_text, live_tokens(tok, e, options, arch), arch)[e.option_ends]
