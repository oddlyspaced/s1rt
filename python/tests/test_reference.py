import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaModel

from s1rt.format import encode
from s1rt.reference import live_tokens, states

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
Q, OPTS = "What is this text mostly about?", ["fast food", "price", "staff behaviour", "app"]
torch.manual_seed(0)
bb = LlamaModel(LlamaConfig(vocab_size=49152, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2)).eval()


def question_states(text, arch):
    e = encode(tok, text, Q, OPTS)
    live = live_tokens(tok, e, OPTS, arch)
    return states(bb, e.ids, e.n_text, live, arch)[e.n_text:], [i - e.n_text for i in live]


def test_only_live_question_tokens_depend_on_the_text():
    for arch in ("readout", "tail"):
        a, live = question_states("great", arch)
        b, _ = question_states("terrible service, never again", arch)
        body = [i for i in range(len(a)) if i not in live]
        assert body and torch.allclose(a[body], b[body], atol=1e-5)
        assert (a[live] - b[live]).abs().amax(-1).min() > 1e-4


def test_tail_starts_at_the_options_marker():
    e = encode(tok, "great", Q, OPTS)
    assert tok.decode(e.ids[live_tokens(tok, e, OPTS, "tail")[0]:]) == "[OPTIONS] fast food | price | staff behaviour | app"
