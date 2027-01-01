"""Convert a Llama or Qwen3 backbone from Hugging Face for s1rt.

    python -m s1rt.convert --model HuggingFaceTB/SmolLM2-135M --out models/smollm2-135m --baseline

Writes: model-q8.s1rt (weights), vocab.gguf (tokenizer), scorer.bin (UNTRAINED option scorer), words.bin (fixed outputs
from the model's own vocabulary), words.txt (their names), reference.jsonl and words.jsonl (the same answers from PyTorch),
and with --baseline model-q8_0.gguf, the same weights for llama.cpp.

The fixed outputs compare how well each word continues the text and a sentence. To change them:

    python -m s1rt.convert --model ... --out ... --prompt "This message is about" --words food delivery payment

The scorer has random weights. It is for speed and correctness checks only: its answers have no meaning. To get useful
answers, train a scorer or fixed outputs on the final states, then write them with s1rt.files.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from s1rt.files import ARCH, check_supported, write_heads, write_model, write_scorer
from s1rt.format import SEG_TEXT, ids_of, text_ids
from s1rt.reference import option_states
from s1rt.samples import QUESTIONS, TEXTS

LLAMA = Path(__file__).resolve().parents[2] / "third_party" / "llama.cpp"
PROMPT, WORDS = "The writer of this message is", ["happy", "angry", "confused"]
MAX_WORDS = 32  # as in examples/typing.c
INNER = 256
SPREAD = 2.0  # standard deviation of the untrained scores: large enough for clear differences between options


def rms_norm(x, eps=1e-6):
    return x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()


def word_ids(tok, words: list[str]) -> list[int]:
    """The token of each word when it is the next word of a sentence. Raises ValueError for words that cannot be compared."""
    words = [w.strip() for w in words]
    if not 2 <= len(words) <= MAX_WORDS:
        raise ValueError(f"give 2 to {MAX_WORDS} words")
    if "" in words:
        raise ValueError("a word is empty")
    if len(set(words)) < len(words):
        raise ValueError("a word is there two times")
    ids = [ids_of(tok, " " + w) for w in words]
    long = [f"{w} ({' + '.join(tok.decode(i).strip() for i in t)})" for w, t in zip(words, ids) if len(t) > 1]
    if long:
        raise ValueError(f"this model splits these words into parts, and only the first part would count: {', '.join(long)}. Use other words")
    return [t[0] for t in ids]


def to_gguf(model_dir: str, out: Path, *extra: str) -> None:
    r = subprocess.run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), model_dir, "--outfile", str(out), *extra],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"the GGUF converter of llama.cpp failed:\n{r.stderr[-3000:]}")


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id or a local directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=list(ARCH), default="joint", help="which question tokens read the text (default: all)")
    ap.add_argument("--baseline", action="store_true", help="also write model-q8_0.gguf for llama.cpp (joint only)")
    ap.add_argument("--prompt", default=PROMPT, help="the sentence that the words continue (default: %(default)s)")
    ap.add_argument("--words", nargs="+", default=WORDS, help="the fixed outputs, one token each (default: happy angry confused)")
    a = ap.parse_args(argv)
    marker, words = "\n" + a.prompt.strip(), [w.strip() for w in a.words]
    if not a.prompt.strip() or len(marker.encode()) > 256:
        ap.error("--prompt needs 1 to 255 bytes")
    if a.arch != "joint" and (a.prompt != PROMPT or a.words != WORDS):
        ap.error("--prompt and --words need the joint layout")
    if a.baseline and a.arch != "joint":
        ap.error("llama.cpp runs the joint layout only")
    if not (LLAMA / "convert_hf_to_gguf.py").exists():
        ap.error("llama.cpp is missing. Run: git submodule update --init --depth 1")
    out = Path(a.out)
    tok = AutoTokenizer.from_pretrained(a.model)
    try:
        ids = word_ids(tok, words) if a.arch == "joint" else []
    except ValueError as e:
        ap.error(f"--words: {e}")
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    bb = lm.model
    check_supported(bb)
    out.mkdir(parents=True, exist_ok=True)
    write_model(bb, out / "model-q8.s1rt", a.arch)
    with tempfile.TemporaryDirectory() as tmp:
        lm.save_pretrained(tmp), tok.save_pretrained(tmp)
        to_gguf(tmp, out / "vocab.gguf", "--vocab-only")
        if a.baseline:
            to_gguf(tmp, out / "model-q8_0.gguf", "--outtype", "q8_0")

    # Free questions, with an untrained scorer.
    rows = [(t, *q) for t in TEXTS for q in QUESTIONS]
    hs = [option_states(bb, tok, t, q, o, a.arch) for t, q, o, _ in rows]
    g, hidden = torch.Generator().manual_seed(0), bb.config.hidden_size
    w1, b1 = torch.randn(INNER, hidden, generator=g) / hidden ** 0.5, torch.zeros(INNER)
    w2 = torch.randn(INNER, generator=g) / INNER ** 0.5
    inner = lambda h: torch.nn.functional.silu(rms_norm(h) @ w1.T + b1)
    raw = inner(torch.cat(hs)) @ w2
    w2 = w2 * (SPREAD / raw.std())
    b2 = float(-raw.mean() * SPREAD / raw.std())
    write_scorer(out / "scorer.bin", torch.ones(hidden), w1, b1, w2, b2)
    with open(out / "reference.jsonl", "w") as f:
        for (t, q, o, kind), h in zip(rows, hs):
            p = torch.softmax(inner(h) @ w2 + b2, 0)
            f.write(json.dumps({"text": t, "question": q, "options": o, "qtype": kind, "probs": p.tolist()}, ensure_ascii=False) + "\n")

    # Fixed outputs: how well each word continues the text. They need no training, because the model's own vocabulary
    # gives the weights. The layout must be joint.
    if a.arch == "joint":
        ends = torch.stack([bb(input_ids=torch.tensor([ids_of(tok, SEG_TEXT) + text_ids(tok, t) + ids_of(tok, marker)])).last_hidden_state[0, -1]
                            for t in TEXTS])
        w = lm.get_output_embeddings().weight[ids] * ends.pow(2).mean(-1).sqrt().mean()  # undo the average of the norm
        write_heads(out / "words.bin", marker, w, torch.zeros(len(ids)))
        (out / "words.txt").write_text("".join(w + "\n" for w in words))
        with open(out / "words.jsonl", "w") as f:
            for t, h in zip(TEXTS, ends):
                f.write(json.dumps({"text": t, "words": words, "outputs": (rms_norm(h) @ w.T).tolist()}, ensure_ascii=False) + "\n")
    print({p.name: p.stat().st_size for p in sorted(out.iterdir())})


if __name__ == "__main__":
    main()
