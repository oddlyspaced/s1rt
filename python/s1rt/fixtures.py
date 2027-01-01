"""Write tests/fixtures/format_cases.json: token ids that the C++ engine must reproduce.

    python -m s1rt.fixtures --out ../tests/fixtures/format_cases.json
"""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from s1rt.format import encode
from s1rt.samples import QUESTIONS, TOKENIZER_TEXTS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    questions = [(q, o) for q, o, _ in QUESTIONS] + [("Which fits best?", ["food | delivery", "app bug", "other"])]
    cases = []
    for i, text in enumerate(TOKENIZER_TEXTS):
        for q, o in questions if i < 2 else [questions[i % len(questions)]]:
            e = encode(tok, text, q, o)
            cases.append({"text": text, "question": q, "options": o, "ids": e.ids, "n_text": e.n_text, "option_ends": e.option_ends})
    Path(a.out).write_text(json.dumps(cases, ensure_ascii=False, indent=None, separators=(",", ":")).replace('},{"text"', '},\n{"text"') + "\n")
    print(len(cases), "cases")
