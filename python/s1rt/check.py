"""Compare the C++ engine with PyTorch on a converted model. Exit code 1 if the answers differ too much.

    python -m s1rt.check --dir ../models/smollm2-135m --cli ../build/s1cli
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MAX_MEAN_DIFF = 0.02  # of a probability


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cli", required=True)
    a = ap.parse_args(argv)
    d, ok = Path(a.dir), True
    with tempfile.TemporaryDirectory() as tmp:
        def cli(cmd, model, head, *args):
            out = Path(tmp) / "out.json"
            subprocess.run([a.cli, cmd, "--model", d / model, "--scorer", d / head, "--out", out, *args], check=True, stdout=subprocess.DEVNULL)
            return json.loads(out.read_text())

        for name, model in (("s1rt", "model-q8.s1rt"), ("llama.cpp", "model-q8_0.gguf")):
            if (d / model).exists():
                r = cli("parity", model, "scorer.bin", "--ref", d / "reference.jsonl")
                ok &= r["mean_abs_diff"] < MAX_MEAN_DIFF
                print(f"{name:9}  free questions, {r['n']} cases: mean difference {r['mean_abs_diff']:.4f}, "
                      f"largest {r['max_abs_diff']:.4f}, other top answer {r['changed_top_share']:.1%}")
        if (d / "words.jsonl").exists():
            ref = [json.loads(x) for x in (d / "words.jsonl").read_text().splitlines()]
            got = softmax(np.array(cli("fixed", "model-q8.s1rt", "words.bin", "--texts", d / "words.jsonl")["outputs"]))
            want = softmax(np.array([r["outputs"] for r in ref]))
            diff = np.abs(got - want)
            ok &= diff.mean() < MAX_MEAN_DIFF
            print(f"s1rt       fixed outputs, {len(ref)} texts: mean difference {diff.mean():.4f}, largest {diff.max():.4f}, "
                  f"other top answer {(got.argmax(1) != want.argmax(1)).mean():.1%}\n")
            for r, p in list(zip(ref, got))[:6]:
                print("  ", "  ".join(f"{w.strip()} {x:4.0%}" for w, x in zip(r["words"], p)), " ", r["text"])
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
