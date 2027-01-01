"""Writers for the files that the engine loads. docs/format.md describes the layouts."""
import struct
from pathlib import Path

import numpy as np

BLOCK = 32  # values per scale
ARCH = {"joint": 0, "readout": 1, "tail": 2}
QUESTION_POS = 400  # first position of a question in a readout or tail model: after the longest text


def array(t) -> np.ndarray:
    return t.detach().cpu().float().numpy().astype("<f4") if hasattr(t, "detach") else np.asarray(t, dtype="<f4")


def quantize(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed 8-bit weights with one scale per 32 values of a row, the same rule as GGUF Q8_0."""
    out, n = w.shape
    if n % BLOCK:
        raise ValueError(f"the row length {n} is not a multiple of {BLOCK}")
    b = w.reshape(out, n // BLOCK, BLOCK)
    s = np.abs(b).max(-1) / 127.0
    q = np.rint(b / np.where(s == 0, 1, s)[..., None]).astype(np.int8)
    return s.astype("<f4"), q.reshape(out, n)


def head_dim(c) -> int:
    return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


def check_supported(backbone) -> None:
    """Raise ValueError if the runtime cannot run this model correctly."""
    c = backbone.config
    problems = []
    if c.model_type not in ("llama", "qwen3"):
        problems.append(f"model type {c.model_type!r}; only 'llama' and 'qwen3' are supported")
    else:
        a, m = backbone.layers[0].self_attn, backbone.layers[0].mlp
        if any(p.bias is not None for p in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj)):
            problems.append("bias terms in attention or MLP")
        if c.hidden_act != "silu":
            problems.append(f"activation {c.hidden_act!r}")
        rope = getattr(c, "rope_parameters", None) or {}
        if rope.get("rope_type", "default") != "default":
            problems.append(f"rotary scaling {rope['rope_type']!r}")
        if getattr(c, "use_sliding_window", False):
            problems.append("sliding-window attention")
        for name, n, by in (("hidden size", c.hidden_size, BLOCK), ("MLP size", c.intermediate_size, BLOCK),
                            ("head size", head_dim(c), 16), ("attention width", head_dim(c) * c.num_attention_heads, BLOCK)):
            if n % by:
                problems.append(f"{name} {n} is not a multiple of {by}")
    if problems:
        raise ValueError("s1rt cannot run this model: " + "; ".join(problems))


def write_model(backbone, path: Path, arch: str = "joint") -> None:
    """Write a Llama or Qwen3 backbone (no LM head) as an 8-bit .s1rt file."""
    check_supported(backbone)
    c = backbone.config
    qk_norm = hasattr(backbone.layers[0].self_attn, "q_norm")
    with open(path, "wb") as f:
        def put(b: bytes):
            f.write(b"\0" * (-f.tell() % 64))
            f.write(b)

        def vec(t):
            put(array(t).tobytes())

        def mat(t):
            for a in quantize(array(t)):
                put(a.tobytes())

        put(b"S1RT" + struct.pack("<11I2f", 1, ARCH[arch], c.num_hidden_layers, c.hidden_size, c.intermediate_size,
                                  c.num_attention_heads, c.num_key_value_heads, head_dim(c), c.vocab_size, int(qk_norm),
                                  0 if arch == "joint" else QUESTION_POS, c.rms_norm_eps, c.rope_parameters["rope_theta"]))
        mat(backbone.embed_tokens.weight)
        for layer in backbone.layers:
            a, m = layer.self_attn, layer.mlp
            vec(layer.input_layernorm.weight)
            for p in (a.q_proj, a.k_proj, a.v_proj):
                mat(p.weight)
            if qk_norm:
                vec(a.q_norm.weight), vec(a.k_norm.weight)
            mat(a.o_proj.weight)
            vec(layer.post_attention_layernorm.weight)
            for p in (m.gate_proj, m.up_proj, m.down_proj):
                mat(p.weight)
        vec(backbone.norm.weight)


def write_scorer(path: Path, norm, w1, b1, w2, b2: float, T=(1.0, 1.0, 1.0), eps: float = 1e-6) -> None:
    """Option scorer: RMSNorm(hidden) -> Linear(hidden, inner) -> SiLU -> Linear(inner, 1).

    norm [hidden], w1 [inner][hidden], b1 [inner], w2 [inner]. T: temperatures for choice, boolean and score questions.
    """
    w1 = array(w1)
    inner, hidden = w1.shape
    with open(path, "wb") as f:
        f.write(b"S1SC" + struct.pack("<3I", 1, hidden, inner) + struct.pack("<4f", eps, *T))
        for t, n in ((norm, hidden), (w1, inner * hidden), (b1, inner), (w2, inner), ([b2], 1)):
            t = array(t).reshape(-1)
            if t.size != n:
                raise ValueError(f"expected {n} values, got {t.size}")
            f.write(t.tobytes())


def write_heads(path: Path, marker: str, w, b, norm=None, eps: float = 1e-6) -> None:
    """Fixed outputs: RMSNorm(hidden) -> Linear(hidden, n_out), read from the last token of `marker` after the text."""
    w = array(w)
    n_out, hidden = w.shape
    norm = np.ones(hidden, dtype="<f4") if norm is None else array(norm)
    b, m = array(b), marker.encode()
    if norm.shape != (hidden,) or b.shape != (n_out,) or not 0 < len(m) <= 256:
        raise ValueError("wrong shape, or a marker that is not 1 to 256 bytes")
    with open(path, "wb") as f:
        f.write(b"S1HD" + struct.pack("<4If", 1, hidden, n_out, len(m), eps) + m)
        for t in (norm, w, b):
            f.write(t.tobytes())
