import struct

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaModel, Qwen3Config, Qwen3Model

from s1rt.files import check_supported, quantize, write_heads, write_model, write_scorer

SMALL = dict(vocab_size=100, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)


def llama(**kw):
    torch.manual_seed(0)
    return LlamaModel(LlamaConfig(**{**SMALL, **kw}))


def test_quantize_error_is_at_most_half_a_step_and_zero_rows_stay_zero():
    w = np.random.default_rng(0).normal(size=(5, 96)).astype("f4")
    w[2] = 0
    s, q = quantize(w)
    assert s.shape == (5, 3) and q.dtype == np.int8 and np.abs(q.astype(int)).max() == 127
    assert (np.abs(q * np.repeat(s, 32, axis=1) - w) <= np.repeat(s, 32, axis=1) * 0.501).all()
    assert (q[2] == 0).all()


def test_quantize_rejects_a_row_length_that_the_kernels_cannot_read():
    with pytest.raises(ValueError, match="multiple of 32"):
        quantize(np.zeros((2, 40), "f4"))


@pytest.mark.parametrize("qk_norm", [0, 1])
def test_model_file_has_the_documented_header_and_size(tmp_path, qk_norm):
    bb = Qwen3Model(Qwen3Config(**SMALL, head_dim=16)) if qk_norm else llama()
    write_model(bb, tmp_path / "m.s1rt", "tail")
    b = (tmp_path / "m.s1rt").read_bytes()
    assert b[:4] == b"S1RT"
    h = struct.unpack_from("<11I2f", b, 4)
    assert h[:11] == (1, 2, 2, 64, 96, 4, 2, 16, 100, qk_norm, 400)
    at = 56

    def skip(n):
        nonlocal at
        at = (at + 63) // 64 * 64 + n

    def mat(out, n):
        skip(out * n // 32 * 4), skip(out * n)

    mat(100, 64)
    for _ in range(2):
        skip(256), mat(64, 64), mat(32, 64), mat(32, 64)
        if qk_norm:
            skip(64), skip(64)
        mat(64, 64), skip(256), mat(96, 64), mat(96, 64), mat(64, 96)
    skip(256)
    assert len(b) == at


@pytest.mark.parametrize("change,message", [
    ({"attention_bias": True}, "bias"), ({"hidden_act": "gelu"}, "activation"), ({"intermediate_size": 100}, "MLP size"),
    ({"rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}}, "rotary scaling")])
def test_a_model_that_would_run_wrongly_is_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        check_supported(llama(**change))


def test_head_files_check_their_shapes(tmp_path):
    with pytest.raises(ValueError):
        write_heads(tmp_path / "h.bin", "", np.zeros((2, 64)), np.zeros(2))
    with pytest.raises(ValueError):
        write_scorer(tmp_path / "s.bin", np.ones(64), np.zeros((8, 64)), np.zeros(7), np.zeros(8), 0.0)
    write_heads(tmp_path / "h.bin", "\nA:", np.zeros((2, 64)), np.zeros(2))
    assert (tmp_path / "h.bin").stat().st_size == 4 + 20 + 3 + 4 * (64 + 128 + 2)
    write_scorer(tmp_path / "s.bin", np.ones(64), np.zeros((8, 64)), np.zeros(8), np.zeros(8), 0.0)
    assert (tmp_path / "s.bin").stat().st_size == 4 + 12 + 16 + 4 * (64 + 512 + 8 + 8 + 1)
