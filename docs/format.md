# File formats

All numbers are little-endian. `f32` is a 32-bit float, `u32` an unsigned 32-bit integer and `i8` a signed 8-bit integer.

## Model: `model-q8.s1rt`

Each block starts at a multiple of 64 bytes. The space before it contains zeros.

**Header block, 56 bytes:**

| Field | Type | Meaning |
|---|---|---|
| magic | 4 bytes | `S1RT` |
| version | u32 | 1 |
| arch | u32 | 0 = joint, 1 = readout, 2 = tail |
| n_layer, hidden, ffn | u32 × 3 | layers, hidden size, MLP size |
| n_head, n_kv, head_dim | u32 × 3 | attention heads, key/value heads, size of one head |
| vocab | u32 | rows of the embedding |
| qk_norm | u32 | 1 if queries and keys have a norm (Qwen3) |
| question_pos | u32 | first position of a question; 0 for joint |
| norm_eps, rope_theta | f32 × 2 | |

**Tensors, in this order:**

1. Embedding (matrix, `vocab` × `hidden`).
2. For each layer: attention norm, Q, K, V, [Q norm, K norm], O, MLP norm, gate, up, down. The norms in brackets exist only if `qk_norm` is 1.
3. Final norm.

A norm is one block of `f32`. A matrix with `out` rows and `in` columns is two blocks:

1. Scales: `f32[out][in / 32]`.
2. Weights: `i8[out][in]`. The value of a weight is `weight × scale` of its group of 32.

**Limits:** `hidden`, `ffn` and `n_head × head_dim` must be multiples of 32, and `head_dim` a multiple of 16. Biases, rotary scaling and sliding-window attention are not supported. The converter rejects such models.

## Tokenizer: `vocab.gguf`

A GGUF file with the vocabulary only, from `convert_hf_to_gguf.py --vocab-only` of llama.cpp.

## Option scorer: `scorer.bin` with the magic `S1SC`

For free questions. The engine reads the final state of the last token of each option: RMSNorm → Linear(hidden, inner) → SiLU → Linear(inner, 1). A softmax over the options of one question gives the probabilities.

| Field | Type | Meaning |
|---|---|---|
| magic | 4 bytes | `S1SC` |
| version | u32 | 1, 2 or 3 |
| hidden, inner | u32 × 2 | |
| split | u32 | versions 2 and 3: layers in a separate lower file; 0 = none |
| eps | f32 | of the RMSNorm |
| T | f32 × 3 | temperatures for choice, boolean and score questions |
| yes_shift | f32 | version 3: added to "yes" in plain yes/no questions |
| norm, w1, b1, w2, b2 | f32 | `[hidden]`, `[inner][hidden]`, `[inner]`, `[inner]`, one value |

The fields follow each other with no space between them. `write_scorer` writes version 1.

## Fixed outputs: a file with the magic `S1HD`

The engine adds a short marker after the text and reads the final state of its last token: RMSNorm → Linear(hidden, n_out). The results are raw outputs; the caller applies a sigmoid or a softmax.

| Field | Type | Meaning |
|---|---|---|
| magic | 4 bytes | `S1HD` |
| version | u32 | 1 |
| hidden, n_out, marker_bytes | u32 × 3 | |
| eps | f32 | of the RMSNorm |
| marker | bytes | UTF-8 |
| norm, w, b | f32 | `[hidden]`, `[n_out][hidden]`, `[n_out]` |

## Input

Each part is tokenized separately, with no special tokens, and then the token ids are joined:

```
"[TEXT] "  text  "\n[QUESTION] " question "\n[OPTIONS]"  " " option  " |"  " " option ...
"[TEXT] "  text  marker                                            (fixed outputs)
```

The engine keeps the last 384 tokens of the text. In a joint model, a question starts at the position after the text. In a tail or readout model, it starts at `question_pos`, so its cached keys stay valid when the text grows.
