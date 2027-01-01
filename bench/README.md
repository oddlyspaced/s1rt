# Measurements

`mac-m5` has the result files of `s1cli bench` on a MacBook with an M5 (4 threads, CPU only, on battery). The names are `<model>_<engine>_<round>.json`.

The table shows the median time in milliseconds of the fastest of five rounds for each engine:

| Case | SmolLM2 llama.cpp | SmolLM2 s1rt | Ratio | Qwen3 llama.cpp | Qwen3 s1rt | Ratio |
|---|---|---|---|---|---|---|
| `full_20tok_1q` | 22 | **13** | 1.7× | 57 | **36** | 1.6× |
| `full_20tok_5q` | 69 | **45** | 1.5× | 162 | **115** | 1.4× |
| `full_20tok_10q` | 170 | **82** | 2.1× | 283 | **205** | 1.4× |
| `full_60tok_1q` | 43 | **27** | 1.6× | 109 | **76** | 1.4× |
| `full_60tok_5q` | 93 | **64** | 1.5× | 219 | **166** | 1.3× |
| `full_60tok_10q` | 195 | **105** | 1.9× | 422 | **265** | 1.6× |
| `full_150tok_1q` | 86 | **65** | 1.3× | 222 | **181** | 1.2× |
| `full_150tok_5q` | 161 | **111** | 1.4× | 379 | **290** | 1.3× |
| `full_150tok_10q` | 241 | **164** | 1.5× | 543 | **411** | 1.3× |
| `append_60tok_5q` | 67 | **46** | 1.4× | 153 | **118** | 1.3× |
| `new_question_60tok` | 13 | **9** | 1.4× | 30 | **22** | 1.4× |

- `full_<T>tok_<Q>q`: a new text of about T tokens, with Q questions.
- `append_60tok_5q`: 3 tokens added to a 60-token text, with 5 questions.
- `new_question_60tok`: one new question about a text that the engine already read.

**Heat changes the results.** Rounds 1 and 2 of Qwen3 ran with no breaks, and some cases took 40% longer than in rounds 3 and 4, which had breaks of 12 seconds. The ratio for `append_60tok_5q` was between 1.3 and 1.7 in the five rounds. The table uses the fastest round of each engine, which gives 1.3.

The `s1rt-tail` and `s1rt-readout` files are for the other two question layouts, with two rounds each.
