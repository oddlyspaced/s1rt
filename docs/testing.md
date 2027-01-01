# Test and measure the two reference models

This guide gives the commands for the two models that s1rt is tested with.

| | SmolLM2-135M | Qwen3-0.6B |
|---|---|---|
| Hugging Face id | `HuggingFaceTB/SmolLM2-135M` | `Qwen/Qwen3-0.6B-Base` |
| Type | Llama | Qwen3: queries and keys have a norm |
| Parameters, layers, hidden size | 135M, 30, 576 | 596M, 28, 1024 |
| Download | 270 MB | 1.2 GB |
| `model-q8.s1rt` | 151 MB | 671 MB |
| `model-q8_0.gguf`, for llama.cpp | 145 MB | 639 MB |
| Licence of the model | Apache 2.0 | Apache 2.0 |

Start with SmolLM2-135M, because each step is faster. Use Qwen3-0.6B to test the Qwen3 type and a larger model.

**Before you start:** build the code and install the Python tools. The [README](../README.md#try-it) gives the commands. Run all the commands below from the root of the repository, with the Python environment active.

## SmolLM2-135M

1. Convert the model:

   ```sh
   (cd python && python -m s1rt.convert --model HuggingFaceTB/SmolLM2-135M --out ../models/smollm2-135m --baseline)
   ```

2. Compare the answers with PyTorch:

   ```sh
   (cd python && python -m s1rt.check --dir ../models/smollm2-135m --cli ../build/s1cli)
   ```

   Expected result:

   ```
   s1rt       free questions, 120 cases: mean difference 0.0057, largest 0.0428, other top answer 0.0%
   llama.cpp  free questions, 120 cases: mean difference 0.0063, largest 0.0510, other top answer 0.0%
   s1rt       fixed outputs, 24 texts: mean difference 0.0098, largest 0.0306, other top answer 0.0%
   ...
   PASS
   ```

3. Run the tests on s1rt, then on llama.cpp:

   ```sh
   S1_TEST_MODEL_DIR=$PWD/models/smollm2-135m S1_TEST_GGUF=model-q8.s1rt   ./build/s1_tests
   S1_TEST_MODEL_DIR=$PWD/models/smollm2-135m S1_TEST_GGUF=model-q8_0.gguf ./build/s1_tests
   ```

4. Measure the speed of the two engines:

   ```sh
   ./build/s1cli bench --model models/smollm2-135m/model-q8.s1rt   --scorer models/smollm2-135m/scorer.bin --out smollm2_s1rt.json
   ./build/s1cli bench --model models/smollm2-135m/model-q8_0.gguf --scorer models/smollm2-135m/scorer.bin --out smollm2_llamacpp.json
   ```

5. Run the typing example:

   ```sh
   ./build/typing models/smollm2-135m "My order never came and nobody answers the phone."
   ```

## Qwen3-0.6B

1. Convert the model:

   ```sh
   (cd python && python -m s1rt.convert --model Qwen/Qwen3-0.6B-Base --out ../models/qwen3-0.6b --baseline)
   ```

2. Compare the answers with PyTorch:

   ```sh
   (cd python && python -m s1rt.check --dir ../models/qwen3-0.6b --cli ../build/s1cli)
   ```

   Expected result:

   ```
   s1rt       free questions, 120 cases: mean difference 0.0114, largest 0.0546, other top answer 0.8%
   llama.cpp  free questions, 120 cases: mean difference 0.0119, largest 0.1256, other top answer 5.0%
   s1rt       fixed outputs, 24 texts: mean difference 0.0094, largest 0.0333, other top answer 0.0%
   ...
   PASS
   ```

3. Run the tests on s1rt, then on llama.cpp:

   ```sh
   S1_TEST_MODEL_DIR=$PWD/models/qwen3-0.6b S1_TEST_GGUF=model-q8.s1rt   ./build/s1_tests
   S1_TEST_MODEL_DIR=$PWD/models/qwen3-0.6b S1_TEST_GGUF=model-q8_0.gguf ./build/s1_tests
   ```

   The test "tokenizer parity with Python fixtures" is skipped, because its token ids are for SmolLM2. Each run takes about 20 seconds on a MacBook M5.

4. Measure the speed of the two engines:

   ```sh
   ./build/s1cli bench --model models/qwen3-0.6b/model-q8.s1rt   --scorer models/qwen3-0.6b/scorer.bin --out qwen3_s1rt.json
   ./build/s1cli bench --model models/qwen3-0.6b/model-q8_0.gguf --scorer models/qwen3-0.6b/scorer.bin --out qwen3_llamacpp.json
   ```

5. Run the typing example:

   ```sh
   ./build/typing models/qwen3-0.6b "My order never came and nobody answers the phone."
   ```

## What the results mean

- **`check`:** the reference is the same model in PyTorch with 32-bit floats. The command fails if the mean difference in probability is 0.02 or more. A small difference is normal, because the weights have 8 bits. Your last digits can be different on another CPU.
- **`s1_tests`:** these tests compare the engine with itself and with PyTorch. For example, a text that you type letter by letter must give the same result as the full text.
- **`bench`:** the scorer has random weights. This does not change the speed, but the answers have no meaning.
- **`typing`:** the answers come from the unmodified model, with no training. They are only approximate.

## Options of `bench`

| Option | Default | Meaning |
|---|---|---|
| `--threads N` | 4 | CPU threads |
| `--runs N` | 50 | measured runs for each case, after 5 warm-up runs |
| `--device NAME` | `mac` | a label for the result file |

Close other programs first. Run one benchmark at a time, repeat it, and let the computer become cool between the runs. A warm laptop was up to 40% slower in my tests. The [README](../README.md#benchmarks) has my results.

| Case in the result file | Meaning |
|---|---|
| `full_<T>tok_<Q>q` | a new text of about T tokens, with Q questions |
| `append_60tok_5q` | 3 tokens added to a 60-token text, with 5 questions: a typing update |
| `new_question_60tok` | one new question about a 60-token text that the engine already read |

## On an Android phone

Build `s1cli` for Android first. The [README](../README.md#android) gives the commands. Then, for SmolLM2-135M:

```sh
adb shell mkdir -p /data/local/tmp/s1rt
adb push build-android/s1cli models/smollm2-135m /data/local/tmp/s1rt/
adb shell "cd /data/local/tmp/s1rt && chmod +x s1cli && ./s1cli bench --model smollm2-135m/model-q8.s1rt --scorer smollm2-135m/scorer.bin --out out.json --runs 20"
```

For Qwen3-0.6B, use `qwen3-0.6b` and not `smollm2-135m`.

The phone becomes warm during a long run, and then it is slower. Let it become cool between the runs.
