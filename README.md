# s1rt

A small C++ runtime that **reads** text with a language model and answers questions about it with probabilities. It does not generate text.

It is for one job: to analyze a text on a phone CPU while a person types it. It keeps the results for the words that did not change, and it calculates only the new ones.

```
$ ./build/typing models/smollm2-135m "My order never came and nobody answers the phone."
  3.7 ms  happy  48%  angry  25%  confused  27%  My
  2.6 ms  happy  72%  angry  13%  confused  15%  My order
  ...
  2.7 ms  happy  42%  angry  35%  confused  23%  My order never came and nobody answers the
  3.5 ms  happy  23%  angry  39%  confused  37%  My order never came and nobody answers the phone.
```

This example runs on a laptop with the public [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) model and no training, so its answers are only approximate.

**Status:** research code. It runs in an Android test app, but the file formats and the API can change.

## What it does

- **Models:** Llama-type and Qwen3-type models, converted from Hugging Face to 8 bits. Tested with SmolLM2-135M and Qwen3-0.6B.
- **CPU:** 64-bit ARM with the dot-product instructions (ARMv8.2 or later). It uses the i8mm instructions if the CPU has them. It does not run on x86.
- **Free questions:** up to 16 questions for each text, with 2 to 10 options each. This needs a trained scorer.
- **Fixed outputs:** one set of outputs for each text, for a model that does one job.
- **Size:** the runtime in [`src/rt`](src/rt) is about 700 lines and has no dependencies. The engine around it uses [llama.cpp](https://github.com/ggml-org/llama.cpp) for the tokenizer, and as the baseline for comparisons.

**No trained weights are included.** The data that I used for my own models does not allow it. The converter writes a scorer with random weights, for speed and correctness checks only.

## Try it

You need CMake, a C++17 compiler and Python 3.10 or later. The model download is about 270 MB.

1. Get the code and build it:

   ```sh
   git clone https://github.com/oddlyspaced/s1rt && cd s1rt
   git submodule update --init --depth 1
   cmake -B build && cmake --build build -j
   ```

2. Convert the public model:

   ```sh
   cd python
   python3 -m venv .venv && . .venv/bin/activate
   pip install -e .
   python -m s1rt.convert --model HuggingFaceTB/SmolLM2-135M --out ../models/smollm2-135m --baseline
   ```

3. Compare the answers with PyTorch. The last line must be `PASS`:

   ```sh
   python -m s1rt.check --dir ../models/smollm2-135m --cli ../build/s1cli
   cd ..
   ```

4. Run the example, then measure the speed of the two engines:

   ```sh
   ./build/typing models/smollm2-135m "Thanks, the new battery works perfectly!"
   ./build/s1cli bench --model models/smollm2-135m/model-q8.s1rt   --scorer models/smollm2-135m/scorer.bin --out s1rt.json
   ./build/s1cli bench --model models/smollm2-135m/model-q8_0.gguf --scorer models/smollm2-135m/scorer.bin --out llamacpp.json
   ```

**To test with Qwen3-0.6B,** use the commands in [`docs/testing.md`](docs/testing.md). It has the full set for both models, with the expected results.

## Benchmarks

Each number is the median time in milliseconds, so lower is better. Both engines run on the CPU with 4 threads and 8-bit weights.

**MacBook, M5:**

| Case | SmolLM2 llama.cpp | SmolLM2 s1rt | Ratio | Qwen3 llama.cpp | Qwen3 s1rt | Ratio |
|---|---|---|---|---|---|---|
| **Typing update:** 3 tokens added to a 60-token text, 5 questions | 67 | **46** | 1.4× | 153 | **118** | 1.3× |
| New 60-token text, 1 question | 43 | **27** | 1.6× | 109 | **76** | 1.4× |
| New 60-token text, 5 questions | 93 | **64** | 1.5× | 219 | **166** | 1.3× |
| New 150-token text, 10 questions | 241 | **164** | 1.5× | 543 | **411** | 1.3× |
| New question, same text | 13 | **9** | 1.4× | 30 | **22** | 1.4× |

**Nothing Phone (3), Snapdragon 8s Gen 4:**

| Case | SmolLM2 llama.cpp | SmolLM2 s1rt | Ratio | Qwen3 llama.cpp | Qwen3 s1rt | Ratio |
|---|---|---|---|---|---|---|
| **Typing update:** 3 tokens added to a 60-token text, 5 questions | 162 | **79** | 2.0× | 462 | **252** | 1.8× |
| New 60-token text, 5 questions | 228 | **103** | 2.2× | 671 | **346** | 1.9× |
| New question, same text | 37 | **16** | 2.3× | 92 | **49** | 1.9× |

**Peak memory of the process:**

| Device | SmolLM2 llama.cpp | SmolLM2 s1rt | Qwen3 llama.cpp | Qwen3 s1rt |
|---|---|---|---|---|
| MacBook, M5 | 368 MB | **231 MB** | 1538 MB | **926 MB** |
| Nothing Phone (3) | 361 MB | **227 MB** | 1,521 MB | **896 MB** |

How to read these numbers:

- **This is one workload.** The result does not show that s1rt is faster than llama.cpp for other work. llama.cpp generates text, supports many more models and runs on many more types of hardware.
- **llama.cpp settings:** commit `50283ac`, CPU only, Q8_0, flash attention off. With flash attention on, the answers depended on how the text was typed. On the phone, a build with i8mm was not faster for SmolLM2 (151 ms against 149 ms in the same session). I did not test the KleidiAI build.
- **Mac:** the fastest of five rounds for each engine, because a warm laptop was up to 40% slower. [`bench`](bench) has all the rounds and all the cases.
- **Phone:** one round for each number, so small differences have no meaning. The two SmolLM2 runs were in the same session, and the two Qwen3 runs were about 30 minutes apart. The phone models were trained versions with the same shape, which are not in this repository.
- **Memory:** llama.cpp maps its model file into memory. The system can take back a part of that memory when other apps need it.

[`docs/testing.md`](docs/testing.md) has the commands to repeat these tests with both models.

**Fixed outputs are much faster,** because there are no questions to read. On the same phone, a 16-layer version of SmolLM2 took about 6 ms for a new message and 3 ms for an added word.

### Question layouts

With free questions, most of the time goes to the questions and not to the text. The converter has two more layouts (`--arch`) that let the engine keep a part of each question. This table shows a typing update with SmolLM2-135M:

| Layout | Question tokens that read the text | MacBook, M5 | Nothing Phone (3) |
|---|---|---|---|
| `joint` | all | 46 ms | 79 ms |
| `tail` | from the `[OPTIONS]` marker to the end | 21 ms | 34 ms |
| `readout` | only the last token of each option | 8 ms | 14 ms |

A model must be trained with its layout. In my tests, `tail` and `readout` had a good average score but failed on new yes/no questions, so my app uses `joint`.

## Accuracy

The reference is the same model in PyTorch with 32-bit floats. The check uses 24 texts with 5 questions each.

| Model | Engine | Mean difference in probability | Largest | Different top answer |
|---|---|---|---|---|
| SmolLM2-135M | s1rt | 0.006 | 0.043 | 0 of 120 |
| SmolLM2-135M | llama.cpp Q8_0 | 0.006 | 0.051 | 0 of 120 |
| Qwen3-0.6B | s1rt | 0.011 | 0.055 | 1 of 120 |
| Qwen3-0.6B | llama.cpp Q8_0 | 0.012 | 0.126 | 6 of 120 |

The scorer has random weights here, so these numbers show the calculation error and not the quality of the answers.

## Use it in your code

The API is plain C. See [`include/s1core.h`](include/s1core.h) and [`examples/typing.c`](examples/typing.c).

```c
s1_engine *e = s1_open("model-q8.s1rt", "scorer.bin", 4, 0);

const char *options[] = {"yes", "no"};
s1_question q = {"Is this a complaint?", options, 2, S1_BOOLEAN};
float p[S1_MAX_OPTIONS];

s1_set_text(e, "The soup was cold");                /* call this after each change */
if (s1_analyze(e, &q, 1, p, NULL) == S1_OK)
    printf("yes: %.0f%%\n", 100 * p[0]);

s1_close(e);
```

- `vocab.gguf` must be in the same directory as the `.s1rt` file.
- The engine uses the last 384 tokens of a longer text.
- Call one engine from one thread only.
- Load only model files that you trust. The loader checks the format, but it is not hardened against hostile files.

### Use your own model

1. Train a scorer or fixed outputs on the final states of a Llama or Qwen3 model. Use the input format in [`python/s1rt/format.py`](python/s1rt/format.py).
2. Write the weights with `write_model`, and the outputs with `write_scorer` or `write_heads`, from [`python/s1rt/files.py`](python/s1rt/files.py).

[`docs/format.md`](docs/format.md) describes the files.

### Android

```sh
cmake -B build-android -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
cmake --build build-android --target s1cli -j
```

Copy `s1cli` and a model directory to `/data/local/tmp` with `adb push`, then run the same `bench` command there.

## How it works

- **One pass for each update.** New text tokens and question tokens go through the layers together.
- **Cached keys and values.** The text has one segment, and each question has one. When the text changes, the engine keeps the part before the change.
- **8-bit kernels.** Weights and activations are signed 8-bit numbers with one scale for each 32 values, the same rule as Q8_0 in GGUF. Weights are packed in groups of 8 rows. There is one kernel for dot-product and one for i8mm, and the CPU selects it when the model loads.
- **Threads that do not sleep during an update.** An update has about 300 very short parallel steps. The threads wait actively between the steps and sleep between the updates.

## Tests

```sh
S1_TEST_MODEL_DIR=$PWD/models/smollm2-135m S1_TEST_GGUF=model-q8.s1rt ./build/s1_tests
cd python && pip install pytest && python -m pytest
```

These commands use SmolLM2-135M. [`docs/testing.md`](docs/testing.md) also has the commands for Qwen3-0.6B. Without `S1_TEST_MODEL_DIR`, the tests that need a model do nothing. To find memory or thread errors, build with `-DS1_SANITIZE=address,undefined` or `-DS1_SANITIZE=thread`.

## Licence

MIT. [llama.cpp](https://github.com/ggml-org/llama.cpp) (submodule) and [doctest](https://github.com/doctest/doctest) (`tests/doctest.h`) are also MIT. The models that you convert keep their own licences.
