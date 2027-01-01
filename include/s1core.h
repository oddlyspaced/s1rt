/* s1core: reads a text once and answers questions about it with probabilities. It generates no text.
 * Plain C interface, for use from C, C++, JNI and Swift.
 *
 * Backends, by file name:
 *   model.s1rt  the s1rt runtime (src/rt). vocab.gguf must be in the same directory.
 *   model.gguf  llama.cpp, the baseline for comparisons. Free questions only.
 *
 * Usage:
 *   s1_engine *e = s1_open("model-q8.s1rt", "scorer.bin", 4, 0);
 *   s1_set_text(e, "the food was cold");          // keeps the text's memory state
 *   s1_analyze(e, questions, n_q, probs, &timing); // probs[q * S1_MAX_OPTIONS + j]
 *   s1_close(e);
 * Not thread-safe: call from one thread.
 */
#ifndef S1CORE_H
#define S1CORE_H

#ifdef __cplusplus
extern "C" {
#endif

#define S1_MAX_OPTIONS 10
#define S1_MAX_QUESTIONS 16
#define S1_TEXT_WINDOW 384

enum {
    S1_OK = 0,
    S1_ERR_EMPTY_TEXT = -1,
    S1_ERR_BAD_QUESTION = -2,
    S1_ERR_LOAD = -3,
    S1_ERR_DECODE = -4,
};

enum s1_qtype { S1_CHOICE = 0, S1_BOOLEAN = 1, S1_SCORE = 2 };

typedef struct s1_engine s1_engine;

typedef struct {
    const char *question;
    const char *const *options;
    int n_options;
    enum s1_qtype qtype;
} s1_question;

typedef struct {
    double text_ms;        /* last s1_set_text: time to update the text state */
    double questions_ms;   /* s1_analyze: time for the question batch + scorer */
    double total_ms;       /* text_ms + questions_ms */
    int new_text_tokens;   /* tokens decoded by the last s1_set_text */
    int kept_text_tokens;  /* text tokens in the window (<= S1_TEXT_WINDOW) */
    int question_tokens;   /* suffix tokens decoded by s1_analyze */
    int truncated;         /* 1 if the text was longer than the window */
} s1_timing;

/* scorer_path: a "S1SC" scorer file (free questions) or a "S1HD" head file (fixed outputs).
 * Returns NULL on failure. use_gpu: 1 = llama.cpp offloads all layers of a .gguf model; s1rt always uses the CPU.
 * A .gguf model can be split: with a version 2 scorer, "<dir>/lower-<name>.gguf" must be next to
 * "<dir>/model-<name>.gguf". The converter does not write split models. */
s1_engine *s1_open(const char *gguf_path, const char *scorer_path, int n_threads, int use_gpu);
void s1_close(s1_engine *e);

/* Update the text. Only tokens after the common prefix with the previous text are decoded.
 * Returns the number of decoded tokens (>= 0) or S1_ERR_DECODE. */
int s1_set_text(s1_engine *e, const char *utf8_text);

/* Answer n_q questions about the current text. Calibrated probabilities go to
 * out_probs[q * S1_MAX_OPTIONS + j]; unused slots are 0. t may be NULL. */
int s1_analyze(s1_engine *e, const s1_question *qs, int n_q, float *out_probs, s1_timing *t);

/* Models with fixed outputs (scorer_path is a "S1HD" head file): one short marker after the text gives all
 * outputs at once, and there are no free questions. Needs an .s1rt model.
 * s1_fixed_count: number of outputs, 0 for a model with free questions.
 * s1_analyze_fixed: raw outputs (logits) for the current text go to out[s1_fixed_count(e)]. */
int s1_fixed_count(const s1_engine *e);
int s1_analyze_fixed(s1_engine *e, float *out, s1_timing *t);

/* Token ids of the full input for (text, q), as in python/s1rt/format.py. For parity tests.
 * out_option_ends needs S1_MAX_OPTIONS slots. Returns S1_OK or an error code. */
int s1_tokenize_format(s1_engine *e, const char *text, const s1_question *q, int *out_ids, int max_ids,
                       int *out_n, int *out_n_text, int *out_option_ends);

#ifdef __cplusplus
}
#endif
#endif
