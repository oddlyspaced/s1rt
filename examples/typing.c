/* Reads a model's fixed outputs again after each word, as a text field does while a person types.
 *
 *   ./build/typing models/smollm2-135m "My order never came and nobody answers the phone."
 *
 * words.bin asks the unmodified model how well each word in words.txt continues the text. s1rt.convert writes both files.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "s1core.h"

enum { MAX_WORDS = 32, WORD_BYTES = 64 };

static int read_words(const char *path, char words[MAX_WORDS][WORD_BYTES]) {
    FILE *f = fopen(path, "r");
    int n = 0;
    if (!f) return 0;
    while (n < MAX_WORDS && fgets(words[n], WORD_BYTES, f)) {
        words[n][strcspn(words[n], "\r\n")] = 0;
        if (words[n][0]) ++n;
    }
    fclose(f);
    return n;
}

int main(int argc, char **argv) {
    char model[1024], heads[1024], names[1024], text[4096], words[MAX_WORDS][WORD_BYTES];
    if (argc != 3 || strlen(argv[2]) >= sizeof text) {
        fprintf(stderr, "usage: typing <model directory> \"<text>\"\n");
        return 2;
    }
    snprintf(model, sizeof model, "%s/model-q8.s1rt", argv[1]);
    snprintf(heads, sizeof heads, "%s/words.bin", argv[1]);
    snprintf(names, sizeof names, "%s/words.txt", argv[1]);
    const int n = read_words(names, words);
    if (n == 0) {
        fprintf(stderr, "cannot read %s. Convert the model again with s1rt.convert.\n", names);
        return 1;
    }
    s1_engine *e = s1_open(model, heads, 4, 0);
    if (!e || s1_fixed_count(e) != n) {
        fprintf(stderr, "cannot load the model in %s\n", argv[1]);
        s1_close(e);
        return 1;
    }
    for (const char *end = argv[2]; *end;) {
        end += strspn(end, " ");
        end += strcspn(end, " ");
        snprintf(text, sizeof text, "%.*s", (int)(end - argv[2]), argv[2]);
        float out[MAX_WORDS], top = -INFINITY, sum = 0;
        s1_timing t;
        s1_set_text(e, text); /* keeps the state of the words that did not change */
        if (s1_analyze_fixed(e, out, &t) != S1_OK) break;
        for (int i = 0; i < n; ++i) top = fmaxf(top, out[i]);
        for (int i = 0; i < n; ++i) sum += expf(out[i] - top); /* minus the largest, so that expf cannot overflow */
        printf("%5.1f ms  ", t.total_ms);
        for (int i = 0; i < n; ++i) printf("%s %3.0f%%  ", words[i], 100 * expf(out[i] - top) / sum);
        printf("%s\n", text);
    }
    s1_close(e);
    return 0;
}
