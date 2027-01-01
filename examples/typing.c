/* Reads a model's fixed outputs again after each word, as a text field does while a person types.
 *
 *   ./build/typing models/smollm2-135m "My order never came and nobody answers the phone."
 *
 * words.bin asks the unmodified model how well " happy", " angry" and " confused" continue the text.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "s1core.h"

int main(int argc, char **argv) {
    static const char *const words[] = {"happy", "angry", "confused"};
    char model[1024], heads[1024], text[4096];
    if (argc != 3 || strlen(argv[2]) >= sizeof text) {
        fprintf(stderr, "usage: typing <model directory> \"<text>\"\n");
        return 2;
    }
    snprintf(model, sizeof model, "%s/model-q8.s1rt", argv[1]);
    snprintf(heads, sizeof heads, "%s/words.bin", argv[1]);
    s1_engine *e = s1_open(model, heads, 4, 0);
    if (!e || s1_fixed_count(e) != 3) {
        fprintf(stderr, "cannot load the model in %s\n", argv[1]);
        s1_close(e);
        return 1;
    }
    for (const char *end = argv[2]; *end;) {
        end += strspn(end, " ");
        end += strcspn(end, " ");
        snprintf(text, sizeof text, "%.*s", (int)(end - argv[2]), argv[2]);
        float out[3];
        s1_timing t;
        s1_set_text(e, text); /* keeps the state of the words that did not change */
        if (s1_analyze_fixed(e, out, &t) != S1_OK) break;
        const float z = expf(out[0]) + expf(out[1]) + expf(out[2]);
        printf("%5.1f ms  ", t.total_ms);
        for (int i = 0; i < 3; ++i) printf("%s %3.0f%%  ", words[i], 100 * expf(out[i]) / z);
        printf("%s\n", text);
    }
    s1_close(e);
    return 0;
}
