// The engine. The input format must match python/s1rt/format.py exactly (see tests/fixtures).
#include "s1core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"
#include "rt/model.h"
#include "scorer.h"
#include "text_cache.h"

namespace {
const char *SEG_TEXT = "[TEXT] ";
const char *SEP = " |";
const int N_SEQ = S1_MAX_QUESTIONS + 1;  // seq 0 = text, 1..16 = questions
const int N_CTX = 2048;

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

// One llama.cpp context over some of the layers. It captures one named tensor and stops the graph
// there: the LM head after it is not needed.
struct Stage {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_batch_ext *batch = nullptr;
    std::string want;        // tensor to capture
    std::vector<float> got;  // its rows, in batch order

    static bool on_eval(ggml_tensor *t, bool ask, void *user) {
        auto *s = static_cast<Stage *>(user);
        if (ask) return s->want == t->name;
        size_t n = (size_t)ggml_nelements(t), at = s->got.size();
        s->got.resize(at + n);
        if (n) ggml_backend_tensor_get(t, s->got.data() + at, 0, n * sizeof(float));
        return false;
    }

    // `this` must not move after open(): the context keeps a pointer to it.
    bool open(const std::string &path, const std::string &tensor, int n_outputs, int n_threads, bool gpu) {
        want = tensor;
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = gpu ? -1 : 0;
        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) return false;
        auto cp = llama_context_default_params();
        cp.n_ctx = N_CTX;
        cp.n_batch = N_CTX;
        cp.n_ubatch = 512;
        cp.n_outputs_max = n_outputs;  // the default reserves a full-vocabulary row per batch token
        cp.n_seq_max = N_SEQ;
        cp.kv_unified = true;
        cp.embeddings = false;  // true makes every token an output, and runs the LM head for each
        cp.op_offload = gpu;  // CPU mode stays on the CPU for every batch size
        // Flash attention picks a different kernel for large vs small batches, so incremental
        // updates would differ from a fresh analysis by ~1e-3. Off: results are exact.
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.n_threads = cp.n_threads_batch = n_threads;
        cp.cb_eval = on_eval;
        cp.cb_eval_user_data = this;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) return false;
        batch = llama_batch_ext_init(ctx);
        return true;
    }

    void close() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    llama_memory_t mem() const { return llama_get_memory(ctx); }
    int hidden() const { return llama_model_n_embd(model); }
    void begin() { llama_batch_ext_clear(batch); }

    // Add one token: by state row (h != nullptr) or by id.
    bool add(llama_seq_id seq, int pos, int id, const float *h, bool output) {
        size_t w = (size_t)hidden();
        int idx = h ? llama_batch_ext_add_embd(batch, seq, llama_embd{h, 1, w}) : llama_batch_ext_add_token(batch, seq, id);
        if (idx < 0) return false;
        llama_pos p = pos;
        return llama_batch_ext_set_pos(batch, idx, &p) && (!output || llama_batch_ext_set_output_embd(batch, idx, true));
    }

    bool run() {
        got.clear();
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    }
};

// A tokenized question. With a split model it also holds the lower-layer states, which do not
// depend on the text: they are computed once per question.
struct Question {
    std::vector<int> ids, ends;
    int options_at = 0;  // index of the "[OPTIONS]" marker
    std::vector<float> states;
    s1rt::Segment seg;   // custom runtime: keys and values of the question
    bool ready = false;  // custom runtime: the body keys are computed
};
const size_t MAX_CACHED_QUESTIONS = 64;

struct s1_engine {
    Stage lower;  // split models only: layers that read the question without the text
    Stage upper;  // the layers that read both; all layers for a joint model
    std::unique_ptr<s1rt::Model> rt;     // custom runtime (.s1rt model); then lower and upper are not used
    llama_model *vocab_model = nullptr;  // custom runtime: vocabulary only
    s1rt::Segment text_seg;
    int text_done = 0;  // custom runtime: text tokens whose keys are computed
    const llama_vocab *vocab = nullptr;
    s1::Scorer scorer;
    s1::Heads heads;    // n_out > 0: fixed outputs instead of free questions
    Question marker;    // the tokens that the fixed outputs are read from
    std::vector<int> cached;  // tokens of seq 0: "[TEXT] " + text window
    std::unordered_map<std::string, Question> questions;
    std::string text;
    double text_ms = 0;
    int new_text_tokens = 0, kept_text_tokens = 0, truncated = 0;

    bool split() const { return scorer.split > 0; }

    std::vector<int> tokenize(const std::string &s) const {
        if (s.empty()) return {};
        std::vector<llama_token> out(s.size() + 8);
        int n = llama_tokenize(vocab, s.c_str(), (int)s.size(), out.data(), (int)out.size(), false, false);
        if (n < 0) {
            out.resize(-n);
            n = llama_tokenize(vocab, s.c_str(), (int)s.size(), out.data(), (int)out.size(), false, false);
        }
        out.resize(n > 0 ? n : 0);
        return std::vector<int>(out.begin(), out.end());
    }

    // Decode text tokens into seq 0 from position pos0, through all layers.
    bool decode_text(const std::vector<int> &ids, int pos0) {
        if (ids.empty()) return true;
        if (split()) {
            lower.begin();
            for (size_t i = 0; i < ids.size(); ++i)
                if (!lower.add(0, pos0 + (int)i, ids[i], nullptr, false)) return false;
            if (!lower.run() || lower.got.size() != ids.size() * (size_t)lower.hidden()) return false;
        }
        upper.begin();
        for (size_t i = 0; i < ids.size(); ++i)
            if (!upper.add(0, pos0 + (int)i, ids[i], split() ? &lower.got[i * lower.hidden()] : nullptr, false)) return false;
        return upper.run();
    }

    // Lower-layer states for questions that do not have them yet, in one batch.
    bool fill_states(const std::vector<Question *> &qs) {
        std::vector<Question *> todo;
        for (auto *q : qs)
            if (q->states.empty() && std::find(todo.begin(), todo.end(), q) == todo.end()) todo.push_back(q);
        if (!split() || todo.empty()) return true;
        lower.begin();
        bool ok = true;
        size_t n = 0;
        for (size_t s = 0; s < todo.size() && ok; ++s) {
            for (size_t i = 0; i < todo[s]->ids.size() && ok; ++i) ok = lower.add((llama_seq_id)s + 1, (int)i, todo[s]->ids[i], nullptr, false);
            n += todo[s]->ids.size();
        }
        const size_t w = (size_t)lower.hidden();
        ok = ok && lower.run() && lower.got.size() == n * w;
        for (size_t s = 0, at = 0; s < todo.size(); ++s) {
            llama_memory_seq_rm(lower.mem(), (llama_seq_id)s + 1, -1, -1);
            if (!ok) continue;
            size_t len = todo[s]->ids.size() * w;
            todo[s]->states.assign(lower.got.begin() + (long)at, lower.got.begin() + (long)(at + len));
            at += len;
        }
        return ok;
    }

    Question &question(const s1_question &q);

    // Final states of every option end of every question, in order: the rows that the scorer reads.
    bool option_states(const std::vector<Question *> &asked, std::vector<float> &rows);
    bool option_states_rt(const std::vector<Question *> &asked, std::vector<float> &rows);
};

static int check_question(const s1_question &q) {
    if (!q.question || s1::is_blank(q.question)) return S1_ERR_BAD_QUESTION;
    if (q.n_options < 2 || q.n_options > S1_MAX_OPTIONS || !q.options) return S1_ERR_BAD_QUESTION;
    for (int j = 0; j < q.n_options; ++j)
        if (!q.options[j] || s1::is_blank(q.options[j])) return S1_ERR_BAD_QUESTION;
    if ((int)q.qtype < 0 || (int)q.qtype > 2) return S1_ERR_BAD_QUESTION;
    return S1_OK;
}

// Suffix ids for one question and option-end indices relative to the suffix start.
static std::vector<int> question_ids(const s1_engine *e, const s1_question &q, std::vector<int> &ends, int *options_at = nullptr) {
    std::vector<int> ids = e->tokenize(std::string("\n[QUESTION] ") + q.question + "\n[OPTIONS]");
    if (options_at) *options_at = (int)ids.size() - (int)e->tokenize("[OPTIONS]").size();
    ends.clear();
    for (int j = 0; j < q.n_options; ++j) {
        if (j) {
            auto s = e->tokenize(SEP);
            ids.insert(ids.end(), s.begin(), s.end());
        }
        auto o = e->tokenize(std::string(" ") + q.options[j]);
        ids.insert(ids.end(), o.begin(), o.end());
        ends.push_back((int)ids.size() - 1);
    }
    return ids;
}

Question &s1_engine::question(const s1_question &q) {
    std::string key = q.question;
    for (int j = 0; j < q.n_options; ++j) key += std::string(1, '\0') + q.options[j];
    auto [it, is_new] = questions.try_emplace(key);
    if (is_new) it->second.ids = question_ids(this, q, it->second.ends, &it->second.options_at);
    return it->second;
}

bool s1_engine::option_states(const std::vector<Question *> &asked, std::vector<float> &rows) {
    if (!fill_states(asked)) return false;
    const int n_pos = (int)cached.size(), w = upper.hidden(), n_q = (int)asked.size();
    size_t n_out = 0;
    bool ok = true;
    upper.begin();
    for (int q = 0; q < n_q && ok; ++q) {
        llama_memory_seq_cp(upper.mem(), 0, q + 1, -1, -1);
        const Question &a = *asked[q];
        size_t k = 0;
        for (size_t i = 0; i < a.ids.size() && ok; ++i) {
            const bool out = k < a.ends.size() && (int)i == a.ends[k];
            ok = upper.add(q + 1, n_pos + (int)i, a.ids[i], a.states.empty() ? nullptr : &a.states[i * w], out);
            k += out;
        }
        n_out += a.ends.size();
    }
    ok = ok && upper.run() && upper.got.size() == n_out * (size_t)w;
    for (int q = 1; q <= n_q; ++q) llama_memory_seq_rm(upper.mem(), q, -1, -1);
    if (ok) rows = upper.got;
    return ok;
}

bool s1_engine::option_states_rt(const std::vector<Question *> &asked, std::vector<float> &rows) {
    const auto &c = rt->config();
    const bool joint = c.arch == s1rt::Config::JOINT;
    const int n_text = (int)cached.size(), first_pos = joint ? n_text : c.question_pos;
    if (n_text > text_seg.cap) return false;
    std::vector<s1rt::Token> toks;
    for (int i = text_done; i < n_text; ++i) toks.push_back({cached[i], &text_seg, i, i, 0, false});
    std::vector<Question *> uniq;  // the same question twice is computed once
    for (auto *q : asked) {
        if (std::find(uniq.begin(), uniq.end(), q) != uniq.end()) continue;
        uniq.push_back(q);
        const int len = (int)q->ids.size();
        if (first_pos + len > s1rt::Model::MAX_POS) return false;
        if (q->seg.cap != len) {
            rt->init(q->seg, len);
            const int live_from = joint ? 0 : c.arch == s1rt::Config::TAIL ? q->options_at : len;
            for (int i = live_from; i < len; ++i) q->seg.live[i] = 1;
            for (int e : q->ends) q->seg.live[e] = 1;
        }
        for (int i = 0; i < len; ++i) {
            const bool live = q->seg.live[i], end = std::find(q->ends.begin(), q->ends.end(), i) != q->ends.end();
            if (live || !q->ready) toks.push_back({q->ids[i], &q->seg, i, first_pos + i, live ? n_text : 0, end});
        }
    }
    std::vector<float> got;
    rt->forward(toks, text_seg, got);
    text_done = n_text;
    const size_t w = (size_t)c.hidden;
    for (auto *q : uniq) q->ready = true;
    for (auto *q : asked) {
        size_t at = 0;
        for (auto *u : uniq) {
            if (u == q) break;
            at += u->ends.size() * w;
        }
        rows.insert(rows.end(), got.begin() + (long)at, got.begin() + (long)(at + q->ends.size() * w));
    }
    return true;
}

// "dir/model-q8_0.gguf" -> "dir/lower-q8_0.gguf". Empty if the name does not start with "model-".
static std::string lower_path(const std::string &path) {
    size_t slash = path.find_last_of('/');
    size_t at = slash == std::string::npos ? 0 : slash + 1;
    if (path.compare(at, 6, "model-") != 0) return "";
    return path.substr(0, at) + "lower-" + path.substr(at + 6);
}

static std::vector<int> text_prefix(const s1_engine *e, const std::string &text, int *kept, int *truncated) {
    auto all = e->tokenize(text);
    auto win = s1::window_last(all, S1_TEXT_WINDOW);
    if (kept) *kept = (int)win.size();
    if (truncated) *truncated = all.size() > win.size() ? 1 : 0;
    auto ids = e->tokenize(SEG_TEXT);
    ids.insert(ids.end(), win.begin(), win.end());
    return ids;
}

extern "C" {

s1_engine *s1_open(const char *gguf_path, const char *scorer_path, int n_threads, int use_gpu) {
    static bool inited = false;
    if (!inited) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);  // first: the next call logs too
        llama_backend_init();
        inited = true;
    }
    auto *e = new s1_engine();
    if (e->heads.load(scorer_path)) e->scorer.hidden = e->heads.hidden;
    else if (e->heads.n_out = 0, !e->scorer.load(scorer_path)) { delete e; return nullptr; }
    const int threads = n_threads > 0 ? n_threads : 4;
    const std::string path = gguf_path;
    if (path.size() > 5 && path.compare(path.size() - 5, 5, ".s1rt") == 0) {
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        e->rt = s1rt::Model::load(path, threads);
        e->vocab_model = llama_model_load_from_file((path.substr(0, path.find_last_of('/') + 1) + "vocab.gguf").c_str(), mp);
        if (!e->rt || !e->vocab_model || e->rt->config().hidden != e->scorer.hidden) { s1_close(e); return nullptr; }
        e->vocab = llama_model_get_vocab(e->vocab_model);
        if (llama_vocab_n_tokens(e->vocab) > e->rt->config().vocab) { s1_close(e); return nullptr; }
        e->rt->init(e->text_seg, S1_TEXT_WINDOW + 16);  // + the "[TEXT] " tokens
        if (e->heads.n_out) {
            e->marker.ids = e->tokenize(e->heads.marker);
            e->marker.ends = {(int)e->marker.ids.size() - 1};
            if (e->marker.ids.empty() || e->rt->config().arch != s1rt::Config::JOINT) { s1_close(e); return nullptr; }
        }
        return e;
    }
    if (e->heads.n_out) { s1_close(e); return nullptr; }  // fixed outputs need the custom runtime
    bool ok = e->upper.open(gguf_path, "result_norm", S1_MAX_QUESTIONS * S1_MAX_OPTIONS, threads, use_gpu) &&
              e->upper.hidden() == e->scorer.hidden;
    if (ok && e->split()) {
        // The lower file has one layer more than the split; that layer never runs.
        ok = e->lower.open(lower_path(gguf_path), "l_out-" + std::to_string(e->scorer.split - 1), N_SEQ, threads, use_gpu) &&
             e->lower.hidden() == e->scorer.hidden && llama_model_n_layer(e->lower.model) == e->scorer.split + 1;
    }
    if (!ok) { s1_close(e); return nullptr; }
    e->vocab = llama_model_get_vocab(e->upper.model);
    return e;
}

void s1_close(s1_engine *e) {
    if (!e) return;
    e->lower.close();
    e->upper.close();
    if (e->vocab_model) llama_model_free(e->vocab_model);
    delete e;
}

int s1_set_text(s1_engine *e, const char *utf8_text) {
    double t0 = now_ms();
    std::string text = utf8_text ? utf8_text : "";
    auto ids = text_prefix(e, text, &e->kept_text_tokens, &e->truncated);
    size_t p = s1::common_prefix(e->cached, ids);
    if (e->rt) {  // the next analysis computes the new tokens together with the options
        e->text_done = std::min(e->text_done, (int)p);
    } else if (p < e->cached.size()) {
        llama_memory_seq_rm(e->upper.mem(), 0, (llama_pos)p, -1);
        if (e->split()) llama_memory_seq_rm(e->lower.mem(), 0, (llama_pos)p, -1);
    }
    std::vector<int> fresh(ids.begin() + (long)p, ids.end());
    if (!e->rt && !e->decode_text(fresh, (int)p)) {  // leave a consistent, empty state
        llama_memory_clear(e->upper.mem(), true);
        if (e->split()) llama_memory_clear(e->lower.mem(), true);
        e->cached.clear();
        e->text.clear();
        return S1_ERR_DECODE;
    }
    e->cached = ids;
    e->text = text;
    e->new_text_tokens = (int)fresh.size();
    e->text_ms = now_ms() - t0;
    return (int)fresh.size();
}

static void fill_timing(const s1_engine *e, double t0, int n_suffix, s1_timing *t) {
    if (!t) return;
    t->text_ms = e->text_ms;
    t->questions_ms = now_ms() - t0;
    t->total_ms = t->text_ms + t->questions_ms;
    t->new_text_tokens = e->new_text_tokens;
    t->kept_text_tokens = e->kept_text_tokens;
    t->question_tokens = n_suffix;
    t->truncated = e->truncated;
}

int s1_fixed_count(const s1_engine *e) { return e->heads.n_out; }

int s1_analyze_fixed(s1_engine *e, float *out, s1_timing *t) {
    if (!e->heads.n_out || !out) return S1_ERR_BAD_QUESTION;
    if (s1::is_blank(e->text)) return S1_ERR_EMPTY_TEXT;
    const double t0 = now_ms();
    std::vector<float> row;
    if (!e->option_states_rt({&e->marker}, row)) return S1_ERR_DECODE;
    e->heads.apply(row.data(), out);
    fill_timing(e, t0, (int)e->marker.ids.size(), t);
    return S1_OK;
}

int s1_analyze(s1_engine *e, const s1_question *qs, int n_q, float *out_probs, s1_timing *t) {
    if (e->heads.n_out) return S1_ERR_BAD_QUESTION;
    if (!qs || n_q < 1 || n_q > S1_MAX_QUESTIONS) return S1_ERR_BAD_QUESTION;
    for (int q = 0; q < n_q; ++q)
        if (check_question(qs[q]) != S1_OK) return S1_ERR_BAD_QUESTION;
    if (s1::is_blank(e->text)) return S1_ERR_EMPTY_TEXT;

    double t0 = now_ms();
    if (e->questions.size() + n_q > MAX_CACHED_QUESTIONS) e->questions.clear();
    std::vector<Question *> asked;  // unordered_map never moves its values
    for (int q = 0; q < n_q; ++q) asked.push_back(&e->question(qs[q]));
    std::vector<float> rows;
    const bool ok = e->rt ? e->option_states_rt(asked, rows) : e->option_states(asked, rows);
    const size_t w = (size_t)e->scorer.hidden;
    int n_suffix = 0;
    for (auto *q : asked) n_suffix += (int)q->ids.size();

    if (ok) {
        std::vector<float> scores(n_q * S1_MAX_OPTIONS, -INFINITY);
        size_t row = 0;
        for (int q = 0; q < n_q; ++q)
            for (int j = 0; j < qs[q].n_options; ++j) scores[q * S1_MAX_OPTIONS + j] = e->scorer.score(&rows[row++ * w]);
        for (int q = 0; q < n_q; ++q) {
            const float T = e->scorer.T[qs[q].qtype];
            float *s = &scores[q * S1_MAX_OPTIONS];
            const int yes = qs[q].qtype == S1_BOOLEAN ? s1::yes_option(qs[q].options, qs[q].n_options) : -1;
            if (yes >= 0) s[yes] += e->scorer.yes_shift * T;
            float m = -INFINITY;
            for (int j = 0; j < qs[q].n_options; ++j) m = std::max(m, s[j] / T);
            double z = 0;
            for (int j = 0; j < qs[q].n_options; ++j) z += std::exp(s[j] / T - m);
            for (int j = 0; j < S1_MAX_OPTIONS; ++j)
                out_probs[q * S1_MAX_OPTIONS + j] = j < qs[q].n_options ? (float)(std::exp(s[j] / T - m) / z) : 0.0f;
        }
    }
    if (!ok) return S1_ERR_DECODE;

    fill_timing(e, t0, n_suffix, t);
    return S1_OK;
}

int s1_tokenize_format(s1_engine *e, const char *text, const s1_question *q, int *out_ids, int max_ids,
                       int *out_n, int *out_n_text, int *out_option_ends) {
    if (!q || check_question(*q) != S1_OK) return S1_ERR_BAD_QUESTION;
    auto ids = text_prefix(e, text ? text : "", nullptr, nullptr);
    int n_text = (int)ids.size();
    std::vector<int> ends;
    auto suf = question_ids(e, *q, ends);
    ids.insert(ids.end(), suf.begin(), suf.end());
    if ((int)ids.size() > max_ids) return S1_ERR_BAD_QUESTION;
    for (size_t i = 0; i < ids.size(); ++i) out_ids[i] = ids[i];
    for (size_t k = 0; k < ends.size(); ++k) out_option_ends[k] = n_text + ends[k];
    *out_n = (int)ids.size();
    *out_n_text = n_text;
    return S1_OK;
}

}  // extern "C"
