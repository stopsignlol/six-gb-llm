#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct TraceState {
    FILE * out = nullptr;
    int split_id = 0;     // 0=calib, 1=heldout
    int prompt_id = 0;
    int tok_step = -1;    // >=0 during single-token decode
    int exec_ord = 0;
    bool recording = false;
    int logged_this_step = 0;
    int topk_hits = 0;
    int fallback_hits = 0;
};

static int parse_il(const char * name) {
    const char * dash = std::strrchr(name, '-');
    if (!dash) return -1;
    return std::atoi(dash + 1);
}

static int layer_phys(int il) {
    // Majorana-1S inkling2_loop: n_phys=24, core_start=6, core_end=18, n_passes=3
    return il < 24 ? il : 6 + (il - 24) % 12;
}

static int layer_pass(int il) {
    if (il < 24) return 0;
    return 1 + (il - 24) / 12;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (TraceState *) user_data;
    if (!st->recording) return false;
    const bool is_topk = (std::strncmp(t->name, "ffn_moe_topk-", 13) == 0);
    if (ask) return is_topk;
    if (!is_topk) return true;
    // Expect ne[0] = k (8), ne[1] = n_tokens (1 during decode)
    if (t->ne[1] != 1 || t->ne[0] > 16 || t->type != GGML_TYPE_I32) return true;
    int32_t ids[16] = {0};
    ggml_backend_tensor_get(t, ids, 0, (size_t) t->ne[0] * sizeof(int32_t));
    const int il = parse_il(t->name);
    const int phys = layer_phys(il);
    const int pass = layer_pass(il);
    std::fprintf(st->out, "%d,%d,%d,%d,%d,%d,%d",
                 st->split_id, st->prompt_id, st->tok_step, st->exec_ord++, il, phys, pass);
    for (int i = 0; i < (int) t->ne[0]; ++i) {
        std::fprintf(st->out, ",%d", ids[i]);
    }
    std::fprintf(st->out, "\n");
    st->logged_this_step++;
    st->topk_hits++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <out.csv>\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    TraceState ts;
    ts.out = std::fopen(argv[2], "w");
    if (!ts.out) return 3;
    std::fprintf(ts.out, "split,prompt_id,tok_step,exec_ord,logical_il,phys_layer,loop_pass,e0,e1,e2,e3,e4,e5,e6,e7\n");

    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_threads = 6;
    cp.n_threads_batch = 6;
    cp.type_k = GGML_TYPE_Q4_0;
    cp.type_v = GGML_TYPE_Q4_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &ts;

    struct PromptItem { int split; int pid; const char * text; };
    const std::vector<PromptItem> prompts = {
        // Calibration split (4 diverse domains x 48 tokens = 192 decode tokens)
        {0, 0, "Write a clean Python implementation of Tarjan's strongly connected components algorithm with comments:\n```python\n"},
        {0, 1, "Explain why Turing TU116 shared memory bank conflicts occur with 16-bit half arrays and how 32-bit half2 pairing eliminates them:\n"},
        {0, 2, "Write a safe Rust function that parses a length-prefixed binary packet without integer overflow or panics:\n```rust\n"},
        {0, 3, "Analyze a heap buffer overflow vulnerability in a C HTTP header parser and show the exact patched bounds check:\n"},
        // Held-out evaluation split (4 completely separate domains x 48 tokens = 192 decode tokens)
        {1, 0, "Design a TypeScript rate-limiter middleware using a sliding window counter with Redis atomic Lua scripting:\n```ts\n"},
        {1, 1, "Prove step by step that the harmonic series diverges and bound the partial sum H_n using integrals:\n"},
        {1, 2, "You are triaging a Linux server experiencing high iowait and OOM kills on a 8GB host. Give exact diagnostic commands and root-cause steps:\n"},
        {1, 3, "Explain the tradeoffs between KV-cache quantization, sliding window attention, and top-k KV page eviction for 256k context windows:\n"},
    };

    const int GEN_TOKENS = 48;
    llama_batch b = llama_batch_init(128, 0, 1);

    for (const auto & pr : prompts) {
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) return 4;

        std::vector<llama_token> toks(256);
        int np = llama_tokenize(vocab, pr.text, (int) std::strlen(pr.text), toks.data(), (int) toks.size(), true, true);
        toks.resize(np);

        ts.split_id = pr.split;
        ts.prompt_id = pr.pid;
        ts.recording = false; // prefill not logged as decode step

        for (int off = 0; off < np; off += 128) {
            int cnt = std::min(128, np - off);
            b.n_tokens = cnt;
            for (int i = 0; i < cnt; ++i) {
                b.token[i] = toks[off + i];
                b.pos[i] = off + i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = (off + i == np - 1) ? 1 : 0;
            }
            if (llama_decode(ctx, b) != 0) return 5;
        }

        auto * lg = llama_get_logits_ith(ctx, -1);
        llama_token next = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
        int cur_pos = np;

        ts.recording = true;
        for (int step = 0; step < GEN_TOKENS; ++step) {
            ts.tok_step = step;
            ts.exec_ord = 0;
            ts.logged_this_step = 0;
            b.n_tokens = 1;
            b.token[0] = next;
            b.pos[0] = cur_pos++;
            b.n_seq_id[0] = 1;
            b.seq_id[0][0] = 0;
            b.logits[0] = 1;
            if (llama_decode(ctx, b) != 0) return 6;
            lg = llama_get_logits_ith(ctx, 0);
            next = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
        }
        ts.recording = false;
        llama_free(ctx);
        std::fprintf(stderr, "DONE split=%d pid=%d topk_hits_total=%d\n", pr.split, pr.pid, ts.topk_hits);
    }

    llama_batch_free(b);
    std::fclose(ts.out);
    llama_model_free(model);
    llama_backend_free();
    std::printf("TRACE_COMPLETE topk_rows=%d\n", ts.topk_hits);
    return 0;
}
