// TRACE_OPT HYP-038. Causal selection and directed extrema on an instrumented dense backend.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

static constexpr int N_GLOBAL   = 8;
static constexpr int N_HEAD     = 24;
static constexpr int N_HEAD_KV  = 8;
static constexpr int GQA_GROUP  = 3;
static constexpr int HEAD_DIM   = 128;
static constexpr int REL_EXTENT = 1024;
static constexpr int BIAS_LEN   = REL_EXTENT + 1;
static constexpr int PAGE_SIZE  = 64;
static constexpr int ANCHOR_PGS = 2;

static double g_peak_cpu_c = 0.0, g_peak_gpu_c = 0.0;

static double read_cpu_temp_c() {
    double mx = 0.0;
    for (int z = 0; z < 8; ++z) {
        char path[64];
        std::snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", z);
        FILE * f = std::fopen(path, "r");
        if (!f) continue;
        int mv = 0;
        if (std::fscanf(f, "%d", &mv) == 1) {
            double c = mv / 1000.0;
            if (c > 10.0 && c < 120.0 && c > mx) mx = c;
        }
        std::fclose(f);
    }
    return mx;
}
static double read_gpu_temp_c() {
    FILE * p = popen("nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) return 0.0;
    double c = 0.0;
    if (std::fscanf(p, "%lf", &c) != 1) c = 0.0;
    pclose(p);
    return c;
}
static void thermal_pace(double soft_c = 71.0, double hard_c = 76.0) {
    double cc = read_cpu_temp_c(), gc = read_gpu_temp_c();
    g_peak_cpu_c = std::max(g_peak_cpu_c, cc);
    g_peak_gpu_c = std::max(g_peak_gpu_c, gc);
    int waited = 0;
    while ((cc >= soft_c || gc >= soft_c) && waited < 60) {
        sleep(2); waited += 2;
        cc = read_cpu_temp_c(); gc = read_gpu_temp_c();
        g_peak_cpu_c = std::max(g_peak_cpu_c, cc);
        g_peak_gpu_c = std::max(g_peak_gpu_c, gc);
    }
    if (cc >= 80.0 || gc >= 80.0) {
        std::fprintf(stderr, "THERMAL_ABORT cpu=%.1fC gpu=%.1fC >= 80.0C\n", cc, gc);
        std::exit(99);
    }
}

// Orthonormal Fast Walsh-Hadamard Transform of size 128 (involution: H(H(x)) == x!)
static void fwht128(float * x) {
    for (int len = 1; len < HEAD_DIM; len <<= 1) {
        for (int i = 0; i < HEAD_DIM; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float s = 1.0f / std::sqrt((float) HEAD_DIM);
    for (int i = 0; i < HEAD_DIM; ++i) x[i] *= s;
}

enum KvMode { KV_FP32 = 0, KV_Q4_RAW = 1, KV_Q4_FWHT = 2 };

static void roundtrip_q4_0_inplace(float * v, float * out_d = nullptr) {
    for (int b = 0; b < 4; ++b) {
        float * x = v + b * 32;
        float amax = 0.0f, maxv = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(x[i]);
            if (a > amax) { amax = a; maxv = x[i]; }
        }
        float d = maxv / -8.0f;
        float dq = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
        float id = (dq != 0.0f) ? (1.0f / dq) : 0.0f;
        if (out_d) out_d[b] = std::fabs(dq);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::floor(x[i] * id + 8.5f);
            q = std::max(0, std::min(15, q));
            x[i] = (float)(q - 8) * dq;
        }
    }
}

static void legacy_outward(float * v, bool is_max) {
    float ds[4];
    roundtrip_q4_0_inplace(v, ds);
    for (int b = 0; b < 4; ++b) {
        float hs = 0.5f * ds[b];
        for (int i = 0; i < 32; ++i) v[b * 32 + i] += is_max ? hs : -hs;
    }
}

// Quantize extrema using a positive binary16 scale with room for either sign.
// Count endpoint containment failures, including the legacy half-step rule.
static long long endpoints, old_errors, errors, applied_prefill, applied_decode;
static void roundtrip_q4_0_outward_inplace(float *v, bool upper) {
    float old[HEAD_DIM];
    std::memcpy(old, v, sizeof old);
    legacy_outward(old, upper);
    for (int i=0; i<HEAD_DIM; i+=32) {
        float a=0;
        for (int j=i;j<i+32;++j) {
            if (!std::isfinite(v[j])) std::abort();
            a=std::max(a,std::fabs(v[j]));
        }
        auto bits=ggml_fp32_to_fp16(a/7);
        if (7*ggml_fp16_to_fp32(bits)<a) ++bits;
        float d=ggml_fp16_to_fp32(bits);
        if(!std::isfinite(d)) std::abort();
        for (int j=i;j<i+32;++j) {
            float x=v[j];
            ++endpoints;
            old_errors += upper ? old[j]<x : old[j]>x;
            int q=!d ? 0 : int(upper ? std::ceil(double(x)/d) : std::floor(double(x)/d));
            if(q < -8 || q>7) std::abort();
            v[j]=q*d;
            errors += upper ? v[j]<x : v[j]>x;
        }
    }
}

static int global_slot(int il) {
    switch (il) {
        case 5: return 0; case 11: return 1; case 17: return 2; case 29: return 3;
        case 35: return 4; case 41: return 5; case 47: return 6; case 23: return 7;
        default: return -1;
    }
}
static int parse_il(const char * name) {
    const char * d = std::strrchr(name, '-'); return d ? std::atoi(d + 1) : -1;
}
static bool exact_layer_name(const char * name, const char * pref, size_t plen) {
    if (std::strncmp(name, pref, plen) != 0) return false;
    const char * p = name + plen;
    if (!*p) return false;
    while (*p) { if (*p < '0' || *p > '9') return false; ++p; }
    return true;
}

struct PageSum {
    float k_min[N_HEAD_KV][HEAD_DIM];
    float k_max[N_HEAD_KV][HEAD_DIM];
    float k_mean[N_HEAD_KV][HEAD_DIM];
    float v_mean[N_HEAD_KV][HEAD_DIM];
    int start_tok = 0;
};

struct Config {
    const char * name;
    const char * pkey;
    KvMode kv_mode;
    bool sparse_prefill;
    bool sparse_decode;
    bool use_hier;
    int top_k;
};

struct ProbeState {
    std::vector<float> K_raw[N_GLOBAL], V_raw[N_GLOBAL]; // exact captured FP32
    std::vector<float> K_use[N_GLOBAL], V_use[N_GLOBAL]; // active quantized representation
    std::vector<PageSum> pages[N_GLOBAL];
    int n_hist[N_GLOBAL] = {0};

    std::vector<float> cur_q[N_GLOBAL], cur_bias[N_GLOBAL];
    int cur_q_nt[N_GLOBAL] = {0}, cur_bias_nt[N_GLOBAL] = {0};
    int expect_bias_g = -1;
    int chunk_start_pos = 0;

    Config cfg = {"dense_dense", "DENSE", KV_FP32, false, false, false, 0};
    bool active = false, is_prefill = false;
    bool capture_only = false;

    double sum_cos = 0.0; long long n_cos = 0;
    double sum_bviol = 0.0; long long n_bchk = 0;
    long long sum_union = 0, n_union = 0;

    void clear_kv() {
        for (int g = 0; g < N_GLOBAL; ++g) {
            K_raw[g].clear(); V_raw[g].clear();
            K_use[g].clear(); V_use[g].clear();
            pages[g].clear(); n_hist[g] = 0;
            cur_q_nt[g] = 0; cur_bias_nt[g] = 0;
        }
        expect_bias_g = -1;
    }
    void reset_stats() { sum_cos = 0; n_cos = 0; sum_bviol = 0; n_bchk = 0; sum_union = 0; n_union = 0; }
};

static void quantize_kv_into_use(const float * src_k, const float * src_v, float * dst_k, float * dst_v, KvMode mode) {
    std::memcpy(dst_k, src_k, HEAD_DIM * sizeof(float));
    std::memcpy(dst_v, src_v, HEAD_DIM * sizeof(float));
    if (mode == KV_Q4_RAW) {
        roundtrip_q4_0_inplace(dst_k);
        roundtrip_q4_0_inplace(dst_v);
    } else if (mode == KV_Q4_FWHT) {
        fwht128(dst_k); roundtrip_q4_0_inplace(dst_k); fwht128(dst_k);
        fwht128(dst_v); roundtrip_q4_0_inplace(dst_v); fwht128(dst_v);
    }
}

static void build_page(ProbeState & st, int g, int pid, KvMode mode) {
    PageSum pg;
    pg.start_tok = pid * PAGE_SIZE;
    for (int hkv = 0; hkv < N_HEAD_KV; ++hkv) {
        float mn[HEAD_DIM], mx[HEAD_DIM], km[HEAD_DIM], vm[HEAD_DIM];
        for (int d = 0; d < HEAD_DIM; ++d) { mn[d] = 1e30f; mx[d] = -1e30f; km[d] = 0.0f; vm[d] = 0.0f; }
        for (int t = pg.start_tok; t < pg.start_tok + PAGE_SIZE; ++t) {
            const float * kp = st.K_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
            const float * vp = st.V_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) {
                mn[d] = std::min(mn[d], kp[d]);
                mx[d] = std::max(mx[d], kp[d]);
                km[d] += kp[d];
                vm[d] += vp[d];
            }
        }
        const float inv = 1.0f / (float) PAGE_SIZE;
        for (int d = 0; d < HEAD_DIM; ++d) { km[d] *= inv; vm[d] *= inv; }
        if (mode == KV_Q4_RAW || mode == KV_Q4_FWHT) {
            roundtrip_q4_0_outward_inplace(mn, false);
            roundtrip_q4_0_outward_inplace(mx, true);
            roundtrip_q4_0_inplace(km);
            roundtrip_q4_0_inplace(vm);
        }
        std::memcpy(pg.k_min[hkv], mn, HEAD_DIM * sizeof(float));
        std::memcpy(pg.k_max[hkv], mx, HEAD_DIM * sizeof(float));
        std::memcpy(pg.k_mean[hkv], km, HEAD_DIM * sizeof(float));
        std::memcpy(pg.v_mean[hkv], vm, HEAD_DIM * sizeof(float));
    }
    st.pages[g].push_back(pg);
}

static void rebuild_use_from_raw(ProbeState & st, KvMode mode) {
    const size_t stride = (size_t) N_HEAD_KV * HEAD_DIM;
    for (int g = 0; g < N_GLOBAL; ++g) {
        int nt = st.n_hist[g];
        st.K_use[g].resize((size_t) nt * stride);
        st.V_use[g].resize((size_t) nt * stride);
        for (int t = 0; t < nt; ++t) {
            for (int hkv = 0; hkv < N_HEAD_KV; ++hkv) {
                size_t off = ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                quantize_kv_into_use(st.K_raw[g].data() + off, st.V_raw[g].data() + off,
                                     st.K_use[g].data() + off, st.V_use[g].data() + off, mode);
            }
        }
        st.pages[g].clear();
        int npg = nt / PAGE_SIZE;
        for (int p = 0; p < npg; ++p) build_page(st, g, p, mode);
    }
}

static void append_kv(ProbeState & st, int g, const float * sk, const float * sv, int nt) {
    const size_t stride = (size_t) N_HEAD_KV * HEAD_DIM;
    int base = st.n_hist[g];
    st.K_raw[g].resize((size_t)(base + nt) * stride);
    st.V_raw[g].resize((size_t)(base + nt) * stride);
    std::memcpy(st.K_raw[g].data() + (size_t) base * stride, sk, (size_t) nt * stride * sizeof(float));
    std::memcpy(st.V_raw[g].data() + (size_t) base * stride, sv, (size_t) nt * stride * sizeof(float));
    if (!st.capture_only) {
        st.K_use[g].resize((size_t)(base + nt) * stride);
        st.V_use[g].resize((size_t)(base + nt) * stride);
        for (int t = 0; t < nt; ++t) {
            for (int hkv = 0; hkv < N_HEAD_KV; ++hkv) {
                size_t off = ((size_t)(base + t) * N_HEAD_KV + hkv) * HEAD_DIM;
                size_t soff = ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                quantize_kv_into_use(sk + soff, sv + soff, st.K_use[g].data() + off, st.V_use[g].data() + off, st.cfg.kv_mode);
            }
        }
        st.n_hist[g] = base + nt;
        int npg = st.n_hist[g] / PAGE_SIZE;
        while ((int) st.pages[g].size() < npg) build_page(st, g, (int) st.pages[g].size(), st.cfg.kv_mode);
    } else {
        st.n_hist[g] = base + nt;
    }
}

static void apply_policy(ProbeState & st, int g, int nt, const float * nat_out, float * out) {
    const int top_k = st.is_prefill ? 24 : st.cfg.top_k;
    const bool use_hier = st.cfg.use_hier;
    const float inv_sd = 1.0f / std::sqrt((float) HEAD_DIM);
    const float log_pg = std::log((float) PAGE_SIZE);

    const int hist_end_tok = std::max(0, st.chunk_start_pos - (REL_EXTENT - 1));
    const int n_hp = std::min((int) st.pages[g].size(), hist_end_tok / PAGE_SIZE);
    if (n_hp <= ANCHOR_PGS + top_k) {
        std::memcpy(out, nat_out, (size_t) nt * N_HEAD * HEAD_DIM * sizeof(float));
        return;
    }

    static std::vector<uint8_t> sel;
    sel.assign((size_t) N_HEAD_KV * n_hp, 0);
    static std::vector<std::pair<float, int>> sc;
    sc.resize(n_hp);
    // Freeze the page mask using only the first query of this chunk.
    const int q_step = nt;
    if (st.is_prefill) ++applied_prefill;
    else ++applied_decode;

    for (int hkv = 0; hkv < N_HEAD_KV; ++hkv) {
        for (int p = 0; p < ANCHOR_PGS; ++p) sel[hkv * n_hp + p] = 1;
        for (int p = ANCHOR_PGS; p < n_hp; ++p) {
            const auto & pg = st.pages[g][p];
            float best = -1e30f;
            for (int ti = 0; ti < nt; ti += q_step) {
                for (int r = 0; r < GQA_GROUP; ++r) {
                    int hq = hkv * GQA_GROUP + r;
                    const float * q = st.cur_q[g].data() + ((size_t) ti * N_HEAD + hq) * HEAD_DIM;
                    float ub = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        float a = q[d] * pg.k_min[hkv][d], b = q[d] * pg.k_max[hkv][d];
                        ub += (a > b ? a : b);
                    }
                    float val = ub * inv_sd + st.cur_bias[g][((size_t) ti * N_HEAD + hq) * BIAS_LEN + REL_EXTENT];
                    if (val > best) best = val;
                }
            }
            sc[p] = {best, p};
        }
        int K = std::min(top_k, n_hp - ANCHOR_PGS);
        std::partial_sort(sc.begin() + ANCHOR_PGS, sc.begin() + ANCHOR_PGS + K, sc.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        for (int i = 0; i < K; ++i) sel[hkv * n_hp + sc[ANCHOR_PGS + i].second] = 1;
        if (st.is_prefill) { st.sum_union += (ANCHOR_PGS + K); st.n_union++; }
    }

    const int recent_start = n_hp * PAGE_SIZE;
    if (!st.is_prefill && n_hp > ANCHOR_PGS + 4) {
        const auto & pg = st.pages[g][n_hp / 2];
        for (int hkv = 0; hkv < N_HEAD_KV; ++hkv) {
            const float * q = st.cur_q[g].data() + (hkv * GQA_GROUP) * HEAD_DIM;
            float ub = 0.0f;
            for (int d = 0; d < HEAD_DIM; ++d) ub += std::max(q[d] * pg.k_min[hkv][d], q[d] * pg.k_max[hkv][d]);
            for (int t = pg.start_tok; t < pg.start_tok + PAGE_SIZE; ++t) {
                const float * kp = st.K_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * kp[d];
                st.n_bchk++;
                if (dot > ub + 1e-3f) st.sum_bviol += 1.0;
            }
        }
    }

    for (int ti = 0; ti < nt; ++ti) {
        const int pos_q = st.chunk_start_pos + ti;
        for (int hq = 0; hq < N_HEAD; ++hq) {
            const int hkv = hq / GQA_GROUP;
            const float * q = st.cur_q[g].data() + ((size_t) ti * N_HEAD + hq) * HEAD_DIM;
            const float * bias = st.cur_bias[g].data() + ((size_t) ti * N_HEAD + hq) * BIAS_LEN;
            const float b_far = bias[REL_EXTENT];

            float m = 0.0f, l = 1.0f;
            float acc[HEAD_DIM] = {0.0f};
            auto add_t = [&](float logit, const float * vp) {
                if (logit > m) {
                    float sc_m = std::exp(m - logit);
                    l = l * sc_m + 1.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) acc[d] = acc[d] * sc_m + vp[d];
                    m = logit;
                } else {
                    float w = std::exp(logit - m);
                    l += w;
                    for (int d = 0; d < HEAD_DIM; ++d) acc[d] += w * vp[d];
                }
            };

            for (int p = 0; p < n_hp; ++p) {
                const auto & pg = st.pages[g][p];
                if (sel[hkv * n_hp + p]) {
                    for (int t = pg.start_tok; t < pg.start_tok + PAGE_SIZE; ++t) {
                        const float * kp = st.K_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                        const float * vp = st.V_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                        float dot = 0.0f;
                        for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * kp[d];
                        add_t(dot * inv_sd + b_far, vp);
                    }
                } else if (use_hier) {
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * pg.k_mean[hkv][d];
                    add_t(dot * inv_sd + b_far + log_pg, pg.v_mean[hkv]);
                }
            }
            for (int t = recent_start; t <= pos_q; ++t) {
                const float * kp = st.K_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                const float * vp = st.V_use[g].data() + ((size_t) t * N_HEAD_KV + hkv) * HEAD_DIM;
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * kp[d];
                int dist = pos_q - t;
                add_t(dot * inv_sd + ((dist >= 0 && dist < REL_EXTENT) ? bias[dist] : b_far), vp);
            }
            float il = 1.0f / l;
            float * dst = out + ((size_t) ti * N_HEAD + hq) * HEAD_DIM;
            const float * nat = nat_out + ((size_t) ti * N_HEAD + hq) * HEAD_DIM;
            double doo = 0.0, n1 = 0.0, n2 = 0.0;
            for (int d = 0; d < HEAD_DIM; ++d) {
                float v = acc[d] * il; dst[d] = v;
                doo += (double) v * nat[d]; n1 += (double) v * v; n2 += (double) nat[d] * nat[d];
            }
            double den = std::sqrt(n1 * n2);
            if (den > 1e-12) { st.sum_cos += doo / den; st.n_cos++; }
        }
    }
}

static std::vector<float> g_pk[N_GLOBAL];
static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (ProbeState *) ud;
    if (!st->active) return false;
    bool ik = exact_layer_name(t->name, "Kcur-", 5);
    bool iv = exact_layer_name(t->name, "Vcur-", 5);
    bool iq = exact_layer_name(t->name, "Qcur-", 5);
    bool ir = exact_layer_name(t->name, "Rcur-", 5);
    bool io = exact_layer_name(t->name, "kqv_out-", 8);
    bool ib = (t->op == GGML_OP_SUB && t->ne[0] == BIAS_LEN && t->ne[1] == N_HEAD);
    if (ask) {
        if (st->capture_only) return (ik || iv) && global_slot(parse_il(t->name)) >= 0;
        if (ik || iv || iq || ir || io) return global_slot(parse_il(t->name)) >= 0;
        return ib;
    }
    if (ik) {
        int g = global_slot(parse_il(t->name)), nt = (int) t->ne[2];
        g_pk[g].resize((size_t) nt * N_HEAD_KV * HEAD_DIM);
        ggml_backend_tensor_get(t, g_pk[g].data(), 0, g_pk[g].size() * sizeof(float));
        return true;
    }
    if (iv) {
        int g = global_slot(parse_il(t->name)), nt = (int) t->ne[2];
        std::vector<float> vb((size_t) nt * N_HEAD_KV * HEAD_DIM);
        ggml_backend_tensor_get(t, vb.data(), 0, vb.size() * sizeof(float));
        append_kv(*st, g, g_pk[g].data(), vb.data(), nt);
        return true;
    }
    if (st->capture_only) return true;
    if (iq) {
        int g = global_slot(parse_il(t->name)), nt = (int) t->ne[2];
        st->cur_q[g].resize((size_t) nt * N_HEAD * HEAD_DIM);
        st->cur_q_nt[g] = nt;
        ggml_backend_tensor_get(t, st->cur_q[g].data(), 0, st->cur_q[g].size() * sizeof(float));
        return true;
    }
    if (ir) { st->expect_bias_g = global_slot(parse_il(t->name)); return true; }
    if (ib) {
        int g = st->expect_bias_g;
        if (g >= 0) {
            int nt = (int) t->ne[2];
            st->cur_bias[g].resize((size_t) nt * N_HEAD * BIAS_LEN);
            st->cur_bias_nt[g] = nt;
            ggml_backend_tensor_get(t, st->cur_bias[g].data(), 0, st->cur_bias[g].size() * sizeof(float));
            st->expect_bias_g = -1;
        }
        return true;
    }
    if (io) {
        int g = global_slot(parse_il(t->name)), nt = (int) t->ne[1];
        if (g >= 0 && st->cur_q_nt[g] == nt && st->cur_bias_nt[g] == nt) {
            bool mod = st->is_prefill ? st->cfg.sparse_prefill : st->cfg.sparse_decode;
            if (mod) {
                std::vector<float> nat((size_t) nt * N_HEAD * HEAD_DIM), out((size_t) nt * N_HEAD * HEAD_DIM);
                ggml_backend_tensor_get(t, nat.data(), 0, nat.size() * sizeof(float));
                apply_policy(*st, g, nt, nat.data(), out.data());
                ggml_backend_tensor_set(t, out.data(), 0, out.size() * sizeof(float));
            }
            st->cur_q_nt[g] = 0; st->cur_bias_nt[g] = 0;
        }
        return true;
    }
    return true;
}

static std::string read_file(const char * p) { std::ifstream f(p, std::ios::binary); std::ostringstream ss; ss << f.rdbuf(); return ss.str(); }
static float logprob(const float * lg, int nv, llama_token tok) {
    float mx = lg[0]; for (int i = 1; i < nv; ++i) mx = std::max(mx, lg[i]);
    double s = 0.0; for (int i = 0; i < nv; ++i) s += std::exp((double) lg[i] - mx);
    return (float)((double) lg[tok] - mx - std::log(s));
}

int main(int argc, char ** argv) {
    if (argc < 6) return 1;
    if (void * h = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_GLOBAL)) {
        if (auto fn = (int (*)(unsigned int)) dlsym(h, "cudaSetDeviceFlags")) fn(0x04);
    }
    setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1);
    ggml_backend_load_all();
    llama_backend_init();

    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::string pstr = read_file(argv[2]), cstr = read_file(argv[3]);
    std::vector<llama_token> pt(32768), ct(512);
    int np = llama_tokenize(vocab, pstr.c_str(), (int) pstr.size(), pt.data(), (int) pt.size(), true, true);
    if(np<=0 || np>32768) return 17;
    pt.resize(np);
    int nc = llama_tokenize(vocab, cstr.c_str(), (int) cstr.size(), ct.data(), (int) ct.size(), false, false);
    if(nc<=0 || nc>512) return 18;
    ct.resize(nc);

    const int n_ctx = std::max(std::atoi(argv[5]), np + 256);
    const int gen_toks = argc > 6 ? std::atoi(argv[6]) : 84;

    ProbeState st;
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 128; cp.n_ubatch = 128;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_Q4_0; cp.type_v = GGML_TYPE_Q4_0;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = eval_cb; cp.cb_eval_user_data = &st;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    llama_batch b = llama_batch_init(128, 0, 1);

    const std::vector<Config> configs = {
        {"native", "dense", KV_FP32, false, false, false, 0},
        {"causal_dense", "causal", KV_Q4_FWHT, true, false, true, 0},
        {"causal_k24", "causal", KV_Q4_FWHT, true, true, true, 24},
        {"causal_k32", "causal", KV_Q4_FWHT, true, true, true, 32},
        {"causal_k48", "causal", KV_Q4_FWHT, true, true, true, 48},
    };

    struct Snap {
        std::vector<uint8_t> state; size_t sz = 0; std::vector<float> logits;
        std::vector<float> Kr[N_GLOBAL], Vr[N_GLOBAL];
        double avg_u = 0.0;
    };
    std::vector<std::pair<std::string, Snap>> snaps;
    auto find_s = [&](const std::string & k) -> Snap * { for (auto & x : snaps) if (x.first == k) return &x.second; return nullptr; };

    FILE * fp = std::fopen(argv[4], "w");
    for (const auto & cfg : configs) {
        thermal_pace(70.0, 76.0);
        st.reset_stats();
        endpoints=old_errors=errors=applied_prefill=applied_decode=0;
        Snap * sn = find_s(cfg.pkey);
        if (!sn) {
            snaps.emplace_back(cfg.pkey, Snap{});
            sn = &snaps.back().second;
            sn->logits.resize(n_vocab);
            llama_memory_clear(llama_get_memory(ctx), true);
            st.clear_kv();
            st.cfg = cfg;
            st.active = true;
            st.is_prefill = true;
            st.capture_only = !cfg.sparse_prefill;
            std::fprintf(stderr, "PREFILL %s (np=%d, sparse=%d)...\n", cfg.pkey, np, (int) cfg.sparse_prefill);
            for (int off = 0; off < np; off += 128) {
                int cnt = std::min(128, np - off);
                st.chunk_start_pos = off;
                b.n_tokens = cnt;
                for (int i = 0; i < cnt; ++i) {
                    b.token[i] = pt[off + i]; b.pos[i] = off + i;
                    b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = (off + i == np - 1) ? 1 : 0;
                }
                if (llama_decode(ctx, b) != 0) return 4;
                if (((off / 128) % 4) == 3) { std::fprintf(stderr,"chunk %d/%d\n",off+cnt,np); thermal_pace(68.0, 76.0); }
            }
            std::memcpy(sn->logits.data(), llama_get_logits_ith(ctx, -1), (size_t) n_vocab * sizeof(float));
            sn->sz = llama_state_seq_get_size(ctx, 0);
            sn->state.resize(sn->sz);
            sn->sz = llama_state_seq_get_data(ctx, sn->state.data(), sn->state.size(), 0);
            for (int g = 0; g < N_GLOBAL; ++g) { sn->Kr[g] = st.K_raw[g]; sn->Vr[g] = st.V_raw[g]; }
            sn->avg_u = st.n_union ? (double) st.sum_union / st.n_union : 0.0;
            st.capture_only = false;
            st.is_prefill = false;
        }

        auto restore = [&]() {
            llama_memory_clear(llama_get_memory(ctx), true);
            if (!sn->sz || llama_state_seq_set_data(ctx, sn->state.data(), sn->sz, 0)!=sn->sz) std::abort();
            for (int g = 0; g < N_GLOBAL; ++g) {
                st.K_raw[g] = sn->Kr[g]; st.V_raw[g] = sn->Vr[g];
                st.n_hist[g] = (int)(st.K_raw[g].size() / ((size_t) N_HEAD_KV * HEAD_DIM));
                st.cur_q_nt[g] = 0; st.cur_bias_nt[g] = 0;
            }
            st.expect_bias_g = -1;
            st.cfg = cfg;
            st.active = true;
            st.is_prefill = false;
            st.capture_only = false;
            if (cfg.sparse_decode) rebuild_use_from_raw(st, cfg.kv_mode);
        };

        restore();
        llama_token next = (llama_token)(std::max_element(sn->logits.begin(), sn->logits.end()) - sn->logits.begin());
        std::string gtxt;
        for (int step = 0; step < gen_toks; ++step) {
            if (step%32==0) thermal_pace(69.0,76.0);
            if (llama_vocab_is_eog(vocab, next)) break;
            char piece[256];
            int pl = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
            if (pl > 0) gtxt.append(piece, pl);
            st.chunk_start_pos = np + step;
            b.n_tokens = 1; b.token[0] = next; b.pos[0] = np + step;
            b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
            if (llama_decode(ctx, b) != 0) return 5;
            const float * lg = llama_get_logits_ith(ctx, 0);
            next = (llama_token)(std::max_element(lg, lg + n_vocab) - lg);
        }

        restore();
        double sum_nll = -logprob(sn->logits.data(), n_vocab, ct[0]);
        int nsc = 1;
        for (int step = 0; step < nc - 1; ++step) {
            if (step%32==0) thermal_pace(69.0,76.0);
            st.chunk_start_pos = np + step;
            b.n_tokens = 1; b.token[0] = ct[step]; b.pos[0] = np + step;
            b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
            if (llama_decode(ctx, b) != 0) return 6;
            sum_nll += -logprob(llama_get_logits_ith(ctx, 0), n_vocab, ct[step + 1]);
            nsc++;
        }
        double nll = sum_nll / nsc;
        double cos_s = st.n_cos ? st.sum_cos / st.n_cos : 1.0;
        double bviol = st.n_bchk ? st.sum_bviol / st.n_bchk : 0.0;
        std::string esc;
        for (unsigned char ch : gtxt) {
            if (ch == '"') esc += "\\\""; else if (ch == '\\') esc += "\\\\";
            else if (ch == '\n') esc += "\\n"; else if (ch >= 32) esc += (char) ch;
        }
        const char * km = cfg.kv_mode == KV_FP32 ? "FP32" : (cfg.kv_mode == KV_Q4_RAW ? "Q4_RAW" : "Q4_FWHT");
        std::fprintf(fp, "{\"endpoints\":%lld,\"legacy_errors\":%lld,\"directed_errors\":%lld,\"prefill_calls\":%lld,\"decode_calls\":%lld,\"dot_checks\":%lld,", endpoints,old_errors,errors,applied_prefill,applied_decode,st.n_bchk);
        std::fprintf(fp, "\"config\":\"%s\",\"kv_mode\":\"%s\",\"sparse_prefill\":%s,\"sparse_decode\":%s,\"use_hier\":%s,\"top_k\":%d,\"prompt_tokens\":%d,\"tf_tokens\":%d,\"mean_nll\":%.6f,\"ppl\":%.4f,\"attn_cos_sim\":%.6f,\"q4_bound_violation_rate\":%.6f,\"avg_prefill_pages\":%.2f,\"gen_text\":\"%s\"}\n",
            cfg.name, cfg.kv_mode==KV_FP32 ? "native_q4" : km, cfg.sparse_prefill?"true":"false", cfg.sparse_decode?"true":"false", cfg.use_hier?"true":"false",
            cfg.top_k, np, nsc, nll, std::exp(nll), cos_s, bviol, sn->avg_u, esc.c_str());
        std::fflush(fp);
        if(errors || (cfg.sparse_decode && !applied_decode) || (st.n_union && !applied_prefill)) return 19;
        std::fprintf(stderr, "CFG %-28s | NLL=%.4f (PPL=%.3f) | cos=%.5f | bviol=%.5f | pref_pg=%.1f\n",
                     cfg.name, nll, std::exp(nll), cos_s, bviol, sn->avg_u);
    }
    std::fclose(fp);
    llama_batch_free(b); llama_free(ctx); llama_model_free(model); llama_backend_free();
    std::printf("HYP038_DONE peak_cpu_c=%.1f peak_gpu_c=%.1f\n", g_peak_cpu_c, g_peak_gpu_c);
    return 0;
}
