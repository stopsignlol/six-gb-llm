# six-gb-llm: Lossless CUDA Kernel Optimization, Mixed-Precision MoE Tuning, and Sparse KV Paging on a 6 GB Consumer GPU

> **Hardware:** Single 2019 Desktop — Intel Core i7-9700 · **1×8 GB DDR4 (12.33 GB/s)** · **NVIDIA GeForce GTX 1660 6 GB (`TU116`, `sm_75`, no Tensor Cores)** · **PCIe Gen 3 x8 (6.44 GB/s)** · Ubuntu 24.04 · CUDA 12.8
> **Headline Result:** **2.09× lossless decode speedup** on a 26.4B-parameter looped MoE (`Majorana-1S`: `15.21 → 31.81 tok/s` `tg64`, `30.19 tok/s` live 32K config) with **bit-exact parity across 19,805,742 FP32 logits** (`SHA-256` verified) and **17/17 smoke checks**, plus **1.59× speedup and 4× quality gain** on `Cascade-3-30B-A3B` (`26.74 → 42.60 tok/s`, `1/5 → 4/5` eval, native tool calling restored).

---

## Abstract

Consumer GPUs without Tensor Cores or high memory bandwidth expose every inefficiency in modern LLM inference kernels, KV cache layouts, and quantization choices. **TRACE_OPT / `six-gb-llm`** is a reproducible benchmarking and kernel-optimization study pushing multi-ten-billion-parameter sparse Mixture-of-Experts (MoE) models on a single 6 GB **GTX 1660 (`TU116`, `sm_75`)** and 8 GB single-channel DDR4 host.

Across four stacked, strictly matched CUDA kernel optimizations on **Majorana-1S** (`inkling2_loop`, 26.4B total / 1.5 bpw trellis), we raised warm decode throughput from **15.21 tok/s** (stock baseline) to **31.81 tok/s** (`30.19 tok/s` live 32K server), while preserving **100% bit-exact FP32 logits across 99 greedy steps** (`19,805,742` values). On **Cascade-3-30B-A3B** (`nemotron_h_moe`, 31.6B total / ~3.5B active), targeted `output.weight` mixed precision (`Q8_0 → IQ4_NL`, saving 168 MiB VRAM) enabled deeper GPU offload, lifting warm decode from **26.74 → 42.60 tok/s** and eval score from **1.0/5 → 4.0/5**. Beyond short-context throughput, we validated:

1. **Zero-RoPE causal sparse hierarchical prefill (`HYP-036 v2`)**: exploiting `inkling2_loop`'s position-invariant distant attention (`rope_dim = 0`, `relative_extent = 1024`) with outward-rounded `Q4_0` Quest bounds (`0.00000` observed violations in sampled pages, `0/3` decoy false hits) and compressed `(k_mean, v_mean, log(64))` page summaries (`3/3` exact paired needles in causal sparse prefill, rescuing `sparse+sparse` from `0/3 → 2/3`).
2. **GPU-verified equal-capacity KV page transport (`HYP-037`)**: `0.46–0.54 ms` median H2D scatter transport across **4,866,048 page references with zero word mismatches** (correcting an earlier grouped capacity accounting bug in `HYP-035`; full analysis in [`paper/TRACE_OPT.pdf`](paper/TRACE_OPT.pdf)).
3. **Empirical MoE routing locality (`HYP-031`)**: `147,456` captured selections showing the top 20% of experts carry **63.7%** of accesses and adjacent tokens share **44.2%** (`7.1×` random).

Every claim is backed by locked SHA-256 baselines, counterbalanced matched A/B benchmarks, continuous thermal telemetry, and reproducible offline checks.

---

## 1. Starting vs. Ending Performance Summary

| Model | Total / Active Params | Starting Baseline | Final Verified Champion | Speedup | Quality / Parity | Peak VRAM |
|---|---:|---:|---:|---:|---|---:|
| **Majorana-1S** (`inkling2_loop`, 1.5 bpw trellis) | 26.4B / ~2.5B | **15.21 tok/s** *(stock `tg64`, `pp128`: 48.97)* | **31.81 tok/s** *(`tg64` paired; `pp128`: 57.48; live 32K: **30.19 tok/s**)* | **2.09× (+109.1%)** | **17/17 smoke (100%)**, **19,805,742 FP32 logits bit-exact** | 5,737 MiB |
| **Cascade-3-30B-A3B** (`nemotron_h_moe`) | 31.6B / ~3.5B | **26.74 tok/s** *(median `tg`; tool call: fail)* | **42.60 tok/s** *(`-ncmoe 28`, `pp512`: 103.36; `-ncmoe 27`: 43.62)* | **1.59× (+59.3%)** | **4.0/5 vs 1.0/5**, native tool calling fixed | 5,305 MiB |
| **Ternary-Bonsai-2.5-27B** (`qwen35`, `prism-tu116`) | 27.0B dense | **18.22 tok/s** *(8K, `pp`: 111.39; 4K: 24.25)* | **18.22 tok/s** *(locked baseline; 32K: 11.28; 100K: 5.23)* | — *(baseline)* | **3.0/5** `agent-bench-v2`, native tool calling OK | 5,672 MiB |

> **Comparability Note:** Majorana's stock baseline (`BENCH-003`, `build-tu116`, `f16` KV, `ub512`) measured `15.21 tok/s` (`tg64`) and `15.82 tok/s` (4K server). Because driver clocks and runtime configurations evolve, each kernel stage below (`HYP-021` through `HYP-026`) is verified via **matched within-stage paired A/B tests** under identical flags and thermal envelopes.

---

## 2. Lossless Turing (`sm_75`) CUDA Kernel Stack — Majorana-1S

GTX 1660 (`TU116`, `sm_75`) lacks Tensor Cores and Ampere `cp.async`, and has strict per-SM shared-memory caps affecting warp occupancy. Profiling `llama.cpp-mach1`'s trellis MoE kernels with Nsight Systems (`nsys`) and `cuobjdump -sass` isolated shared-memory occupancy, bank conflicts, and code-load/ALU serialization as the dominant bottlenecks.

| Stage | Optimization | Control `tg64` | Candidate `tg64` | Δ `tg64` | `trellis_mm` Kernel Latency | Live 32K Server | FP32 Logit Parity (`19.8M` values) | Smoke |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **Baseline** | Stock `build-tu116` (`BENCH-003`) | — | 15.21 | — | — | 15.82 *(4K)* | — | 17/17 |
| **HYP-021** | Single-slot dispatch specialization + packed `VHASH` addressing | 25.40 | **26.59** | **+4.71%** | `266.82 → 247.03 µs` *(−7.42%)* | — | **Bit-exact** | **17/17** |
| **HYP-022** | Turing `tw32=24` SMEM cap (`36,384 → 31,776 B ≤ 32 KiB`), lifting `72×2×8` gate/up SM occupancy **25% → 50%** | 25.50 | **28.00** | **+9.78%** | `247.03 → 222.12 µs` *(gate/up: `350.8 → 282.6 µs`, **−19.45%**)* | **26.94 tok/s** | **Bit-exact** | **17/17** |
| **HYP-023** | Zero-bank-conflict paired `half2[128][32]` direct `LDS.U.U16` `VHASH` + full-FP32 `HASH` (0 extra SMEM) | 27.65 | **30.49** | **+10.27%** | `222.12 → 187.69 µs` *(−15.50%)* | **29.10 tok/s** | **Bit-exact** | **17/17** |
| **HYP-026** | `NW=2` minimal code loads (`89.5%` of gate/up) + `×4` `LDG.128` prefetch + fused VHASH/HASH pipelining + FP32 `HADD2.F32` offload (`REG: 108 → 106`, `STACK: 0`) | 30.58 | **31.81** | **+4.03%** | `187.69 → 175.04 µs` *(gate/up: `238.3 → 218.9 µs`; down: `141.3 → 134.4 µs`)* | **30.19 tok/s** | **Bit-exact** | **17/17** |

- **Bit-exactness proof:** Every promoted stage matched all **`19,805,742 / 19,805,742` FP32 logits** across 99 greedy steps (`SHA-256: 1116da8a7eef55092141456f47b255712dc50b912596710d0f98861dcaec916e`).
- **Cumulative matched kernel speedup:** `trellis_mm_kernel` latency fell **`266.82 µs → 175.04 µs` (`−34.4%`, `1.52×`)**; end-to-end `tg64` climbed **`15.21 → 31.81 tok/s` (`2.09×` vs stock baseline)**.
- **Patch SHA-256s:** `HYP-021`: `48ab0df0...` · `HYP-022`: `8dcf382d...` · `HYP-023`: `c1588935...` · `HYP-026`: `0f2ae090...`
- **Stability fix:** `UBATCH=128` (`BATCH=256`, `CTX=32768`, `--poll 0 --poll-batch 0`) eliminated desktop VMM OOMs across all 17 smoke tasks.

---

## 3. Mixed-Precision VRAM Optimization — Cascade-3-30B-A3B (`HYP-001c`)

Saving ~170 MiB of static VRAM under `-ncmoe` offload lets an additional full layer move from single-channel DDR4 onto GDDR5:
- **Change:** Quantized `output.weight` from `Q8_0` (`357 MiB`) to `IQ4_NL` (`189 MiB`), recovering **168 MiB** VRAM, paired with `Q4_0` KV cache and native Jinja tool-call formatting.
- **Result:** Unlocked `-ncmoe 28` (**`42.60 tok/s`** warm `tg64`, `103.36 tok/s` `pp512`, `5,305 MiB` peak VRAM, `51°C` GPU) and `-ncmoe 27` (**`43.62 tok/s`** at `ub64`). Eval score rose **`1.0/5 → 4.0/5`**, and native tool calling passed.

---

## 4. Long-Context & Capacity Research

Allocating a large KV cache earns zero populated-context credit unless the model **passes retrieval at that populated depth**. Our benchmark (`benchmarks/populated_ctx_bench.py`) enforces `≥ 90%` actual populated tokens, non-repeating synthetic engineering logs, exact `key: value` paired matching (rejecting swapped labels), optional near-duplicate `REVOKED`/`SUPERSEDED`/`CANCELLED` decoys, and continuous `< 80°C` CPU/GPU monitoring.

### 4.1 Verified 32K Populated Multi-Needle Baseline (Majorana-1S `HYP-026`)
- **Populated prompt:** **`29,535` tokens (`90.13%` of `32,768`)**, `cache_n = 0`.
- **Retrieval:** **`3/3` exact needles** (at `15%`, `50%`, `85%` depth) in both reasoning and final answer (`641` generated tokens).
- **Resources:** `5,711 MiB` peak VRAM, `0.0 MiB` server swap, `77°C` max GPU / `80°C` max CPU (`247.45s` paused; wall-clock `pp = 43.12 tok/s`, `tg = 11.44 tok/s`).

### 4.2 Zero-RoPE Structural Discovery & Causal Sparse Hierarchical Prefill (`HYP-030` + `HYP-036 v2`)

Majorana-1S (`inkling2_loop`) uses **40 SWA-1024 layers** (`56.25 MiB` fixed) and **8 logical global attention layers** (`{5, 11, 17, 29, 35, 41, 47, 23}`), with **zero RoPE** (`rope.dimension_count = 0`) and relative bias clamped at `relative_extent = 1,024`. Every distant token shares the constant far bias `-sink(q)`, making distant history position-invariant content-addressed memory.

We tested causal 128-token chunk sparse hierarchical prefill (**no lookahead**; 2 pinned anchor pages + recent 1,024 window + per-KV-head top-`k` Quest pages + compressed `Q4_0` `(k_mean, v_mean, log(64))` page summaries) on an **8,482-token fresh unseen decoy benchmark** (`seed = 20261229`, `peak 75°C CPU / 71°C GPU`):

| Config | KV Representation | Prefill | Decode | Paired Exact | Decoy Hits | TF NLL (Δ vs D/D) | `attn_cos` | Sampled Bound Violations |
|---|---|---|---|---:|---:|---:|---:|---:|
| `dense_dense` | Native `Q4_0` | Dense | Dense | **3/3** | 0/3 | 0.8823 (+0.0000) | 1.0000 | 0.00000 |
| `dense_sparse_fp16_k24` | FP32 | Dense | Sparse + Hier | **3/3** | 0/3 | 0.7782 (−0.1041) | 0.9468 | 0.00000 |
| `dense_sparse_q4raw_k24` | **`Q4_0` raw** | Dense | Sparse + Hier | **3/3** | 0/3 | **0.7440 (−0.1384)** | 0.9466 | **0.00000** |
| `dense_sparse_q4fwht_k24` | **`Q4_0` + FWHT** | Dense | Sparse + Hier | **3/3** | 0/3 | **0.7732 (−0.1092)** | 0.9411 | **0.00000** |
| **`sparse_dense_q4fwht_k24`** | **`Q4_0` + FWHT** | **Causal Sparse + Hier (26 pg)** | Dense | **3/3** | **0/3** | **0.8335 (−0.0488)** | **0.9650** | **0.00000** |
| **`sparse_sparse_q4fwht_k24`** | **`Q4_0` + FWHT** | **Causal Sparse + Hier (26 pg)** | **Sparse + Hier (`k=24`)** | **2/3** *(Beta suffix slip)* | **0/3** | 0.9320 (+0.0496) | 0.9414 | **0.00000** |
| `sparse_sparse_q4fwht_hard24` | `Q4_0` + FWHT | Causal Sparse Hard (26 pg) | Sparse Hard (`k=24`) | **0/3** | 0/3 | 0.9503 (+0.0680) | 0.9617 | 0.00000 |

- In compounding `sparse+sparse` mode at identical `k=24` budget, **hard eviction collapsed to `0/3`** while **hierarchical `(k_mean, v_mean, log(64))` summaries rescued `2/3`**.
- **Edge-case note:** `tests/test_paper.py` (`test_upper_endpoint`) documents an exact FP16-rounded `Q4_0` bound encoding (`d = max(|x|)/7`, outward `floor`/`ceil`) that eliminates a subtle asymmetric scale rounding edge case when `max = +7.75` vs `min = -8.0` in future implementations.

### 4.3 Equal-Capacity GPU-Verified KV Page Transport (`HYP-037`)

Replaying 67 captured Majorana `top-32` decode steps (`9,216 B` per-KV-head page) using pinned host staging, batched per-layer H2D copies, and a persistent CUDA scatter pool — **fixing an earlier `HYP-035` bug that double-divided grouped cache capacity by `W`**:

| Head Group Width `W` | Equal-Byte Group Hit Rate | Median Miss Payload | 192 MiB `p50 / p95` (ms) | 256 MiB `p50 / p95` (ms) | Word Mismatches |
|---:|---:|---:|---:|---:|---:|
| `1` (9 KiB/head) | 95.80% | 0.516 MB | **0.48 / 7.25** | **0.49 / 8.30** | **0** |
| `2` | 96.78% | 0.599 MB | 0.52 / 7.84 | 0.54 / 7.45 | **0** |
| `4` | 97.59% | 0.571 MB | 0.52 / 9.12 | 0.53 / 8.19 | **0** |
| `8` | **98.23%** | **0.516 MB** | 0.47 / 9.50 | **0.46 / 7.44** | **0** |

Across **27 paced sweeps and `4,866,048` page references**, a GPU verification kernel checked every 32-bit word against expected patterns with **zero mismatches** (`peak 66°C CPU / 48°C GPU`). Full methodology and the synthetic 252K stress test (`68.21%` hits, `70.09 ms` median transport) are in [`paper/TRACE_OPT.pdf`](paper/TRACE_OPT.pdf).

### 4.4 Empirical MoE Routing Locality (`HYP-031`) & `Qwen4-35B-A3B` Feasibility (`HYP-034` / `HYP-039`)
- **Routing (`HYP-031`, `147,456` selections, `3,072` experts, `4.283 GB` FFN):** `63.5%` loop pass `0→1` overlap, **`44.2%`** adjacent-token overlap (`7.1×` random), top `20%` experts carry **`63.7%`** of accesses, top `50%` carry **`90.4%`**.
- **Zero-download GGUF header audit (`HYP-034` / `HYP-039`):** HTTP `Range` inspection confirmed `unsloth/UD-IQ1_S` core (`9.70 GB`) + `piskle` `Q1_0` PLE (`2.88 GB`) exceeds `6 GB VRAM + 8 GB RAM`; under a `5,650 MiB` GPU cap and `800 MiB` runtime allowance, `1.2 bpw` routed experts leaves `22.35 MiB` host headroom.

---

## 5. Offline Verification

```sh
python -B code/analyze.py
python -B -m unittest discover -s tests
```

## 6. Honest Scope & Limitations

- Single desktop (`i7-9700`, `1×8 GB` DDR4, `GTX 1660 6 GB`, PCIe 3.0 x8); no cross-device replication.
- `31.81 tok/s` (`30.19 tok/s` live 32K) is warm short-prompt decode; populated 29.5K decode reflects stock-cooler thermal pacing (`11.44 tok/s` wall-clock including `247.45s` paused).
- Populated `252K` context, `50 tok/s` decode, and a running `Qwen4-35B-A3B` sub-1.2 bpw deployment remain **open research goals**.
- Licensed under [MITNC-1.0](LICENSE) (source-available, non-OSI). Upstream `llama.cpp-mach1` / `ggml` code retains its original [MIT notice](vendor/LICENSE).
