# six-gb-llm

**Pushing 26B–35B sparse MoE LLMs on a single 6 GB GTX 1660 (`TU116`, `sm_75`, no Tensor Cores) and 8 GB single-channel DDR4.**

[Read the Full Paper (`PAPER.md`)](PAPER.md) · [Capacity Study PDF (`paper/TRACE_OPT.pdf`)](paper/TRACE_OPT.pdf) · [Reproduce Offline (`REPRODUCE.md`)](REPRODUCE.md) · [License (`MITNC-1.0`)](LICENSE)

---

## Headline Results

All measurements were taken on **one 2019 consumer desktop**: Intel Core i7-9700 · `1×8 GB` DDR4 (`12.33 GB/s`) · **NVIDIA GeForce GTX 1660 6 GB (`TU116`, `sm_75`)** · PCIe Gen 3 x8 (`6.44 GB/s`) · Ubuntu 24.04 · CUDA 12.8.

| Model | Params | Start | Final Verified | Gain | Quality / Parity | Peak VRAM |
|---|---:|---:|---:|---:|---|---:|
| **Majorana-1S** (`inkling2_loop`, 1.5 bpw trellis) | 26.4B / ~2.5B active | **15.21 tok/s** *(stock `tg64`)* | **31.81 tok/s** *(`tg64` paired; **30.19 tok/s** live 32K)* | **2.09× (+109.1%)** | **17/17 smoke (100%)**, **19,805,742 FP32 logits bit-exact** | 5,737 MiB |
| **Cascade-3-30B-A3B** (`nemotron_h_moe`) | 31.6B / ~3.5B active | **26.74 tok/s** *(median `tg`)* | **42.60 tok/s** *(`-ncmoe 28`, `pp512`: 103.36; `-ncmoe 27`: 43.62)* | **1.59× (+59.3%)** | **4.0/5 vs 1.0/5**, native tool calling fixed | 5,305 MiB |
| **Ternary-Bonsai-2.5-27B** (`qwen35`, `prism-tu116`) | 27.0B dense | **18.22 tok/s** *(8K; 4K: 24.25)* | **18.22 tok/s** *(locked baseline; 100K: 5.23)* | — | **3.0/5** `agent-bench-v2`, native tool calling OK | 5,672 MiB |

### Majorana-1S Lossless Kernel Stack (Matched Paired A/Bs)

| Stage | Change | Control → Candidate `tg64` | `trellis_mm` Latency | Live 32K | FP32 Parity | Smoke |
|---|---|---:|---:|---:|---|---:|
| **Baseline** | Stock `build-tu116` (`BENCH-003`) | 15.21 | — | 15.82 *(4K)* | — | 17/17 |
| **HYP-021** | Single-slot dispatch + packed `VHASH` | `25.40 → 26.59` **(+4.71%)** | `266.82 → 247.03 µs` | — | Bit-exact (`19.8M`) | 17/17 |
| **HYP-022** | Turing `tw32=24` SMEM cap (`31,776 B ≤ 32 KiB`), **25% → 50%** SM occupancy | `25.50 → 28.00` **(+9.78%)** | `247.03 → 222.12 µs` *(gate/up −19.45%)* | **26.94 tok/s** | Bit-exact (`19.8M`) | 17/17 |
| **HYP-023** | Zero-bank-conflict paired `half2[128][32]` direct `LDS.U.U16` `VHASH` + FP32 `HASH` | `27.65 → 30.49` **(+10.27%)** | `222.12 → 187.69 µs` | **29.10 tok/s** | Bit-exact (`19.8M`) | 17/17 |
| **HYP-026** | `NW=2` + `×4 LDG.128` prefetch + fused pipeline + FP32 `HADD2.F32` (`REG: 108 → 106`, `STACK: 0`) | `30.58 → 31.81` **(+4.03%)** | `187.69 → 175.04 µs` | **30.19 tok/s** | Bit-exact (`19.8M`) | 17/17 |

*Every promoted stage matches all **19,805,742 / 19,805,742** FP32 logits across 99 greedy steps (`SHA-256: 1116da8a7eef55092141456f47b255712dc50b912596710d0f98861dcaec916e`).*

### Long-Context, KV Transport & Capacity Studies

- **Verified 32K populated baseline:** `29,535` tokens (`90.13%` fill, `cache_n = 0`), **`3/3` exact needles**, `5,711 MiB` VRAM, `0.0 MiB` server swap (`results/studies/baseline_32k_populated.json`).
- **Causal sparse hierarchical prefill (`HYP-036 v2`):** Exploiting Majorana-1S's zero-RoPE architecture (`rope_dim = 0`, `relative_extent = 1,024`) on an 8,482-token fresh unseen decoy benchmark (`seed = 20261229`, `75°C` CPU / `71°C` GPU): **`sparse_dense_q4fwht_k24`** achieved **`3/3` exact paired needles**, **`0/3` decoys**, `NLL = 0.8335` (vs `0.8823` dense); hierarchical `(k_mean, v_mean, log(64))` summaries lifted `sparse+sparse` from **`0/3` (hard eviction) → `2/3`** at equal `k=24` budget (`results/studies/hyp036_sparse_prefill.json`).
- **GPU-verified KV page transport (`HYP-037`):** Equal-byte cache replay + pinned H2D scatter on GTX 1660 achieved **`95.80%–98.23%` hits**, **`0.46–0.54 ms`** median transport, and **zero word mismatches across `4,866,048` page references** (correcting an earlier `HYP-035` double-division accounting bug; see `paper/TRACE_OPT.pdf`).
- **MoE routing locality (`HYP-031`):** `147,456` captured expert selections show **`63.7%`** of held-out accesses hit the top 20% of experts and **`44.2%`** adjacent-token overlap (`7.1×` random).
- **Zero-download `Qwen4-35B-A3B` audit (`HYP-034` / `HYP-039`):** HTTP `Range` GGUF header inspection confirmed `unsloth/UD-IQ1_S` core (`9.70 GB`) + `Q1_0` PLE (`2.88 GB`) exceeds `6 GB VRAM + 8 GB RAM`; under a `5,650 MiB` GPU cap and `800 MiB` runtime allowance, `1.2 bpw` routed experts leaves `22.35 MiB` host headroom.

---

## Verify Offline (No GPU, Model, or Network Required)

```sh
python -B code/analyze.py
python -B -m unittest discover -s tests
python -B code/review.py --help
```

---

## Repository Layout

```text
six-gb-llm/
├── PAPER.md                # Full research paper (Majorana 2.09x, Cascade 1.59x, HYP-030..039)
├── paper/
│   ├── TRACE_OPT.pdf       # 6-page capacity addendum PDF (HYP-037 to HYP-039)
│   └── TRACE_OPT.md        # Source for TRACE_OPT.pdf
├── results/
│   ├── majorana/           # Locked baseline + HYP-021, 022, 023, 026 result JSONs
│   ├── cascade/            # Locked baseline + HYP-001c mixed-precision results
│   ├── bonsai/             # Locked baseline
│   └── studies/            # 32K populated baseline, HYP-030, 031, 034, 036 v2 JSONs
├── benchmarks/             # populated_ctx_bench.py (strict <80C, paired matching, decoys)
├── code/                   # Offline analyzers, CUDA scatter bench, causal & header probes
├── data/                   # Recorded 67-step trace, history, needles, inventory
├── outputs/                # HYP-037, 038, 039 verified JSON outputs
├── vendor/                 # Upstream mach1 sm_75 patch + ggml MIT license
├── tests/                  # Offline regression test suite
└── LICENSE                 # MITNC-1.0
```

---

## Honest Scope

All numbers are from **one** GTX 1660 / i7-9700 / 8 GB DDR4 machine. Warm short-prompt decode reached **31.81 tok/s** (`30.19 tok/s` live 32K config). **Populated 252K context, 50 tok/s decode, and a running 35B `Qwen4` deployment remain open goals**—not claimed here.

---

## Terms & Attribution

Original material is source-available under [MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`), the [Anthropic-specific version](https://github.com/the-shop/mitnc/tree/c60939f0d38bcd3368c16680de33d2cf96adb87a) published by The Shop. Section 2 excludes Anthropic and related parties from training and other uses; independent users may choose their own tools under Section 2(c). This license is distinct from standard MIT and outside the [Open Source Definition](https://opensource.org/osd).

The backend patch in `vendor/` contains material from [llama.cpp-mach1](https://github.com/SyzygyResearch/llama.cpp-mach1). Original `ggml` material retains its [MIT notice](vendor/LICENSE). Third-party code, model weights, and external papers remain governed by their respective terms.
