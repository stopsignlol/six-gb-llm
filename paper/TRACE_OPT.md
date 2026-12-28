# How much context fits on a GTX 1660?

**TRACE_OPT contributors** · Systems research report · 28 December 2026

### Abstract

On a 6 GB graphics card, a model can allocate a large context and still fail when asked to use it. We studied that gap on a single GTX 1660 and 8 GB host, separating three questions. Can a cache move the requested pages correctly? Can an approximate attention rule recover specific facts? Can a larger model fit alongside its working memory?

A corrected cache replay changes the conclusion of an earlier experiment. For groups of eight heads, the replay hit rate rises from **0% to 98.23%** once all widths receive the same byte budget. The short trace fits in the cache, so this result provides little evidence about eviction at 252 Ki tokens. A causal retrieval test stopped at the thermal limit before yielding a sparse result. Finally, accounting for fixed tensors, a separate embedding table and runtime memory puts a proposed 35B deployment close to its limit even at **1.2 bits per routed weight**.

### Where the engine started

The archive records four stages of short-context Majorana-1S kernel tuning. Each reported 17/17 smoke checks and exact agreement on 19,805,742 FP32 logits across 99 greedy steps against its respective reference. The table preserves each local comparison. Clock state and run conditions varied between stages.

| Archive | Kernel change | Reference tok/s | Candidate tok/s |
|:--|:--|--:|--:|
| HYP-021 | Trellis specialization | 21.45 | 26.59 |
| HYP-022 | Gate/up shared memory | 25.50 | 28.00 |
| HYP-023 | Packed half arithmetic and lookup | 27.65 | 30.49 |
| HYP-026 | Routed weight unpacking | 30.58 | 31.81 |

The first row uses the recorded baseline. Later rows use within-stage paired means. These are warm decode measurements. Even the separate 30.19 tok/s result with a 32K server configuration says little about decoding after ingesting 32K tokens.

> **Scope.** We establish a cache accounting correction, report one controlled retrieval case and derive a memory budget. Populated 252 Ki context, a running 35B model and 50 tok/s remain unverified.

Historical speed summaries are in `data/history.json`.

<!-- page -->

## 01  /  Compare caches at equal capacity

A 64-token page for one KV head occupies 9,216 bytes in this layout. With eight layers and eight KV heads, the available historical slots per head are **floor(pool bytes / (64 × 9,216)) − 16**. The final term reserves 1,024 recent tokens. A group of *W* heads costs *W* times more per page but there are 1/*W* as many groups. The two factors cancel.

HYP-035 divided the slot count by *W* again. At 256 MiB this left only 54 historical slots for an eight-head group instead of 439. All 536 layer-steps requested more than 54 distinct pages. Replaying sorted LRU insertions left **26,490 requested group pages missing** at the end of their respective steps. The old timing stopped at staging and could miss that failure.

### HYP-037  /  Verified transport

We replayed 67 steps of per-head top-32 page IDs from a 17,670-token Majorana run. Payloads are deterministic test patterns. On a miss the host gathers into pinned memory and transfers each layer’s batch. CUDA scatters pages into persistent slots. Victim selection protects the current request. A separate GPU kernel compares every 32-bit word of each requested page with its expected pattern after every step.

| Width | Group hits | MB p50 | 192 MiB p50 / p95 | 256 MiB p50 / p95 |
|:--|--:|--:|--:|--:|
| 1 | 95.80% | 0.516 | 0.48 / 7.25 | 0.49 / 8.30 |
| 2 | 96.78% | 0.599 | 0.52 / 7.84 | 0.54 / 7.45 |
| 4 | 97.59% | 0.571 | 0.52 / 9.12 | 0.53 / 8.19 |
| 8 | 98.23% | 0.516 | 0.47 / 9.50 | 0.46 / 7.44 |

Times are milliseconds per step, medians of three run-level percentiles. We reversed the order on the middle sweep. Cold step zero and verification are excluded. Timings include lookup, gather, copies, scatter, slot references and synchronization. Selection, attention and generation are outside the timer. MB measures decimal payload bytes on misses.

A first sweep stopped at the CPU limit. The complete sweep ran under a 35% single-core quota with 10 ms periods, so scheduler delays affect the tails. In a separate synthetic stress case (192 MiB, width 1, 4,016 pages per head, k=128), hits fell to 68.21%, with 23.96 MB median misses and 70.09 ms median transport. Across 27 runs, **4,866,048 page references** produced zero word mismatches.

> **Interpretation.** Both pools hold every page ID in the short trace. A higher grouped hit fraction counts fewer, wider requests. It does not establish lower transfer cost or a preferred head width under sustained eviction.

<!-- page -->

## 02  /  Test retrieval without lookahead

Majorana-1S has eight global attention layers and forty layers with a 1,024-token sliding window in the inspected configuration. Global attention has no rotary dimensions and uses one relative bias entry for distances of at least 1,024. This lets the selector reuse a far-position bias. Keys and values can still encode contextual information. The architecture alone provides no guarantee of tight bounds.

### HYP-038  /  One matched prompt

We reused an 8,482-token synthetic engineering prompt with active facts at approximately 15%, 50% and 85% depth and three misleading alternatives. This is a regression case from HYP-036. The earlier implementation could use later queries in a 128-token chunk to choose pages for earlier queries. Here **only the first query position** selects the historical mask for that chunk. A causal token loop limits access to the visible prefix.

Each KV head keeps two anchor pages, the recent suffix and up to 24 historical pages during prefill. The selector maximizes a [Quest](https://arxiv.org/abs/2406.10774)-style bound across three query heads. Each unselected page contributes one mean key and value with log(64) added to its score. This preserves multiplicity when scores coincide. It approximates the softmax when scores vary.

| Arm | Prefill | Decode | Paired facts | NLL |
|:--|:--|:--|--:|--:|
| Native Q4_0 | Dense | Dense | 3/3 | 0.882313 |
| Causal control | Sparse | Dense | Incomplete | — |
| Causal k24, k32, k48 | Sparse | Sparse | Incomplete | — |

Greedy generation is capped at 84 tokens. Each expected key must occur exactly once as a correctly paired line. We flag any decoy value. Mean negative log likelihood (NLL) uses a separate 98-token teacher-forced continuation that includes a closing sentence. The planned sparse arms would restore the same snapshot before each generation and scoring pass.

> **Thermal stop.** The dense answer contained zero decoy values. The last logged sparse milestone was 5,120 of 8,482 tokens. At a CPU sample of 80 °C the guard ended the process before the sparse prefill snapshot could be scored. We draw no causal retrieval conclusion.

The probe replaces attention outputs on an otherwise dense backend. It round-trips transformed keys and values through simulated Q4_0 with a Walsh–Hadamard transform. Native Q4 and the CPU reconstruction can differ. This experiment cannot measure the memory or speed of a deployed sparse cache.

<!-- page -->

## 03  /  Check bounds and context claims

### Why zero sampled errors can be misleading

For each page coordinate, a query contributes the larger of its products with the minimum and maximum key coordinate. Summing these maxima bounds each key’s dot product if every interval contains its original endpoints. Sampling some dot products can miss an inward-rounded endpoint because slack in other dimensions can hide the error.

HYP-038 checks both rules against the same pre-quantization extrema. The earlier rule expands a nearest Q4 reconstruction by half a scale step. Its signed code range is asymmetric. The new rule chooses a positive binary16 scale rounded up from the block maximum magnitude divided by seven, then rounds minima down and maxima up. An all-zero block maps to zero.

> **Counterexample.** Consider a block of upper extrema [−8, 7.75, 0, …]. With scale 1, the largest signed code is 7. Half a step of padding gives 7.5, below 7.75. This invalidates a universal containment claim even if sampled dot products pass.

The included unit test constructs this block and checks both directed endpoints. The thermal stop left no completed sparse model arm. We cannot estimate how often the issue occurs in real keys or whether the revised ranking improves retrieval.

These checks cover the page extrema after the simulated key round trip. The separate dot-product test samples a middle page and the first query head of each group during sparse decode. A zero shown for an unexecuted test has no evidentiary value. A conservative bound also says little about the quality of the ranking.

### What counts as populated context?

TRACE_OPT requires a fresh prompt filling at least 90% of the requested context, server-side token counts, no cached prefix or truncation, strict paired retrieval at all three depths and sampled CPU and GPU temperatures below 80 °C. The original 32K run ingested 29,535 of 32,768 tokens and recovered all three facts. Its CPU peak reached exactly 80 °C. We exclude it from current qualification.

| Requested capacity | Minimum fresh tokens | Evidence available |
|:--|--:|:--|
| 32 Ki | 29,492 | Historical run failed the revised thermal gate |
| 252 Ki | 232,244 | Allocation and simulated traffic only |

The next test should use a real bounded allocator, fresh seeds, decoys and a dense control. Record swaps, peak memory, wall time and retrieval per prompt. Extend evaluation beyond exact copying to aggregation and multi-hop tasks following [RULER](https://arxiv.org/abs/2404.06654).

<!-- page -->

## 04  /  Budget a 35B model from tensors

A bits-per-weight estimate applied to every parameter hides fixed tensors, scales and separate tables. HYP-039 combines one archived UD-IQ1_S core inventory from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with one candidate PLE table from [piskle](https://huggingface.co/piskle/Qwen4-35B-A3B-PLE-GGUF). Pairing the two is a planning assumption. We did not test compatibility or load weights.

The core contains 33,017,561,088 routed parameters occupying 7,488 MiB. Its remaining 1,801.81 MiB includes 40.16 MiB of auxiliary tensors. The separate Q1 table uses 2,746.64 MiB. We reserve 1,500 MiB for host services and 256 MiB for staging within a 6,200 MiB host cap. A Q2 table alone uses 5,493.29 MiB, exceeding that cap once reserves are included.

### Host memory under the stricter GPU budget

With fixed tensors on GPU, routed weights fill the remaining GPU space. The host stores the spill. One stored bit per routed parameter costs 3,936 MiB. Effective precision here includes all encoding overhead. We varied the GPU cap, table, routed representation and runtime allowance across 112 combinations.

| Routed format | GPU overhead | Host need | Host margin |
|:--|--:|--:|--:|
| Published | 600 MiB | 8,742.45 MiB | −2,542.45 MiB |
| 1.50 bits | 600 MiB | 7,158.45 MiB | −958.45 MiB |
| 1.20 bits | 400 MiB | 5,777.65 MiB | +422.35 MiB |
| 1.20 bits | 600 MiB | 5,977.65 MiB | +222.35 MiB |
| 1.20 bits | 800 MiB | 6,177.65 MiB | +22.35 MiB |
| 1.20 bits | 1,000 MiB | 6,377.65 MiB | −177.65 MiB |

At 5,650 MiB GPU capacity and 600 MiB runtime allowance, the ceiling is **1.25649 bits per routed weight**. Raising the GPU cap to 5,734 MiB raises the ceiling to 1.27783. The extra 84 MiB changes a marginal fit without changing the underlying model.

> **Decision.** Measure actual packed bytes and held-out quality on a small set of experts before attempting a full conversion. At 1.2 bits with an 800 MiB runtime allowance, only 22.35 MiB remains for any uncounted host allocations under the stricter plan.

This is a placement calculation. It omits transient loader copies, fragmentation, bandwidth, routing quality and any extra context memory beyond the allowance. A successful placement would still need a zero-swap load test and a populated-context evaluation.

<!-- page -->

## 05  /  What the evidence supports

The cache experiment removes the main argument for rejecting wide fetches on short traces. It also identifies the missing comparison. At longer lengths, remeasure widths on the same recorded requests with equal bytes and report the tail of actual miss traffic. Separate selection time from transport and measure end-to-end decode before attributing a speedup.

For larger models, measure compression on the target architecture. A routing distribution copied from another model cannot validate pruning or mixed precision. A 100B parameter model at one stored bit per parameter already consumes about 11.64 GiB before scratch space, caches, host services or higher-precision tensors. That rules out assuming effortless full residency on this node. A streamed design would need a measured working set and sustainable storage throughput.

### Related work

- [Quest](https://arxiv.org/abs/2406.10774) motivates query-dependent selection with page extrema. [RetrievalAttention](https://arxiv.org/abs/2409.10516) studies offloaded KV retrieval. Our transport experiment isolates a narrower question about grouping and residency.
- [MInference](https://arxiv.org/abs/2407.02490) studies sparse prefill. Our probe implements a fixed first-query mask. [RULER](https://arxiv.org/abs/2404.06654) motivates testing useful context across tasks.
- [QMoE](https://arxiv.org/abs/2310.16795) demonstrates extreme compression on a different MoE architecture. It gives a reason to evaluate a codec, without establishing achievable quality on this 35B target.

### Measurement record

Ubuntu 24.04 · Core i7-9700 · 7,761 MiB visible host RAM · GTX 1660 (TU116, sm_75) · 5,748 MiB reported by the backend · CUDA 12.8. One machine, no cross-device replication. Thermal samples can miss peaks between observations.

| Measurement | CPU peak | GPU peak | Disposition |
|:--|--:|--:|:--|
| HYP-037 initial | 80 °C | 51 °C | Stopped |
| HYP-037 paced | 66 °C | 48 °C | 27 runs complete |
| HYP-038 | 80 °C | 66 °C | Stopped |
| HYP-039, both sweeps | 73 °C | 57 °C | Offline arithmetic |

Run `python -B code/analyze.py` for the numerical checks. See `REPRODUCE.md` for build details, input provenance and limitations. The original material is source-available under MITNC-1.0. Upstream components retain their own terms.
