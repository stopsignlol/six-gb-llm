# Reproducing the study

Run from the release root. Python 3.10+ needs no third-party packages for analysis. Files in `outputs/` are the archived observations. Use `local/` for new results.

```sh
python -B -m unittest discover -s tests
python -B code/analyze.py
python -B code/envelope.py data/inventory.json --vram 5650 --ram 6200
python -B code/review.py --help
```

The analysis script reconstructs legacy LRU results from archived IDs, compares equal-capacity hit fractions with the GPU sweep, checks page counts and integrity, scores the dense answer and validates both memory sweeps. It rejects an eligible flag on the thermally stopped test. Separate CLI tools support matched llama-bench comparisons and speculative decoding cost estimates.

### Inputs

- TRACE_OPT base `feb4684`. Historical kernel data are selected fields from HYP-021, 022, 023 and 026. These are archival summaries. The raw historical logits, server and machine-specific orchestration remain outside this package.
- `data/trace.csv` contains 67 time steps × 8 global layers × 8 heads from HYP-030, each with 32 page IDs. `legacy_cache.json` contains HYP-035 hit and payload measurements. Each GPU verification reference checks 2,304 words. Group hit fractions use group requests as denominator. Zero misses at cold start would be unexpected. Step zero is excluded from steady statistics.
- The synthetic HYP-036 prompt, answer and decoy file use seed 20261229. All identifiers in the task are fictitious. Treat the prompt as public regression data. The answer is used for scoring and teacher forcing only. The native 8,482-token pass completed before the CPU cutoff. No causal sparse arm completed. Do not score incomplete rows or count this prompt as a fresh benchmark.
- The Qwen4-35B-A3B inventory contains aggregated tensor sizes from the earlier HYP-034 GGUF header inspection. Each input identifies its source repository and filename. Tables Q1 and Q2 are alternatives. The 5,734 MiB sweep is a sensitivity check. The paper uses the planned 5,650 MiB GPU cap. Host memory includes a 1,500 MiB reserve plus 256 MiB staging. Neither the header nor the model is downloaded by the scripts.

### Hardware runs

Use a dedicated Linux NVIDIA device, CUDA 12.8, a compatible C++17 compiler, systemd user services and working hwmon sensors. The thermal guard samples the first GPU and CPU sensors, rejects missing readings and terminates the child process group at 80 °C. Monitor the machine independently. The included probe assumes this model’s exact layout. Never use arbitrary weights or arbitrary input sizes with it.

```sh
mkdir -p local
python3 -B code/thermal_guard.py
python3 -B code/thermal_guard.py --run nvcc -O3 -std=c++17 -arch=sm_75 code/scatter.cu -o local/scatter
systemd-run --user --wait --pipe --collect --working-directory="$PWD" \
  -p CPUQuota=35% -p CPUQuotaPeriodSec=10ms \
  python3 -B code/thermal_guard.py --run python3 -B code/run_scatter.py \
  local/scatter data/trace.csv >local/037.json 2>local/037.log
```

The first unrestricted attempt reached 80 °C on the CPU. Only the complete quota-limited sweep is analyzed. The CPU quota can delay the timer across scheduling periods. The repeat ID changes sweep order, not the synthetic seed. The synthetic case allocates 4,016 historical pages per head and replaces 43 of 128 IDs per step after initialization. A previously replaced ID can recur. No model runs in the scatter benchmark.

### Optional model probe

Supply a local `Majorana-1-1.5bpw.gguf` (5,009,281,472 bytes in this run) and set `MODEL` to its absolute path. No weights are redistributed. The following builds the instrumented probe against the recorded backend revision. The patch matches the working diff on the test machine. Use a fresh checkout.

```sh
git clone https://github.com/SyzygyResearch/llama.cpp-mach1 local/mach1
M="$PWD/local/mach1"
git -C "$M" checkout 257c8b1729cba6efc506d9323646cce12b4f1738
git -C "$M" apply "$PWD/vendor/mach1_tu116_sm75_speedup.patch"
python3 -B code/thermal_guard.py --run cmake -S "$M" -B "$M/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_FA=ON -DGGML_NATIVE=ON
python3 -B code/thermal_guard.py --run cmake --build "$M/build" --target llama -j1
L="$M/build/bin"
python3 -B code/thermal_guard.py --run g++ -O3 -march=native -ffp-contract=off \
  -std=c++17 -I"$M/include" -I"$M/ggml/include" code/causal.cpp -L"$L" \
  -Wl,-rpath,"$L" -lllama -lggml -lggml-base -ldl -o local/causal
export LD_LIBRARY_PATH="$L:/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH"
export GGML_MACH1_D4_TC=0
python3 -B code/thermal_guard.py --run local/causal "${MODEL:?set MODEL}" \
  data/prompt.txt data/continuation.txt local/038.jsonl 9216 84 2>local/038.log
```

Each JSONL row is flushed on completion. The probe holds dense state, reconstructed K/V and snapshots in memory. It may exceed the budget on other systems. The original run stopped during sparse prefill. A zero violation rate with zero checks is undefined. For completed sparse arms, snapshot rebuilds repeat some endpoint checks. Totals are not independent samples.

### Paper

Read the Markdown directly or regenerate the six-page PDF with Python markdown-it-py, Node.js, Playwright and Chromium using `python paper/print.py`. Set `CHROME` to a local Chromium executable when needed. Fonts affect line wrapping. The renderer rejects pages with insufficient footer clearance.
