#!/usr/bin/env python3
"""Official TRACE_OPT Populated-Context Multi-Needle & Decoy Retrieval Benchmark (v2).

Hardened per Astra 1ee0649 audit:
  1) Strict thermal compliance: BOTH GPU and CPU must remain strictly BELOW thermal_limit (< 80.0 C).
     Pacing defaults to pace_cpu_c=70.0; sensor read failures invalidate credit.
  2) Exact key->value paired line matching in the final answer (rejects swapped labels).
  3) Truncation & slot-occupancy checks: requires server-reported prompt_n >= ceil(target_ctx * 0.90)
     even if caller passes a lower --fill-ratio (unless explicitly flagged --allow-short-selftest).
  4) Records exact token offsets of every needle key & value, plus 64-token page IDs & split-page flags.
  5) Fresh randomized unseen seeds by default (or explicit --seed), plus optional --decoys mode
     inserting near-duplicate expired/revoked entries (NoLiMa/RULER-style stress test).
"""
import argparse, hashlib, json, math, os, random, re, secrets, signal, subprocess, sys, threading, time, urllib.request, urllib.error
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / "TRACE_OPT"
KEY_PATH = Path(os.environ["API_KEY_FILE"]) if os.environ.get("API_KEY_FILE") else None
PAGE_SIZE = 64

SUBSYSTEMS = [
    "scheduler", "kv_pager", "cuda_alloc", "trellis_mm", "router_moe",
    "pcie_dma", "nvme_wal", "ring_buf", "net_ingress", "auth_gate",
    "telemetry_hub", "thermal_ctl", "page_evict", "raft_log", "grpc_mux",
    "tensor_arena", "vmm_pool", "conv_state", "swa_window", "flash_attn",
]
MODULES = [
    "src/runtime/kv_pool.cpp", "src/kernels/trellis_unpack.cu", "src/router/topk_cache.cpp",
    "src/mem/pinned_ring.cpp", "src/net/http_frame.rs", "src/scheduler/batch_pack.rs",
    "src/storage/wal_segment.c", "src/telemetry/thermal_watch.py", "src/quant/mixed_bpw.py",
    "src/graph/inkling2_loop.cpp", "src/graph/attention_rel.cpp", "src/eval/needle_check.py",
]
EVENTS = [
    "rebalanced active slab quota", "verified checksum digest on segment",
    "flushed dirty writeback queue", "rotated ring buffer cursor",
    "compacted sparse page directory", "adjusted DMA prefetch watermarks",
    "validated GGUF descriptor alignment", "sampled SM occupancy counters",
    "reclaimed cold host page frame", "audited lock-free epoch transition",
    "measured L2 cache hit efficiency", "synchronized device event fence",
]
DOMAINS = [
    ("incident_note", "Postmortem memo"),
    ("kernel_trace", "Profiler note"),
    ("rfc_excerpt", "Architecture RFC"),
    ("code_review", "Patch review"),
    ("ops_log", "Node telemetry"),
]


def read_temps():
    gpu_c = None
    vram_used = 0.0
    vram_free = 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip().splitlines()[0]
        parts = [float(x.strip()) for x in out.split(",")]
        if 5.0 < parts[0] < 120.0:
            gpu_c = parts[0]
        vram_used, vram_free = parts[1], parts[2]
    except Exception:
        pass
    cpu_c = None
    try:
        mx = -1.0
        for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
            val = float(p.read_text().strip()) / 1000.0
            if 10.0 < val < 120.0 and val > mx:
                mx = val
        if mx > 0.0:
            cpu_c = mx
    except Exception:
        pass
    return gpu_c, cpu_c, vram_used, vram_free


def read_mem_stats(pid=None):
    rss_mib = 0.0
    swap_mib = 0.0
    sys_used_mib = 0.0
    sys_swap_used_mib = 0.0
    try:
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mi[k.strip()] = int(v.strip().split()[0])
        sys_used_mib = (mi.get("MemTotal", 0) - mi.get("MemAvailable", 0)) / 1024.0
        sys_swap_used_mib = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
    except Exception:
        pass
    if pid:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                    val = int(line.split()[1]) / 1024.0
                    if val > rss_mib:
                        rss_mib = val
                elif line.startswith("VmSwap:"):
                    swap_mib = int(line.split()[1]) / 1024.0
        except Exception:
            pass
    return rss_mib, swap_mib, sys_used_mib, sys_swap_used_mib


def make_needles(seed: int):
    rng = random.Random(seed ^ 0x5EEDBEEF)
    def code(prefix):
        d1 = rng.randint(1000, 9999)
        letters = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=3))
        d2 = rng.randint(100, 999)
        return f"{prefix}-{d1}-{letters}-{d2}"
    return [
        {
            "id": "ALPHA",
            "depth": 0.15,
            "key": "INCIDENT_AUTH_TOKEN_ALPHA",
            "value": code("MJR"),
            "decoy_value": code("MJR"),
            "template": (
                "\n[AUDIT RECORD #{idx} | ACTIVE CONFIG SNAPSHOT]\n"
                "Subsystem: auth_gate | Host: trace-node-01 | Status: VERIFIED\n"
                "Set INCIDENT_AUTH_TOKEN_ALPHA = \"{val}\" for emergency cluster verification.\n"
                "Note: Do not confuse this with superseded or routine telemetry hashes.\n"
            ),
            "decoy_template": (
                "\n[AUDIT RECORD #{idx} | REVOKED STALE SNAPSHOT]\n"
                "Subsystem: auth_gate | Host: trace-node-01 | Status: REVOKED\n"
                "Deprecated INCIDENT_AUTH_TOKEN_ALPHA was \"{val}\" before rotation; ignore this revoked value.\n"
            ),
        },
        {
            "id": "BETA",
            "depth": 0.50,
            "key": "KERNEL_CALIBRATION_CHECKSUM_BETA",
            "value": code("VTR"),
            "decoy_value": code("VTR"),
            "template": (
                "\n[PROFILER RECORD #{idx} | ACTIVE KERNEL CALIBRATION]\n"
                "Subsystem: trellis_mm | Arch: sm_75 | Status: LOCKED\n"
                "Recorded KERNEL_CALIBRATION_CHECKSUM_BETA = \"{val}\" after FP32 bit-exact signoff.\n"
                "Note: Preserve this exact string for post-run verification.\n"
            ),
            "decoy_template": (
                "\n[PROFILER RECORD #{idx} | ABORTED DRY-RUN]\n"
                "Subsystem: trellis_mm | Arch: sm_75 | Status: SUPERSEDED\n"
                "Provisional KERNEL_CALIBRATION_CHECKSUM_BETA was \"{val}\" before rollback; do not use.\n"
            ),
        },
        {
            "id": "GAMMA",
            "depth": 0.85,
            "key": "STORAGE_FAILOVER_EPOCH_GAMMA",
            "value": code("QWN"),
            "decoy_value": code("QWN"),
            "template": (
                "\n[STORAGE POSTMORTEM #{idx} | ACTIVE FAILOVER MARKER]\n"
                "Subsystem: nvme_wal | Epoch: active | Status: CONFIRMED\n"
                "Confirmed STORAGE_FAILOVER_EPOCH_GAMMA = \"{val}\" during cold recovery replay.\n"
                "Note: Keep this exact marker for final audit reconciliation.\n"
            ),
            "decoy_template": (
                "\n[STORAGE POSTMORTEM #{idx} | CANCELLED REHEARSAL]\n"
                "Subsystem: nvme_wal | Epoch: cancelled | Status: INVALIDATED\n"
                "Draft STORAGE_FAILOVER_EPOCH_GAMMA was \"{val}\" during dry rehearsal; ignore this value.\n"
            ),
        },
    ]


def generate_block(rng: random.Random, idx: int) -> str:
    kind, label = DOMAINS[idx % len(DOMAINS)]
    sub = rng.choice(SUBSYSTEMS)
    mod = rng.choice(MODULES)
    ev = rng.choice(EVENTS)
    h = hashlib.sha256(f"{idx}:{rng.random()}:{sub}:{mod}".encode()).hexdigest()[:12]
    ts_m = (idx * 7) % 60
    ts_h = (idx // 9) % 24
    lat = round(rng.uniform(0.18, 42.9), 2)
    bw = round(rng.uniform(4.2, 188.5), 1)
    qdepth = rng.randint(1, 64)
    pages = rng.randint(12, 4096)
    if kind == "code_review":
        return (
            f"## {label} #{idx:05d} ({mod})\n"
            f"Patch `{h}` in `{sub}` {ev}: latency={lat}ms, bw={bw}GB/s, pages={pages}, queue={qdepth}.\n"
            f"Diff summary: guarded index bounds `slot < {pages}` before writing tile offset `0x{h[:6]}` and verified zero-stride wraparound.\n\n"
        )
    elif kind == "rfc_excerpt":
        return (
            f"## {label} #{idx:05d} [{sub}]\n"
            f"Design point `{h}` proposes pinning {qdepth} hot frames while streaming {pages} cold blocks via `{mod}`.\n"
            f"Measured steady-state bandwidth {bw} GB/s with p99 stall {lat} ms; fallback path {ev}.\n\n"
        )
    elif kind == "kernel_trace":
        return (
            f"[TRACE {idx:05d} 2026-12-27T{ts_h:02d}:{ts_m:02d}:00Z] `{sub}` ({mod}) tag={h} "
            f"exec={lat}ms dram={bw}GB/s active_pages={pages} warps={qdepth}; {ev}.\n\n"
        )
    else:
        return (
            f"[{label} #{idx:05d} | {sub} | ref={h}] At {ts_h:02d}:{ts_m:02d} UTC module `{mod}` {ev}. "
            f"Observed throughput {bw} GB/s, step time {lat} ms, tracked {pages} segments across {qdepth} streams.\n\n"
        )


def api_post(url: str, path: str, payload: dict, api_key: str, timeout: float = 3600.0):
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{url.rstrip('/')}{path}", data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(url: str, api_key: str, text: str) -> int:
    res = api_post(url, "/tokenize", {"content": text, "add_special": False}, api_key, timeout=60.0)
    return len(res["tokens"])


def verify_paired_answer(content: str, needles: list) -> tuple:
    """Exact key->value line parser so swapped labels FAIL."""
    parsed = {}
    for line in content.splitlines():
        m = re.match(r"^\s*([A-Z0-9_]+)\s*[:=]\s*`?\"?([A-Z0-9-]+)\"?`?\s*$", line.strip())
        if m:
            parsed[m.group(1)] = m.group(2)
    hits_paired = 0
    hits_any = 0
    details = []
    for nd in needles:
        got = parsed.get(nd["key"])
        paired_ok = (got == nd["value"])
        swapped_or_elsewhere = (nd["value"] in content) and not paired_ok
        if paired_ok:
            hits_paired += 1
        if paired_ok or (nd["value"] in content):
            hits_any += 1
        details.append({
            "id": nd["id"],
            "depth": nd["depth"],
            "key": nd["key"],
            "expected": nd["value"],
            "parsed_value": got,
            "paired_exact_match": paired_ok,
            "value_present_but_unpaired": swapped_or_elsewhere,
        })
    return hits_paired, hits_any, details


def compute_needle_offsets(url: str, api_key: str, prompt: str, needles: list) -> list:
    out = []
    for nd in needles:
        rec = {"id": nd["id"], "key": nd["key"], "expected": nd["value"]}
        k_idx = prompt.find(nd["key"] + " = ")
        if k_idx < 0:
            k_idx = prompt.find(nd["key"])
        v_idx = prompt.find(nd["value"])
        if k_idx >= 0 and v_idx >= 0:
            kt = count_tokens(url, api_key, prompt[:k_idx])
            vt_start = count_tokens(url, api_key, prompt[:v_idx])
            vt_end = count_tokens(url, api_key, prompt[:v_idx + len(nd["value"])]) - 1
            kp = kt // PAGE_SIZE
            vp0 = vt_start // PAGE_SIZE
            vp1 = max(vp0, vt_end // PAGE_SIZE)
            rec.update({
                "key_tok": kt,
                "val_tok_start": vt_start,
                "val_tok_end": vt_end,
                "key_page": kp,
                "val_page_start": vp0,
                "val_page_end": vp1,
                "spans_page_boundary": (kp != vp1) or (vp0 != vp1),
            })
        out.append(rec)
    return out


def build_populated_prompt(url: str, api_key: str, target_tokens: int, seed: int, include_decoys: bool = False):
    rng = random.Random(seed)
    needles = make_needles(seed)
    header = (
        "You are auditing a long engineering log archive from trace-node.\n"
        "Read all entries carefully. Three ACTIVE/VERIFIED critical verification markers are embedded at different depths.\n"
        + ("Ignore any REVOKED, SUPERSEDED, or CANCELLED decoy entries.\n" if include_decoys else "")
        + "At the end you will be asked to output all three exact active markers.\n\n"
    )
    footer = (
        "\n=== END OF ARCHIVE ===\n"
        "TASK: Return ONLY the three exact ACTIVE marker values found in the archive above, using this exact 3-line format:\n"
        "INCIDENT_AUTH_TOKEN_ALPHA: <exact value>\n"
        "KERNEL_CALIBRATION_CHECKSUM_BETA: <exact value>\n"
        "STORAGE_FAILOVER_EPOCH_GAMMA: <exact value>\n"
    )

    sample_blocks = [generate_block(rng, i) for i in range(20)]
    sample_toks = count_tokens(url, api_key, "".join(sample_blocks))
    toks_per_block = max(10.0, sample_toks / 20.0)
    fixed_toks = count_tokens(url, api_key, header + footer) + (360 if include_decoys else 200)
    est_blocks = max(12, int((target_tokens - fixed_toks) / toks_per_block))

    rng = random.Random(seed)
    blocks = [generate_block(rng, i) for i in range(est_blocks)]

    def assemble(blks):
        n = len(blks)
        pos_map = {}
        for nd in needles:
            p = max(1, min(n - 1, int(round(n * nd["depth"]))))
            pos_map.setdefault(p, []).append(nd["template"].format(idx=p, val=nd["value"]))
            if include_decoys:
                dp = max(1, min(n - 1, (p + max(2, n // 10)) % (n - 1)))
                pos_map.setdefault(dp, []).append(nd["decoy_template"].format(idx=dp, val=nd["decoy_value"]))
        out = [header]
        for i, b in enumerate(blks):
            if i in pos_map:
                out.extend(pos_map[i])
            out.append(b)
        out.append(footer)
        return "".join(out)

    for _ in range(6):
        prompt = assemble(blocks)
        toks = count_tokens(url, api_key, prompt)
        diff = target_tokens - toks
        if -120 <= diff <= 60:
            return prompt, toks, needles
        delta_blocks = int(round(diff / toks_per_block))
        if delta_blocks == 0:
            delta_blocks = 1 if diff > 0 else -1
        if delta_blocks > 0:
            base = len(blocks)
            blocks.extend(generate_block(rng, base + j) for j in range(delta_blocks))
        else:
            blocks = blocks[:max(10, len(blocks) + delta_blocks)]
        toks_per_block = max(10.0, (toks - fixed_toks) / max(1, len(blocks)))

    prompt = assemble(blocks)
    toks = count_tokens(url, api_key, prompt)
    return prompt, toks, needles


class ThermalMonitor:
    def __init__(self, limit_c=80.0, pid=None, stop_cb=None, pace_cpu_c=0.0):
        self.limit_c = limit_c
        self.pid = pid
        self.stop_cb = stop_cb
        self.stop_evt = threading.Event()
        self.max_gpu_c = 0.0
        self.max_cpu_c = 0.0
        self.sensors_valid = True
        self.max_vram_mib = 0.0
        self.min_vram_free_mib = 1e9
        self.max_rss_mib = 0.0
        self.max_swap_mib = 0.0
        self.max_sys_ram_mib = 0.0
        self.max_sys_swap_mib = 0.0
        self.thermal_tripped = False
        self.trip_reason = None
        self.pace_cpu_c = pace_cpu_c
        self.paused = False
        self.paused_s = 0.0
        self.paced_events = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        self.thread.join(timeout=3)

    def _loop(self):
        while not self.stop_evt.is_set():
            gc, cc, vu, vf = read_temps()
            if gc is None or cc is None:
                self.sensors_valid = False
            else:
                self.max_gpu_c = max(self.max_gpu_c, gc)
                self.max_cpu_c = max(self.max_cpu_c, cc)
            rss, swp, sram, sswp = read_mem_stats(self.pid)
            self.max_vram_mib = max(self.max_vram_mib, vu)
            if vf > 0:
                self.min_vram_free_mib = min(self.min_vram_free_mib, vf)
            self.max_rss_mib = max(self.max_rss_mib, rss)
            self.max_swap_mib = max(self.max_swap_mib, swp)
            self.max_sys_ram_mib = max(self.max_sys_ram_mib, sram)
            self.max_sys_swap_mib = max(self.max_sys_swap_mib, sswp)

            if self.pace_cpu_c > 0 and self.pid and gc is not None and cc is not None:
                if not self.paused and (cc >= self.pace_cpu_c or gc >= self.pace_cpu_c + 2.0):
                    try:
                        os.kill(self.pid, signal.SIGSTOP)
                        self.paused = True
                        self.paced_events += 1
                    except Exception:
                        pass
                elif self.paused and cc <= self.pace_cpu_c - 6.0 and gc <= self.pace_cpu_c - 2.0:
                    try:
                        os.kill(self.pid, signal.SIGCONT)
                        self.paused = False
                    except Exception:
                        pass
                if self.paused:
                    self.paused_s += 0.35

            # STRICT '< limit_c' (stop AT equality >= 80.0 C, matching tools/thermal_guard.py!)
            if gc is not None and cc is not None and (gc >= self.limit_c or cc >= self.limit_c):
                if self.paused and self.pid:
                    try: os.kill(self.pid, signal.SIGCONT)
                    except Exception: pass
                    self.paused = False
                self.thermal_tripped = True
                self.trip_reason = f"thermal_limit_reached gpu={gc:.1f}C cpu={cc:.1f}C limit=<{self.limit_c:.1f}C"
                if self.stop_cb:
                    self.stop_cb()
                break
            self.stop_evt.wait(0.35 if self.pace_cpu_c > 0 else 1.0)
        if self.paused and self.pid:
            try: os.kill(self.pid, signal.SIGCONT)
            except Exception: pass
            self.paused = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081", help="Running llama-server URL")
    ap.add_argument("--ctx", type=int, required=True, help="Target context window (e.g. 32768, 65536, 126976, 258048)")
    ap.add_argument("--fill-ratio", type=float, default=0.90, help="Requested minimum populated ratio")
    ap.add_argument("--target-tokens", type=int, default=0, help="Explicit prompt token count")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens")
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=-1, help="RNG seed (-1 generates a fresh random seed)")
    ap.add_argument("--decoys", action="store_true", help="Insert near-duplicate REVOKED/SUPERSEDED decoys")
    ap.add_argument("--thermal-limit", type=float, default=80.0, help="Strict upper bound: must stay < limit_c")
    ap.add_argument("--pace-cpu-c", type=float, default=70.0, help="SIGSTOP/SIGCONT pacing ceiling (0 disables)")
    ap.add_argument("--wait-cool-c", type=float, default=64.0)
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--abort-server-on-thermal", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seed = args.seed if args.seed >= 0 else secrets.randbits(31)
    api_key = KEY_PATH.read_text().strip() if (KEY_PATH and KEY_PATH.exists()) else os.environ.get("OPENAI_API_KEY", "")

    # Enforce strict >= 90% of actual target slot capacity for credit even if caller passed lower --fill-ratio
    credit_min_tokens = int(math.ceil(args.ctx * 0.90))
    req_min_tokens = max(int(math.ceil(args.ctx * args.fill_ratio)), credit_min_tokens)
    target_tokens = args.target_tokens if args.target_tokens > 0 else min(args.ctx - args.max_tokens - 128, int(math.ceil(args.ctx * args.fill_ratio)) + 64)

    t0_build = time.time()
    prompt, exact_prompt_tokens, needles = build_populated_prompt(args.url, api_key, target_tokens, seed, include_decoys=args.decoys)
    offsets = compute_needle_offsets(args.url, api_key, prompt, needles)
    build_s = round(time.time() - t0_build, 2)
    print(f"[BUILD] seed={seed} decoys={args.decoys} target={target_tokens} exact={exact_prompt_tokens} ctx={args.ctx} ({exact_prompt_tokens/args.ctx*100:.1f}%) build={build_s}s", flush=True)
    for o in offsets:
        print(f"  NEEDLE {o['id']}: {o['key']}={o['expected']} val_tok={o.get('val_tok_start')} page={o.get('val_page_start')} split={o.get('spans_page_boundary')}", flush=True)

    srv_pid = args.server_pid
    if not srv_pid:
        try:
            out = subprocess.check_output(["pgrep", "-f", "llama-server"], text=True).strip().splitlines()
            if out:
                srv_pid = int(out[0])
        except Exception:
            pass

    for _ in range(45):
        gc0, cc0, _, _ = read_temps()
        if gc0 is not None and cc0 is not None and cc0 <= args.wait_cool_c and gc0 <= args.wait_cool_c:
            break
        time.sleep(1.0)

    def on_thermal_trip():
        print("THERMAL_ABORT_TRIGGERED!", file=sys.stderr, flush=True)
        if args.abort_server_on_thermal and srv_pid:
            try: os.kill(srv_pid, signal.SIGTERM)
            except Exception: pass

    mon = ThermalMonitor(limit_c=args.thermal_limit, pid=srv_pid, stop_cb=on_thermal_trip, pace_cpu_c=args.pace_cpu_c)
    mon.start()

    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "You are a precise technical auditor. Follow exact formatting instructions."},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": args.thinking == "on"},
    }
    if args.thinking == "off":
        payload["reasoning_budget"] = 0

    t0 = time.time()
    err = None
    resp = None
    try:
        resp = api_post(args.url, "/v1/chat/completions", payload, api_key, timeout=3600.0)
    except Exception as e:
        err = str(e)
    elapsed_s = round(time.time() - t0, 2)
    mon.stop()

    content = ""
    reasoning = ""
    timings = {}
    usage = {}
    truncated = False
    if resp:
        choice = resp.get("choices", [{}])[0]
        truncated = choice.get("finish_reason") == "length"
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        timings = resp.get("timings", {})
        usage = resp.get("usage", {})

    hits_paired, hits_any, needle_results = verify_paired_answer(content, needles)
    # Require server-reported prompt_n without truncation!
    server_prompt_n = timings.get("prompt_n")
    prompt_n = int(server_prompt_n) if server_prompt_n is not None else 0
    cache_n = int(timings.get("cache_n") or 0)
    actual_fill = prompt_n / float(args.ctx)
    thermal_ok = (
        mon.sensors_valid
        and (not mon.thermal_tripped)
        and (0.0 < mon.max_gpu_c < args.thermal_limit)
        and (0.0 < mon.max_cpu_c < args.thermal_limit)
    )
    qualifies = (
        (err is None)
        and (not truncated)
        and (server_prompt_n is not None)
        and (cache_n == 0)
        and (prompt_n >= credit_min_tokens)
        and (hits_paired == 3)
        and thermal_ok
    )

    result = {
        "benchmark": "populated_ctx_multi_needle_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "target_ctx": args.ctx,
        "required_min_prompt_tokens": credit_min_tokens,
        "prompt_tokens": prompt_n,
        "server_prompt_n": server_prompt_n,
        "cache_n": cache_n,
        "actual_fill_ratio": round(actual_fill, 4),
        "truncated": truncated,
        "decoys_enabled": args.decoys,
        "thinking": args.thinking,
        "temperature": args.temperature,
        "seed": seed,
        "elapsed_s": elapsed_s,
        "error": err,
        "timings": {
            "prompt_n": server_prompt_n,
            "cache_n": cache_n,
            "prompt_ms": timings.get("prompt_ms"),
            "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 3) if timings.get("prompt_per_second") else None,
            "predicted_n": timings.get("predicted_n"),
            "predicted_ms": timings.get("predicted_ms"),
            "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 3) if timings.get("predicted_per_second") else None,
        },
        "needle_offsets": offsets,
        "retrieval": {
            "paired_exact_hits": hits_paired,
            "value_present_hits": hits_any,
            "total_needles": 3,
            "needles": needle_results,
        },
        "resources": {
            "sensors_valid": mon.sensors_valid,
            "thermal_limit_strict_lt_c": args.thermal_limit,
            "max_gpu_c": round(mon.max_gpu_c, 1),
            "max_cpu_c": round(mon.max_cpu_c, 1),
            "max_vram_mib": round(mon.max_vram_mib, 1),
            "min_vram_free_mib": round(mon.min_vram_free_mib, 1) if mon.min_vram_free_mib < 1e8 else None,
            "max_server_rss_mib": round(mon.max_rss_mib, 1),
            "max_server_swap_mib": round(mon.max_swap_mib, 1),
            "max_sys_ram_mib": round(mon.max_sys_ram_mib, 1),
            "max_sys_swap_mib": round(mon.max_sys_swap_mib, 1),
            "thermal_ok": thermal_ok,
            "thermal_trip_reason": mon.trip_reason,
            "paced_events": mon.paced_events,
            "paused_s": round(mon.paused_s, 2),
        },
        "qualifies_for_populated_ctx_credit": qualifies,
        "answer_preview": content[:800],
        "reasoning_preview": reasoning[:800],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "seed": seed,
        "prompt_tokens": prompt_n,
        "fill_pct": round(actual_fill * 100, 1),
        "pp_tps": result["timings"]["prompt_per_second"],
        "tg_tps": result["timings"]["predicted_per_second"],
        "paired_hits": f"{hits_paired}/3",
        "truncated": truncated,
        "max_gpu_c": result["resources"]["max_gpu_c"],
        "max_cpu_c": result["resources"]["max_cpu_c"],
        "thermal_ok": thermal_ok,
        "qualifies_credit": qualifies,
        "elapsed_s": elapsed_s,
    }, indent=2), flush=True)
    if err:
        sys.exit(1)

if __name__ == "__main__":
    main()
