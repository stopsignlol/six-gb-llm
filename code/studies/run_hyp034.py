#!/usr/bin/env python3
"""HYP-034: Zero-download exact GGUF header & byte-budget inventory for Qwen4-35B-A3B split-memory architecture.

Reads ONLY Hugging Face API metadata and the first few MiB of GGUF headers via HTTP Range requests
(NO multi-GB model downloads!) to break down exact tensor categories, bytes, shapes, types, and
RAM/VRAM feasibility against trace-node's 5,734 MiB VRAM and 6,200 MiB RAM budgets.
"""
import collections, json, struct, sys, urllib.request, urllib.error
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / "TRACE_OPT"
OUT = ROOT / "results/20261227/HYP-034_qwen4_inventory"
OUT.mkdir(parents=True, exist_ok=True)

GGML_TYPE_INFO = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    9:  ("Q8_1",    32,  36),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    15: ("Q8_K",    256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",      1,   1),
    25: ("I16",     1,   2),
    26: ("I32",     1,   4),
    27: ("I64",     1,   8),
    28: ("F64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
    34: ("TQ1_0",   256, 54),
    35: ("TQ2_0",   256, 66),
    39: ("MXFP4",   32,  17),
    40: ("NVFP4",   64,  36),
    41: ("Q1_0",    128, 18),
    42: ("Q2_0",    128, 36),
}

# Hardware budgets from trace-node / Astra 1ee0649
VRAM_CAP_MIB = 5734.0
RAM_CAP_MIB = 6200.0
RAM_TOTAL_MIB = 7761.0
OS_RAM_MIB = 1500.0


def hf_get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "TRACE_OPT/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_range(url: str, start: int, end: int, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "TRACE_OPT/1.0", "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class RangeReader:
    """Buffered forward reader over HTTP Range requests (fetches 2 MiB chunks on demand)."""
    def __init__(self, url: str, chunk: int = 2 * 1024 * 1024, max_bytes: int = 24 * 1024 * 1024):
        self.url = url
        self.chunk = chunk
        self.max_bytes = max_bytes
        self.buf = bytearray()
        self.pos = 0
        self.fetched = 0

    def ensure(self, n: int):
        while self.pos + n > len(self.buf):
            if self.fetched >= self.max_bytes:
                raise RuntimeError(f"Header exceeded max_bytes={self.max_bytes}")
            end = min(self.max_bytes, self.fetched + self.chunk) - 1
            data = hf_range(self.url, self.fetched, end)
            if not data:
                raise EOFError("Unexpected EOF fetching GGUF header")
            self.buf.extend(data)
            self.fetched += len(data)

    def read(self, n: int) -> bytes:
        self.ensure(n)
        out = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return out

    def u(self, fmt: str = "I"):
        sz = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.read(sz))[0]

    def string(self) -> str:
        ln = self.u("Q")
        return self.read(ln).decode("utf-8", "replace")

    def val(self, t: int, capture: bool = False):
        if t == 8:
            return self.string()
        if t == 9:
            k, n = self.u("I"), self.u("Q")
            if not capture:
                # Skip fast for scalar fixed-size arrays
                fsz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(k)
                if fsz is not None:
                    self.ensure(fsz * n)
                    self.pos += fsz * n
                    return f"<arr type={k} len={n}>"
                for _ in range(n):
                    self.val(k, False)
                return f"<arr type={k} len={n}>"
            else:
                if n <= 64:
                    return [self.val(k, True) for _ in range(n)]
                head = [self.val(k, True) for _ in range(8)]
                for _ in range(n - 8):
                    self.val(k, False)
                return {"len": n, "head": head}
        fmt = "BbHhIif?xxQqd"[t]
        return self.u(fmt)


def tensor_bytes(shape, ttype: int) -> int:
    ne = 1
    for d in shape:
        ne *= d
    info = GGML_TYPE_INFO.get(ttype)
    if not info:
        return -1
    _, blk, bsz = info
    return (ne // blk) * bsz if ne % blk == 0 else int(ne * bsz / blk)


def classify_tensor(name: str) -> str:
    nl = name.lower()
    if any(w in nl for w in ("ple", "engram", "ngram", "per_layer_emb", "per_layer_token")):
        return "ple_ngram"
    if "token_embd" in nl:
        return "token_embd"
    if nl in ("output.weight", "output_norm.weight") or nl.startswith("output."):
        return "output_head"
    if "exps" in nl or "expert" in nl:
        if "shexp" in nl or "shared" in nl:
            return "shared_experts"
        return "routed_experts"
    if "ffn_gate_inp" in nl or "router" in nl:
        return "router"
    if any(w in nl for w in ("attn_", "q_proj", "k_proj", "v_proj", "o_proj", "indexer", "qsa", "ssm_", "hc_")):
        return "attn_and_norms"
    if "norm" in nl:
        return "attn_and_norms"
    return "other"


def inspect_gguf_remote(repo: str, filename: str):
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    rr = RangeReader(url)
    magic = rr.read(4)
    if magic != b"GGUF":
        raise RuntimeError(f"Not GGUF: {magic!r}")
    ver = rr.u("I")
    n_tensors = rr.u("Q")
    n_kv = rr.u("Q")
    kv_keep = {}
    keep_keys = (
        "general.architecture", "general.name", "general.file_type",
        "context_length", "block_count", "embedding_length", "expert_count",
        "expert_used_count", "head_count", "head_count_kv", "key_length",
        "value_length", "sliding_window", "ple", "engram", "ngram",
        "vocab_size", "quantization_version", "full_attention_interval",
    )
    for _ in range(n_kv):
        k = rr.string()
        vt = rr.u("I")
        cap = any(kk in k for kk in keep_keys)
        v = rr.val(vt, capture=cap)
        if cap:
            kv_keep[k] = v

    cats = collections.defaultdict(lambda: {"count": 0, "params": 0, "bytes": 0, "types": collections.Counter()})
    sample_ple = []
    max_end = 0
    unknown_types = collections.Counter()
    for _ in range(n_tensors):
        name = rr.string()
        nd = rr.u("I")
        shape = [rr.u("Q") for _ in range(nd)]
        ttype = rr.u("I")
        off = rr.u("Q")
        ne = 1
        for d in shape:
            ne *= d
        nb = tensor_bytes(shape, ttype)
        tname = GGML_TYPE_INFO[ttype][0] if ttype in GGML_TYPE_INFO else f"TYPE_{ttype}"
        if ttype not in GGML_TYPE_INFO:
            unknown_types[ttype] += 1
        cat = classify_tensor(name)
        cats[cat]["count"] += 1
        cats[cat]["params"] += ne
        if nb >= 0:
            cats[cat]["bytes"] += nb
            max_end = max(max_end, off + nb)
        cats[cat]["types"][tname] += 1
        if cat == "ple_ngram" and len(sample_ple) < 8:
            sample_ple.append({"name": name, "shape": shape, "type": tname, "mib": round(nb / 1048576, 2) if nb >= 0 else None})

    return {
        "repo": repo,
        "filename": filename,
        "gguf_version": ver,
        "header_bytes_fetched": rr.fetched,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "kv_summary": kv_keep,
        "unknown_types": dict(unknown_types),
        "sample_ple_tensors": sample_ple,
        "categories": {
            k: {
                "count": v["count"],
                "params": v["params"],
                "mib": round(v["bytes"] / 1048576.0, 2),
                "gb_decimal": round(v["bytes"] / 1e9, 3),
                "types": dict(v["types"]),
            }
            for k, v in sorted(cats.items())
        },
        "total_tensor_gb_decimal": round(sum(v["bytes"] for v in cats.values()) / 1e9, 3),
        "total_tensor_mib": round(sum(v["bytes"] for v in cats.values()) / 1048576.0, 2),
    }


def list_repo_ggufs(repo: str):
    data = hf_get_json(f"https://huggingface.co/api/models/{repo}?blobs=true")
    out = []
    for sib in data.get("siblings", []):
        fn = sib.get("rfilename", "")
        if fn.endswith(".gguf"):
            out.append({"filename": fn, "size_gb": round((sib.get("size") or 0) / 1e9, 3), "size_mib": round((sib.get("size") or 0) / 1048576.0, 1)})
    return out


def main():
    report = {
        "hypothesis_id": "HYP-034",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "zero_download_http_range_header_inventory",
        "hardware_budgets_mib": {
            "vram_cap": VRAM_CAP_MIB,
            "ram_cap_conservative": RAM_CAP_MIB,
            "ram_total": RAM_TOTAL_MIB,
            "os_reserve": OS_RAM_MIB,
        },
        "repos_checked": {},
        "gguf_headers": [],
        "qwen4_config": None,
        "errors": [],
    }

    # 1. Fetch official Qwen4-35B-A3B config.json (small JSON)
    try:
        cfg = hf_get_json("https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json")
        tc = cfg.get("text_config", cfg)
        report["qwen4_config"] = {
            k: tc.get(k) for k in (
                "architectures", "model_type", "hidden_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "head_dim",
                "num_experts", "num_experts_per_tok", "moe_intermediate_size",
                "shared_expert_intermediate_size", "vocab_size", "max_position_embeddings",
                "full_attention_interval", "linear_num_key_heads", "linear_num_value_heads",
                "engram_config", "ple_config", "ngram_vocab_size", "layer_types",
            ) if k in tc
        }
        report["qwen4_config"]["top_keys"] = sorted(list(cfg.keys()))
        report["qwen4_config"]["text_keys"] = sorted(list(tc.keys()))
    except Exception as e:
        report["errors"].append(f"qwen4_config: {e}")

    # 2. List GGUFs in split PLE repo + search small/community Qwen4-35B-A3B GGUF repos
    candidate_repos = [
        "piskle/Qwen4-35B-A3B-PLE-GGUF",
        "kineticforge/Particle-Qwen4-35B-A3B-IQ2-Q1-PLE",
        "unsloth/Qwen4-35B-A3B-GGUF",
        "ggml-org/Qwen4-35B-A3B-GGUF",
    ]
    for repo in candidate_repos:
        try:
            files = list_repo_ggufs(repo)
            report["repos_checked"][repo] = files
            print(f"[REPO] {repo}: {len(files)} ggufs", flush=True)
            for fl in files[:8]:
                print(f"  - {fl['filename']} ({fl['size_gb']} GB)", flush=True)
        except Exception as e:
            report["errors"].append(f"repo {repo}: {e}")
            print(f"[REPO ERR] {repo}: {e}", flush=True)

    # 3. Inspect GGUF headers via HTTP Range for representative Q1/Q2 PLE shards and smallest core GGUF!
    inspect_targets = []
    ple_files = report["repos_checked"].get("piskle/Qwen4-35B-A3B-PLE-GGUF", [])
    for pref in ("Q1_0", "Q2_0", "Q4_0"):
        match = next((x["filename"] for x in ple_files if pref in x["filename"]), None)
        if match:
            inspect_targets.append(("piskle/Qwen4-35B-A3B-PLE-GGUF", match))
    for repo in ("kineticforge/Particle-Qwen4-35B-A3B-IQ2-Q1-PLE", "unsloth/Qwen4-35B-A3B-GGUF"):
        fls = sorted(report["repos_checked"].get(repo, []), key=lambda x: x["size_gb"])
        if fls:
            # Prefer smallest non-mmproj, non-split-part-2 file
            pick = next((x["filename"] for x in fls if "mmproj" not in x["filename"].lower() and "-00002-" not in x["filename"] and x["size_gb"] > 1.0), None)
            if pick:
                inspect_targets.append((repo, pick))

    for repo, fn in inspect_targets:
        try:
            hdr = inspect_gguf_remote(repo, fn)
            report["gguf_headers"].append(hdr)
            print(f"\n[HEADER] {repo}/{fn} (fetched {hdr['header_bytes_fetched']/1024:.1f} KiB, {hdr['n_tensors']} tensors, total={hdr['total_tensor_gb_decimal']} GB)", flush=True)
            for cat, info in hdr["categories"].items():
                print(f"  {cat:16s} | cnt={info['count']:4d} | params={info['params']/1e9:6.3f}B | {info['mib']:8.1f} MiB ({info['gb_decimal']:5.3f} GB) | {info['types']}", flush=True)
        except Exception as e:
            report["errors"].append(f"header {repo}/{fn}: {e}")
            print(f"[HEADER ERR] {repo}/{fn}: {e}", flush=True)

    # 4. Compute exact split-memory feasibility table (GPU core + CPU PLE + KV + scratch)
    # Use actual Q1_0 / Q2_0 PLE bytes if inspected, else flag missing
    ple_mib_map = {}
    for h in report["gguf_headers"]:
        if h["repo"] == "piskle/Qwen4-35B-A3B-PLE-GGUF":
            for tag in ("Q1_0", "Q2_0", "Q4_0"):
                if tag in h["filename"]:
                    ple_mib_map[tag] = h["total_tensor_mib"]

    core_scenarios = [
        ("Real smallest core if inspected (IQ2/Q1)", None, None),
        ("Hypothetical 1.50 bpw core (35B)", 1.50, round(35.0 * 1.50 / 8.0 * 1e9 / 1048576.0, 1)),
        ("Hypothetical 1.20 bpw core (35B)", 1.20, round(35.0 * 1.20 / 8.0 * 1e9 / 1048576.0, 1)),
        ("Hypothetical 1.05 bpw core (35B)", 1.05, round(35.0 * 1.05 / 8.0 * 1e9 / 1048576.0, 1)),
    ]
    # Substitute real inspected core if present
    for h in report["gguf_headers"]:
        if h["repo"] != "piskle/Qwen4-35B-A3B-PLE-GGUF":
            non_ple_mib = sum(v["mib"] for k, v in h["categories"].items() if k != "ple_ngram")
            core_scenarios[0] = (f"Inspected {h['repo']}/{h['filename']} (non-PLE)", None, round(non_ple_mib, 1))
            break

    feas = []
    for label, bpw, core_mib in core_scenarios:
        if core_mib is None:
            continue
        for ple_tag, ple_mib in ple_mib_map.items():
            # GPU scenario: core in VRAM (+ 350 MiB scratch + 250 MiB KV = 600 MiB overhead)
            gpu_req = core_mib + 600.0
            gpu_overflow = max(0.0, gpu_req - VRAM_CAP_MIB)
            # Overflow spills to CPU RAM alongside PLE!
            ram_req = OS_RAM_MIB + ple_mib + gpu_overflow + 256.0
            feas.append({
                "core_scenario": label,
                "core_mib": core_mib,
                "ple_quant": ple_tag,
                "ple_mib": round(ple_mib, 1),
                "gpu_req_mib_if_all_core_gpu": round(gpu_req, 1),
                "core_spill_to_ram_mib": round(gpu_overflow, 1),
                "ram_req_total_mib": round(ram_req, 1),
                "ram_margin_vs_7761_mib": round(RAM_TOTAL_MIB - ram_req, 1),
                "ram_margin_vs_6200_cap_mib": round(RAM_CAP_MIB - ram_req, 1),
                "fits_without_hdd_swap": (ram_req <= RAM_TOTAL_MIB - 256.0),
                "fits_conservative_budget": (gpu_overflow == 0.0 and ram_req <= RAM_CAP_MIB),
            })
    report["feasibility_matrix"] = feas

    out_path = OUT / "result.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== FEASIBILITY MATRIX (VRAM cap={VRAM_CAP_MIB} MiB, RAM total={RAM_TOTAL_MIB} MiB, OS={OS_RAM_MIB} MiB) ===")
    for row in feas:
        print(f"  {row['core_scenario'][:40]:40s} + PLE {row['ple_quant']:4s} ({row['ple_mib']:6.0f}M) | spill={row['core_spill_to_ram_mib']:6.0f}M | RAM={row['ram_req_total_mib']:6.0f}M | margin_phys={row['ram_margin_vs_7761_mib']:+6.0f}M | no_swap={row['fits_without_hdd_swap']}")
    print(f"\nSAVED: {out_path}")


if __name__ == "__main__":
    main()
