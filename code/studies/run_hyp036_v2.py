#!/usr/bin/env python3
"""HYP-036 v2: Fast 8k Sparse Hierarchical Prefill 2x2 + Q4_0 Hadamard Isolation."""
import json, random, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / "TRACE_OPT"
CAND = ROOT / "candidates/HYP-036_sparse_prefill"
OUT = ROOT / "results/20261227/HYP-036_sparse_prefill"
OUT.mkdir(parents=True, exist_ok=True)
PROBE = CAND / "sparse_prefill_v2"
MODEL = Path("$HOME/majorana-exp/models/Majorana-1-1.5bpw.gguf")
sys.path.insert(0, str(ROOT / "bench"))
from populated_ctx_bench import make_needles, generate_block, verify_paired_answer, read_temps

SEED = 20261229
rng = random.Random(SEED)
needles = make_needles(SEED)
# ~8,200 tokens (all 3 needles at 15%, 50%, 85% strictly outside 1,024-tok recent window; fast 2x2!)
N_BLOCKS = 92
blocks = [generate_block(rng, i) for i in range(N_BLOCKS)]
pos_map = {}
for nd in needles:
    p = max(3, min(N_BLOCKS - 2, int(round(N_BLOCKS * nd["depth"]))))
    pos_map.setdefault(p, []).append(nd["template"].format(idx=p, val=nd["value"]))
    dp = max(3, min(N_BLOCKS - 2, (p + 8) % (N_BLOCKS - 2)))
    # Keep decoy strictly outside final 1,024-token recent window too for fair test
    if dp > N_BLOCKS - 16:
        dp = max(5, p - 10)
    pos_map.setdefault(dp, []).append(nd["decoy_template"].format(idx=dp, val=nd["decoy_value"]))

sys_msg = (
    "<|message_system|><|content_text|>You are a precise technical auditor. "
    "Follow exact formatting instructions. Ignore any REVOKED, SUPERSEDED, or CANCELLED decoy entries.<|end_message|>"
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
)
user_hdr = (
    "<|message_user|><|content_text|>"
    "You are auditing a long engineering log archive from trace-node.\n"
    "Three ACTIVE/VERIFIED critical markers are embedded at 15%, 50%, and 85% depth.\n"
    "Ignore revoked, superseded, or cancelled decoys.\n\n"
)
user_ftr = (
    "\n=== END OF ARCHIVE ===\n"
    "Return ONLY the three exact ACTIVE marker values found above using this exact 3-line format:\n"
    "INCIDENT_AUTH_TOKEN_ALPHA: <exact value>\n"
    "KERNEL_CALIBRATION_CHECKSUM_BETA: <exact value>\n"
    "STORAGE_FAILOVER_EPOCH_GAMMA: <exact value>\n"
    "<|end_message|><|message_model|><|content_text|>"
)
prompt = sys_msg + user_hdr + "".join("".join(pos_map.get(i, [])) + b for i, b in enumerate(blocks)) + user_ftr
cont = (
    f"INCIDENT_AUTH_TOKEN_ALPHA: {needles[0]['value']}\n"
    f"KERNEL_CALIBRATION_CHECKSUM_BETA: {needles[1]['value']}\n"
    f"STORAGE_FAILOVER_EPOCH_GAMMA: {needles[2]['value']}\n"
    "Audit reconciliation complete: active auth_gate, trellis_mm, and nvme_wal markers matched; revoked decoys ignored.\n"
)
pfile = OUT / "prompt_8k_decoy.txt"
cfile = OUT / "cont_8k_decoy.txt"
jfile = OUT / "ablation_v2.jsonl"
pfile.write_text(prompt); cfile.write_text(cont)

# Cool wait before launching
for _ in range(45):
    gc, cc, _, _ = read_temps()
    if gc is not None and cc is not None and cc < 62.0 and gc < 55.0:
        break
    time.sleep(2)

STOPPED = False
try:
    subprocess.run(["systemctl", "--user", "stop", "trace-qwen.service"], check=True)
    STOPPED = True
    time.sleep(2)
    t0 = time.time()
    subprocess.run([str(PROBE), str(MODEL), str(pfile), str(cfile), str(jfile), "9216", "84"], check=True)
    elapsed_s = round(time.time() - t0, 2)
finally:
    if STOPPED:
        subprocess.run(["systemctl", "--user", "start", "trace-qwen.service"], check=False)
        time.sleep(3)

rows = []
base_nll = None
for line in jfile.read_text().splitlines():
    r = json.loads(line)
    hp, ha, det = verify_paired_answer(r["gen_text"], needles)
    r["paired_exact_hits"] = hp
    r["value_present_hits"] = ha
    r["decoy_false_hits"] = sum(1 for nd in needles if nd["decoy_value"] in r["gen_text"])
    r["needle_detail"] = det
    if r["config"] == "dense_dense": base_nll = r["mean_nll"]
    rows.append(r)
for r in rows:
    r["delta_nll_vs_dense_dense"] = round(r["mean_nll"] - (base_nll or 0.0), 6)

print("\n=== HYP-036 v2 (8k, FRESH SEED 20261229, DECOYS, FP32 vs Q4_RAW vs Q4_FWHT, 2x2 SPARSE PREFILL) ===")
for r in rows:
    print(f"  {r['config']:28s} | {r['kv_mode']:7s} | paired={r['paired_exact_hits']}/3 decoy={r['decoy_false_hits']}/3 | NLL={r['mean_nll']:.4f} (d={r['delta_nll_vs_dense_dense']:+.4f}) | cos={r['attn_cos_sim']:.5f} | bviol={r['q4_bound_violation_rate']:.5f} | gen={r['gen_text'][:90]!r}")

gc, cc, _, _ = read_temps()
out = {
    "hypothesis_id": "HYP-036",
    "model": "majorana",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "seed": SEED,
    "decoys_enabled": True,
    "elapsed_s": elapsed_s,
    "needles": [{"id": n["id"], "depth": n["depth"], "active": n["value"], "decoy": n["decoy_value"]} for n in needles],
    "configs": rows,
    "end_temps": {"gpu_c": gc, "cpu_c": cc},
}
(OUT / "result.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"SAVED: {OUT/'result.json'} elapsed={elapsed_s}s")
