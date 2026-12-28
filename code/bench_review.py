"""Offline checks for llama-bench pairs and speculative decoding. No model loads."""
from __future__ import annotations

import hashlib
import json
import math
import statistics as stats
import sys
from pathlib import Path

VARIABLE = {"build_commit", "build_number", "test_time", "avg_ns", "stddev_ns",
            "avg_ts", "stddev_ts", "samples_ns", "samples_ts"}
REQUIRED = {"model_filename", "model_size", "gpu_info", "backends", "n_batch",
            "n_ubatch", "n_threads", "n_prompt", "n_gen", "n_gpu_layers",
            "type_k", "type_v", "flash_attn"}


def number(value, label, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def bench_rows(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected llama-bench -o json rows")
    rows = {}
    for r in raw:
        if not isinstance(r, dict) or not REQUIRED.issubset(r):
            raise ValueError(f"{path}: incomplete llama-bench row")
        p, g = r["n_prompt"], r["n_gen"]
        if type(p) != int or type(g) != int or min(p, g) < 0 or bool(p) == bool(g):
            raise ValueError("Use separate pure prompt and decode rows")
        name = f"pp{p}" if p else f"tg{g}"
        if name in rows:
            raise ValueError(f"Duplicate phase {name} in {path}")
        samples = r.get("samples_ts")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"{name}: missing samples_ts")
        rates = [number(v, "sample", True) for v in samples]
        avg = number(r.get("avg_ts"), "avg_ts", True)
        if not math.isclose(stats.mean(rates), avg, rel_tol=0.0001, abs_tol=0.0001):
            raise ValueError(f"{name}: avg_ts disagrees with samples")
        rows[name] = ({k: v for k, v in r.items() if k not in VARIABLE}, avg, len(rates))
    return rows


def compare(pairs):
    """One observation per run pair, irrespective of internal repetitions."""
    if not pairs:
        raise ValueError("Need at least one pair")
    reference = None
    seen = set()
    rates = {}
    for left, right in pairs:
        for path in (left, right):
            key = hashlib.sha256(Path(path).read_bytes()).digest()
            if key in seen:
                raise ValueError("Each run must have distinct input data")
            seen.add(key)
        a, b = bench_rows(left), bench_rows(right)
        if reference is None:
            reference = a
        if a.keys() != b.keys() or a.keys() != reference.keys():
            raise ValueError("Different benchmark phases")
        for name, (config, _, n) in reference.items():
            for run in (a, b):
                actual, _, reps = run[name]
                if config != actual or reps != n:
                    diff = sorted(k for k in config.keys() | actual.keys()
                                  if k not in config or k not in actual or actual[k] != config[k])
                    raise ValueError(f"{name}: mismatch in {diff or ['repetitions']}")
            rates.setdefault(name, []).append((a[name][1], b[name][1]))
    result = {}
    for name, vals in rates.items():
        gains = [100 * (y/x - 1) for x, y in vals]
        result[name] = dict(control_median=stats.median(x for x, _ in vals),
                            candidate_median=stats.median(y for _, y in vals),
                            median_delta_pct=stats.median(gains), pair_delta_pct=gains,
                            pairs_won=sum(g > 0 for g in gains), repetitions=reference[name][2])
    return dict(run_pairs=len(pairs), phases=result,
                scope="Timing screen only. Confirm file hashes, clocks, thermals and quality separately.",
                evidence="single pair" if len(pairs) == 1 else "multiple pairs")


def draft_budget(baseline, step_ms, width, committed, free_mib, extra_mib, reserve_mib):
    """Use actual output tokens per complete step, including rejected work in elapsed time."""
    for name, v in (("baseline", baseline), ("step_ms", step_ms), ("committed", committed)):
        number(v, name, True)
    for v in (free_mib, extra_mib, reserve_mib):
        number(v, "memory budget")
    if type(width) != int or width < 1 or committed > width + 1:
        raise ValueError("Provide a positive depth and at most depth + 1 committed tokens per step")
    margin = free_mib - extra_mib - reserve_mib
    speed = 1000 * committed / step_ms
    return dict(mode="estimate", projected_tps=speed, gain_pct=100*(speed/baseline - 1),
                break_even_tokens_per_step=baseline * step_ms / 1000,
                max_ms_for_2pct_gain=1000*committed/(baseline*1.02),
                memory_margin_mib=margin, fits_budget=margin >= 0,
                clears_2pct_and_memory=margin >= 0 and speed >= baseline*1.02,
                perfect_chain_ceiling_tps=1000*(width+1)/step_ms)


def draft_replay(path):
    """Review archived per-task server timings without starting a server."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = raw.get("results") if isinstance(raw, dict) else None
    if not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs):
        raise ValueError("Expected server results array")
    good = {}
    for r in runs:
        if r.get("ok") is not True:
            continue
        name, tasks = r.get("name"), r.get("tasks")
        if not isinstance(name, str) or not name or name in good or not isinstance(tasks, dict) or not tasks:
            raise ValueError("Expected unique run names and nonempty tasks")
        good[name] = tasks
    control = good.get("baseline_none")
    if not control or len(good) < 2:
        raise ValueError("Need baseline_none and a successful candidate")
    rows = []
    for name, tasks in good.items():
        if tasks.keys() != control.keys():
            raise ValueError(f"{name}: unmatched tasks")
        for task, rec in tasks.items():
            base = control[task]
            for sample in (rec, base):
                if not isinstance(sample, dict):
                    raise ValueError(f"{task}: expected task metrics")
                for field in ("tg_tps", "wall_s", "predicted_n", "prompt_n"):
                    number(sample.get(field), field, True)
                for field in ("draft_n", "draft_n_accepted", "predicted_n", "prompt_n"):
                    if type(sample.get(field)) != int or sample[field] < 0:
                        raise ValueError(f"Invalid {field}")
                if sample["draft_n_accepted"] > sample["draft_n"]:
                    raise ValueError("Accepted more drafts than proposed")
            if base["draft_n"] or rec["prompt_n"] != base["prompt_n"]:
                raise ValueError(f"{task}: invalid control or prompt length mismatch")
            if name == "baseline_none":
                continue
            n, accepted = rec["draft_n"], rec["draft_n_accepted"]
            rows.append(dict(name=name, task=task, proposed=n, accepted=accepted,
                             acceptance_pct=100*accepted/n if n else None,
                             baseline_tps=base["tg_tps"], candidate_tps=rec["tg_tps"],
                             delta_pct=100*(rec["tg_tps"]/base["tg_tps"] - 1),
                             wall_tps=rec["predicted_n"]/rec["wall_s"],
                             baseline_wall_tps=base["predicted_n"]/base["wall_s"],
                             same_output_length=rec["predicted_n"] == base["predicted_n"]))
    return dict(tasks=rows, skipped_runs=len(runs)-len(good),
                scope="Historical screen only. Wall rates include prompt time. Check output parity separately.")


def report(args):
    try:
        if args.cmd == "compare":
            data = compare(args.pair)
        elif args.cmd == "draft-report":
            data = draft_replay(args.input)
        else:
            data = draft_budget(args.baseline, args.step_ms, args.width, args.committed,
                                args.free_mib, args.extra_mib, args.reserve_mib)
        print(json.dumps(data, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, OverflowError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2


def register(sub):
    p = sub.add_parser("compare", help="Check matched llama-bench JSON runs without promoting")
    p.add_argument("--pair", nargs=2, metavar=("CONTROL", "CANDIDATE"), action="append", required=True)
    p.set_defaults(fn=report)
    p = sub.add_parser("draft-report", help="Compare archived server tasks with baseline_none")
    p.add_argument("--input", type=Path, required=True)
    p.set_defaults(fn=report)
    p = sub.add_parser("draft-budget", help="Estimate speculative decode break-even and memory margin")
    for flag, help_text in [
        ("baseline", "Unassisted decode tok/s at the same context"),
        ("step-ms", "Elapsed ms per full step including draft, verification, sync and rollback"),
        ("committed", "Mean final tokens emitted per step including any bonus token"),
        ("free-mib", "Minimum free VRAM under matched baseline load"),
        ("extra-mib", "Added peak allocation including weights, cache and scratch"),
        ("reserve-mib", "VRAM left free after all allocations"),
    ]:
        p.add_argument("--"+flag, type=float, required=True, help=help_text)
    p.add_argument("--width", type=int, required=True, help="Maximum sequential draft depth")
    p.set_defaults(fn=report)
