#!/usr/bin/env python3
"""Reusable thermal guard for Linux NVIDIA GPU and CPU."""
import glob
import math
import signal
import os
import json
import subprocess
import sys
from pathlib import Path


def read_gpu() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.free,fan.speed,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "temp_c": float(parts[0]),
            "vram_used_mib": int(float(parts[1])),
            "vram_free_mib": int(float(parts[2])),
            "fan_pct": parts[3],
            "power_w": parts[4],
        }
    except Exception as e:
        return {"error": str(e), "temp_c": None}


def read_cpu_temp_c():
    best = None
    for lbl_path in glob.glob("/sys/class/hwmon/hwmon*/temp*_label"):
        try:
            lbl = Path(lbl_path).read_text().strip()
            if "Package" in lbl or "Tctl" in lbl or "Core" in lbl:
                val_path = lbl_path.replace("_label", "_input")
                c = int(Path(val_path).read_text().strip()) / 1000.0
                best = c if best is None else max(best, c)
        except Exception:
            pass
    return best


def sample(max_gpu=80, max_cpu=80):
    gpu, cpu = read_gpu(), read_cpu_temp_c()
    reasons = []
    for label, temp, limit in (("GPU", gpu.get("temp_c"), max_gpu), ("CPU", cpu, max_cpu)):
        if temp is None or not math.isfinite(temp) or temp <= 0:
            reasons.append(f"{label} temperature unavailable")
        elif temp >= min(80, limit):
            reasons.append(f"{label} {temp:.1f}C reached limit {min(80, limit)}C")
    return dict(ok=not reasons, gpu=gpu, cpu_temp_c=cpu, reasons=reasons)


def main():
    args = sys.argv[1:]
    pos = args.index("--run") if "--run" in args else len(args)
    limits = [float(v) for v in args[:pos]]
    if len(limits) > 2 or any(not math.isfinite(v) or v <= 0 for v in limits):
        raise SystemExit("Expected GPU and CPU limits in degrees C")
    report = sample(*limits)
    print(json.dumps(report), flush=True, file=sys.stderr if pos < len(args) else sys.stdout)
    if not report["ok"]:
        return 2
    if pos == len(args):
        return 0
    if pos + 1 >= len(args):
        raise SystemExit("Missing command after --run")

    # The child inherits stdio. Keep stdout clean for llama-bench -o json.
    proc = subprocess.Popen(args[pos+1:], start_new_session=True)
    def forward(sig, frame):
        if proc.poll() is None:
            os.killpg(proc.pid, sig)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, forward)
    peaks = {}
    try:
        while True:
            for key, value in (("peak_gpu_temp_c", report["gpu"].get("temp_c")),
                               ("peak_cpu_temp_c", report["cpu_temp_c"]),
                               ("peak_vram_mib", report["gpu"].get("vram_used_mib"))):
                if value is not None:
                    peaks[key] = max(peaks.get(key, value), value)
            if not report["ok"]:
                print(json.dumps(report), file=sys.stderr)
                return 2
            if proc.poll() is not None:
                return proc.returncode
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            report = sample(*limits)
    finally:
        if proc.poll() is None:
            forward(signal.SIGTERM, None)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                forward(signal.SIGKILL, None)
                proc.wait()
        print(json.dumps(peaks), file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
