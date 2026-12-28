"""Reconcile a single core shard and a separate PLE table in MiB."""
from pathlib import Path
import argparse, json


def run(data, vram=5734, ram=6200):
    core, *tables = json.loads(Path(data).read_bytes())
    cat = core["categories"]
    expert = cat["routed_experts"]
    fixed = core["total_tensor_mib"] - expert["mib"]
    if abs(sum(x["mib"] for x in cat.values())-core["total_tensor_mib"]) > .1:
        raise ValueError("Core categories do not reconcile")
    if not 0 < vram < 1e6 or not 0 < ram < 1e6:
        raise ValueError("Invalid cap")
    per_bit = expert["params"] / 8 / 2**20
    rows = []
    for i, table in enumerate(tables):
        shared = table["total_tensor_mib"]
        for overhead in [400, 600, 800, 1000]:
            cpu_fixed = 1500 + 256 + shared
            # Only routed weights may spill in this placement.
            gpu_room = vram - fixed - overhead
            ceiling = (ram-cpu_fixed+gpu_room)/per_bit if ram>=cpu_fixed and gpu_room>=0 else None
            for bpw in [None, 1.50, 1.30, 1.25, 1.20, 1.15, 1.0]:
                size = expert["mib"] if bpw is None else bpw*per_bit
                spill = max(0, size - gpu_room)
                need = cpu_fixed + spill
                rows.append(dict(ple=["Q1","Q2"][i], gpu_overhead_mib=overhead,
                    routed_bpw=bpw if bpw else "published", spill_mib=round(spill,2),
                    ram_mib=round(need,2), margin_mib=round(ram-need,2),
                    fits=need<=ram and gpu_room>=0, max_bpw=None if ceiling is None else round(ceiling,5)))
    return dict(vram_cap_mib=vram, ram_cap_including_reserve_mib=ram,
                fixed_mib=round(fixed,2), mib_per_bit=per_bit, rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory")
    p.add_argument("--vram",type=float,default=5734)
    p.add_argument("--ram",type=float,default=6200)
    args=p.parse_args()
    print(json.dumps(run(args.inventory,args.vram,args.ram),indent=2,allow_nan=False))
