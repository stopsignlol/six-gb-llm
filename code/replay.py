"""Reproduce HYP-035 LRU accounting, then equalize cache capacity. No CUDA timing claims."""
import collections
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = 9216


def read_trace():
    trace = collections.defaultdict(dict)
    with (ROOT/'data'/'trace.csv').open() as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            t, g, h, *pages = map(int, row)
            assert len(pages) == len(set(pages)) == 32 and (g, h) not in trace[t]
            trace[t][g, h] = set(pages)
    assert len(trace) == 67 and all(len(trace[i]) == 64 for i in range(67))
    return trace


def replay(trace, pool, width, legacy):
    slots = pool * 2**20 // (64 * PAGE) - 16
    # A group owns width times as many bytes. Each page also costs width times as much.
    cap = max(32, slots // width) if legacy else slots
    cache = collections.defaultdict(collections.OrderedDict)
    hit = requests = absent = overflow = 0
    miss_mb = []
    for t in range(len(trace)):
        misses = 0
        for g in range(8):
            for head in range(0, 8, width):
                c = cache[g, head]
                selected = set.union(*(trace[t][g, h] for h in range(head, head+width)))
                overflow += len(selected) > cap
                for p in sorted(selected):
                    if t:
                        requests += 1
                    if p in c:
                        hit += bool(t)
                        c.move_to_end(p)
                    else:
                        misses += 1
                        if len(c) == cap:
                            c.popitem(last=False)
                        c[p] = True
                absent += len(selected - c.keys())
        if t:
            miss_mb.append(misses * width * PAGE / 1e6)
    return dict(slots=cap, hit=round(hit/requests, 4), p50_miss_MB=round(statistics.median(miss_mb), 2),
                overflow_groups=overflow, absent_group_pages=absent)
