"""Validate the paper from local data. Standard library only."""
import json
import math
import statistics as stats
from pathlib import Path

from envelope import run
from replay import read_trace, replay

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    return json.loads((OUT / name).read_bytes())


def score(text, expected, decoys):
    lines = [line.strip() for line in text.splitlines()]
    hits = []
    for target in expected:
        key = target.split(':')[0]
        candidates = [line for line in lines if line.partition(':')[0].strip() == key]
        hits.append(candidates == [target])
    return sum(hits), sum(value in text for value in decoys)


def causal(report):
    expected = (DATA/'continuation.txt').read_text().splitlines()[:3]
    decoys = [x['decoy'] for x in json.loads((DATA/'needles.json').read_bytes())]
    check(report['status']=='thermal_abort' and report['eligible'] is False, 'invalid eligibility')
    check(report['peaks']['peak_cpu_temp_c']==80 and report['last_reported_sparse_chunk']==5120,
          'unexpected stop')
    check(report['incomplete']==['causal_dense','causal_k24','causal_k32','causal_k48'], 'missing arms')
    check([r['config'] for r in report['completed']]==['native'], 'unexpected result')
    r = report['completed'][0]
    check((r['prompt_tokens'],r['tf_tokens'])==(8482,98) and r['mean_nll']==0.882313, 'control drift')
    hits, wrong = score(r['gen_text'], expected, decoys)
    check((hits,wrong)==(3,0),'control score changed')
    return dict(status=report['status'],eligible=False,control_exact=hits,control_decoys=wrong,
                control_nll=r['mean_nll'],completed_sparse_arms=0)


def transport(rows):
    traces = read_trace()
    legacy = json.loads((DATA/'legacy_cache.json').read_bytes())
    check(len(legacy)==8 and len(rows)==27, 'incomplete transport sweep')
    groups = {}
    for r in rows:
        synthetic = r['workload']=='synthetic'
        check(r['checked_pages']==(64*64*128 if synthetic else 67*64*32)
              and r['bad_words']==0, 'integrity failure')
        check(0 < r['p50_ms'] <= r['p95_ms'] < math.inf, 'timing error')
        groups.setdefault((r['workload'],r['pool_mib'],r['width']),[]).append(r)
    for r in legacy:
        m, w = r['pool_mib'], r['group_w']
        old = replay(traces, m, w, True)
        check(old['hit']==r['steady_lru_hit_rate'] and old['p50_miss_MB']==r['p50_miss_mb'],
              'legacy replay mismatch')
        fair = replay(traces, m, w, False)
        for s in groups['recorded',m,w]:
            check(fair['slots']==s['slots'] and fair['hit']==round(s['hit_fraction'],4)
                  and fair['absent_group_pages']==0, 'cache accounting error')
    check(len(groups)==9 and ('synthetic',192,1) in groups, 'missing sweep')
    summary = []
    for key, rs in sorted(groups.items()):
        check(sorted(r['repeat'] for r in rs)==[1,2,3], 'repeat ids')
        values = {k:stats.median(r[k] for r in rs) for k in
                  ('p50_mb','p50_ms','p95_ms','hit_fraction','cold_ms')}
        summary.append(dict(group=key, **values, p95_range=sorted(r['p95_ms'] for r in rs)))
    return summary


def main():
    plan = run(DATA/'inventory.json')
    check(plan==load('039.json') and len(plan['rows'])==56, 'placement drift')
    check(run(DATA/'inventory.json',5650)==load('039-plan5650.json'), 'strict placement drift')
    peaks = load('peaks.json')
    check(set(peaks)=={'037','038','039'}, 'missing sensors')
    check(peaks['038']==load('038.json')['peaks'], 'abort mismatch')
    for r in [peaks['037'],peaks['039']]:
        for k in ('peak_cpu_temp_c','peak_gpu_temp_c'):
            check(0 < r[k] < 80, 'invalid temperature or limit reached')
    rows = load('037.json')
    print(json.dumps(dict(scatter=transport(rows), checked_pages=sum(r['checked_pages'] for r in rows),
                          retrieval=causal(load('038.json')), placements=2*len(plan['rows']),
                          peaks=peaks), indent=2))


if __name__=='__main__':
    main()
