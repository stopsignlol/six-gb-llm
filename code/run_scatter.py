"""Run alternating trace sweeps and a larger synthetic transfer control."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    binary, trace = sys.argv[1:]
    rows = []
    for rep in range(1, 4):
        jobs = [(m,w) for m in (192,256) for w in (1,2,4,8)]
        if rep%2 == 0:
            jobs.reverse()
        for pool, width in jobs + [(192,1)]:
            source = trace if len(rows)%9 < 8 else 'synthetic'
            cmd = [binary, source, str(pool), str(width), str(rep)]
            r = json.loads(subprocess.check_output(cmd, text=True))
            if r['bad_words'] or r['checked_pages'] != (64*64*128 if source=='synthetic' else 67*64*32):
                raise ValueError('data integrity error')
            print(source, pool, width, rep, r["p95_ms"],file=sys.stderr,flush=True)
            rows.append(r)
    print(json.dumps(rows, indent=2))


if __name__=="__main__":
    main()
