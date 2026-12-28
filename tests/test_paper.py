import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
import analyze
import bench_review
import thermal_guard


class Checks(unittest.TestCase):
    def test_swaps_and_duplicates(self):
        answers = ['A: 1', 'B: 2', 'C: 3']
        self.assertEqual(analyze.score('A: 2\nB: 1\nC: 3', answers, []), (1,0))
        self.assertEqual(analyze.score('A: 1\nA: 1\nB: 2\nC: 3\nrevoked', answers, ['revoked']), (2,1))

    def test_cache_accounting(self):
        t = analyze.read_trace()
        old = analyze.replay(t, 256, 8, True)
        new = analyze.replay(t, 256, 8, False)
        self.assertEqual(old['overflow_groups'], 536)
        self.assertEqual(old['absent_group_pages'], 26490)
        self.assertEqual((new['slots'],new['absent_group_pages']), (439,0))
        self.assertEqual(new['hit'], .9823)

    def test_host_cap(self):
        m = analyze.run(ROOT/'data'/'inventory.json',5650)
        self.assertFalse(any(r['fits'] for r in m['rows'] if r['ple']=='Q2'))
        self.assertEqual([r['margin_mib'] for r in m['rows']
                        if r['ple']=='Q1' and r['routed_bpw']==1.2], [422.35,222.35,22.35,-177.65])

    def test_sensors(self):
        for cpu,gpu,ok in [(79,79,True),(80,70,False),(70,80,False),(None,60,False),(60,float('nan'),False)]:
            with patch.object(thermal_guard,'read_cpu_temp_c',return_value=cpu), \
                 patch.object(thermal_guard,'read_gpu',return_value={'temp_c':gpu}):
                self.assertEqual(thermal_guard.sample()['ok'], ok)

    def test_integrity_failure(self):
        rows = analyze.load('037.json')
        rows[1]['bad_words'] = 1
        with self.assertRaisesRegex(ValueError, 'integrity'):
            analyze.transport(rows)

    def test_abort_is_ineligible(self):
        r = analyze.load('038.json')
        r['eligible'] = True
        with self.assertRaisesRegex(ValueError, 'eligibility'):
            analyze.causal(r)

    def test_upper_endpoint(self):
        import math, struct
        block = [-8.0, 7.75] + [0.] * 30
        scale = max(block, key=abs) / -8
        legacy = min(7, math.floor(block[1] / scale + .5))*scale + abs(scale)/2
        self.assertLess(legacy, block[1])
        d = max(map(abs, block)) / 7
        bits, = struct.unpack('<H',struct.pack('<e',d))
        half = lambda b: struct.unpack('<e',struct.pack('<H',b))[0]
        step = half(bits + int(half(bits) < d))
        for x in block:
            lo, hi = math.floor(x/step), math.ceil(x/step)
            self.assertTrue(-8 <= lo <= hi <= 7 and lo*step <= x <= hi*step)

    def test_invalid_speculation(self):
        with self.assertRaises(ValueError):
            bench_review.draft_budget(30, 36, 2, 4, 900, 700, 100)


if __name__ == '__main__':
    unittest.main()
