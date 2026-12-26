"""Pick each method's best tuning configuration by mean accuracy on `tune`; write results/best.json."""
import glob, json, sys, numpy as np
from collections import defaultdict
from experiments.e2_compare import summary
T = defaultdict(list)
for f in sorted(glob.glob('results/tune/*.jsonl')):
    for l in open(f):
        r = json.loads(l); q = summary(r); T[r['scn'], r['method']].append((q['acc'].mean(), q, r))
best = defaultdict(dict)
for scn in sorted({k[0] for k in T}):
    print(f'\n{scn:12s} acc   worst forget learn online cap  extra-passes  best hp  (trials)')
    for (s, m), v in sorted(T.items(), key=lambda kv: -max(x[0] for x in kv[1])):
        if s != scn: continue
        a, q, r = max(v, key=lambda x: x[0]); best[scn][m] = r['hp']
        print(f"{m:10s} {a:.3f}  {q['worst'].mean():.3f} {q['forget'].mean():.3f}  {q['learn'].mean():.3f} {q['online'].mean():.3f} {r['cap']:4d} {r['fb']:7.0f}   {r['hp']} ({len(v)})")
json.dump(best, open('results/best.json', 'w'), indent=1)
