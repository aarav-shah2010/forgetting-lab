"""Post-hoc check on E1 (x1 step): same correlations inside one candidate source, so between-source contrasts cannot carry them.
Also rho(true now, lasting) against the surviving fraction of damage, over scenario/horizon cells. Writes results/e1_within.json."""
import glob, json, numpy as np
from scipy.stats import spearmanr
from experiments.e1_confirm import boot
R = [json.loads(l) for f in sorted(glob.glob('results/e1/s1_*.jsonl')) for l in open(f)]; out = {}
for r in R: r['src'] = ['relabel' if s.startswith('relabel') else s for s in r['src']]      # the relabel tag carries the seed
for scn in ('rot', 'perm', 'class'):
    Q = [r for r in R if r['scn'] == scn]; names = sorted(set(Q[0]['src'])); print(scn, {n: Q[0]['src'].count(n) for n in names})
    for h in ('0', '100', '300'):
        for n in ['pooled'] + names:
            T = {'true_now': [], 'look_buffer': [], 'filter_probe': [], 'gain': []}
            for r in Q:
                ix = [i for i, s in enumerate(r['src']) if n == 'pooled' or s == n]; v = (np.array(r['V']['replay'][h]) + np.array(r['V']['replay_rep'][h]))[ix]; f = lambda p: spearmanr(np.array(p)[ix], v)[0]
                a, b, c = f(r['V']['replay']['0']), f(r['pred']['look_buffer']), f(r['predH'][h]['filter_probe'])
                for k, x in zip(T, (a, b, c, c - a)): T[k].append(x)
            out[f'{scn}|{h}|{n}'] = {k: boot(x) for k, x in T.items()}
            if h != '0': print(f'  H={h} {n:10s}', '  '.join(f'{k} {x[0]:.2f} [{x[1]:.2f},{x[2]:.2f}]' for k, x in out[f'{scn}|{h}|{n}'].items()))
json.dump(out, open('results/e1_within.json', 'w'), indent=1)
