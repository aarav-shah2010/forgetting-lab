"""Transformer: rho with lasting damage, pooled over candidate sources and within the new domain only; plus surviving fraction."""
import json, sys, numpy as np
from scipy.stats import spearmanr
from experiments.e1_confirm import boot
def table(path):
    R = [json.loads(l) for l in open(path)]; out = {}
    for sub in ('all', 'legal'):
        for i, h in enumerate(R[0]['H']):
            a = {}
            for r in R:
                ix = [j for j, s in enumerate(r['src']) if sub == 'all' or s == sub]; V, W = np.array(r['V'])[ix], np.array(r['V_rep'])[ix]; v = V[:, i] + W[:, i]; f = lambda p: spearmanr(np.array(p)[ix], v)[0]
                d = dict(ceiling=spearmanr(V[:, i], W[:, i])[0], true_now=spearmanr(V[:, 0], v)[0], **{k: f(p) for k, p in r['pred'].items()}, filter=f(r['filter'][str(h)]), size_ratio=np.abs(v / 2).mean() / np.abs(V[:, 0]).mean(), sign_flip=((V[:, 0] > 0) != (v > 0)).mean())
                for k, x in d.items(): a.setdefault(k, []).append(x)
            out[f'{sub}|{h}'] = {k: boot(x) for k, x in a.items()}
    return out, len(R)
if __name__ == '__main__':
    o, n = table(sys.argv[1]); json.dump(o, open('results/lm_summary.json', 'w'), indent=1); print('seeds', n)
    for k, d in o.items(): print(f'{k:10s}', '  '.join(f'{m} {x[0]:.2f}[{x[1]:.2f},{x[2]:.2f}]' for m, x in d.items()))
