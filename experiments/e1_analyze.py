"""Mean within-state Spearman correlation between predictors and true held-out damage."""
import sys, json, numpy as np
from collections import defaultdict
from scipy.stats import spearmanr
SHOW = ['CEILING', 'TRUE V0', 'first_buffer', 'look_buffer', 'mir_buffer', 'look_probe', 'ewc_diag', 'drift_total', 'reach_layer', 'reach_ntk',
        'filter_stats', 'filter_probe', 'filter_mix_probe']
def corr(R, cont, sub=None):
    acc = defaultdict(lambda: defaultdict(list))
    for r in R:
        ix = [i for i, s in enumerate(r['src']) if sub is None or s == sub]
        f = lambda v: np.array(v)[ix]; V, V2 = r['V'][cont], r['V'][cont + '_rep']
        for h in V:                                   # truth averaged over two independent continuations
            v = f(V[h]) + f(V2[h]); add = lambda k, p: acc[k][h].append(spearmanr(f(p), v)[0])
            c = spearmanr(f(V[h]), f(V2[h]))[0]; acc['CEILING'][h].append((max(2 * c / (1 + c), 0) ** .5) if c > 0 else 0.)
            add('TRUE V0', V['0'])
            for k, p in r['pred'].items(): add(k, p)
            for k, p in r['predH'][h].items(): add(k, p)
    return acc
if __name__ == '__main__':
    for f in sys.argv[1:]:
        R = [json.loads(l) for l in open(f)]
        for cont in ('replay', 'mixed'):
            T = {s: corr([r for r in R if r['scn'] == s], cont) for s in sorted({r['scn'] for r in R})}
            hs = list(next(iter(T.values()))['CEILING'])
            print(f"\n{f} | {cont} | " + ' || '.join(f"{s}: H=" + ','.join(hs) for s in T))
            for k in SHOW: print(f'{k:17s}' + ' || '.join(''.join(f'{np.mean(T[s][k][h]):6.2f}' if h in T[s][k] else '   -  ' for h in hs) for s in T))
