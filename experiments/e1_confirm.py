"""Registered confirmatory tests P1, P3-P6 on E1 seeds 100-115. Writes results/e1_confirm.json."""
import glob, json, numpy as np
from scipy.stats import spearmanr
def boot(x, B=10000):
    x = np.asarray(x, float); r = np.random.default_rng(0); m = x[r.integers(0, len(x), (B, len(x)))].mean(1); return [float(x.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]
def rhos(r, cont, h):
    a, b = np.array(r['V'][cont][h]), np.array(r['V'][cont + '_rep'][h]); v = a + b; c = spearmanr(a, b)[0]; f = lambda p: spearmanr(p, v)[0]
    d = {k: f(p) for k, p in {**r['pred'], **r['predH'][h]}.items()}; d['true_now'] = f(r['V'][cont]['0']); d['ceiling'] = max(2 * c / (1 + c), 0) ** .5 if c > 0 else 0.
    n = np.array(r['V'][cont]['0']); d['sign_flip'] = float(((n > 0) != (v > 0)).mean()); d['size_ratio'] = float(np.abs(v / 2).mean() / np.abs(n).mean()); return d
if __name__ == '__main__':
    out = {}
    for sc in ('1', '10'):
        R = [json.loads(l) for f in sorted(glob.glob(f'results/e1/s{sc}_*.jsonl')) for l in open(f)]
        for scn in ('rot', 'perm', 'class') if R else ():
            Q = [r for r in R if r['scn'] == scn]
            for cont in ('replay', 'mixed'):
                for h in Q[0]['V'][cont]:
                    T = [rhos(r, cont, h) for r in Q]; out[f'{sc}|{scn}|{cont}|{h}'] = dict(n=len(Q), **{k: boot([t[k] for t in T]) for k in T[0]},
                        P4_gain=boot([t['filter_probe'] - t['true_now'] for t in T]), P3_gain=boot([t['look_probe'] - t['look_buffer'] for t in T]))
    json.dump(out, open('results/e1_confirm.json', 'w'), indent=1); f = lambda x: f'{x[0]:5.2f} [{x[1]:5.2f},{x[2]:5.2f}]'
    for sc, cont in (('1', 'replay'), ('1', 'mixed'), ('10', 'replay')):
        if f'{sc}|class|{cont}|0' not in out: continue
        print(f'\n== step x{sc}, {cont} continuation'); print(f"{'':12s}" + ''.join(f'{x:>21s}' for x in ('ceiling', 'true damage now', 'buffer look-ahead', 'replay-filtered probe', 'reach_ntk', 'filter minus now', 'sign flips')))
        for scn in ('rot', 'perm', 'class'):
            for h in ('10', '100', '300'):
                o = out[f'{sc}|{scn}|{cont}|{h}']; print(f"{scn:5s} H={h:4s} " + ''.join(f'{f(o[k]):>21s}' for k in ('ceiling', 'true_now', 'look_buffer', 'filter_probe', 'reach_ntk', 'P4_gain', 'sign_flip')))
    print('\nH=0: ' + ' | '.join(f"{s}: buffer {f(out[f'1|{s}|replay|0']['look_buffer'])} probe {f(out[f'1|{s}|replay|0']['look_probe'])} gain {f(out[f'1|{s}|replay|0']['P3_gain'])}" for s in ('rot', 'perm', 'class')))
    print('mean |lasting| / mean |immediate| at H=100:', {s: round(out[f'1|{s}|replay|100']['size_ratio'][0], 3) for s in ('rot', 'perm', 'class')})
