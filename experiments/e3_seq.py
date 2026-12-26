"""Sequential transformer adaptation. `pick TUNE`: print the learning rate per method with the lowest mean final loss on the tuning split.
`table`: reads results/final_lm/lmseq{512,64}_*.jsonl; per-method test loss, forgetting (rise since just learned) and paired difference to er -> results/lm_seq_summary.json."""
import json, sys, numpy as np
from collections import defaultdict
fin = lambda r: float(np.mean(r['R'][-1]))
if sys.argv[1] == 'pick':
    T = defaultdict(list)
    for r in map(json.loads, open(sys.argv[2])): T[r['method'], r['lr']].append(fin(r))
    for m in dict.fromkeys(k[0] for k in T): print(m, min((np.mean(v), k[1]) for k, v in T.items() if k[0] == m)[1])
else:
    import glob
    from experiments.e1_confirm import boot
    out = {}
    for b in ('512', '64'):
        T = defaultdict(dict)                                       # method -> seed -> record (dict: a seed run twice counts once)
        for f in sorted(glob.glob(f'results/final_lm/lmseq{b}_*.jsonl')):
            for r in map(json.loads, open(f)): T[r['method']][r['seed']] = r
        out[b] = {}
        for m, v in T.items():
            q = [v[s] for s in sorted(v)]; assert set(v) <= set(T['er']), (b, m)
            out[b][m] = dict(n=len(q), lr=q[0]['lr'], final=boot([fin(r) for r in q]), forget=boot([np.mean([r['R'][-1][i] - r['R'][i + 1][i] for i in range(3)]) for r in q]),
                learned=boot([np.mean([r['R'][i + 1][i] for i in range(4)]) for r in q]), diff=boot([fin(r) - fin(T['er'][r['seed']]) for r in q])); print(b, m, {k: (np.round(x, 3).tolist() if isinstance(x, list) else x) for k, x in out[b][m].items()})
    json.dump(out, open('results/lm_seq_summary.json', 'w'), indent=1)
