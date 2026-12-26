"""H12: ridge value model on cheap features (within-state ranks), trained on two scenarios, tested on the third. Target: lasting damage, H=100."""
import glob, json, numpy as np
from scipy.stats import rankdata, spearmanr
from experiments.e1_confirm import boot
R = [json.loads(l) for f in sorted(glob.glob('results/e1/s1_*.jsonl')) for l in open(f)]
z = lambda v: (rankdata(v) - (len(v) + 1) / 2) / len(v)
SETS = dict(cheap=['first_buffer', 'look_buffer', 'mir_buffer', 'curv_buffer', 'ewc_diag', 'drift_total', 'drift_inputs', 'reach_layer', 'reach_inputs', 'reach_ntk'], with_probe=['first_probe', 'look_probe', 'filter_probe'], filter_only=['filter_probe'])
SETS['all'] = SETS['cheap'] + SETS['with_probe']; out = {}
def feats(r, names): return np.stack([z(r['pred'].get(k) or r['predH']['100'][k]) for k in names], 1)
y = lambda r: z(np.array(r['V']['replay']['100']) + np.array(r['V']['replay_rep']['100']))
for name, ks in SETS.items():
    for test in ('rot', 'perm', 'class'):
        tr = [r for r in R if r['scn'] != test]; X = np.concatenate([feats(r, ks) for r in tr]); Y = np.concatenate([y(r) for r in tr])
        w = np.linalg.solve(X.T @ X + 1. * np.eye(len(ks)), X.T @ Y); out[f'{name}|{test}'] = boot([spearmanr(feats(r, ks) @ w, y(r))[0] for r in R if r['scn'] == test])
json.dump(out, open('results/h12.json', 'w'), indent=1)
for k, v in out.items(): print(f'{k:22s} rho {v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]')
