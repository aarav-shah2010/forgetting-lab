"""Paired final comparison. Writes results/final_summary.json."""
import glob, json, os, numpy as np
from experiments.e2_compare import summary
from experiments.e1_confirm import boot
def signflip(d, B=20000):
    d = np.asarray(d); r = np.random.default_rng(1); s = r.choice([-1, 1], (B, len(d))); return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
if __name__ == '__main__':
    out = {}
    for f in sorted(glob.glob('results/final/*.jsonl')):
        tag = os.path.basename(f)[:-6]; Q = {}
        for l in open(f): r = json.loads(l); Q[r['method']] = (summary(r), r)
        ref = Q['er'][0]['acc']; ps = {m: signflip(q['acc'] - ref) for m, (q, _) in Q.items() if m != 'er'}; order = sorted(ps, key=ps.get); run = 0; holm = {}
        for i, m in enumerate(order): run = max(run, min(1, ps[m] * (len(order) - i))); holm[m] = run
        print(f'\n{tag:12s} n={len(ref)}  acc [95% CI]              vs er [95% CI]          p_holm  worst forget  bwt    fwt    learn  online cka    cap passes')
        for m, (q, r) in sorted(Q.items(), key=lambda kv: -kv[1][0]['acc'].mean()):
            a, d = boot(q['acc']), boot(q['acc'] - ref)
            o = dict(acc=a, diff=d, p=holm.get(m), n=len(ref), hp=r['hp'], cap=r['cap'], passes=r['fb'], order=r['order'], seg_online=np.array(r['online']).mean(0).tolist(), seg_acc=np.array(r['R']).mean(0).tolist(),
                     **{k: boot(q[k]) for k in ('worst', 'forget', 'bwt', 'fwt', 'learn', 'online', 'cka')}, **{k + '_d': boot(q[k] - Q['er'][0][k]) for k in ('forget', 'learn', 'online')})
            if tag == 'conflict': R = np.array(r['R']); o['obsolete'] = boot(R[:, -1, 0]); o['obsolete_before'] = boot(R[:, -2, 0])
            out[f'{tag}|{m}'] = o
            print(f"  {m:9s} {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]   {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]  {holm.get(m, float('nan')):6.3f}  " + '  '.join(f'{o[k][0]:.3f}' for k in ('worst', 'forget', 'bwt', 'fwt', 'learn', 'online', 'cka')) + f"  {r['cap']} {r['fb']:.0f}" + (f"  obsolete-rule acc {o['obsolete'][0]:.3f} (was {o['obsolete_before'][0]:.3f})" if 'obsolete' in o else ''))
    json.dump(out, open('results/final_summary.json', 'w'), indent=1)
