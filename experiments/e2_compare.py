"""E2: matched-byte, matched-step comparison on task-free streams. Tuning uses `tune`; `--final` reads `test`."""
import argparse, json, time, torch, numpy as np
from cl import net, data
from cl.methods import Learner, VECTOR
torch.set_num_threads(1)

def make_stream(scn, seed, T, n):
    """Returns (list of (domain index)), domains, and batches per segment."""
    if scn == 'perm':   D = data.permuted(T, seed)
    elif scn == 'rot':  D = data.rotated([180 * t / T for t in range(T)])
    elif scn == 'class': D = data.split_classes()
    elif scn == 'mixed_shift': D = [data.rotated([0])[0], data.noisy(.4, seed), data.rotated([90])[0], data.permuted(1, seed)[0], data.rotated([45])[0]]
    elif scn == 'recur': D = data.permuted(3, seed); return [0, 1, 2] * (T // 3), D
    elif scn == 'conflict':                                    # last domain re-labels domain 0: old labels are obsolete
        p = data.permuted(4, seed); r = data.relabeled(seed + 7); D = p + [data.Domain('relabel0', p[0].x, r.y)]
    return list(range(len(D))), D

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

def cka(A, B):
    """Linear CKA between two (S, n, d) activation sets; 1 = same representation up to rotation and scale."""
    A, B = A - A.mean(1, keepdim=True), B - B.mean(1, keepdim=True); f = lambda M: (M ** 2).sum((1, 2)).sqrt()
    return f(A.transpose(1, 2) @ B) ** 2 / (f(A.transpose(1, 2) @ A) * f(B.transpose(1, 2) @ B)).clamp_min(1e-12)

def run(method, scn, seeds, hps, a, split, dev=DEV):
    """All configurations in `hps` x all seeds at once. Returns one record per configuration."""
    U, C = len(seeds), len(hps); st = [make_stream(scn, s, a.T, a.n) for s in seeds]; order = st[0][0]; nd = len(st[0][1])
    L = Learner(method, [196] + [a.h] * a.depth + [10], seeds, a.budget * 197, hps, dev)
    g = [torch.Generator().manual_seed(500 + s) for s in seeds]; held = []; tile = lambda t: t.repeat(C, *[1] * (t.dim() - 1))
    for k in range(nd):                                        # held-out sets: (U, N, d)
        c = [st[i][1][k].load(split, take=a.ne) for i in range(U)]; m = min(len(x) for x, _ in c)
        held.append((torch.stack([x[:m] for x, _ in c]).to(dev), torch.stack([y[:m] for _, y in c]).to(dev)))
    @torch.no_grad()
    def acc(k): return (net.forward(L.W, tile(held[k][0])).argmax(-1) == tile(held[k][1])).float().mean(1)
    @torch.no_grad()
    def rep(k): return net.forward(L.W, tile(held[k][0][:, :300]), acts=True)[1][-1]      # last hidden layer
    R = [torch.stack([acc(k) for k in range(nd)])]; online = []; t0 = time.time(); snap = {}
    for k in order:
        c = [st[i][1][k].load('train', take=lambda n, q=g[i]: torch.randint(0, n, (a.n * 10,), generator=q)) for i in range(U)]
        X = torch.stack([x for x, _ in c]).to(dev); Y = torch.stack([y for _, y in c]).to(dev); hit = 0
        for u in range(a.n):
            x, y = tile(X[:, 10*u:10*u+10]), tile(Y[:, 10*u:10*u+10])
            with torch.no_grad(): hit = hit + (net.forward(L.W, x).argmax(-1) == y).float().mean(1)      # prequential accuracy
            L.step(x, y)
        snap.setdefault(k, rep(k)); online.append(hit / a.n); R.append(torch.stack([acc(j) for j in range(nd)]))
    dr = torch.stack([cka(snap[k], rep(k)) for k in snap if k != order[-1]] or [torch.ones(U * C)]).mean(0).view(C, U).cpu().tolist()
    R = torch.stack(R).permute(2, 0, 1).view(C, U, len(order) + 1, nd).cpu().tolist(); on = torch.stack(online, 1).view(C, U, -1).cpu().tolist(); sec = time.time() - t0
    return [dict(method=method, scn=scn, hp=hps[c], seeds=seeds, order=order, budget=a.budget, T=a.T, h=a.h, n=a.n, cap=L.cap, pcap=L.pcap, fb=L.fb / L.t,
                 sec=sec / C, split=split, R=R[c], online=on[c], cka=dr[c]) for c in range(C)]

def summary(r):
    """Per-seed metrics. For `conflict`, domain 0 is obsolete and is excluded from retention but reported apart."""
    R = np.array(r['R']); o = r['order']; last = {}; out = {}
    for t, k in enumerate(o): last[k] = t + 1
    ks = [k for k in last if not (r['scn'] == 'conflict' and k == 0)]
    fin = R[:, -1][:, ks]; out['acc'] = fin.mean(1); out['worst'] = fin.min(1)
    first = {}
    for t, k in enumerate(o): first.setdefault(k, t + 1)
    old = [k for k in ks if first[k] < len(o)]
    out['forget'] = np.mean([R[:, first[k]:, k].max(1) - R[:, -1, k] for k in old], 0); out['bwt'] = np.mean([R[:, -1, k] - R[:, first[k], k] for k in old], 0)
    out['learn'] = np.mean([R[:, first[k], k] for k in ks], 0); out['fwt'] = np.mean([R[:, first[k] - 1, k] - R[:, 0, k] for k in ks if first[k] > 1], 0)
    if 'cka' in r: out['cka'] = np.array(r['cka'])
    out['online'] = np.array(r['online']).mean(1); out['online_last'] = np.array(r['online'])[:, -1]
    return out

W3 = [.3, 3., 30.]                                             # 12 tuning trials per method: 4 learning rates x 3 settings
GRID = dict(finetune=[{}], er=[dict(rb=v) for v in (10, 20, 40)], agem=[dict(rb=v) for v in (10, 20, 40)], mir=[dict(k=v) for v in (20, 50, 100)],
            derpp=[dict(alpha=v, beta=1.) for v in (.03, .1, .3)], ewc=[dict(w=v) for v in (.1, 1., 10.)], lpr=[dict(w=v) for v in W3],
            total=[dict(w=v) for v in W3], cpr=[dict(w=v) for v in W3], cpr_add=[dict(w=v) for v in W3], gate=[dict(w=1., hz=v) for v in (0, 20, 60)],
            lpr_new=[dict(w=v) for v in W3], lpr_der=[dict(w=v, alpha=.3, beta=1.) for v in W3],
            xlr=[dict(k=50, hz=v) for v in (0, 20, 60)])

def batches(hps):
    """Group configurations whose structural hyper-parameters agree, so each group trains as one tensor."""
    out = {}
    for h in hps: out.setdefault(tuple(sorted((k, v) for k, v in h.items() if k not in VECTOR)), []).append(h)
    return list(out.values())

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k, v in dict(T=10, n=200, h=100, depth=2, budget=200, ne=1000).items(): p.add_argument('--' + k, type=int, default=v)
    p.add_argument('--scn', required=True); p.add_argument('--methods', required=True); p.add_argument('--out', required=True)
    p.add_argument('--seeds', default='0-3'); p.add_argument('--final', default=''); p.add_argument('--hp_from', default=''); p.add_argument('--lrs', default='.02,.05,.1,.2'); a = p.parse_args(); lo, hi = map(int, a.seeds.split('-')); sd = list(range(lo, hi + 1))
    with open(a.out, 'w') as f:
        for m in a.methods.split(','):
            todo = [json.load(open(a.final))[a.hp_from or a.scn][m]] if a.final else [dict(lr=l, **h) for l in map(float, a.lrs.split(',')) for h in GRID[m]]
            for hp in batches(todo):
                try: rs = run(m, a.scn, sd, hp, a, 'test' if a.final else 'tune')
                except ValueError as e: print('SKIP', m, hp, e); continue
                for r in rs:
                    f.write(json.dumps(r) + '\n'); q = summary(r)
                    print(f"{a.scn} {m:8s} {json.dumps(r['hp']):44s} acc {q['acc'].mean():.3f} forget {q['forget'].mean():.3f} learn {q['learn'].mean():.3f} cap {r['cap']} {r['sec']:.1f}s", flush=True)
                f.flush()
