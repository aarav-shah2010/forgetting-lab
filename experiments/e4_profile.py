"""E4: H8 (does a short capability profile predict WHICH old domain an update damages?) and H18 (are update values additive?).
Profile of a domain = (probe loss, probe gradient norm, <probe gradient, D>) from 50 quarantined examples per domain."""
import json, sys, torch, numpy as np
from scipy.stats import spearmanr
from cl import net
from experiments.e1_counterfactual import stream, load, DT
torch.set_num_threads(1)

def run(scn, seed, h=64, lr=.05, b=10, m=150, steps=800, n=24, H=100):
    g = torch.Generator().manual_seed(seed); ri = lambda n, k: torch.randint(0, n, (k,), generator=g); old, new, alt = stream(scn, seed); W = net.init([196, h, h, 10], 1, [seed], DT)
    tr = [load(d, 'train') for d in old]; dg = [tuple(t[:800] for t in load(d, 'diag')) for d in old]; bx = by = None
    sgd = lambda W, x, y: [w - lr * q for w, q in zip(W, net.grads(W, lambda P: net.xent(net.forward(P, x), y))[1])]
    for X, y in tr:
        for _ in range(steps):
            i = ri(len(X), b); xb, yb = X[i], y[i]
            if bx is not None: j = ri(len(bx), b); xb, yb = torch.cat([xb, bx[j]]), torch.cat([yb, by[j]])
            W = sgd(W, xb, yb)
        i = ri(len(X), m // 3); bx, by = (X[i], y[i]) if bx is None else (torch.cat([bx, X[i]]), torch.cat([by, y[i]]))
    pb = [(X[(i := ri(len(X), 50))], y[i]) for X, y in tr]; cand = []
    for d in [new] + alt:
        X, y = load(d, 'train'); k = n // (1 + len(alt)); i = torch.stack([ri(len(X), b) for _ in range(k)]); WW = [w.expand(k, -1, -1) for w in W]
        cand.append([-lr * q for q in net.grads(WW, lambda P: net.xent(net.forward(P, X[i]), y[i]))[1]])
    D = [torch.cat([c[l] for c in cand]) for l in range(3)]; N = len(D[0])
    G = [net.grads(W, lambda P: net.xent(net.forward(P, x), y)) for x, y in pb]
    ip = np.stack([sum((q * d).sum((1, 2)) for q, d in zip(gr, D)).numpy() for _, gr in G], 1); pl = np.array([l.item() for l, _ in G]); pn = np.array([sum((q ** 2).sum() for q in gr).item() ** .5 for _, gr in G])
    pairs = [(int(ri(N, 1)), int(ri(N, 1))) for _ in range(N)]; E = [torch.cat([d, torch.stack([d[i] + d[j] for i, j in pairs])]) for d in D]
    C = [torch.cat([w, w + e]) for w, e in zip(W, E)]; V = {}; q = torch.Generator().manual_seed(seed + 99)
    for t in range(H + 1):
        if t in (0, H): L = torch.stack([net.evaluate(C, x, y)[0] for x, y in dg], 1).numpy(); V[t] = L[1:] - L[0]
        j = torch.randint(0, len(bx), (2 * b,), generator=q); C = sgd(C, bx[j], by[j])
    out = dict(scn=scn, seed=seed)
    for t, v in V.items():
        s, p = v[:N], v[N:]; add = np.stack([s[i] + s[j] for i, j in pairs])
        out[f'H{t}'] = dict(add_r=float(np.corrcoef(add.mean(1), p.mean(1))[0, 1]), add_relerr=float(np.abs(p.mean(1) - add.mean(1)).mean() / np.abs(p.mean(1)).mean()),
            top_grad=float((ip.argmax(1) == s.argmax(1)).mean()), top_profile=float((pl.argmax() == s.argmax(1)).mean()), top_norm=float((pn.argmax() == s.argmax(1)).mean()),
            top_mode=float(np.bincount(s.argmax(1), minlength=3).max() / N), rho_grad=float(np.nanmean([spearmanr(ip[i], s[i])[0] for i in range(N)])))
    return out
if __name__ == '__main__':
    with open(sys.argv[1], 'w') as f:
        for scn in ('rot', 'perm', 'class'):
            for s in range(300, 300 + int(sys.argv[2])): r = run(scn, s); f.write(json.dumps(r) + '\n'); f.flush(); print(scn, s, {k: {a: round(b, 2) for a, b in v.items()} for k, v in r.items() if k[0] == 'H'}, flush=True)
