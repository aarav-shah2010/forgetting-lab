"""E1: what predicts the immediate and the lasting damage of one candidate update? See docs/PROTOCOL.md."""
import argparse, json, time, torch, numpy as np
from scipy.stats import spearmanr
from cl import net, data
from cl.stats import second_moments, layer_inputs, reach_residual, kron_energy
from cl.reach import Reach
torch.set_default_dtype(torch.float32); DT = torch.float64
torch.set_num_threads(1)

def stream(scn, seed):
    if scn == 'rot':  D = data.rotated([0, 40, 80, 120]); alt = data.rotated([200]) + [data.noisy(.5, seed), data.relabeled(seed + 7)]
    if scn == 'perm': D = data.permuted(4, seed); alt = data.permuted(5, seed + 50)[4:] + [data.noisy(.5, seed), data.relabeled(seed + 7)]
    if scn == 'class': D = data.split_classes(((0,1,2),(3,4),(5,6),(7,8,9))); alt = [data.noisy(.5, seed), data.relabeled(seed + 7)]
    return D[:3], D[3], alt

def load(d, split): X, y = d.load(split); return X.to(DT), y

def run(scn, seed, a):
    g = torch.Generator().manual_seed(seed); ri = lambda n, k: torch.randint(0, n, (k,), generator=g)
    old, new, alt = stream(scn, seed)
    W = net.init([196, a.h, a.h, 10], 1, [seed], DT)
    tr = [load(d, 'train') for d in old]; dg = [load(d, 'diag') for d in old]
    per = a.m // 3; bx = by = None
    sgd = lambda W, G: [w - a.lr * h for w, h in zip(W, G)]
    for k, (X, y) in enumerate(tr):                                    # old domains, with replay
        for _ in range(a.steps):
            i = ri(len(X), a.b); xb, yb = X[i], y[i]
            if bx is not None: j = ri(len(bx), a.b); xb, yb = torch.cat([xb, bx[j]]), torch.cat([yb, by[j]])
            W = sgd(W, net.grads(W, lambda P: net.xent(net.forward(P, xb), yb))[1])
        i = torch.randperm(len(X), generator=g)[:per]
        bx, by = (X[i], y[i]) if bx is None else (torch.cat([bx, X[i]]), torch.cat([by, y[i]]))
    for _ in range(a.settle):                                          # settle on the buffer alone
        j = ri(len(bx), 2 * a.b); W = sgd(W, net.grads(W, lambda P: net.xent(net.forward(P, bx[j]), by[j]))[1])
    pick = lambda ds, n: (torch.cat([X[(i := ri(len(X), n // len(ds)))] for X, _ in ds]), None)
    # quarantined probe: same size as buffer, never rehearsed; statistics sample: running-stream stand-in
    P_x, P_y = [], []
    for X, y in tr: i = ri(len(X), per); P_x.append(X[i]); P_y.append(y[i])
    px, py = torch.cat(P_x), torch.cat(P_y)
    sx = torch.cat([X[ri(len(X), 1500)] for X, _ in tr])
    ox = torch.cat([X[:1000] for X, _ in dg]); oy = torch.cat([y[:1000] for _, y in dg])   # TRUTH ONLY
    # candidate updates
    cands, src = [], []
    newtr = load(new, 'train')
    for name, dom, n in [('new', newtr, a.n)] + [(d.name, load(d, 'train'), a.n // 4) for d in alt]:
        X, y = dom
        i = torch.stack([ri(len(X), a.b) for _ in range(n)])
        WW = [w.expand(n, -1, -1) for w in W]
        G = net.grads(WW, lambda P: net.xent(net.forward(P, X[i]), y[i]))[1]
        cands.append([-a.lr * h for h in G]); src += [name] * n
    D = [torch.cat([c[l] for c in cands]) for l in range(len(W))]
    nrm = sum((d ** 2).sum((1, 2)) for d in D).sqrt(); med = nrm.median()
    D = [d * (a.scale * med / nrm)[:, None, None] for d in D]
    N = len(src)
    # predictors
    A, G = second_moments(W, sx); A = [x[0] for x in A]; G = [x[0] for x in G]
    Z = layer_inputs(W, bx); R = [reach_residual(x[None], z, a.eps)[0] for x, z in zip(A, Z)]
    WN = [w.expand(N, -1, -1) for w in W]; plus = lambda D: [w + d for w, d in zip(WN, D)]
    look = lambda D, x, y: net.xent(net.forward(plus(D), x), y, False) - net.xent(net.forward(W, x), y, False)
    first = lambda x, y: sum((g * d).sum((1, 2)) for g, d in zip(net.grads(W, lambda P: net.xent(net.forward(P, x), y))[1], D))
    fis = [0.] * len(W)
    for i in range(300):
        o = net.forward(W, sx[i * 7:i * 7 + 1]); yy = torch.multinomial(o[0].softmax(-1), 1, generator=g)[0]
        for l, h in enumerate(net.grads(W, lambda P: net.xent(net.forward(P, sx[i * 7:i * 7 + 1]), yy))[1]): fis[l] = fis[l] + h[0] ** 2 / 300
    lb = look(D, bx, by); rc = Reach(W, bx); ob, tb = net.jvp(WN, D, bx)
    pred = dict(first_buffer=first(bx, by), look_buffer=lb.mean(1), mir_buffer=lb.topk(10, 1).values.mean(1), curv_buffer=net.ggn_quad(ob, tb),
                first_probe=first(px, py), look_probe=look(D, px, py).mean(1),
                ewc_diag=sum((f * d ** 2).sum((1, 2)) for f, d in zip(fis, D)),
                drift_total=kron_energy(D, A, G), drift_inputs=kron_energy(D, A), reach_layer=kron_energy(D, R, G), reach_inputs=kron_energy(D, R))
    Dinf = rc.survive(D, float('inf')); pred['reach_ntk'] = kron_energy(Dinf, A, G); pred['probe_reach_ntk'] = look(Dinf, px, py).mean(1)
    H = [0, 1, 10, 100, 300, 1000][:a.nh]
    nX, ny = newtr
    ru = Reach(W, torch.cat([bx, nX[ri(len(nX), len(bx))]])) if a.mixfilter else None   # buffer + new-domain inputs
    filt = {h: rc.survive(D, a.lr * h) for h in H}
    fu = {h: ru.survive(D, a.lr * h) if ru else None for h in H}
    predH = {h: dict(**({'filter_mix_probe': look(fu[h], px, py).mean(1)} if ru else {}), filter_stats=kron_energy(filt[h], A, G), filter_probe=look(filt[h], px, py).mean(1)) for h in H}
    # truth
    out = dict(scn=scn, seed=seed, src=src, base_loss=[], V={}, pred={k: v.tolist() for k, v in pred.items()},
               predH={str(h): {k: v.tolist() for k, v in d.items()} for h, d in predH.items()},
               buffer_loss=net.evaluate(W, bx, by)[0].item(), old=[x.item() for x in net.evaluate(W, ox, oy)])
    for cont, rep in (('replay', 0), ('mixed', 0), ('replay', 1), ('mixed', 1)):
        C = [torch.cat([w, w + d]) for w, d in zip(W, D)]; t = 0; V = {}                   # clone 0 = control
        gg = torch.Generator().manual_seed(seed + 999 + 5000 * rep)
        for h in H:
            while t < h:
                j = torch.randint(0, len(bx), (a.b if cont == 'mixed' else 2 * a.b,), generator=gg); xb, yb = bx[j], by[j]
                if cont == 'mixed': i = torch.randint(0, len(nX), (a.b,), generator=gg); xb, yb = torch.cat([xb, nX[i]]), torch.cat([yb, ny[i]])
                C = sgd(C, net.grads(C, lambda P: net.xent(net.forward(P, xb), yb))[1]); t += 1
            L = net.evaluate(C, ox, oy)[0]; V[str(h)] = (L[1:] - L[0]).tolist()
        out['V'][cont + ('_rep' if rep else '')] = V
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k, v in dict(h=64, m=150, b=10, lr=.05, steps=1500, settle=500, n=24, scale=1., eps=1e-3, nh=5).items(): p.add_argument('--' + k, type=type(v), default=v)
    p.add_argument('--seeds', default='0-1'); p.add_argument('--scn', default='rot,perm,class'); p.add_argument('--out', required=True); p.add_argument('--mixfilter', type=int, default=0)
    a = p.parse_args(); lo, hi = map(int, a.seeds.split('-'))
    with open(a.out, 'w') as f:
        for scn in a.scn.split(','):
            for s in range(lo, hi + 1):
                t = time.time(); r = run(scn, s, a); r['sec'] = time.time() - t; f.write(json.dumps(r) + '\n'); f.flush()
                print(scn, s, f"{r['sec']:.1f}s old loss/acc {r['old'][0]:.3f}/{r['old'][1]:.3f} buffer loss {r['buffer_loss']:.4f}", flush=True)
