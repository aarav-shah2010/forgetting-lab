"""E3: character-level transformer. `cf`: immediate vs lasting damage of single updates. `seq`: sequential domain adaptation.
Text comes only from files that ship with the runtime (Python standard library, C headers, licence texts) plus generated arithmetic."""
import argparse, glob, hashlib, json, os, sys, time, torch, numpy as np, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, jvp, vjp
from scipy.stats import spearmanr
torch.set_num_threads(1); CTX = 64; V = 96

def corpus(n=400_000):
    def files(ps):
        b, seen = '', 0
        for p in sorted(f for q in ps for f in glob.glob(q, recursive=True)):
            try: t = open(p, encoding='ascii').read()
            except (UnicodeDecodeError, OSError): continue
            b += t[:20_000] + '\n'
            if len(b) > n: break
        return b[:n]
    lib = os.path.dirname(os.__file__); r = np.random.default_rng(0)
    ar = ''.join(f'{a}{o}{b}={a + b if o == "+" else a * b if o == "*" else a - b};\n' for a, b, o in zip(r.integers(0, 100, 40_000), r.integers(0, 100, 40_000), r.choice(list('+*-'), 40_000)))[:n]
    inc = sys.prefix + '/include/**/*.h'
    D = dict(python=files([lib + '/*.py']), c=files(['/usr/include/*.h', '/usr/include/linux/*.h'] if os.path.isdir('/usr/include') else [inc]),
             legal=files(['/usr/share/common-licenses/*', sys.prefix + '/lib/python*/site-packages/**/LICENSE*', '/usr/share/doc/**/copyright']), arith=ar)
    out = {}
    for k, t in D.items():
        x = torch.tensor([ord(c) - 32 if 32 <= ord(c) < 127 else 95 for c in t]); assert len(x) > 60_000, (k, len(x)); c = int(.8 * len(x)); d = int(.1 * len(x))
        out[k] = dict(train=x[:c], diag=x[c:c + d], test=x[c + d:], sha=hashlib.sha256(t.encode()).hexdigest()[:12])
    return out

class LM(nn.Module):
    def __init__(s, d=64, L=2, h=4):
        super().__init__(); s.te, s.pe = nn.Embedding(V, d), nn.Embedding(CTX, d); s.h = h; s.out = nn.Linear(d, V)
        s.b = nn.ModuleList(nn.ModuleDict(dict(n1=nn.LayerNorm(d), q=nn.Linear(d, 3 * d), o=nn.Linear(d, d), n2=nn.LayerNorm(d), a=nn.Linear(d, 4 * d), c=nn.Linear(4 * d, d))) for _ in range(L)); s.n = nn.LayerNorm(d)
        s.register_buffer('mask', torch.full((CTX, CTX), float('-inf')).triu(1))
    def forward(s, x):
        B, T = x.shape; h = s.te(x) + s.pe.weight[:T]
        for b in s.b:
            q, k, v = b['q'](b['n1'](h)).view(B, T, 3, s.h, -1).permute(2, 0, 3, 1, 4)
            a = (q @ k.transpose(-1, -2) / q.shape[-1] ** .5 + s.mask[:T, :T]).softmax(-1)
            h = h + b['o']((a @ v).transpose(1, 2).reshape(B, T, -1)); h = h + b['c'](F.gelu(b['a'](b['n2'](h))))
        return s.out(s.n(h))

def batch(x, n, g): i = torch.randint(0, len(x) - CTX - 1, (n,), generator=g); return torch.stack([x[j:j + CTX + 1] for j in i])
def lossf(m, P, s): return F.cross_entropy(functional_call(m, P, (s[:, :-1],)).reshape(-1, V), s[:, 1:].reshape(-1))
def grad(m, P, s):
    Q = {k: v.detach().requires_grad_(True) for k, v in P.items()}; l = lossf(m, Q, s); return l.item(), dict(zip(Q, torch.autograd.grad(l, list(Q.values()))))
def ev(m, P, S):
    with torch.no_grad(): return float(np.mean([lossf(m, P, S[i:i + 32]).item() for i in range(0, len(S), 32)]))
def ggnvp(m, P, v, s):
    f = lambda p: functional_call(m, p, (s[:, :-1],)); o, t = jvp(f, (P,), (v,)); p = o.softmax(-1); h = (p * t - p * (p * t).sum(-1, keepdim=True)) / (o.shape[0] * o.shape[1])
    return vjp(f, P)[1](h)[0]
ax = lambda P, c, D: {k: P[k] + c * D[k] for k in P}
ip = lambda A, B: sum((A[k] * B[k]).sum().item() for k in A)

def adam(m, P, st, G, lr):
    st['t'] += 1; out = {}
    for k in P:
        st['m'][k] = .9 * st['m'][k] + .1 * G[k]; st['v'][k] = .99 * st['v'][k] + .01 * G[k] ** 2
        out[k] = P[k] - lr * st['m'][k] / (1 - .9 ** st['t']) / ((st['v'][k] / (1 - .99 ** st['t'])).sqrt() + 1e-8)
    return out
def fresh(P): return dict(t=0, m={k: torch.zeros_like(v) for k, v in P.items()}, v={k: torch.zeros_like(v) for k, v in P.items()})

def cf(C, seed, a):
    """Old domains: python, c. New: legal (candidates also include arithmetic). Rehearsed buffer, quarantined probe, held-out truth."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = LM(); P = {k: v.detach().clone() for k, v in m.named_parameters()}; st = fresh(P); old = ['python', 'c']
    buf = torch.cat([batch(C[k]['train'], a.m // 2, g) for k in old]); prb = torch.cat([batch(C[k]['train'], a.m // 2, g) for k in old]); truth = torch.cat([batch(C[k]['diag'], 64, g) for k in old])
    for t in range(a.pre): P = adam(m, P, st, grad(m, P, torch.cat([batch(C[k]['train'], 8, g) for k in old]))[1], 3e-3)
    draw = lambda q: buf[torch.randint(0, len(buf), (16,), generator=q)]; sgd = lambda P, s: ax(P, -a.lr, grad(m, P, s)[1])
    for t in range(a.settle): P = sgd(P, draw(g))
    base = ev(m, P, truth); bl = ev(m, P, buf)
    src = ['legal'] * (a.n // 2) + ['arith'] * (a.n // 4) + ['python'] * (a.n - a.n // 2 - a.n // 4); D = [grad(m, P, batch(C[k]['train'], 8, g))[1] for k in src]
    nr = np.array([ip(d, d) ** .5 for d in D]); D = [{k: -a.lr * a.scale * np.median(nr) / n * v for k, v in d.items()} for d, n in zip(D, nr)]
    gb, gp = grad(m, P, buf)[1], grad(m, P, prb)[1]; Hs = [0, 10, 50, 150][:a.nh]; v = gp; q = torch.Generator().manual_seed(seed + 31); fil = {0: gp}
    for t in range(1, Hs[-1] + 1):                                  # adjoint: filter the probe gradient once, score every candidate by a dot product
        v = ax(v, -a.lr, ggnvp(m, P, v, draw(q)))
        if t in Hs: fil[t] = v
    lb, lp = ev(m, P, buf), ev(m, P, prb)
    pred = dict(first_buffer=[ip(gb, d) for d in D], look_buffer=[ev(m, ax(P, 1, d), buf) - lb for d in D], first_probe=[ip(gp, d) for d in D], look_probe=[ev(m, ax(P, 1, d), prb) - lp for d in D])
    pf = {h: [ip(fil[h], d) for d in D] for h in Hs}; T = {}
    for rep in (0, 1):
        def roll(P0):
            q = torch.Generator().manual_seed(seed + 500 + rep); out = [ev(m, P0, truth)]; X = P0
            for t in range(1, Hs[-1] + 1):
                X = sgd(X, draw(q))
                if t in Hs: out.append(ev(m, X, truth))
            return np.array(out)
        c = roll(P); T[rep] = np.stack([roll(ax(P, 1, d)) - c for d in D])
    return dict(mode='cf', seed=seed, src=src, H=Hs, base=base, buffer_loss=bl, scale=a.scale, V=T[0].tolist(), V_rep=T[1].tolist(), pred=pred, filter={str(h): x for h, x in pf.items()}, sha={k: c['sha'] for k, c in C.items()})

def seq(C, seed, a, method, lr, split):
    """python -> c -> legal -> arith; budget = a.m stored windows; equal optimiser steps."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 9); m = LM(); P = {k: v.detach().clone() for k, v in m.named_parameters()}; st = fresh(P)
    E = {k: batch(c[split], 64, torch.Generator().manual_seed(1)) for k, c in C.items()}; B = []; seen = 0; R = [[ev(m, P, E[k]) for k in C]]
    for k in C:
        for t in range(a.pre):
            s = batch(C[k]['train'], 8, g); x = s
            if method != 'finetune' and len(B) >= 8:
                i = torch.randint(0, len(B), (8 if method != 'mir' else 24,), generator=g); r = torch.stack([B[j] for j in i])
                if method == 'mir':
                    V_ = ax(P, -.1, grad(m, P, s)[1]); per = lambda Q: F.cross_entropy(functional_call(m, Q, (r[:, :-1],)).transpose(1, 2), r[:, 1:], reduction='none').mean(1)
                    with torch.no_grad(): r = r[(per(V_) - per(P)).topk(8).indices]
                x = torch.cat([s, r])
            P = adam(m, P, st, grad(m, P, x)[1], lr)
            for w in s:
                seen += 1
                if len(B) < a.m: B.append(w)
                elif (j := int(torch.randint(0, seen, (1,), generator=g))) < a.m: B[j] = w
        R.append([ev(m, P, E[j]) for j in C])
    return dict(mode='seq', seed=seed, method=method, lr=lr, split=split, R=R, domains=list(C))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--out', required=True); p.add_argument('--seeds', default='0-0'); p.add_argument('--methods', default='finetune,er,mir'); p.add_argument('--lrs', default='1e-3,3e-3'); p.add_argument('--split', default='diag')
    for k, v in dict(m=64, pre=600, settle=150, n=20, lr=.1, scale=1., nh=4).items(): p.add_argument('--' + k, type=type(v), default=v)
    a = p.parse_args(); lo, hi = map(int, a.seeds.split('-')); C = corpus()
    with open(a.out, 'w') as f:
        for s in range(lo, hi + 1):
            if a.mode == 'cf':
                t = time.time(); r = cf(C, s, a); r['sec'] = time.time() - t; f.write(json.dumps(r) + '\n'); f.flush(); V1 = np.array(r['V']) + np.array(r['V_rep']); rho = lambda x, y: round(float(spearmanr(x, y)[0]), 2)
                print(f"cf seed {s} {r['sec']:.0f}s old {r['base']:.3f} buffer {r['buffer_loss']:.3f}")
                for i, h in enumerate(r['H']): print(f"  H={h}: ceiling {rho(np.array(r['V'])[:, i], np.array(r['V_rep'])[:, i])} V0 {rho(V1[:, 0], V1[:, i])} look_buffer {rho(r['pred']['look_buffer'], V1[:, i])} look_probe {rho(r['pred']['look_probe'], V1[:, i])} filter {rho(r['filter'][str(h)], V1[:, i])}", flush=True)
            else:
                for me in a.methods.split(','):
                    for lr in map(float, a.lrs.split(',')):
                        t = time.time(); r = seq(C, s, a, me, lr, a.split); f.write(json.dumps(r) + '\n'); f.flush(); print(me, lr, s, 'final', np.round(r['R'][-1], 2), 'learned', [round(r['R'][i + 1][i], 2) for i in range(4)], f'{time.time() - t:.0f}s', flush=True)
