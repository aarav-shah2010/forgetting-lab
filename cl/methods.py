"""Online continual learners sharing one loop, one byte budget and one step count.

Task-free: a learner sees small batches and never a task label. C configurations x U seeds train in one tensor
(network index = c*U + u). Configurations share each seed's stream, buffer draws and initial weights, so comparisons are paired.

Budget: `bytes_total` pays for all persistent state beyond the model: buffer images (uint8 pixels + 1 label byte), stored
logits, sketches (float32). Matrices recomputed from that state (preconditioners, projectors) are scratch and are not charged.
EWC's Fisher and anchor (8 bytes per weight) exceed small budgets; they are NOT charged, which favours EWC.
"""
import torch
from . import net

DER = ('derpp', 'lpr_der')
LPR = ('lpr', 'lpr_new', 'lpr_der')
SKETCH = ('total', 'cpr', 'cpr_add')
VECTOR = ('lr', 'w', 'alpha', 'beta', 'gamma')                                # may differ across configurations in one batch
DEFAULT = dict(lr=.05, w=1., alpha=.3, beta=1., gamma=1., rb=10, k=50, rank=10, every=20, eps=1e-2, probe=.25, hz=20)

class Reservoir:
    """Reservoir sampling per seed; contents are tiled over configurations. Bookkeeping on CPU, one indexed write per step."""
    def __init__(s, U, C, cap, d, gens, dev, c=10, logits=False):
        s.U, s.C, s.cap, s.n, s.seen, s.g, s.dev = U, C, cap, 0, 0, gens, dev; S = U * C
        s.x = torch.zeros(S, cap, d, device=dev); s.y = torch.zeros(S, cap, dtype=torch.long, device=dev)
        s.z = torch.zeros(S, cap, c, device=dev) if logits else None; s.ix = torch.arange(S, device=dev)[:, None]
    def add(s, x, y, z=None):
        """Returns (evicted x, mask) or None. x is (S,B,d)."""
        B = x.shape[1]; U = s.U; last = {}
        for b in range(B):
            if s.n < s.cap:
                for u in range(U): last[u, s.n] = b
                s.n += 1
            else:
                for u, g in enumerate(s.g):
                    j = int(torch.randint(0, s.seen + 1, (1,), generator=g))
                    if j < s.cap: last[u, j] = b
            s.seen += 1
        if not last: return None
        full = s.seen > s.cap + B - 1
        k = torch.tensor([(u + c * U, j, b) for c in range(s.C) for (u, j), b in last.items()], device=s.dev); i, j, b = k.T
        out = None
        if full: ox = torch.zeros_like(x); om = torch.zeros(x.shape[:2], device=s.dev); ox[i, b] = s.x[i, j]; om[i, b] = 1.; out = (ox, om)
        s.x[i, j] = x[i, b]; s.y[i, j] = y[i, b]
        if s.z is not None: s.z[i, j] = z[i, b]
        return out
    def idx(s, k): return torch.stack([torch.randint(0, s.n, (k,), generator=g) for g in s.g]).repeat(s.C, 1).to(s.dev, non_blocking=True)
    def get(s, i): return s.x[s.ix, i], s.y[s.ix, i]
    def all(s): return s.x[:, :s.n], s.y[:, :s.n]

def ce(P, x, y): return net.xent(net.forward(P, x), y)
def dot(A, B): return sum((a * b).sum((1, 2)) for a, b in zip(A, B))

def guard(A):
    """Replace non-finite matrices (diverged networks) by I, so one diverged configuration cannot abort its batch. Finite ones are untouched."""
    ok = torch.isfinite(A).all(-1).all(-1)
    return A if bool(ok.all()) else torch.where(ok[:, None, None], A, torch.eye(A.shape[-1], device=A.device))

def eigh(A):
    A = guard(A)
    try: return torch.linalg.eigh(A)
    except torch.linalg.LinAlgError:                                       # near-overflow entries: retry scaled, in double
        c = A.abs().amax((1, 2), keepdim=True).clamp_min(1e-30); e, V = torch.linalg.eigh((A / c).double()); return (e * c[..., 0]).to(A), V.to(A)

def soft_inverse(A, w, tot):
    """(I + w d A / tot)^-1, batched. tot = total activation energy, so w means the same thing for every method."""
    d = A.shape[-1]
    return torch.linalg.inv(guard(torch.eye(d, device=A.device) + (w * d / tot.clamp_min(1e-12))[:, None, None] * A))

def reach_complement(Z, eps):
    """Q = I - ridge projector onto the rows of Z (the buffer's layer inputs)."""
    d = Z.shape[-1]; K = Z.transpose(1, 2) @ Z; lam = eps * K.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
    return lam * torch.linalg.inv(guard(K + lam * torch.eye(d, device=Z.device)))

def ggn_vp(W, V, X):
    """Softmax Gauss-Newton matrix of the batch times V (one tangent pass, one backward pass)."""
    P = [w.detach().requires_grad_(True) for w in W]; o = net.forward(P, X)
    with torch.no_grad(): _, t = net.jvp(W, V, X); p = o.softmax(-1); h = (p * t - p * (p * t).sum(-1, keepdim=True)) / X.shape[1]
    return list(torch.autograd.grad(o, P, grad_outputs=h))

class Learner:
    """finetune, er, agem, mir, derpp, ewc (online EWC + replay), lpr, total (protect all stream directions),
    cpr (protect only what the buffer cannot reach), cpr_add (additive ablation), gate (replay-filtered probe gradient),
    xlr (cross-fitted lasting-value replay: each buffer half scores the other half, no extra memory),
    lpr_new (LPR's preconditioner built from the last `cap` stream inputs, i.e. no old knowledge; its window is NOT charged),
    lpr_der (LPR on DER++)"""
    def __init__(s, method, sizes, seeds, bytes_total, hps, dev='cpu'):
        s.m, s.dev = method, dev; hps = [dict(DEFAULT, **h) for h in hps]; s.C, s.U = len(hps), len(seeds); S = s.S = s.C * s.U
        for k in DEFAULT:
            v = [h[k] for h in hps]
            if k in VECTOR: setattr(s, k, torch.tensor(v, dtype=torch.float32, device=dev).repeat_interleave(s.U))
            else:
                assert len(set(v)) == 1, f'{k} must match within a batch'; setattr(s, k, v[0])
        s.eta = s.lr[:, None, None]; s.t = 0; s.fb = 0                     # fb: extra example passes beyond plain replay
        s.W = [w.repeat(s.C, 1, 1).to(dev) for w in net.init(sizes, s.U, seeds)]
        s.g = [torch.Generator().manual_seed(77_000 + x) for x in seeds]
        d = sizes[0]; left = bytes_total; per = d + 1; g2 = [torch.Generator().manual_seed(88_000 + x) for x in seeds]
        if method in SKETCH: left -= sum(4 * s.rank * (a + 1) for a in sizes[:-1])
        if method in DER: per += 4 * sizes[-1]
        s.cap = 0 if method == 'finetune' else max(int(left // per), 0); s.pcap = 0
        if method == 'gate': s.pcap = int(s.cap * s.probe); s.cap -= s.pcap; s.prb = Reservoir(s.U, s.C, s.pcap, d, g2, dev)
        if method != 'finetune' and s.cap < s.rb: raise ValueError(f'{method}: budget leaves only {s.cap} buffer items')
        s.buf = Reservoir(s.U, s.C, s.cap, d, s.g, dev, sizes[-1], method in DER) if s.cap else None
        s.P = s.Q = s.v = None; s.recent = []
        if method in SKETCH: s.B = [torch.zeros(S, s.rank, a + 1, device=dev) for a in sizes[:-1]]; s.tot = [torch.zeros(S, device=dev) for _ in s.B]
        if method == 'ewc': s.F = [torch.zeros_like(w) for w in s.W]; s.anchor = [w.clone() for w in s.W]

    def acts(s, x):
        with torch.no_grad(): return net.forward(s.W, x, acts=True)[1]
    def fold(s, X):
        """Rank-r sketch of layer inputs: B <- top-r of [sqrt(gamma) B; X]. No queue is kept."""
        for l, x in enumerate(X):
            if s.Q is not None: x = x @ s.Q[l]                              # ours: keep only what replay cannot reach
            M = torch.cat([s.gamma[:, None, None] ** .5 * s.B[l], x], 1); _, U = eigh(M @ M.transpose(1, 2))
            s.B[l] = U[:, :, -s.rank:].transpose(1, 2) @ M
    def refresh(s):
        if s.m != 'total': Z = s.acts(torch.cat(s.recent, 1) if s.m == 'lpr_new' else s.buf.all()[0]); s.fb += s.buf.n
        if s.m in LPR: s.P = [soft_inverse(z.transpose(1, 2) @ z, s.w, (z ** 2).sum((1, 2))) for z in Z]; return
        if s.m == 'cpr': s.Q = [reach_complement(z, s.eps) for z in Z]; s.B = [b @ q for b, q in zip(s.B, s.Q)]
        s.P = []
        for l, B in enumerate(s.B):
            A = B.transpose(1, 2) @ B
            if s.m == 'cpr_add':                                           # ablation: subtract the buffer's own energy, no projection
                e, V = eigh(A - Z[l].transpose(1, 2) @ Z[l]); A = (V * e.clamp_min(0)[:, None]) @ V.transpose(1, 2)
            s.P.append(soft_inverse(A, s.w, s.tot[l]))
    def refresh_gate(s):
        """v = (I - lr F_M)^hz grad L_probe: the part of the held-out gradient that hz replay steps would leave standing."""
        px, py = s.prb.all(); _, v = net.grads(s.W, lambda P: ce(P, px, py)); s.fb += 3 * s.prb.n + 4 * s.hz * 2 * s.rb
        for _ in range(s.hz):
            x, _ = s.buf.get(s.buf.idx(2 * s.rb)); v = [a - s.eta * b for a, b in zip(v, ggn_vp(s.W, v, x))]
        s.v = v; s.vv = dot(v, v).clamp_min(1e-12)

    def refresh_xlr(s):
        """v[h]: gradient of the loss on buffer slots of parity h, filtered by hz linearised replay steps on the other half."""
        s.v = []; n = s.buf.n // 2
        for h in (0, 1):
            X, Y = s.buf.x[:, h:2 * n:2], s.buf.y[:, h:2 * n:2]; _, v = net.grads(s.W, lambda P: ce(P, X, Y))
            for _ in range(s.hz):
                i = (s.buf.idx(2 * s.rb) // 2).clamp_max(n - 1) * 2 + (1 - h); x, _ = s.buf.get(i); v = [a - s.eta * b for a, b in zip(v, ggn_vp(s.W, v, x))]
            s.v.append(v)
        s.fb += 3 * 2 * n + 2 * 4 * s.hz * 2 * s.rb
    def pick_xlr(s):
        """Top-rb of k candidates by <grad loss_z, v_other-half> (one tangent pass): the items whose rehearsal most reduces lasting damage."""
        i = s.buf.idx(s.k); x, y = s.buf.get(i); sc = []
        with torch.no_grad():
            for h in (0, 1):
                o, t = net.jvp(s.W, s.v[h], x); p = o.softmax(-1); sc.append((p * t).sum(-1) - t.gather(-1, y[..., None])[..., 0])
        score = torch.where(i % 2 == 0, sc[1], sc[0]); s.fb += 4 * s.k                  # an even slot is scored by the odd half
        return i.gather(1, score.topk(s.rb, 1).indices)

    def step(s, x, y):
        """x (S,B,d), y (S,B): already tiled over configurations."""
        m = s.m; W = s.W; b = x.shape[1]; rep = s.buf is not None and s.buf.n >= s.rb
        if m == 'gate' and rep:
            new = lambda P: ce(P, x, y); _, g = net.grads(W, new); bx, by = s.buf.get(s.buf.idx(s.rb))
            if s.v is not None: c = (dot(g, s.v).clamp_max(0) / s.vv * s.w.clamp_max(1.))[:, None, None]; g = [a - c * q for a, q in zip(g, s.v)]
            _, r = net.grads(W, lambda P: ce(P, bx, by)); g = [a + q for a, q in zip(g, r)]
        elif m == 'agem':
            _, g = net.grads(W, lambda P: ce(P, x, y))
            if rep:
                bx, by = s.buf.get(s.buf.idx(s.rb)); _, r = net.grads(W, lambda P: ce(P, bx, by))
                c = (dot(g, r).clamp_max(0) / dot(r, r).clamp_min(1e-12))[:, None, None]; g = [a - c * q for a, q in zip(g, r)]
        else:
            L = lambda P: ce(P, x, y)
            if rep:
                if m == 'mir':                                             # exact virtual step, keep the most interfered
                    _, gv = net.grads(W, L); i = s.buf.idx(s.k); cx, cy = s.buf.get(i)
                    with torch.no_grad():
                        V = [w - s.eta * h for w, h in zip(W, gv)]
                        sc = net.xent(net.forward(V, cx), cy, False) - net.xent(net.forward(W, cx), cy, False)
                    j = i.gather(1, sc.topk(s.rb, 1).indices); s.fb += 3 * b + 2 * s.k
                elif m == 'xlr' and s.v is not None: j = s.pick_xlr()
                else: j = s.buf.idx(s.rb)
                bx, by = s.buf.get(j)
                if m in DER:
                    bz = s.buf.z[s.buf.ix, j]; b2, y2 = s.buf.get(s.buf.idx(s.rb)); s.fb += 3 * s.rb
                    L = lambda P: ce(P, x, y) + s.alpha * ((net.forward(P, bx) - bz) ** 2).mean((1, 2)) + s.beta * ce(P, b2, y2)
                else: L = lambda P: ce(P, x, y) + ce(P, bx, by)
            _, g = net.grads(W, L)
        if m == 'ewc':
            pw = s.w[:, None, None]                                         # implicit step: stable for any strength
            s.W = [w - s.eta * (h + pw * f * (w - a)) / (1 + s.eta * pw * f) for w, h, f, a in zip(W, g, s.F, s.anchor)]
        elif s.P is not None: s.W = [w - s.eta * (p @ h) for w, h, p in zip(W, g, s.P)]
        else: s.W = [w - s.eta * h for w, h in zip(W, g)]
        # memory
        z = None
        if m == 'lpr_new': s.recent = (s.recent + [x])[-max(1, s.cap // b):]
        if m in DER:
            with torch.no_grad(): z = net.forward(s.W, x)
        if m in SKETCH: A = s.acts(x); s.tot = [s.gamma * t + (a ** 2).sum((1, 2)) for t, a in zip(s.tot, A)]; s.fold(A); s.fb += b
        if m == 'gate' and s.t % 4 == 3: s.prb.add(x, y)                    # a quarter of batches go to quarantine, never to rehearsal
        elif s.buf is not None:
            out = s.buf.add(x, y, z)
            if m == 'cpr' and out is not None: s.fold([a * out[1][..., None] for a in s.acts(out[0])]); s.fb += b   # evicted -> out of reach
        s.t += 1
        if s.t % s.every == 0:
            if m in SKETCH or m in LPR: s.refresh()
            if m == 'gate' and s.prb.n: s.refresh_gate()
            if m == 'xlr' and s.buf.n >= 2 * s.rb: s.refresh_xlr()
            if m == 'ewc':
                _, h = net.grads(s.W, lambda P: ce(P, x, y)); r = .5 ** (1 / 50); s.fb += 3 * b
                s.F = [r * f + (1 - r) * q ** 2 * b for f, q in zip(s.F, h)]; s.anchor = [r * a + (1 - r) * w for a, w in zip(s.anchor, s.W)]
