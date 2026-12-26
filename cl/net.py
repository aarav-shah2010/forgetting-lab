"""Batched MLPs: S independent networks (seeds or counterfactual clones) in one tensor.

Weights are W[l] with shape (S, d_in+1, d_out); the last input is a constant 1 (bias).
Row-vector convention: h_{l+1} = relu([h_l, 1] W_l).
"""
import torch
import torch.nn.functional as F

def init(sizes, S, seeds, dtype=torch.float32):
    W = []
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    assert len(gens) == S
    for a, b in zip(sizes[:-1], sizes[1:]):
        w = torch.stack([torch.randn(a + 1, b, generator=g, dtype=torch.float32) for g in gens]) * (2.0 / a) ** .5
        w[:, -1] = 0
        W.append(w.to(dtype))
    return W

def ones(h):
    return torch.cat([h, torch.ones(*h.shape[:-1], 1, dtype=h.dtype, device=h.device)], -1)

def forward(W, X, acts=False):
    """X (S,B,d) or (B,d) broadcast. Returns logits (S,B,c) [, list of bias-augmented layer inputs]."""
    h = X if X.dim() == 3 else X.expand(W[0].shape[0], *X.shape)
    A = []
    for l, w in enumerate(W):
        a = ones(h); A.append(a)
        h = torch.bmm(a, w)
        if l < len(W) - 1: h = F.relu(h)
    return (h, A) if acts else h

def xent(logits, y, reduce=True):
    """Per-network mean cross-entropy (S,), or per-example (S,B)."""
    S, B, c = logits.shape
    y = y if y.dim() == 2 else y.expand(S, B)
    l = F.cross_entropy(logits.reshape(-1, c), y.reshape(-1), reduction='none').view(S, B)
    return l.mean(1) if reduce else l

def grads(W, fn):
    """Gradient of sum_s fn(W)[s]; networks are independent so each slice is its own gradient."""
    P = [w.detach().requires_grad_(True) for w in W]
    out = fn(P)
    return out.detach(), list(torch.autograd.grad(out.sum(), P))

@torch.no_grad()
def evaluate(W, X, y, chunk=1000):
    """(loss, acc) per network, X (n,d) shared."""
    L = A = 0
    for i in range(0, len(X), chunk):
        o = forward(W, X[i:i+chunk]); yy = y[i:i+chunk]
        L = L + xent(o, yy, False).sum(1); A = A + (o.argmax(-1) == yy).sum(1)
    return L / len(X), A.float() / len(X)

def jvp(W, D, X):
    """Directional derivative of logits along D: (logits, J D), same cost as ~2 forwards."""
    h = X if X.dim() == 3 else X.expand(W[0].shape[0], *X.shape)
    t = torch.zeros_like(h)
    for l, (w, d) in enumerate(zip(W, D)):
        a = ones(h); ta = torch.cat([t, torch.zeros(*t.shape[:-1], 1, dtype=t.dtype, device=t.device)], -1)
        h = torch.bmm(a, w); t = torch.bmm(ta, w) + torch.bmm(a, d)
        if l < len(W) - 1:
            m = (h > 0).to(h.dtype); h = h * m; t = t * m
    return h, t

def ggn_quad(logits, df):
    """Delta^T GGN Delta per network for softmax cross-entropy, averaged over examples."""
    p = logits.softmax(-1)
    return ((p * df ** 2).sum(-1) - (p * df).sum(-1) ** 2).mean(1)
