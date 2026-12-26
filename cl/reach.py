"""Function-space reach of a replay buffer.

Linearised replay on buffer M with step eta for t steps contracts a perturbation D as
    D_t = exp(-eta t F_M) D,   F_M = (1/m) J_M' H_M J_M      (softmax GGN on the buffer)
so D_inf is the part of D that replay cannot see. With S S' = H (per example) and Jt = S'J, K = Jt Jt':
    D_t = D - Jt' [ (1 - exp(-eta t K/m)) / K ] Jt D
K is assembled from layer inputs and back-propagated deltas; J is never formed.
"""
import torch
from . import net

def _root_h(logits):
    p = logits.softmax(-1); r = p.sqrt()
    return torch.diag_embed(r) - p.unsqueeze(-1) * r.unsqueeze(-2)      # (m,c,c), S S' = diag(p)-pp'

class Reach:
    def __init__(self, W, X):
        """W: single network (S=1). X (m,d)."""
        self.W = W; self.X = X; m = len(X)
        P = [w.detach().requires_grad_(True) for w in W]
        h = X[None]; acts = []; pre = []
        for l, w in enumerate(P):
            a = net.ones(h); acts.append(a.detach()[0]); z = torch.bmm(a, w); pre.append(z)
            h = torch.relu(z) if l < len(P) - 1 else z
        self.S = _root_h(h.detach()[0]); c = h.shape[-1]
        dl = [[] for _ in pre]
        for k in range(c):
            g = torch.autograd.grad(h, pre, grad_outputs=self.S[:, :, k][None], retain_graph=True)
            for l in range(len(pre)): dl[l].append(g[l][0])
        self.acts = acts; self.dl = [torch.stack(d, 1) for d in dl]     # (m,c,o)
        K = 0
        for a, d in zip(self.acts, self.dl):
            f = d.reshape(m * c, -1)
            K = K + (a @ a.T).repeat_interleave(c, 0).repeat_interleave(c, 1) * (f @ f.T)
        self.m, self.c = m, c
        self.lam, self.U = torch.linalg.eigh((K + K.T) / 2)
        self.lam = self.lam.clamp_min(0)
    def fwd(self, D):
        """Jt D for a batch of N updates -> (N, m*c)."""
        r = 0
        for a, d, u in zip(self.acts, self.dl, D):
            r = r + torch.einsum('mi,nio,mco->nmc', a, u, d)
        return r.reshape(r.shape[0], -1)
    def back(self, v):
        v = v.reshape(v.shape[0], self.m, self.c)
        return [torch.einsum('mi,nmc,mco->nio', a, v, d) for a, d in zip(self.acts, self.dl)]
    def survive(self, D, eta_t, rcond=1e-7):
        """D after eta*t of linearised replay; eta_t=inf projects out the whole reach."""
        lam = self.lam; ok = lam > rcond * lam.max()
        f = torch.zeros_like(lam)
        f[ok] = (1. if eta_t == float('inf') else 1 - torch.exp(-eta_t * lam[ok] / self.m)) / lam[ok]
        v = (self.fwd(D) @ self.U * f) @ self.U.T
        return [d - b for d, b in zip(D, self.back(v))]
