"""Layer statistics, buffer reach, and update predictors."""
import torch
from . import net

def second_moments(W, X, chunk=2000):
    """List of (S,d+1,d+1) uncentred second moments of layer inputs, plus output GGN factors (S,o,o)."""
    n = X.shape[-2]; A = [0.] * len(W); G = [0.] * len(W)
    for i in range(0, n, chunk):
        x = X[..., i:i+chunk, :]
        P = [w.detach().requires_grad_(True) for w in W]
        h = x if x.dim() == 3 else x.expand(W[0].shape[0], *x.shape)
        pre = []
        for l, w in enumerate(P):
            a = net.ones(h); A[l] = A[l] + torch.einsum('sbi,sbj->sij', a.detach(), a.detach()) / n
            z = torch.bmm(a, w); pre.append(z); h = torch.relu(z) if l < len(P) - 1 else z
        p = h.softmax(-1).detach()
        # sample labels from the model: unbiased for the GGN of softmax cross-entropy
        y = torch.multinomial(p.reshape(-1, p.shape[-1]), 1).view(p.shape[:-1])
        L = net.xent(h, y, False).sum()
        for l, g in enumerate(torch.autograd.grad(L, pre)):
            G[l] = G[l] + torch.einsum('sbi,sbj->sij', g, g) / n
    return [a.detach() for a in A], [g.detach() for g in G]

def layer_inputs(W, X):
    with torch.no_grad(): return net.forward(W, X, acts=True)[1]

def reach_residual(A, Z, eps):
    """(I-P) A (I-P) with ridge projector P = Z'(ZZ' + eps*tr/m I)^-1 Z onto the buffer's layer inputs Z (S,m,d)."""
    S, m, d = Z.shape
    if m <= d:
        K = Z @ Z.transpose(1, 2); lam = eps * K.diagonal(dim1=1, dim2=2).mean(1)
        P = Z.transpose(1, 2) @ torch.linalg.solve(K + lam[:, None, None] * torch.eye(m, dtype=Z.dtype), Z)
    else:
        C = Z.transpose(1, 2) @ Z; lam = eps * C.diagonal(dim1=1, dim2=2).sum(1) / m
        P = torch.linalg.solve(C + lam[:, None, None] * torch.eye(d, dtype=Z.dtype), C)
    Q = torch.eye(d, dtype=Z.dtype) - P
    R = Q.transpose(1, 2) @ A @ Q
    return (R + R.transpose(1, 2)) / 2

def kron_energy(D, A, G=None):
    """sum_l tr(D_l' A_l D_l G_l). D_l (N,d,o); A,G for a single network (d,d),(o,o)."""
    e = 0
    for l, d in enumerate(D):
        Ad = torch.einsum('ij,njk->nik', A[l], d)
        e = e + ((d @ G[l] if G is not None else d) * Ad).sum((1, 2))
    return e
