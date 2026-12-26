import unittest, torch
from cl import net
from cl.reach import Reach
from cl.stats import reach_residual, second_moments, kron_energy
torch.manual_seed(0)

class R(unittest.TestCase):
    def setUp(s):
        s.W = net.init([6, 8, 3], 1, [0], torch.float64); s.X = torch.randn(4, 6, dtype=torch.float64)
        s.D = [torch.randn(5, *w.shape[1:], dtype=torch.float64) for w in s.W]; s.r = Reach(s.W, s.X)
        # explicit Jacobian
        rows = []
        P = [w.detach().requires_grad_(True) for w in s.W]; o = net.forward(P, s.X)[0]
        for i in range(4):
            for c in range(3): rows.append(torch.cat([g.flatten() for g in torch.autograd.grad(o[i, c], P, retain_graph=True)]))
        J = torch.stack(rows); p = o.detach().softmax(-1)
        H = torch.block_diag(*[torch.diag(q) - q[:, None] @ q[None] for q in p])
        s.F = J.T @ H @ J / 4; s.vec = torch.stack([torch.cat([d[n].flatten() for d in s.D]) for n in range(5)])
    def test_matches_matrix_exponential(s):
        for t in (.3, 5.):
            e = s.vec @ torch.matrix_exp(-t * s.F).T
            g = s.r.survive(s.D, t); g = torch.stack([torch.cat([d[n].flatten() for d in g]) for n in range(5)])
            s.assertLess((e - g).abs().max().item(), 1e-8)
    def test_infinite_time_is_projection(s):
        g = s.r.survive(s.D, float('inf')); s.assertLess(s.r.fwd(g).abs().max().item(), 1e-6)
        h = s.r.survive(g, float('inf')); s.assertLess(max((a - b).abs().max().item() for a, b in zip(g, h)), 1e-6)
    def test_layer_residual_kills_buffer_span(s):
        Z = torch.randn(1, 3, 7, dtype=torch.float64); A = Z.transpose(1, 2) @ Z
        s.assertLess(reach_residual(A, Z, 1e-9).abs().max().item(), 1e-6)
        v = torch.linalg.svd(Z[0])[2][-1]; B = A + v[None, :, None] * v[None, None]
        s.assertAlmostEqual((v @ reach_residual(B, Z, 1e-9)[0] @ v).item(), 1., 5)
    def test_kron_energy(s):
        A, G = second_moments(s.W, torch.randn(50, 6, dtype=torch.float64)); A = [a[0] for a in A]; G = [g[0] for g in G]
        e = kron_energy(s.D, A, G)
        ref = sum(torch.stack([torch.trace(d[n].T @ a @ d[n] @ g) for n in range(5)]) for d, a, g in zip(s.D, A, G))
        s.assertLess((e - ref).abs().max().item(), 1e-9)
if __name__ == '__main__': unittest.main()
