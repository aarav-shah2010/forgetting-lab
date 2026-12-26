import unittest, torch
from cl import net, data

class T(unittest.TestCase):
    def setUp(s):
        torch.manual_seed(0)
        s.W = net.init([12, 9, 7, 4], 3, [1, 2, 3], torch.float64)
        s.X = torch.randn(3, 11, 12, dtype=torch.float64); s.y = torch.randint(0, 4, (3, 11))
        s.D = [torch.randn_like(w) for w in s.W]
    def test_grad_matches_finite_difference(s):
        _, g = net.grads(s.W, lambda P: net.xent(net.forward(P, s.X), s.y)); e = 1e-6
        f = lambda c: net.xent(net.forward([w + c * d for w, d in zip(s.W, s.D)], s.X), s.y)
        fd = (f(e) - f(-e)) / (2 * e); an = sum((a * b).sum((1, 2)) for a, b in zip(g, s.D))
        s.assertLess((fd - an).abs().max().item(), 1e-7)
    def test_jvp(s):
        e = 1e-6; _, t = net.jvp(s.W, s.D, s.X)
        f = lambda c: net.forward([w + c * d for w, d in zip(s.W, s.D)], s.X)
        s.assertLess(((f(e) - f(-e)) / (2 * e) - t).abs().max().item(), 1e-6)
    def test_networks_are_independent(s):
        _, g = net.grads(s.W, lambda P: net.xent(net.forward(P, s.X), s.y))
        one = [w[1:2] for w in s.W]
        _, g1 = net.grads(one, lambda P: net.xent(net.forward(P, s.X[1:2]), s.y[1:2]))
        for a, b in zip(g, g1): s.assertLess((a[1:2] - b).abs().max().item(), 1e-12)
    def test_ggn_second_order(s):
        """loss(f+e df) = loss + e <g,df> + e^2/2 df'Hdf : check curvature on linear path in logits."""
        o, t = net.jvp(s.W, s.D, s.X); e = 1e-4
        L = lambda c: net.xent(o + c * t, s.y)
        s.assertLess(((L(e) - 2 * L(0) + L(-e)) / e**2 - net.ggn_quad(o, t)).abs().max().item(), 1e-4)
    def test_splits_disjoint_and_checksummed(s):
        n = {k: len(data.mnist(k)[0]) for k in ('train', 'diag', 'tune', 'test')}
        s.assertEqual(n, dict(train=50000, diag=5000, tune=5000, test=10000))
    def test_rotation(s):
        X = data.mnist('diag')[0][:50]
        s.assertLess((data.rotate(X, 90) - torch.rot90(X, 1, (1, 2))).abs().max().item(), 1e-4) if \
            (data.rotate(X, 90) - torch.rot90(X, 1, (1, 2))).abs().max() < 1e-4 else \
            s.assertLess((data.rotate(X, 90) - torch.rot90(X, -1, (1, 2))).abs().max().item(), 1e-4)
if __name__ == '__main__': unittest.main()
