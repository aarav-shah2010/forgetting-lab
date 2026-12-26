"""Numerical checks of docs/THEORY.md on exact linear-quadratic problems, and counterexamples."""
import unittest, torch
torch.set_default_dtype(torch.float64)
class Theory(unittest.TestCase):
    def setUp(s):
        torch.manual_seed(1); s.p = 20
        JM, JO = torch.randn(6, s.p), torch.randn(12, s.p); s.FM, s.FO = JM.T @ JM / 6, JO.T @ JO / 12
        s.a, s.b = JM.T @ torch.randn(6), torch.randn(s.p); s.th = torch.randn(s.p)
        s.LO = lambda x: .5 * x @ s.FO @ x + s.b @ x
        s.P = JM.T @ torch.linalg.solve(JM @ JM.T, JM)
    def flow(s, x, t):                                        # exact gradient flow on 1/2 x'FMx + a'x, a in range(FM)
        xs = -torch.linalg.pinv(s.FM, hermitian=True) @ s.a; return xs + torch.matrix_exp(-t * s.FM) @ (x - xs)
    def test_prop1(s):
        for t in (0., .5, 5., 500.):
            D = torch.randn(s.p); e = s.flow(s.th, t); V = s.LO(s.flow(s.th + D, t)) - s.LO(e); Dt = torch.matrix_exp(-t * s.FM) @ D
            s.assertAlmostEqual(V.item(), ((s.FO @ e + s.b) @ Dt + .5 * Dt @ s.FO @ Dt).item(), 8)
        s.assertLess((torch.matrix_exp(-1e5 * s.FM) @ D - D + s.P @ D).norm().item(), 1e-6)
    def test_prop2_huge_immediate_zero_lasting(s):
        D = 1e3 * s.P @ torch.randn(s.p); T = 1e5
        s.assertGreater((s.LO(s.th + D) - s.LO(s.th)).item(), 1e3); s.assertLess(abs((s.LO(s.flow(s.th + D, T)) - s.LO(s.flow(s.th, T))).item()), 1e-3)
    def test_prop2_helpful_now_harmful_later(s):
        T = 1e5; Q = torch.eye(s.p) - s.P; u = Q @ (s.FO @ s.flow(s.th, T) + s.b); g0 = s.FO @ s.th + s.b; best = None
        w = -s.P @ torch.linalg.pinv(s.P @ s.FO @ s.P) @ s.P @ g0; D = 1e-2 * u + w
        s.assertLess((s.LO(s.th + D) - s.LO(s.th)).item(), 0); s.assertGreater((s.LO(s.flow(s.th + D, T)) - s.LO(s.flow(s.th, T))).item(), 0)
    def test_prop3_rank_condition(s):
        Q = torch.eye(s.p) - s.P; R = Q @ s.FO @ Q; e, V = torch.linalg.eigh(R); need = int((e > 1e-9).sum()); s.assertEqual(need, 12)     # generic: 6+r>=rank fails until r=12
        for r, ok in ((11, False), (12, True)):
            B = V[:, -r:]; q = torch.eye(s.p) - B @ B.T; s.assertEqual(bool(torch.linalg.eigvalsh(q @ R @ q)[-1] < 1e-9), ok)
if __name__ == '__main__': unittest.main()
