import unittest, torch
from cl.methods import Learner, reach_complement, soft_inverse, Reservoir
class M(unittest.TestCase):
    def test_all_methods_learn_and_respect_budget(s):
        torch.manual_seed(0); c = torch.randn(4, 196) * 1.5; B = 200 * 197
        for m in ('finetune','er','agem','mir','derpp','lpr','total','cpr','cpr_add','ewc','gate','xlr','lpr_new','lpr_der'):
            L = Learner(m, [196, 32, 32, 4], [0, 1], B, [dict(rank=10, w=.5)])
            for _ in range(80):
                y = torch.randint(0, 4, (2, 10)); L.step(c[y] + torch.randn(2, 10, 196), y)
            y = torch.randint(0, 4, (300,)); from cl import net
            s.assertGreater(net.evaluate(L.W, c[y] + torch.randn(300, 196), y)[1].min().item(), .9, m)
            used = L.cap * (197 + (16 if m in ('derpp', 'lpr_der') else 0)) + (sum(4 * b[0].numel() for b in L.B) if hasattr(L, 'B') else 0)
            if m != 'ewc': s.assertLessEqual(used + L.pcap * 197, B, m)
    def test_seed_isolation(s):
        """Running a seed alone or in a batch gives the same network."""
        x = torch.randn(3, 60, 10, 196); y = torch.randint(0, 4, (3, 60, 10))
        for m in ('er', 'mir', 'cpr', 'lpr', 'gate', 'xlr'):
            a = Learner(m, [196, 16, 4], [5, 6, 7], 30000, [dict(rank=5)]); b = Learner(m, [196, 16, 4], [6], 30000, [dict(rank=5)])
            for t in range(60): a.step(x[:, t], y[:, t]); b.step(x[1:2, t], y[1:2, t])
            s.assertLess(max((p[1] - q[0]).abs().max().item() for p, q in zip(a.W, b.W)), 1e-3, m)
    def test_project_out_and_inverse(s):
        Z = torch.randn(1, 3, 8); C = Z.transpose(1, 2) @ Z
        Q = reach_complement(Z, 1e-4); s.assertLess((Q @ C @ Q).abs().max().item(), 1e-2)
        s.assertLess((soft_inverse(C, torch.zeros(1), torch.ones(1)) - torch.eye(8)).abs().max().item(), 1e-6)
    def test_configs_match_solo_runs(s):
        x = torch.randn(2, 60, 10, 196); y = torch.randint(0, 4, (2, 60, 10)); h = [dict(lr=.05, w=.1), dict(lr=.1, w=2.)]
        for m in ('er', 'lpr', 'cpr', 'gate', 'derpp', 'ewc'):
            a = Learner(m, [196, 16, 4], [5, 6], 30000, h); b = Learner(m, [196, 16, 4], [5, 6], 30000, h[1:])
            for t in range(60): a.step(x[:, t].repeat(2, 1, 1), y[:, t].repeat(2, 1)); b.step(x[:, t], y[:, t])
            s.assertLess(max((p[2:] - q).abs().max().item() for p, q in zip(a.W, b.W)), 1e-3, m)
    def test_divergence_is_contained(s):
        """A configuration that blows up neither crashes its batch nor changes the other networks in it."""
        torch.manual_seed(1); x = 3 * torch.randn(1, 60, 10, 196); y = torch.randint(0, 4, (1, 60, 10))
        for m in ('er','agem','mir','derpp','lpr','total','cpr','cpr_add','ewc','gate','xlr','lpr_new','lpr_der'):
            a = Learner(m, [196, 16, 4], [5], 30000, [dict(lr=1e6, rank=5), dict(lr=.05, rank=5)]); b = Learner(m, [196, 16, 4], [5], 30000, [dict(lr=.05, rank=5)])
            for t in range(60): a.step(x[:, t].repeat(2, 1, 1), y[:, t].repeat(2, 1)); b.step(x[:, t], y[:, t])
            s.assertFalse(all(p[0].abs().max() < 1e3 for p in a.W), m)
            s.assertLess(max((p[1] - q[0]).abs().max().item() for p, q in zip(a.W, b.W)), 1e-3, m)
    def test_xlr_score_is_cross_half_gradient_product(s):
        from cl import net
        L = Learner('xlr', [196, 8, 4], [3], 60 * 197, [dict(k=60, rb=10, hz=5)])
        for t in range(40): L.step(torch.randn(1, 10, 196), torch.randint(0, 4, (1, 10)))
        L.buf.idx = lambda k: torch.arange(60)[None]; j = set(L.pick_xlr()[0].tolist()); true = []
        for z in range(60):
            _, g = net.grads(L.W, lambda P: net.xent(net.forward(P, L.buf.x[:, z:z+1]), L.buf.y[:, z:z+1])); true.append(sum((a * b).sum() for a, b in zip(g, L.v[1 - z % 2])).item())
        s.assertEqual(j, set(torch.tensor(true).topk(10).indices.tolist()))
    def test_ggn_vp(s):
        from cl.methods import ggn_vp; from cl import net
        W = net.init([6, 5, 3], 2, [0, 1], torch.float64); X = torch.randn(2, 7, 6, dtype=torch.float64); V = [torch.randn_like(w) for w in W]
        o, t = net.jvp(W, V, X); s.assertLess((sum((a * b).sum((1, 2)) for a, b in zip(ggn_vp(W, V, X), V)) - net.ggn_quad(o, t)).abs().max().item(), 1e-9)
    def test_eviction_reported(s):
        r = Reservoir(1, 1, 5, 1, [torch.Generator().manual_seed(0)], 'cpu'); r.add(torch.arange(5.).view(1, 5, 1), torch.zeros(1, 5, dtype=torch.long)); n = 0
        for i in range(5, 60):
            before = set(r.x[0, :, 0].tolist()); o = r.add(torch.tensor([[[float(i)]]]), torch.zeros(1, 1, dtype=torch.long)); gone = before - set(r.x[0, :, 0].tolist())
            s.assertEqual(gone, set() if o is None else {o[0][0, 0, 0].item()}); n += len(gone)
        s.assertGreater(n, 3)
    def test_reservoir_uniform(s):
        r = Reservoir(1, 1, 50, 1, [torch.Generator().manual_seed(0)], 'cpu'); hits = torch.zeros(500)
        for rep in range(40):
            r = Reservoir(1, 1, 50, 1, [torch.Generator().manual_seed(rep)], 'cpu')
            for i in range(500): r.add(torch.full((1, 1, 1), float(i)), torch.zeros(1, 1, dtype=torch.long))
            hits[r.x[0, :, 0].long()] += 1
        s.assertLess(abs(hits[:250].mean() - hits[250:].mean()).item(), .8)
if __name__ == '__main__': unittest.main()
