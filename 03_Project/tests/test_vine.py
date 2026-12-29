import unittest

import numpy as np

from vine.experiments import batch
from vine.grid import Grid, estimate_q, estimate_v, snapshot, softmax, step_advantages
from vine.sampling import choose, truth, vine


class Checks(unittest.TestCase):
    def setUp(self):
        self.e = Grid("tiny", 7, 0.2)
        self.pi = self.e.policy(0.4)
        self.rng = np.random.default_rng(21)

    def test_kernel(self):
        e = self.e
        np.testing.assert_allclose(e.trans.sum(2), 1)
        self.assertAlmostEqual(e.trans[0, 0, 0], 0.9)
        self.assertEqual(e.trans[1, 2, 1], 0.8)
        self.assertTrue((e.next[e.goal] == e.goal).all())
        self.assertEqual(e.values(self.pi)[0][3, 0], 0)

    def test_exact_gradient(self):
        e = self.e
        w = self.rng.normal(size=self.pi.shape)
        g = e.gradient(softmax(w))
        for idx in np.ndindex(w.shape):
            vals = []
            for delta in [-1e-5, 1e-5]:
                w[idx] += delta
                vals.append(e.values(softmax(w))[0][e.start])
                w[idx] -= delta
            self.assertAlmostEqual(g[idx], (vals[1] - vals[0]) / 2e-5, places=8)

    def test_snapshot(self):
        p = snapshot(self.pi)
        self.pi[:] = 0
        self.assertFalse(p.flags.writeable)
        edges, r = self.e.trajectory(p, self.rng)
        self.assertEqual(edges[0][0], self.e.start)
        self.assertEqual(len(step_advantages(self.e, p, edges, r, 8, self.rng)), len(edges))
        self.assertTrue(all(np.isclose(np.exp(log), p[s][a]) for s, a, _, log in edges))
        self.assertEqual(self.e.restore(edges[0][2]), edges[1][0])

    def test_mc(self):
        v, q = self.e.values(self.pi)
        s = self.e.start
        self.assertAlmostEqual(
            estimate_q(self.e, self.pi, s, 1, 8000, self.rng), q[s][1], delta=0.022
        )
        self.assertAlmostEqual(estimate_v(self.e, self.pi, s, 8000, self.rng), v[s], delta=0.022)

    def test_decomposition(self):
        t, x = self.e.start
        g, u, w = truth(self.pi[t, x], self.e.values(self.pi)[1][t, x])
        est, d = vine(self.e, self.pi, self.rng, [t] * 4000, [x] * 4000, "F4", 16, 0)
        self.assertLess(np.linalg.norm(est.mean(0) - g), 0.01)
        self.assertAlmostEqual(est.var(0).sum() / (u / 4 + w / 16), 1, delta=0.06)
        self.assertTrue((d["cost"] == 16).all())

    def test_branch_updates(self):
        cfg = dict(batch=9000, train_B=8, train_c=1, default_k=1)
        for mode in ["reinforce", "F1", "adaptive"]:
            g, _, _ = batch(self.e, self.pi, self.rng, mode, cfg)
            self.assertLess(np.linalg.norm(g - self.e.gradient(self.pi)), 0.035)

    def test_fallback(self):
        for B, c, why in [(64, 4, "budget"), (128, 4, "stat"), (32, 16, "infeasible")]:
            g, d = vine(self.e, self.pi, self.rng, [1], [0], "both", B, c)
            self.assertEqual(d["reason"][0], why)
            self.assertLessEqual(d["cost"][0], B)
            self.assertEqual(d["pilot"], 32 if why == "stat" else 0)
            self.assertEqual(d["steps"][0], d["pilot_steps"][0] + d["m"][0] * d["k"][0])
        self.assertEqual(int(choose(0.05, 0.9, 128, 0)), 1)

    def test_history(self):
        class Store:
            def blend(self, t, x, u, w):
                return u, w

            def observe(self, t, x, u, w):
                self.saved = (u, w)

        obj = Store()
        vine(self.e, self.pi, self.rng, [7], [0], "adaptive", 128, 4, history=obj)
        self.assertEqual(len(obj.saved), 2)


if __name__ == "__main__":
    unittest.main()
