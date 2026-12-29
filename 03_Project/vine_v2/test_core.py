import tempfile
import unittest
from pathlib import Path

import numpy as np

from vine.grid import Grid

from .core import (
    History,
    Rule,
    World,
    allocate,
    dense,
    estimate,
    softmax,
    streams,
    suffix,
)
from .run import initial, train


class Tests(unittest.TestCase):
    def test_equivalence(self):
        for name in ["maze", "holdout", "open"]:
            e = World(name)
            g = Grid(name)
            p = g.policy(0.56)
            v, q, d = e.dp(p[::-1][:-1])
            np.testing.assert_allclose(g.trans, e.P)
            np.testing.assert_allclose(v, g.values(p)[0][::-1])
            np.testing.assert_allclose(d, g.gradient(p)[::-1][:-1], atol=1e-13)

    def test_dp(self):
        for name in ("fork", "eight"):
            e = World(name)
            w = initial(e)
            g = e.dp(softmax(w))[2]
            for j in range(e.A):
                z = w.copy()
                z[0, 0, j] = 1e-5
                fd = (e.dp(softmax(w + z))[0][0, 0] - e.dp(softmax(w - z))[0][0, 0]) / 2e-5
                self.assertAlmostEqual(g[0, 0, j], fd, places=8)
            self.assertTrue((e.next[-1] == e.goal).all())

    def test_mean_gradient(self):
        e = World("tiny", 6)
        p = softmax(initial(e))
        target = e.dp(p)[2]
        for m in [
            "RF",
            "Single",
            "Enum",
            "CRN",
            "H1",
            "H2x1",
            "early",
            "late",
            "joint",
            "V1",
            "V2",
        ]:
            g = 0.0
            ss = streams(715)
            hist = History(e)
            for i in range(25):
                x, z, *_ = estimate(e, p, m, 512, ss, hist)
                g += dense(e, x, z) / 25
            self.assertLess(np.linalg.norm(g - target), 0.025, m)

    def test_cost_and_trunk(self):
        e = World()
        p = softmax(initial(e))
        x, z, steps, _, _ = estimate(e, p, "RF", 32, streams(0), History(e))
        for m in ["Enum", "CRN", "H1", "V1", "joint", "Single"]:
            xx, g, cost, k, aux = estimate(e, p, m, 32, streams(0), History(e))
            np.testing.assert_array_equal(xx, x)
            np.testing.assert_array_equal(steps + aux, cost)
            self.assertTrue((k.sum(1) <= aux).all())
            if m == "H1":
                np.testing.assert_array_equal(g[k == 0], z[k == 0])

    def test_paired_noise(self):
        e = World()
        p = softmax(initial(e))
        t = np.zeros(500, int)
        r, s = suffix(e, p, t, t, streams(5)[0], t, pair=np.arange(500) // 2)
        np.testing.assert_array_equal(r[::2], r[1::2])
        np.testing.assert_array_equal(s[::2], s[1::2])

    def test_joint(self):
        e = World()
        p = softmax(initial(e))
        h = History(e)
        h.visits[:] = 100
        h.wins[:, 0] = 50
        x = np.zeros((5, 20), int)
        x[:, 1:] = 1
        mask, k = allocate(e, Rule("hybrid", 2, 1, "joint"), p, x, x, streams(0)[0], h)
        self.assertTrue((k[:, 0] == 4).all() and (k[:, 1:] == 1).all())

    def test_limits(self):
        e = World()
        cfg = dict(batch=4, lr=0.08, steps=500, seconds=0.004, updates=3)
        with tempfile.TemporaryDirectory(dir=".") as d:
            r = train(e, initial(e), cfg, 5, "H1", Path(d), "test")
            for key in ("seconds", "steps", "updates"):
                self.assertLessEqual(r[key + "_spent"], cfg[key])
            z = np.load(Path(d) / "test.npz")
            self.assertAlmostEqual(e.dp(softmax(z["w"]))[0][0, 0], r["steps_success"])
            z.close()
