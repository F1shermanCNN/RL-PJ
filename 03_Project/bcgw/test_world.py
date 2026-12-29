import unittest
import numpy as np
from .world import Grid,paths
from .run import MAPS,frozen

class TestGrid(unittest.TestCase):
    def test_lengths(self):
        for l,n,matched in MAPS:
            e=Grid(l,n,matched)
            self.assertEqual(e.short,116 if matched else 20+l)
            self.assertEqual(len(e.key),n)
            self.assertTrue(e.fork[e.key].all())
            self.assertEqual(e.nxt[e.start,3],e.start)
            for s in e.key:
                self.assertEqual(e.pay[e.nxt[e.nxt[e.nxt[e.nxt[s,1],1],0],0]] in e.odds,True)

    def test_dp(self):
        e=Grid(10)
        v,q,g=e.dp(e.prior)
        x,a,r=paths(e,e.prior,12000,np.random.default_rng(2))
        self.assertLess(abs(r.mean()-v[0,e.start]),.02)
        self.assertTrue(np.any(x==e.xy.index((3,-1))))
        self.assertTrue(np.any(x==e.xy.index((7,1))))
        p=e.prior.copy()
        s=e.key[0]
        p[s,1]*=np.exp(.00001)
        p[s]/=p[s].sum()
        self.assertAlmostEqual((e.dp(p)[0][0,e.start]-v[0,e.start])/1e-5,g[s,1],places=5)

    def test_budget(self):
        e=Grid(20,16,True)
        for r in frozen(e,17,120000,e.dp(e.prior)):
            self.assertLessEqual(r["spent"],120000)
            if r["method"] in ("Structural","Oracle"):
                self.assertEqual(r["key_coverage"],1)
