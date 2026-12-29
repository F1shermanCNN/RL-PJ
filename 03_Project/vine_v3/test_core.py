import unittest
import numpy as np
from vine_v2.run import Train,initial
from .core import environment, Learner, choose, History, phase

class Tests(unittest.TestCase):
    def test_legacy(self):
        e=environment()
        for m in ("RF","H1","E20x4","joint"):
            a=Train(e,initial(e),dict(batch=4,lr=.08),[20261228,0,0,18])
            b=Learner(e,m,4,0)
            for _ in range(8):
                a.update(m)
                b.update()
            np.testing.assert_allclose(a.w,b.w)
            self.assertEqual((a.steps,a.cost),(b.steps,b.extra))

    def test_start(self):
        e=environment()
        for k in (2,12):
            other=environment(start=k)
            self.assertAlmostEqual(other.dp(other.policy(initial(other)))[0][0,0],
                                   e.dp(e.policy(initial(e)))[0][0,k])

    def test_masks(self):
        e=environment()
        p=e.policy(initial(e))
        x=np.zeros((16,20),int)
        x[0,4:]=e.goal
        def pick(m,rate=.6):
            return choose(e,p,x,np.zeros_like(x),History(e),np.random.default_rng(5),m,rate)
        a=pick("combo")
        self.assertTrue(a.any())
        np.testing.assert_array_equal(a.sum(0),pick("shuffle").sum(0))
        self.assertFalse(pick("shuffle")[0,4:].any())
        self.assertLessEqual((a*np.arange(20,0,-1)).sum(),64)
        self.assertFalse(pick("combo",.8).any())
        self.assertFalse(pick("combo",.1)[:,:18].any())
        self.assertEqual(phase(.5),"middle")
        x[:,10:]=e.goal
        np.testing.assert_array_equal(a[:,:10],pick("combo")[:,:10])

    def test_fallback(self):
        a=Learner(environment(),"combo",4,0)
        b=Learner(environment(),"RF",4,0)
        a.rate=.95
        a.update()
        b.update()
        np.testing.assert_allclose(a.w,b.w)
        self.assertEqual(a.extra,0)
