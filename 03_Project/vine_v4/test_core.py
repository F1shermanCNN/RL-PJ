import unittest
import numpy as np
from .tasks import Gates,make,frozen,Batch,groups
from .experiment import stream,train,scan,credit
from .local import prefix

class Checks(unittest.TestCase):
    def test_value(self):
        e=Gates(8)
        p=frozen(e)
        v,q,g=e.dp(p)
        self.assertAlmostEqual(v[0,0],.95*(.8+.2*.55)**8)
        self.assertAlmostEqual(q[0,0,0],.55*q[0,0,1])
        w=np.log(p)
        w[0,0,1]+=1e-5
        self.assertAlmostEqual((e.dp(e.policy(w))[0][0,0]-v[0,0])/1e-5,g[0,0,1],places=5)

    def test_sampling(self):
        e=Gates(8)
        t=np.full(3000,7)
        x=np.full(3000,e.ids[7][1])
        a,r,c=groups(e,frozen(e),t,x,4,8,stream(1))
        self.assertEqual(a.shape,(3000,4))
        self.assertEqual(r.shape,(3000,4,8))
        self.assertTrue((c==1).all())
        self.assertLess(abs(a.mean()-.8),.02)
        for act in (0,1):
            self.assertLess(abs(r[a==act].mean()-.95*.55**(2-act)),.02)
        self.assertTrue((r.var(2)>0).any())

    def test_delta(self):
        for name in ("gates8","maze","long"):
            e=make(name)
            p=frozen(e)
            b=Batch(e,p,64,stream(3))
            v,c=b.nested(4,2,stream(4))
            np.testing.assert_allclose(b.delta(v).sum(1),b.r-v[:,0])
            self.assertTrue((c<=8*e.H*(e.H+1)/2).all())
            if name=="gates8":
                self.assertTrue((c==288).all())

    def test_rollouts(self):
        rows=list(scan(Gates(8),17,256,64))
        self.assertEqual(len(rows),25)
        for b in [4,8,16,32,64]:
            d=[r for r in rows if r["budget"]==b]
            self.assertEqual(min(d,key=lambda r:r["expected_v"])["k"],1)

    def test_credit(self):
        for r in credit(make("maze"),2,48,1000):
            self.assertAlmostEqual(r["sign"]+r["wrong"]+r["zero"],1)
            if r["method"]=="oracle_A":
                self.assertAlmostEqual(r["mse"],0)

    def test_train(self):
        r=train(Gates(8),1,"DeltaV",4,2,10000,10)
        self.assertEqual(r[1]["steps"],4*(8+8*36))
        self.assertTrue(r[-1]["steps"]>10000)

    def test_prefix(self):
        self.assertTrue(all(x["vine"]<=x["independent"] for x in prefix()))
