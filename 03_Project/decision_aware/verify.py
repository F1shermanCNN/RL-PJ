from .diagnose import *
from .deploy import test
def check():
    assert rank_metrics(np.array([1,1,1]),np.array([0,1,0]))['auc']==.5
    assert rank_metrics(np.array([0,1,2]),np.array([0,1,1]))['auc']==1.
    for i in range(14,24):control(*CTRL[i-14])
    for i in (0,3,4,8,13,14,19):
        j=Job(i,9501);e=j.e
        assert abs(j.success(j.p)-j.base)<1e-10
        r,z=j.run('GAE',1)
        assert np.array_equal(z[:,4],z[:,5])
        rr,zz=j.run('DA',1,share=0)
        assert np.array_equal(z,zz)
        x,d=j.run('DA',1)
        assert np.array_equal(z[:len(d),:5],d[:,:5])
        assert np.all(d[:,7]<=d[:,6])
        truth=j.adv.copy()
        j.adv[:]=999.
        assert np.array_equal(j.run('DA',1)[1],d)
        j.adv[:]=truth
        s,a,t=d[:,:3].astype(int).T
        q=d[:,5]+j.v[s//j.alias]
        assert np.allclose(5*q[d[:,7]>0],np.rint(5*q[d[:,7]>0]))
        # Independent forward flow until the known terminal fork. All ties averaged.
        eligible=e.iskey if j.group=='special' else e.fork
        prob=np.zeros(j.S);prob[e.start]=1
        gain=0.
        for h in range(e.H):
            if e.H-h<=j.limit:
                for state in np.flatnonzero(eligible & (prob>0)):
                    pick=(s==state)&(t==h)
                    if pick.any():
                        actions=np.unique(a[pick])
                        means=np.array([d[pick & (a==u),5].mean() for u in actions])
                        best=actions[np.isclose(means,means.max(),rtol=0,atol=1e-10)]
                        gain+=prob[state]*j.adv[h,state,best].mean()
                    prob[state]=0
            prob=np.bincount(e.nxt.ravel(),weights=(prob[:,None]*j.trans(j.p)).ravel(),minlength=j.S)
            prob[e.term]=0
        assert abs(gain-test(j,d,'DA')['gain_fork'])<1e-9
        a1=j.run('GAE',0)[0];a2=j.run('DA',0,share=0)[0]
        assert np.array_equal(a1[:,6],a2[:,6])
        print(e.name,'ok')
if __name__=='__main__':check()


