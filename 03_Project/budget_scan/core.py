from pathlib import Path
import csv,ctypes as ct,time,json
import numpy as np
from bcgw.compare import CASES,setup,b,paths
from bcgw.world import Grid
ROOT=Path(__file__).resolve().parent
engine=ct.CDLL(str(ROOT/'engine.dll')).sample
engine.argtypes=[ct.c_void_p]*14
engine.restype=ct.c_int
METHODS='GAE Random Margin Disagree Critic Entropy Impact DA PreRank ErrorOracle P125 MarginI Dense Pre'.split()
CTRL=[(2,.2,0),(16,.2,0),(64,.2,0),(16,.05,0),(16,.4,0),(16,.2,.5),
      (8,.2,0),(32,.2,0),(16,.1,0),(16,.2,.25)]
def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def control(delay,gap,slip):
    # Compressed directed four-arm corridor: forced prefix, four choices, forced suffix.
    e=Grid.__new__(Grid)
    e.name=f'D{delay}_gap{int(200*gap)}_slip{int(100*slip)}'
    e.start=0;e.H=e.short=8+delay;e.S=9+4*delay;e.slip=slip
    e.nxt=np.repeat(np.arange(1,e.S+1)[:,None],4,axis=1)
    arms=9+np.arange(4)*delay
    e.nxt[8]=arms
    ends=arms+delay-1
    e.nxt[ends]=ends[:,None]
    e.pay=np.full(e.S,-1.)
    e.pay[ends]=.5+np.array([gap,-gap,0,0])/(1-slip)
    e.term=e.pay>=0;e.fork=np.arange(e.S)==8
    e.prior=np.full((e.S,4),.25)
    assert np.allclose(e.dp(e.prior)[1][8,8],[.5+gap,.5-gap,.5,.5])
    return e

class Job:
    def __init__(self,idx,seed,weak=False,custom=None):
        self.seed=seed;self.ordinary=idx<4;self.weak=weak
        self.group='weak' if weak else 'ordinary' if idx<4 else 'special' if idx<14 else 'control'
        e=self.e=setup(custom if custom else CASES[idx])[0] if idx<14 else control(*CTRL[idx-14])
        if self.ordinary:e.pay=np.where(e.term,1.,-1.)
        self.name=e.name
        self.S,self.A=e.prior.shape
        self.limit=e.H if idx>=14 else 32
        self.alias=e.S if weak else 1
        self.start_history(seed)
        self.set_policy(self.init)
    def start_history(self,seed):
        e=self.e
        fun=paths if self.ordinary else b.paths
        x,a,r=fun(e,e.prior,int(24000/e.short)+2,np.random.default_rng([seed,1]))
        valid=~e.term[x];spent=valid.sum(1).cumsum()
        n=spent.searchsorted(24000,side='right');self.hist=int(spent[n-1])
        i,t=np.nonzero(valid[:n]);s=x[i,t];j=s*self.A+a[i,t]
        self.ac=np.bincount(j,minlength=e.S*self.A).astype(float)
        self.aw=np.bincount(j,weights=r[i],minlength=e.S*self.A)
        cnt=np.bincount(s,minlength=e.S).astype(float)
        v=(np.bincount(s,weights=r[i],minlength=e.S)+r[:n].mean())/(cnt+1);v[e.term]=0
        if self.weak:v[0]=np.average(v,weights=cnt);cnt[0]=cnt.sum()
        self.init=np.concatenate([e.prior.ravel(),v,cnt,self.ac,self.aw])
    def set_policy(self,snap):
        e=self.e;S,A=self.S,self.A
        p,v,c,ac,aw=np.split(snap,[S*A,S*(A+1),S*(A+2),S*(2*A+2)])
        self.p=p.reshape(S,A);self.v=v;self.c=c;self.ac=ac;self.aw=aw
        self.V,self.Q,g=self.dp(self.p)
        self.g=g.sum(0) if self.ordinary else g
        self.adv=self.Q-self.V[:-1,:,None]
        trans=self.trans(self.p)
        d=np.zeros((e.H+1,S));d[0,e.start]=1.
        for t in range(e.H):
            d[t+1]=np.bincount(e.nxt.ravel(),weights=(d[t,:,None]*trans).ravel(),minlength=S)
            d[t+1,e.term]=0
        self.occ=d[:-1]
        self.key=(np.ptp(self.Q,axis=2)>=.10-1e-10)&e.fork[None,:]&(np.arange(e.H)[:,None]>=e.H-self.limit)&(self.occ>0)
        self.kt,self.ks=np.nonzero(self.key)
        self.kw=self.occ[self.key];self.kw/=self.kw.sum()
        self.kq=self.Q[self.key];self.opt=self.kq.max(1)
        self.base=self.V[0,e.start]
        state=np.arange(S)//self.alias
        hist=(aw.reshape(S,A)+4*v[state,None])/(ac.reshape(S,A)+4)
        score=np.ptp(hist,axis=1)*np.sqrt((v[state]*(1-v[state])+.01)/(1+c[state]))
        self.threshold=np.median(score[e.fork])
    def trans(self,p):
        e=self.e
        return (1-e.slip)*p+e.slip*((np.roll(p,1,1)+np.roll(p,-1,1))*.5 if self.ordinary else .25)
    def dp(self,p):
        e=self.e
        return e.dp(np.broadcast_to(p,e.pt.shape) if self.ordinary else p)
    def success(self,p):
        e=self.e;trans=self.trans(p)
        y=np.zeros(e.S)
        for _ in range(e.H):
            y[e.term]=e.pay[e.term]
            y=(trans*y[e.nxt]).sum(1)
        return y[e.start]
    def run(self,method,mode,cap=120000,share=.2,K=5,fresh=False,lr=1.2,seed=None,keyed=False,begin=0.,end=1.,schedule=0,audit=True,tilt=0.):
        assert mode==0 and method in ('GAE','Random','Disagree','DA') and not fresh and K==5
        assert 0<=begin<end<=1 and schedule in (0,1,2,3,4) and abs(tilt)<=1
        e=self.e;S,A=self.S,self.A;m=METHODS.index(method)
        assert 0<=share<=.4 and K>=2 and (mode or m!=9)
        cfg=[S,A,e.H,e.start,self.ordinary,seed or self.seed,m,cap-self.hist,mode,K,int(fresh),self.alias,15000,self.hist,self.limit,int(keyed),schedule,int(audit)]
        assert cap-self.hist>cap*share
        o=np.empty((15000,14));z=np.empty((cap if mode else 1,16))
        snaps=np.empty((3,S*(3*A+2)))
        arrays=[cfg,e.nxt,e.fork,e.pay,self.p.copy(),self.v.copy(),self.c.copy(),self.ac.copy(),self.aw.copy(),
                self.adv if m==9 else [0.],[e.slip,lr,share,self.threshold,begin,end,tilt],o,z,snaps]
        args=[np.ascontiguousarray(a,np.int32 if i<3 else np.float64) for i,a in enumerate(arrays)]
        n=engine(*[a.ctypes.data for a in args])
        assert 1<n<15000
        r=o[:n];last=r[-1];assert last[0]<=cap and np.all(r[:,0]==self.hist+r[:,1]+r[:,2])
        if m not in [10,12]:assert last[2]<=share*(1+abs(tilt))*cap+1e-7
        if mode:
            data=z[:int(last[1])]
            assert data[:,7].sum()==last[6] and np.isfinite(data).all()
            return r,data
        assert np.allclose(args[4].sum(1),1) and abs(last[6]-self.success(args[4]))<1e-10
        return r,snaps




