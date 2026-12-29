"""Run from project root: python -m bcgw.compare"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bcgw import run as b
from vine_v2.core import World,trunk,suffix

OUT=Path("results_bcgw/compare")
METHODS=["RF_BL","GAE","Structural","Random"]
CAP=120000
CASES=["maze","holdout","open","eight"]+b.MAPS

def paths(e,p,n,rng):
    x,a=trunk(e,e.pt,n,rng)
    return x[:,:-1],a,(x[:,-1]==e.goal).astype(float)

def simulate(e,p,x,a,mask,rng,k=4):
    i,t=np.nonzero(mask)
    q,c=suffix(e,e.pt,t.repeat(k),x[i,t].repeat(k),rng,a[i,t].repeat(k))
    return i,t,q.reshape(-1,k).mean(1),c.reshape(-1,k).sum(1)

def setup(case):
    if isinstance(case,str):
        e=World(case)
        e.start=0
        e.short=4 if e.A==8 else 8
        e.term=np.arange(e.S)==e.goal
        e.nxt=e.next
        e.fork=(e.next!=np.arange(e.S)[:,None]).sum(1)>=3
        w=np.zeros((e.S,e.A))
        w[:,[e.A//4,e.A//2]]=.65
        p=e.prior=e.policy(w)
        e.pt=np.broadcast_to(p,(e.H,*p.shape))
        v,q,g=e.dp(e.pt)
        g=g.sum(0)
        trans=(1-e.slip)*p+e.slip/2*(np.roll(p,1,1)+np.roll(p,-1,1))
    else:
        e=b.Grid(*case)
        p=e.prior
        v,q,g=e.dp(p)
        trans=(1-e.slip)*p+e.slip/4
    d=np.zeros_like(v)
    d[0,0 if isinstance(case,str) else e.start]=1
    for t in range(e.H):
        d[t+1]=np.bincount(e.nxt.ravel(),weights=(d[t,:,None]*trans).ravel(),minlength=e.S)
        d[t+1,e.term]=0
    d=d[:-1]
    adv=q-v[:-1,:,None]
    gt=d[:,:,None]*p*adv
    assert np.allclose(gt.sum(0),g)
    # Top quarter by expected visitation mass, including ties. Never passed to signals.
    gap=np.ptp(q,axis=2).round(10)
    order=np.argsort(-gap.ravel())
    cut=gap.ravel()[order[np.searchsorted(d.ravel()[order].cumsum(),d.sum()*.25)]]
    key=(gap>=cut)&(gap>0)
    return e,adv,g,key,gap>=.10,(gt*key[:,:,None]).sum(0),float(d[key].sum()/d.sum()),cut

def grad(x,a,z,p,n):
    h=np.bincount(x*p.shape[1]+a,weights=z,minlength=p.size).reshape(p.shape)
    return (h-p*h.sum(1,keepdims=True))/n

def trial(case):
    e,adv,g,key,high,kg,mass,cut=setup(case)
    p=e.prior
    ordinary=isinstance(case,str)
    rows=[]
    with patch.object(b,'paths',paths if ordinary else b.paths),patch.object(b,'simulate',simulate if ordinary else b.simulate):
        for seed in range(7301,7321):
            v,prob,fee,_=b.history(e,p,CAP//5,seed)
            x,a,r=b.paths(e,p,CAP//e.short+2,np.random.default_rng([seed,2,CAP]))
            for m in METHODS:
                n=512 if ordinary and m in METHODS[2:] else len(x)
                while True:
                    z,c,rs,mask=b.signals(e,p,x[:n],a[:n],r[:n],v,prob,m,np.random.default_rng([seed,3,CAP]))
                    total=c.cumsum()+fee
                    k=b.fit(total,CAP)
                    if k<len(total): break
                    assert n<len(x)
                    n=min(n*2,len(x))
                i,t=np.nonzero(~e.term[x[:k]])
                s=x[i,t]
                act=a[i,t]
                y=z[i,t]
                truth=adv[t,s,act]
                err=(y-truth)**2
                sel=key[t,s]
                ok=sel&(abs(truth)>1e-4)
                assert k>0 and ok.any() and total[k-1]<=CAP<total[k]
                gg=grad(s,act,y,p,k)
                h=high[t,s]
                assert h.any()
                rows.append(dict(env=e.name,group="ordinary" if ordinary else "special",method=m,seed=seed,
                    budget=CAP,spent=total[k-1],history=fee,trunks=k,restores=rs[:k].sum(),
                    cut=cut,mass=mass,coverage=mask[i,t][sel].mean(),rate=mask[i,t].mean(),
                    key_mse=err[sel].mean(),key_sign=(y[ok]*truth[ok]>0).mean(),
                    key_grad_error=((grad(s[sel],act[sel],y[sel],p,k)-kg)**2).sum(),
                    mse=err.mean(),gradient_error=((gg-g)**2).sum(),
                    high_mse=err[h].mean(),high_coverage=mask[i,t][h].mean(),high_share=h.mean(),
                    high_sign=(y[h&(abs(truth)>1e-4)]*truth[h&(abs(truth)>1e-4)]>0).mean(),
                    fork_mse=np.nan if ordinary else err[e.iskey[s]].mean(),
                    fork_grad=np.nan if ordinary else ((gg[e.key]-g[e.key])**2).sum()))
    print(e.name,flush=True)
    return rows

if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        rows=sum(pool.map(trial,CASES),[])
    b.save(OUT/"seeds.csv",rows)
    stats=[]
    for env in dict.fromkeys(r["env"] for r in rows):
        for m in METHODS:
            part=[r for r in rows if r["env"]==env and r["method"]==m]
            assert len(part)==20
            stats.append(dict(env=env,group=part[0]["group"],method=m,n=len(part),
                              **{k:np.mean([r[k] for r in part]) for k in list(part[0])[4:]}))
    b.save(OUT/"summary.csv",stats)
