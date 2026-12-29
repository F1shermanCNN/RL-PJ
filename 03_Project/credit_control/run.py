"""Frozen terminal-credit estimators. No policy optimization."""
import argparse
import copy
from pathlib import Path
from statistics import mean
import numpy as np
from vine_v4.tasks import make, frozen, Batch
from vine_v4.experiment import baseline,stream
from vine_v4.metrics import evaluate
from vine_v2.run import save

ENVS=["gates8","gates16","maze","holdout","noisy","long"]
CAP=120000
HIST=12000
SEEDS=range(5301,5311)


def first(b,n):
    z=copy.copy(b)
    z.b=n
    for k in ("a","x","r","live","base","score"):
        setattr(z,k,getattr(b,k)[:n])
    z.idx=(z.t,z.x)
    return z


def fit_count(cost,cap):
    return int(np.searchsorted(np.cumsum(cost),cap,side="right"))


def gae(td,lam):
    z=td.copy()
    for j in range(z.shape[1]-2,-1,-1):
        z[:,j]+=lam*z[:,j+1]
    return z


def pooled(b):
    # Twofold out-of-sample MC prediction with one state-value pseudo-observation.
    z=np.zeros_like(b.a,float)
    for fold in (0,1):
        ii,jj=np.nonzero(b.live)
        mask=ii%2!=fold
        i,j=ii[mask],jj[mask]
        count=np.zeros_like(b.p)
        wins=np.zeros_like(b.p)
        ix=(j,b.x[i,j],b.a[i,j])
        np.add.at(count,ix,1)
        np.add.at(wins,ix,b.r[i])
        prior=(wins.sum(2)+b.r[1-fold::2].mean())/(1+count.sum(2))
        q=(wins+prior[...,None])/(count+1)
        v=(b.p*q).sum(2)
        i,j=ii[~mask],jj[~mask]
        z[i,j]=q[j,b.x[i,j],b.a[i,j]]-v[j,b.x[i,j]]
    return z


def experiment(name,seed):
    e=make(name)
    p=frozen(e)
    dp=e.dp(p)
    past=Batch(e,p,2*HIST//e.H+10,stream(seed,41))
    nh=fit_count(past.base,HIST)
    assert nh<past.b
    hist=first(past,nh)
    fee=int(hist.base.sum())
    all_b=Batch(e,p,2*CAP//e.H+10,stream(seed,42))
    nr=fit_count(all_b.base,CAP)
    assert nr<all_b.b
    n=fit_count(all_b.base,CAP-fee)
    b=first(all_b,n)
    values=baseline(hist)[b.idx]
    td=b.delta(np.where(b.live,values,1.))
    ret=b.r[:,None]*b.live
    zero=np.zeros(n)
    methods={"RF":(first(all_b,nr),all_b.r[:nr,None]*all_b.live[:nr],np.zeros(nr),0),
             "RF_BL":(b,ret-values*b.live,zero,fee),
             "TD0":(b,td,zero,fee),
             "GAE95":(b,gae(td,.95),zero,fee),
             "GAE50":(b,gae(td,.5),zero,fee),
             "MC_QV":(first(all_b,nr),pooled(first(all_b,nr)),np.zeros(nr),0)}
    np.testing.assert_allclose(gae(td,1),methods["RF_BL"][1],atol=1e-12)
    # Only generate enough branch groups to cross the step ceiling.
    for method in ["VineQ4","VineDelta4"]:
        size=min(n, int(3*CAP/(2*e.H**2))+64)
        while True:
            small=first(b,size)
            if method=="VineQ4":
                q,c=small.full(4,stream(seed,43),True)
                z=(q-values[:size])*small.live
                charge=fee
            else:
                v,c=small.nested(4,1,stream(seed,44))
                z=small.delta(v)
                charge=0
            count=fit_count(small.base+c,CAP-charge)
            if count<size:
                break
            assert size<n
            size=min(n,size*2)
        methods[method]=(first(small,count),z[:count],c[:count],charge)
    common=min(x.b for x,_,_,_ in methods.values())
    assert common>1
    for m,(batch,z,extra,setup) in methods.items():
        cost=int(batch.base.sum()+extra.sum()+setup)
        assert cost<=CAP
        for view,count in (("paired",common),("budget",batch.b)):
            g=first(batch,count)
            truth=g.truth(dp)
            weights=z[:count]
            out=evaluate(g,truth,weights,extra[:count],dp,0)
            for k in ("cap","cap_n","cap_grad_error","cost","extra"):
                del out[k]
            out["gradient_error"]=np.square(g.gradient(weights)-dp[2]).sum()
            for j,ix in enumerate(np.array_split(np.arange(e.H),3)):
                out[f"mse_{j}"]=np.mean(((weights-truth)[:,ix]**2)[g.live[:,ix]])
            yield dict(env=name,seed=seed,method=m,view=view,trunks=count,
                       total=cost,history=setup,branch=int(extra.sum()),**out)


def fork(seed):
    # Equal cost at a forced junction. Uniform policy, 0.7 vs 0.3 terminal odds.
    rng=stream(seed,50)
    for prefix in (0,10,40,80):
        for method in ("RF","RF_const","Vine_const"):
            vine=method=="Vine_const"
            n=(360-prefix)//5 if vine else 360//(prefix+5)
            a=rng.random((5000,n))<.5
            r=rng.random(a.shape)<np.where(a,.7,.3)
            est=((a-.5)*(r.astype(float)-(0 if method=="RF" else .5))).mean(1)
            yield dict(seed=seed,prefix=prefix,method=method,samples=n,
                       spent=n*5+(prefix if vine else n*prefix),
                       grad_mse=np.mean((est-.1)**2),correct=np.mean(est>0),
                       reversed=np.mean(est<0),silent=np.mean(est==0))


def summarize(rows,keys):
    groups={}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for key,rs in groups.items():
        out=dict(zip(keys,key))
        for k in rs[0]:
            if k in keys or k=="seed":
                continue
            v=np.array([r[k] for r in rs])
            out[k]=np.nanmean(v) if np.isfinite(v).any() else np.nan
        if "loc_credit" in out:
            out["locate"]=out["loc_credit"]/out["eligible"] if out["eligible"] else np.nan
        yield out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tag",default="")
    dest=Path("results_credit")/("terminal"+parser.parse_args().tag)
    dest.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        for name in ENVS:
            rows.extend(experiment(name,seed))
        print(seed,flush=True)
    f=[x for s in SEEDS for x in fork(s)]
    save(dest/"fork.csv",f)
    save(dest/"fork_mean.csv",list(summarize(f,["prefix","method"])))
    save(dest/"seeds.csv",rows)
    save(dest/"mean.csv",list(summarize(rows,["env","view","method"])))
