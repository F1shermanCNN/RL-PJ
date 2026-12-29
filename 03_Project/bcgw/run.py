from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from vine_v2.run import save
from bcgw.world import Grid,paths,simulate

MAPS=[(l,1,False) for l in (0,10,20,40,80)]+[(20,n,True) for n in (1,2,4,8,16)]
BUDGETS=(30000,120000,480000)
MODES=("RF_BL","TD","GAE","Structural","Random","All","Oracle")
SEEDS=range(6401,6411)


def fit(total,cap):
    return np.searchsorted(total,cap,side="right")


def history(e,p,cap,seed):
    x,a,r=paths(e,p,int(cap/e.short)+2,np.random.default_rng([seed,1]))
    live=~e.term[x]
    costs=live.sum(1).cumsum()
    n=fit(costs,cap)
    i,t=np.nonzero(live[:n])
    s=x[i,t]
    counts=np.bincount(s,minlength=e.S)
    wins=np.bincount(s,weights=r[i],minlength=e.S)
    v=(wins+r[:n].mean())/(counts+1)
    v[e.term]=0
    prob=np.divide(np.bincount(t,weights=e.fork[s],minlength=e.H),
                   np.maximum(1,np.bincount(t,minlength=e.H)))
    return v,prob,costs[n-1],counts


def signals(e,p,x,a,r,v,prob,method,rng):
    live=~e.term[x]
    z=(r[:,None]-v[x])*live
    cost=live.sum(1)
    resets=np.zeros(len(x),int)
    mask=np.zeros_like(live)
    if method in ("TD","GAE"):
        nextv=np.column_stack([v[x[:,1:]],np.zeros(len(x))])
        next_live=np.column_stack([live[:,1:],np.zeros(len(x),bool)])
        z=(np.where(next_live,nextv,r[:,None])-v[x])*live
        if method=="GAE":
            for t in range(e.H-2,-1,-1):
                z[:,t]+=.95*z[:,t+1]
    elif method!="RF_BL":
        window=np.arange(e.H)>=e.H-32
        if method=="Structural":
            mask=live & e.fork[x] & window
        elif method=="Random":
            mask=live & (rng.random(x.shape)<prob) & window
        elif method=="Oracle":
            mask=live & e.iskey[x]
        elif method=="All":
            mask=live.copy()
        else:
            raise ValueError(method)
        i,t,q,c=simulate(e,p,x,a,mask,rng)
        z[i,t]=(.2*r[i]+.8*q)-v[x[i,t]]
        np.add.at(cost,i,c)
        resets=4*mask.sum(1)
    return z,cost,resets,mask


def gradient(e,p,x,a,z):
    flat=np.bincount((4*x+a).ravel(),weights=z.ravel(),minlength=e.S*4).reshape(e.S,4)
    return (flat-p*flat.sum(1,keepdims=True))/len(x)


def scores(e,p,dp,x,a,r,z,mask):
    v,q,g=dp
    live=~e.term[x]
    i,t=np.nonzero(live)
    s=x[i,t]
    adv=q[t,s,a[i,t]]-v[t,s]
    w=z[i,t]
    key=e.iskey[s]
    valid=abs(adv)>1e-4
    grad=gradient(e,p,x,a,z)
    # Equal lane weight for choosing the higher-probability terminal.
    side=np.where(np.arange(e.lanes)%2==0,1,2)
    diff=grad[e.key,side]-grad[e.key,3-side]
    def avg(arr,sel):
        return arr[sel].mean() if sel.any() else np.nan
    err=(w-adv)**2
    wrong=live.copy()
    wrong[:]=False
    wrong[i,t]=adv<-.0001
    truth=np.full(x.shape,np.inf)
    truth[i,t]=adv
    target=(truth==truth.min(1)[:,None])&wrong
    cohort=(r==0)&(target.sum(1)==1)
    mins=np.where(live,z,np.inf).min(1)
    tie=(z==mins[:,None])&live
    hit=(target&tie).sum(1)/tie.sum(1)*(mins<0)
    return dict(key_mse=avg(err,key),key_sign=avg(w*adv>0,key&valid),
                key_grad_error=((grad[e.key]-g[e.key])**2).sum(),
                direction=(diff>0).mean(),unseen=(diff==0).mean(),
                key_visits=int(key.sum()),key_coverage=avg(mask[i,t],key),
                mse=err.mean(),gradient_error=((grad-g)**2).sum(),
                rescue=avg(w>0,(adv>.0001)&(r[i]==0)),locate=avg(hit,cohort))


def frozen(e,seed,cap,dp):
    p=e.prior
    v,prob,fee,counts=history(e,p,cap//5,seed)
    x,a,r=paths(e,p,int(cap/e.short)+2,np.random.default_rng([seed,2,cap]))
    for m in MODES:
        n=len(x) if m!="All" else min(len(x),int(cap/(1.6*e.short**2))+8)
        z,cost,rs,mask=signals(e,p,x[:n],a[:n],r[:n],v,prob,m,np.random.default_rng([seed,3,cap]))
        for reset in ((0,1,5,10,20) if cap==120000 else (0,)):
            total=np.cumsum(cost+reset*rs)+fee
            k=fit(total,cap)
            assert k<n
            if k==0:
                continue
            yield dict(env=e.name,seed=seed,budget=cap,method=m,restore=reset,
                       spent=total[k-1],trunks=k,restores=rs[:k].sum(),history=fee,
                       prior_visits=counts[e.key].mean(),success=dp[0][0,e.start],
                       **scores(e,p,dp,x[:k],a[:k],r[:k],z[:k],mask[:k]))


def training(e,seed,method,cap=120000):
    from vine.grid import softmax
    w=np.log(e.prior)
    p=softmax(w)
    v,prob,steps,visits=history(e,p,cap//5,seed)
    main=np.random.default_rng([seed,60])
    aux=np.random.default_rng([seed,61])
    u=0
    while True:
        x,a,r=paths(e,p,8,main)
        z,cost,rs,mask=signals(e,p,x,a,r,v,prob,method,aux)
        k=fit(cost.cumsum(),cap-steps)
        if not k:
            break
        x,a,r,z=x[:k],a[:k],r[:k],z[:k]
        steps+=cost[:k].sum()
        g=gradient(e,p,x,a,z)
        w+=.3*g
        p=softmax(w)
        i,t=np.nonzero(~e.term[x])
        s=x[i,t]
        count=np.bincount(s,minlength=e.S)
        wins=np.bincount(s,weights=r[i],minlength=e.S)
        v=(v*(visits+1)+wins)/(visits+1+count)
        visits+=count
        u+=1
        if k<8:
            break
    return dict(env=e.name,seed=seed,method=method,steps=steps,updates=u,
                success=e.dp(p)[0][0,e.start],safe=p[e.key,np.where(np.arange(e.lanes)%2==0,1,2)].mean())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--tag",default="")
    args=parser.parse_args()
    start=perf_counter()
    root=Path("results_bcgw")/(("pilot" if args.pilot else "standard")+args.tag)
    root.mkdir(parents=True,exist_ok=False)
    for l,d,match,diff in [(*x,"medium") for x in MAPS]+[(l,d,m,h) for l,d,m in [(80,1,False),(20,16,True)] for h in ("hard","easy")]:
        e=Grid(l,d,match,dict(medium=(.8,.4),hard=(.6,.5),easy=(.9,.1))[diff])
        if diff!="medium":
            e.name+="_"+diff
        dp=e.dp(e.prior)
        rows=[]
        tr=[]
        for seed in ([6400] if args.pilot else SEEDS):
            for cap in BUDGETS:
                rows.extend(frozen(e,seed,cap,dp))
            if diff=="medium" and (l in (0,80) or match and d in (1,16)):
                for method in MODES:
                    tr.append(training(e,seed,method))
        save(root/(e.name+".csv"),rows)
        if tr:
            save(root/(e.name+"_train.csv"),tr)
        print(e.name,e.short,e.S,round(dp[0][0,e.start],3),round(perf_counter()-start,2),flush=True)
