from time import perf_counter
import numpy as np
from .tasks import Batch, groups, frozen, Gates
from .metrics import evaluate,average


def stream(seed,*args):
    return np.random.default_rng([seed,404,*args])


def scan(e,seed,n,max_b):
    p=frozen(e)
    v,q,_=e.dp(p)
    b=Batch(e,p,n,stream(seed,1))
    # One live position per frozen trunk; same positions for every M,K.
    t=stream(seed,2).integers(b.base)
    x=b.x[np.arange(n),t]
    probs=p[t,x]
    qa=q[t,x]
    va=v[t,x]
    u=(probs*(qa-va[:,None])**2).sum(1)
    w=(probs*qa*(1-qa)).sum(1)
    target=probs*(qa-va[:,None])
    score=np.eye(e.A)[None,:,:]-probs[:,None,:]
    norm=(score**2).sum(2)
    ug=(probs*norm*qa**2).sum(1)-(target**2).sum(1)
    wg=(probs*norm*qa*(1-qa)).sum(1)
    # Equal first-action samples across budgets by reusing the first K repetitions.
    for m in (1,2,4,8,16,32,64):
        if m>max_b:
            break
        tic=perf_counter()
        a,r,c=groups(e,p,t,x,m,max_b//m,stream(seed,3,m))
        sec=perf_counter()-tic
        g=np.eye(e.A)[a]-probs[:,None,:]
        for k in (1,2,4,8,16,32,64):
            budget=m*k
            if budget<4 or budget>max_b:
                continue
            y=r[:,:,:k].mean(2)
            vh=y.mean(1)
            gh=(g*y[:,:,None]).mean(1)
            yield dict(budget=budget,m=m,k=k,value_mae=np.abs(vh-va).mean(),
                       value_mse=np.mean((vh-va)**2),expected_v=(u/m+w/budget).mean(),
                       grad_mse=np.square(gh-target).sum(1).mean(),
                       expected_g=(ug/m+wg/budget).mean(),action_var=u.mean(),
                       suffix_var=w.mean(),distinct=np.any(a[:,:,None]==np.arange(e.A),axis=1).sum(1).mean(),
                       steps=c[:,:,:k].sum()/n,bank_ms=sec*1000)


def baseline(b):
    visits=np.zeros((b.e.H,b.e.S))
    wins=np.zeros_like(visits)
    i,j=np.nonzero(b.live)
    np.add.at(visits,(j,b.x[i,j]),1)
    np.add.at(wins,(j,b.x[i,j]),b.r[i])
    return (wins+b.r.mean())/(visits+1)


def credit(e,seed,n,cap):
    p=frozen(e)
    dp=e.dp(p)
    b=Batch(e,p,n,stream(seed,10))
    past=Batch(e,p,n,stream(seed,11))
    bl=baseline(past)[b.idx]
    true=b.truth(dp)
    zeros=np.zeros(n)
    ret=b.r[:,None]*b.live
    def record(method,z,extra,m=0,k=0,qk=0,v=None):
        return dict(method=method,m=m,k=k,qk=qk,
                    value_mae=average(np.abs(v-dp[0][b.idx]),b.live) if v is not None else np.nan,
                    **evaluate(b,true,z,extra,dp,cap))
    yield record("RF",ret,zeros)
    yield record("RF_BL",ret-bl,zeros,v=bl)
    yield record("RF_exactV",ret-dp[0][b.idx],zeros)
    yield record("oracle_A",true,zeros)
    for k in (1,4,8):
        q,c=b.full(k,stream(seed,12,k),True)
        yield record("Q",q,c,qk=k)
        yield record("Q_BL",q-bl,c,qk=k,v=bl)
        yield record("Q_exactV",q-dp[0][b.idx],c,qk=k)
        if k==4:
            q4,c4=q,c
    for m,k in ((1,1),(4,1),(8,1),(4,2),(2,4),(1,8),(16,1)):
        v,c=b.nested(m,k,stream(seed,13,m,k))
        yield record("DeltaV",b.delta(v),c,m,k,v=v)
        yield record("QminusV",q4-v,c+c4,m,k,4,v)
    # Exact values with a sampled next state: transition noise remains.
    yield record("Delta_exactV",b.delta(dp[0][b.idx]),zeros)


METHODS=[("RF",0,0),("RF_BL",0,0),("Q_BL",0,4),("QminusV",4,1),
         ("DeltaV",8,1),("DeltaV",4,2),("DeltaV",2,4),("DeltaV",1,8)]


def train(e,seed,method,m,k,limit,updates,batch=4):
    main,aux,other=[stream(seed,20,i) for i in range(3)]
    w=np.zeros((e.H,e.S,e.A))
    # Shared initial frozen-policy distribution only for diagnostics, train from uniform.
    avg=np.zeros_like(w)
    sq=np.zeros_like(w)
    visits=np.zeros(w.shape[:2])
    wins=np.zeros_like(visits)
    elapsed=0.
    steps=u=0
    def checkpoint():
        return dict(updates=u,steps=steps,seconds=elapsed,success=e.dp(e.policy(w))[0][0,0])
    rows=[checkpoint()]
    while steps<=limit or u<updates:
        tic=perf_counter()
        b=Batch(e,e.policy(w),batch,main)
        cost=b.base.sum()
        z=b.r[:,None]*b.live
        if method in ("RF_BL","Q_BL"):
            idx=b.idx
            bl=wins[idx]/(visits[idx]+1)
            if method=="Q_BL":
                z,c=b.full(k,aux,True)
                cost+=c.sum()
            z=z-bl
            i,j=np.nonzero(b.live)
            np.add.at(visits,(j,b.x[i,j]),1)
            np.add.at(wins,(j,b.x[i,j]),b.r[i])
        if method in ("DeltaV","QminusV"):
            v,c=b.nested(m,k,aux)
            cost+=c.sum()
            if method=="DeltaV":
                z=b.delta(v)
            else:
                q,c=b.full(4,other,True)
                cost+=c.sum()
                z=q-v
        g=b.gradient(z)
        u+=1
        avg=.9*avg+.1*g
        sq=.999*sq+.001*g*g
        w+=.08*(avg/(1-.9**u))/(np.sqrt(sq/(1-.999**u))+1e-8)
        steps+=int(cost)
        elapsed+=perf_counter()-tic
        rows.append(checkpoint())
    return rows
