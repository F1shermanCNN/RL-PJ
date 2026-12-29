"""Exact initial-policy MSE via the first two moments of the GAE lambda return.
Condition on the 20 actually sampled baseline tables; integrate over all paths.
No re-training. Writes to the separate paired output folder.
"""
from .run import *
folder=ROOT/'results'/'standard_paired'
rows=[]
for i in range(14):
    job=Job(i,9101)
    e=job.e
    p=e.prior
    v=np.stack([Job(i,s).v for s in range(9101,9121)])
    H,S,A=e.H,e.S,p.shape[1]
    def slip(z):
        noise=(np.roll(z,1,-1)+np.roll(z,-1,-1))*.5 if i<4 else z.mean(-1,keepdims=True)
        return z*(1-e.slip)+e.slip*noise
    visit=np.zeros((H+1,S))
    visit[0,e.start]=1
    w=slip(p)
    for t in range(H):
        visit[t+1]=np.bincount(e.nxt.ravel(),weights=(visit[t,:,None]*w).ravel(),minlength=S)
        visit[t+1,e.term]=0
    V,Q,_=e.dp(e.pt if i<4 else p)
    # W_t = v_t + lambda * A_GAE(t). At terminal boundaries the target is binary.
    first=np.zeros_like(v); second=np.zeros_like(v)
    first[:,~e.term]=v[:,~e.term];second=first**2
    # Timeout has zero return, regardless of the value table.
    first[:]=0;second[:]=0
    mass=eligible=0.
    err=np.zeros((3,len(v)))
    for t in reversed(range(H)):
        first[:,e.term]=second[:,e.term]=e.pay[e.term]
        u=slip(first[:,e.nxt]);u2=slip(second[:,e.nxt])
        weight=visit[t,:,None]*p*job.high[t,:,None]
        branch=e.fork[:,None] & (H-t<=32)
        mass+=weight.sum();eligible+=(weight*branch).sum()
        shift=v[:,:,None]+job.adv[t]
        eg=u2-2*u*shift+shift**2
        eq=Q[t]*(1-Q[t])/5+(V[t]-v)[:,:,None]**2
        err[0]+=(eg*weight).sum((1,2))
        err[1]+=((eg+.125*branch*(eq-eg))*weight).sum((1,2))
        err[2]+=((eq-eg)*weight*branch).sum((1,2))
        m=(p*u).sum(-1)
        first=.05*v+.95*m
        second=.05**2*v**2+2*.05*.95*v*m+.95**2*(p*u2).sum(-1)
    eg,eh,change=err.mean(1)/mass
    assert abs(eh-eg-.125*change)<1e-10
    rows.append(dict(env=e.name,GAE=eg,GAE_Q=eh,improvement_pct=(1-eh/eg)*100,
                     eligible=eligible/mass,trigger_share=.125*eligible/mass))
    print(e.name,round(eg,6),round(eh,6),round((1-eh/eg)*100,3),round(eligible/mass,3))
assert not (folder/'exact.csv').exists()
save(folder/'exact.csv',rows)
