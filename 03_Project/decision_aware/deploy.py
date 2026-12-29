"""Evaluate a one-time intervention, using no optimal action or Q to choose the point."""
from .train import config
from .core import *
def test(j,d,m):
    e=j.e;A=j.A
    s,a,t=d[:,:3].astype(int).T
    ix=(t*j.S+s)*A+a
    n=np.bincount(ix,minlength=e.H*j.S*A).reshape(e.H,j.S,A)
    total=np.bincount(ix,d[:,5],minlength=n.size).reshape(n.shape)
    score=np.where(n>0,total/np.maximum(n,1),-np.inf)
    mask=np.isclose(score,score.max(2,keepdims=True),atol=1e-10,rtol=0.)
    pi=mask/mask.sum(2,keepdims=True)
    seen=n.sum(2)>0
    pi[~seen]=np.broadcast_to(j.p,n.shape)[~seen]
    scoreG=np.sum(pi*j.Q,axis=-1)
    correct=np.sum(pi*(j.Q>=j.Q.max(-1,keepdims=True)-1e-10),axis=-1)
    def first(eligible):
        # On the first eligible state, use recommended action once, then follow the base policy.
        delta=np.zeros(e.S)
        for k in reversed(range(e.H)):
            delta=(j.trans(j.p)*delta[e.nxt]).sum(1)
            delta[e.term]=0
            if e.H-k<=j.limit:
                delta[eligible]=scoreG[k,eligible]-j.V[k,eligible]
        return delta[e.start]
    fork=e.iskey if j.group=='special' else e.fork
    return dict(group=j.group,env=j.name,seed=j.seed,method=m,base=j.base,
          gain_first=first(e.fork),gain_fork=first(fork),acc=j.kw@correct[j.key],
          regret=j.kw@(j.opt-scoreG[j.key]))
def run(dest,jobs,seeds):
    out=dest/'deploy';out.mkdir()
    rows=[];tic=time.perf_counter()
    for i,weak in jobs:
        for seed in seeds:
            j=Job(i,seed,weak)
            for method in ['GAE','Random','Disagree','DA','DA_fresh','Pre','P125','Margin','Impact']:
                _,d=j.run(method.split('_')[0],1,fresh='fresh' in method)
                rows.append(test(j,d,method))
        print(i,round(time.perf_counter()-tic,1),flush=True)
    save(out/'results.csv',rows)
    (out/'seconds.txt').write_text(str(time.perf_counter()-tic))
if __name__=='__main__':run(*config())

