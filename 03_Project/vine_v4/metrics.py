import numpy as np
from .tasks import Gates


def average(z,mask):
    return float(z[mask].mean()) if np.any(mask) else np.nan


def evaluate(b,truth,z,extra,dp,cap):
    z=z*b.live
    e=b.e
    err=(z-truth)**2
    valid=b.live & (np.abs(truth)>1e-4)
    prod=z*truth
    fail=(b.r==0)[:,None]
    neg=valid & (truth<0)
    pos=valid & (truth>0)
    # Pinpoint an erroneous decision only when there is a unique true worst negative.
    worst=np.where(neg,truth,np.inf).min(1)
    target=neg & np.isclose(truth,worst[:,None],atol=1e-10,rtol=0)
    cohort=fail[:,0] & (target.sum(1)==1)
    if isinstance(e,Gates):
        cohort &= (b.a==0).sum(1)==1
    minima=np.where(b.live,z,np.inf).min(1)
    tie=b.live & (z==minima[:,None])
    hit=(target & tie).sum(1)/tie.sum(1)
    locate=hit*(minima<0)
    # A fixed step cap buys as many whole independent trunks as fit.
    steps=b.base+extra
    n=int(np.searchsorted(np.cumsum(steps),cap,side="right"))
    grad=b.gradient(z)
    true=dp[2]
    denom=np.linalg.norm(grad)*np.linalg.norm(true)
    if 0<n<b.b:
        from vine_v2.core import dense
        limited=dense(e,b.x[:n],b.score[:n]*z[:n,:,None])
        grad_error=float(np.square(limited-true).sum())
    else:
        grad_error=np.nan
    g2=(b.score**2).sum(2)*z**2
    var=(g2.sum()-b.b*(grad**2).sum())/(b.b-1)
    return dict(mse=average(err,b.live),mae=average(abs(z-truth),b.live),sign=average(prod>0,valid),
                wrong=average(prod<0,valid),zero=average(z==0,valid),
                rescue=average(z>0,fail & pos),false_reward=average(z>0,~fail & neg),
                locate=average(locate,cohort),eligible=int(cohort.sum()),
                loc_credit=locate[cohort].sum(),valid=int(valid.sum()),
                grad_var=var,cosine=float((grad*true).sum()/denom) if denom else np.nan,
                cost=steps.mean(),extra=extra.mean(),cap=cap,cap_n=n,cap_grad_error=grad_error)
