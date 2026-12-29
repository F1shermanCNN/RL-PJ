"""One controlled decision: a corridor, a binary fork, forced suffix, final coin."""
import numpy as np


def local(seed,n,old):
    rng=np.random.default_rng([seed,401])
    for gap in (.1,.2,.4,.6):
        # Centered at .5; uniform policy. Condition on each first action.
        p,q=.5+gap/2,.5-gap/2
        good=rng.random((n,32))<p
        bad=rng.random((n,32))<q
        for k in (1,2,4,8,16,32):
            x,y=good[:,:k].mean(1),bad[:,:k].mean(1)
            # Fixed good action: score of good-action logit = .5.
            yield dict(seed=seed,gap=gap,k=k,good_q=p,bad_q=q,
                       correct=np.mean(x>y),tie=np.mean(x==y),reversed=np.mean(x<y),
                       grad_var=np.var(.5*x,ddof=1),expected_var=.25*p*(1-p)/k,
                       wrong_sign=np.mean(x<.5),silent=np.mean(x==.5),
                       good_fail=np.mean(x==0),bad_success=np.mean(y>0))


def prefix():
    for l in (0,5,10,20,40,80):
        for d in (2,5,10,20):
            for k in (1,2,4,8,16,32):
                # K paired draws per action; both arms sampled after one shared prefix.
                independent=2*k*(l+d)
                vine=l+2*k*d
                yield dict(prefix=l,suffix=d,k_per_action=k,independent=independent,
                           vine=vine,saving=1-vine/independent)


def original(seed,n):
    rng=np.random.default_rng([seed,402])
    for b in (8,16,32,64):
        for k in (1,2,4,8,16,32,64):
            if k>b:
                continue
            m=b//k
            probs=np.where(rng.random((n,m))<.5,.7,.3)
            v=rng.binomial(k,probs).sum(1)/b
            yield dict(seed=seed,budget=b,m_action=m,k=k,mse=np.mean((v-.5)**2),
                       theoretical=.04/m+.21/b)
