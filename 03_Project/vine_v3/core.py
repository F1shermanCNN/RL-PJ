"""V3 reuses the V2 simulator, independent random streams and optimizer settings."""
from time import perf_counter
import numpy as np
from vine_v2.core import World, History, trunk, suffix, dense, estimate, streams
from vine_v2.run import initial


def environment(name="maze", horizon=20, slip=.1, start=0):
    e = World(name, horizon, slip)
    if start:
        # Relabel the start as zero to keep trunk and DP consistent.
        assert e.free[start] and start != e.goal
        swap = np.arange(e.S)
        swap[[0, start]] = start, 0
        e.next = swap[e.next[swap]]
        e.P = e.P[swap][:, :, swap]
        e.free = e.free[swap]
    return e


def phase(rate):
    return "early" if rate < .5 else "middle" if rate < .8 else "off"


def choose(e, p, x, a, hist, rng, mode, rate):
    """No future-conditioned selection. Permute selected sites within each time for controls."""
    b, H = x.shape
    t = np.arange(H)
    live = x != e.goal
    stage = phase(rate) if mode in ("stage","combo","shuffle") else "middle"
    if stage == "off":
        return np.zeros_like(live)
    if stage == "early":
        return live & (t >= H-2)
    if mode == "stage":
        return live & (t == rng.integers(H, size=(b,1)))
    idx = (t,x,a)
    # Shrink local estimates towards past trunk success, with a small exploration prior.
    mu = (hist.wins[idx] + 4*np.clip(rate,.05,.95))/(hist.visits[idx]+4)
    z = p[t,x]
    norm2 = 1 - 2*p[idx] + (z*z).sum(-1)
    gain = .5*mu*(1-mu)*norm2
    priority = gain/(H-t)
    prob = np.clip((priority-.001)*12,0,1)
    mask = live & (rng.random(x.shape) < prob)
    # Chronological reservation by upper bound, permitting zero extra rollouts.
    ordered = mask.T
    reserve = np.cumsum(ordered*(H-t)[:,None]).reshape(H,b)
    mask &= reserve.T <= .2*b*H
    if mode in ("shuffle","cost_random"):
        ranks = np.argsort(np.argsort(np.where(live,rng.random(x.shape),2),axis=0),axis=0)
        mask = ranks < mask.sum(0)
    return mask


class Learner:
    def __init__(self, e, method, batch, seed):
        self.e, self.method, self.b = e, method, batch
        self.w = initial(e)
        self.avg, self.sq = initial(e), initial(e)
        self.hist, self.rng = History(e), streams([20261228,seed,0,18])
        self.rate = 0.
        self.steps = self.updates = self.extra = self.seconds = 0

    def hybrid(self, p):
        e, (main, loc, aux) = self.e, self.rng
        path, a = trunk(e,p,self.b,main)
        x = path[:,:-1]
        live = x != e.goal
        mask = choose(e,p,x,a,self.hist,loc,self.method,self.rate)
        r = (path[:,-1] == e.goal).astype(float)
        y = live*r[:,None]
        i,j = np.nonzero(mask)
        ret, cost = suffix(e,p,j,x[i,j],aux,a[i,j])
        y[i,j] = (r[i]+ret)/2
        if self.method != "stage":
            u,v = np.nonzero(live)
            self.hist.update(v,x[u,v],a[u,v],r[u])
        self.rate += (1-.93**(self.b/4))*(r.mean()-self.rate)
        g = (np.eye(e.A)[a]-p[np.arange(e.H),x])*y[...,None]
        return x,g,int(live.sum()+cost.sum()),int(cost.sum())

    def update(self):
        tic = perf_counter()
        p = self.e.policy(self.w)
        if self.method in ("stage","cost","combo","shuffle","cost_random"):
            x,g,steps,cost = self.hybrid(p)
        else:
            x,g,s,_,c = estimate(self.e,p,self.method,self.b,self.rng,self.hist)
            steps,cost = int(s.sum()),int(c.sum())
        grad = dense(self.e,x,g)
        self.updates += 1
        n = self.updates
        self.avg = .9*self.avg+.1*grad
        self.sq = .999*self.sq+.001*grad**2
        self.w += .08*(self.avg/(1-.9**n))/(np.sqrt(self.sq/(1-.999**n))+1e-8)
        self.seconds += perf_counter()-tic
        self.steps += steps
        self.extra += cost

    def state(self):
        return dict(steps=self.steps,updates=self.updates,seconds=self.seconds,
                    extra=self.extra,rate=self.rate,success=float(self.e.dp(self.e.policy(self.w))[0][0,0]))
