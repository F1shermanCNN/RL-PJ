import numpy as np
from vine.grid import softmax
from vine_v2.core import World, trunk, suffix, dense


class Gates:
    """Binary decisions. Each wrong turn multiplies final success chance by .55.
    State encodes (depth, number of previous mistakes); no intermediate reward.
    """
    def __init__(self, h=16):
        self.H, self.A, self.name = h, 2, f"gates{h}"
        self.S = h*(h+1)//2+2
        self.goal = self.S-1
        self.fail = self.S-2
        self.ids = [np.arange(t+1)+t*(t+1)//2 for t in range(h)]
        self.dest = np.zeros((self.S,2),int)
        self.chance = np.zeros((self.S,2))
        for t,ix in enumerate(self.ids):
            mistakes = np.arange(t+1)[:,None] + np.array([1,0])
            if t<h-1:
                self.dest[ix] = self.ids[t+1][mistakes]
            else:
                self.dest[ix] = self.fail
                self.chance[ix] = .95*.55**mistakes
        self.dest[self.goal]=self.goal
        self.dest[self.fail]=self.fail

    def move(self,x,a,u):
        return np.where(u<self.chance[x,a], self.goal, self.dest[x,a])

    def policy(self,w):
        return softmax(w)

    def dp(self,p):
        v=np.zeros((self.H+1,self.S))
        v[:,self.goal]=1
        q=np.zeros_like(p)
        d=np.zeros_like(v)
        d[0,0]=1
        for t in reversed(range(self.H)):
            ix=self.ids[t]
            q[t,ix]=self.chance[ix] if t==self.H-1 else v[t+1,self.dest[ix]]
            v[t,ix]=(p[t,ix]*q[t,ix]).sum(1)
        for t,ix in enumerate(self.ids[:-1]):
            np.add.at(d[t+1],self.dest[ix],p[t,ix]*d[t,ix,None])
        return v,q,d[:-1,:,None]*p*(q-v[:-1,:,None])


def make(name):
    if name.startswith("gates"):
        return Gates(int(name[5:]))
    return World("maze" if name in ("noisy","long") else name,
                 40 if name=="long" else 20,.3 if name=="noisy" else .1)


def frozen(e):
    # Simple fixed stochastic policy. Never use the DP oracle to choose actions.
    w=np.zeros((e.H,e.S,e.A))
    if isinstance(e,Gates):
        w[:,:,1]=np.log(4.)
    else:
        w[:,:,[1,2]]=.65
    return e.policy(w)


class Batch:
    def __init__(self,e,p,b,rng):
        self.e,self.p,self.b=e,p,b
        path,self.a=trunk(e,p,b,rng)
        self.x=path[:,:-1]
        self.r=(path[:,-1]==e.goal).astype(float)
        self.live=self.x!=e.goal
        self.t=np.arange(e.H)
        self.idx=(self.t,self.x)
        self.score=np.eye(e.A)[self.a]-p[self.idx]
        self.base=self.live.sum(1)

    def truth(self,dp):
        v,q,_=dp
        return (q[self.t,self.x,self.a]-v[self.idx])*self.live

    def gradient(self,z):
        return dense(self.e,self.x,self.score*(z*self.live)[...,None])

    def sample(self,sites,k,rng,fixed=False):
        # For each selected position produce K independent completions.
        i,j=np.nonzero(sites & self.live)
        ss=np.repeat(self.x[i,j],k)
        act=np.repeat(self.a[i,j],k) if fixed else None
        rewards,steps=suffix(self.e,self.p,np.repeat(j,k),ss,rng,act)
        return i,j,rewards.reshape(len(i),k),steps.reshape(len(i),k)

    def full(self,k,rng,fixed=False):
        i,j,r,c=self.sample(self.live,k,rng,fixed)
        y=np.zeros_like(self.a,float)
        y[i,j]=r.mean(1)
        return y,np.bincount(i,weights=c.sum(1),minlength=self.b)

    def nested(self,m,k,rng):
        i,t=np.nonzero(self.live)
        _,r,c=groups(self.e,self.p,t,self.x[i,t],m,k,rng)
        v=np.ones_like(self.a,float)
        v[i,t]=r.mean((1,2))
        return v,np.bincount(i,weights=c.sum((1,2)),minlength=self.b)

    def delta(self,v):
        return np.diff(np.column_stack([v,self.r]),axis=1)*self.live


def groups(e,p,t,x,m,k,rng):
    """M iid first actions per state, then K fresh transitions and suffixes per draw."""
    cum=p[t,x].cumsum(1)
    a=(rng.random((len(t),m,1))>=cum[:,None,:-1]).sum(2)
    r,c=suffix(e,p,np.repeat(t,m*k),np.repeat(x,m*k),rng,np.repeat(a.ravel(),k))
    return a,r.reshape(len(t),m,k),c.reshape(len(t),m,k)
