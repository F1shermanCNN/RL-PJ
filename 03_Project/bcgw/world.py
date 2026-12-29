"""Branching Corridor GridWorld: static, fully observable four-neighbour grid."""
from collections import deque
import numpy as np

DIR=((1,0),(0,-1),(0,1),(-1,0))


class Grid:
    def __init__(self,L=20,lanes=1,match=False,odds=(.8,.4),slip=.03):
        depth=lanes.bit_length()-1
        assert 2**depth==lanes and depth<=4
        self.L,self.lanes,self.odds,self.slip=L,lanes,odds,slip
        self.name=f"L{L}_N{lanes}"+("_matched" if match else "")
        cells=set()
        def line(x,y,u,v):
            assert x==u or y==v
            for i in range(min(x,u),max(x,u)+1):
                for j in range(min(y,v),max(y,v)+1):
                    cells.add((i,j))
        # Dead end, longer rejoining path, adjustable trunk.
        gap=4*(lanes-1)+4*depth
        x=16+L+(76-gap if match else 0)
        line(0,0,x,0)
        line(3,0,3,-3)
        line(7,0,7,3)
        line(7,3,11,3)
        line(11,3,11,0)
        ys=[0]
        for j in reversed(range(depth)):
            dy=4*2**j
            for y in ys:
                line(x,y-dy,x,y+dy)
            ys=[y+a*dy for y in ys for a in (-1,1)]
            for y in ys:
                line(x,y,x+4,y)
            x+=4
        ends={}
        for i,y in enumerate(ys):
            line(x,y-2,x,y+2)
            for k,s in enumerate((-1,1)):
                line(x,y+s*2,x+2,y+s*2)
                ends[x+2,y+s*2]=odds[(i+k)%2]
        self.xy=sorted(cells)
        ids={z:i for i,z in enumerate(self.xy)}
        self.S=len(cells)
        self.key=np.array([ids[x,y] for y in ys])
        self.iskey=np.isin(np.arange(self.S),self.key)
        self.start=ids[0,0]
        self.pay=np.array([ends.get(z,-1) for z in self.xy])
        self.term=self.pay>=0
        self.nxt=np.array([[ids.get((i+dx,j+dy),s) for dx,dy in DIR] for s,(i,j) in enumerate(self.xy)])
        self.fork=(self.nxt!=np.arange(self.S)[:,None]).sum(1)>=3
        dist=np.full(self.S,10000)
        q=deque(np.where(self.term)[0])
        dist[self.term]=0
        while q:
            s=q.popleft()
            for v in self.nxt[s]:
                if dist[v]>dist[s]+1:
                    dist[v]=dist[s]+1
                    q.append(v)
        assert max(dist)<10000 and all(dist[self.key]==4)
        self.short=int(dist[self.start])
        self.H=self.short+20
        # Navigation prior knows geometry and terminal locations only, never payoff.
        best=dist[self.nxt]<dist[:,None]
        self.prior=.96*best/np.maximum(best.sum(1,keepdims=True),1)+.01
        self.prior[self.term]=.25
        self.nxt[self.term]=np.where(self.term)[0][:,None]

    def dp(self,p):
        v=np.zeros((self.H+1,self.S))
        q=np.zeros((self.H,self.S,4))
        d=np.zeros_like(v)
        d[0,self.start]=1
        trans=(1-self.slip)*p+self.slip/4
        for t in reversed(range(self.H)):
            y=self.nxt
            a=np.where(self.term[y],self.pay[y],v[t+1,y])
            q[t]=(1-self.slip)*a+self.slip*a.mean(1,keepdims=True)
            q[t,self.term]=0
            v[t]=(p*q[t]).sum(1)
        for t in range(self.H):
            d[t+1]=np.bincount(self.nxt.ravel(),weights=(d[t,:,None]*trans).ravel(),minlength=self.S)
            d[t+1,self.term]=0
        g=(d[:-1,:,None]*p*(q-v[:-1,:,None])).sum(0)
        return v,q,g


def move(e,s,a,rng):
    u=rng.random(len(s))
    return e.nxt[s,np.where(u<e.slip,(4*u/e.slip).astype(int) if e.slip else 0,a)]


def paths(e,p,n,rng):
    cum=p.cumsum(1)
    x=np.empty((n,e.H+1),int)
    a=np.empty((n,e.H),int)
    x[:,0]=e.start
    for j in range(e.H):
        s=x[:,j]
        a[:,j]=(rng.random((n,1))>=cum[s,:3]).sum(1)
        x[:,j+1]=move(e,s,a[:,j],rng)
    r=(rng.random(n)<e.pay[x[:,-1]]).astype(float)
    return x[:,:-1],a,r


def simulate(e,p,x,a,mask,rng,k=4):
    i,t=np.nonzero(mask)
    s=np.repeat(x[i,t],k)
    rem=np.repeat(e.H-t,k)
    u=np.repeat(a[i,t],k)
    steps=np.zeros_like(s)
    cum=p.cumsum(1)
    for j in range(int(rem.max(initial=0))):
        ix=np.where((~e.term[s])&(rem>j))[0]
        if not len(ix):
            break
        y=s[ix]
        act=u[ix] if j==0 else (rng.random((len(ix),1))>=cum[y,:3]).sum(1)
        s[ix]=move(e,y,act,rng)
        steps[ix]+=1
    return i,t,(rng.random(len(s))<e.pay[s]).reshape(-1,k).mean(1),steps.reshape(-1,k).sum(1)
