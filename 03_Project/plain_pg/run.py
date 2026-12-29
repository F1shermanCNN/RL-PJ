"""Run from project root: python -m plain_pg.run"""
import argparse,csv,ctypes as ct,json,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bcgw.compare import setup,CASES,b,paths

ROOT=Path(__file__).resolve().parent
fn=ct.CDLL(str(ROOT/'engine.dll')).train
fn.argtypes=[ct.c_void_p]*11
fn.restype=ct.c_int
HEADER='steps base trunks ms success hits sse valid correct all_sse clipped checks batches'.split()
METHODS=[('RF_BL',0,0.),('GAE',2,0.),('Dense',1,1.),('Sparse',1,.125),('GAE_Q',6,.125)]
TIME=5.
CAP=120000
def save(file,rows):
    with file.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

class Job:
    def __init__(self,idx,seed):
        self.idx,self.seed=idx,seed
        self.ord=idx<4
        self.e,self.adv,_,_,self.high,*_=setup(CASES[idx])
        e=self.e
        if self.ord:e.pay=np.where(e.term,1.,-1.)
        with patch.object(b,'paths',paths if self.ord else b.paths):
            start=time.perf_counter()
            self.v,_,self.fee,self.count=b.history(e,e.prior,24000,seed)
            self.hist_ms=1000*(time.perf_counter()-start)

    def dp(self,p):
        e=self.e
        return e.dp(np.broadcast_to(p,e.pt.shape) if self.ord else p)[0][0,e.start]

    def run(self,m,mode,weak=False,epochs=1,k=4,rate=1.,lr=.3,target=1.):
        e=self.e
        assert epochs==1 and m in (0,1,2,6)
        alias=e.S if weak else 1
        v=self.v.copy()
        if weak:v[0]=np.average(v,weights=self.count)
        fee=self.fee
        cfg=[e.S,e.prior.shape[1],e.H,e.start,self.ord,self.seed,m,(3840000 if mode==3 else CAP)-fee,mode,epochs,k,alias,(6001 if mode==3 else 12000)]
        buf=np.empty((cfg[-1],len(HEADER)))
        args=[np.ascontiguousarray(a,np.int32 if j in (0,1,2,8) else np.float64)
              for j,a in enumerate([cfg,e.nxt,e.fork,e.pay,e.prior.copy(),v,self.count.astype(float),
                                    self.adv,self.high,[e.slip,TIME,lr,rate,target],buf])]
        n=fn(*[a.ctypes.data for a in args])
        assert 1<=n<=cfg[-1] and (mode==3 or n<cfg[-1])
        r=buf[:n].copy()
        r[:,0]+=fee
        assert np.isfinite(r).all() and np.allclose(args[4].sum(1),1)
        assert abs(self.dp(args[4])-r[-1,4])<1e-10
        assert (r[:,0]-fee>=r[:,1]).all()
        if m in (0,2):assert (r[:,0]-fee==r[:,1]).all()
        if mode==0:assert r[-1,0]<=CAP
        if mode==1:assert n>=9 and r[-1,3]>=TIME
        return r


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    out=ROOT/'standard'
    out.mkdir()
    old=read(ROOT.parent/'vineppo/results/standard_analysis/combined.csv')
    lookup={(a['env'],a['group'],int(a['seed']),a['method']):a for a in old}
    training_ref=dict(RF_BL='RF_BL',GAE='GAE_1epoch',Dense='VineQ',Sparse='VineQ_low')
    rows=[]
    tic=time.perf_counter()
    for idx in range(14):
        traces={}
        for seed in range(9101,9121):
            j=Job(idx,seed)
            for weak in ([False,True] if idx in (0,3,13) else [False]):
                g='weak' if weak else ('ordinary' if idx<4 else 'special')
                for k in np.random.default_rng([idx,seed]).permutation(len(METHODS)):
                    name,m,rate=METHODS[k]
                    kw=dict(rate=rate,weak=weak)
                    a=j.run(m,0,**kw)
                    t=j.run(m,1,**kw)
                    f=j.run(m,4,**kw)[-1]
                    b=j.run(m,2,**kw)[-1]
                    assert f[5]>0 and b[5]>0 and t.shape[0]>32
                    n=min(len(a)-1,len(t))
                    assert np.array_equal(a[:n,4],t[:n,4])
                    x=a[-1]
                    assert x[10]==x[11]==0 and x[12]==np.ceil(x[2]/8)
                    row=dict(group=g,env=j.e.name,seed=seed,method=name,success=x[4],spent=x[0],
                        branch=x[0]-x[1]-j.fee,trunks=x[2],updates=x[12],history=j.fee,
                        at32=t[32,4],steps32=t[32,0],timed=t[t[:,3]<=TIME][-1,4],ms=x[3],
                        fixed_mse=f[6]/f[5],fixed_sign=f[8]/f[7],fixed_visits=f[5],mse=b[6]/b[5],sign=b[8]/b[7])
                    for pct in (80,95):
                        hits=np.flatnonzero(a[:,4]>=(1 if j.ord else .8)*pct/100)
                        row['cost'+str(pct)]=a[hits[0],0] if len(hits) else ''
                    ref=lookup[j.e.name,g,seed,training_ref.get(name,name)]
                    for field in ['mse','fixed_mse','fixed_sign','sign']+(['success','spent'] if name!='GAE_Q' else []):
                        assert abs(float(ref[field])-row[field])<1e-10,(name,field,row[field],ref[field])
                    rows.append(row)
                    traces[f'{g}_{seed}_{name}']=a[:,[0,1,2,3,4,12]]
        np.savez_compressed(out/(j.e.name+'.npz'),**traces)
        print(idx,len(rows),round(time.perf_counter()-tic,2),flush=True)
    save(out/'seeds.csv',rows)
    costs=[]
    for idx in range(4):
        for seed in range(9101,9121):
            j=Job(idx,seed)
            for name,m,rate in METHODS:
                a=j.run(m,3,rate=rate,target=.9978)
                r=dict(env=j.e.name,seed=seed,method=name,last_cost=a[-1,0],updates=a[-1,12])
                for pct in (.95,.9978):
                    hit=np.flatnonzero(a[:,4]>=pct)
                    r['cost'+str(round(pct*10000))]=a[hit[0],0] if len(hit) else ''
                costs.append(r)
        print('cost',idx,round(time.perf_counter()-tic,2),flush=True)
    save(out/'cost.csv',costs)
if __name__=='__main__':main()

