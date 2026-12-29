"""Run from project root: python -m vineppo.run --tag quick"""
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
METHODS=['RF_BL','VineQ','PPO_GAE','PPO_Q','VinePPO']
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

    def run(self,m,mode,weak=False,epochs=None,k=4,rate=1.,lr=.3,target=1.):
        e=self.e
        if epochs is None:epochs=1 if m<2 else 4
        alias=e.S if weak else 1
        v=self.v.copy()
        if weak:v[0]=np.average(v,weights=self.count)
        fee=0 if m==4 else self.fee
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

def metrics(job,m,weak,k,rate,name,traces,epochs=None):
    kw=dict(weak=weak,k=k,rate=rate,epochs=epochs)
    run=job.run(m,0,**kw)
    more=job.run(m,1,**kw)
    frozen=job.run(m,2,**kw)[-1]
    assert abs(frozen[4]-run[0,4])<1e-10
    h=0 if m==4 else job.fee
    last=run[-1]
    t=more[more[:,3]<=TIME][-1]
    assert np.allclose(run[:min(len(run)-1,len(more)),4],more[:min(len(run)-1,len(more)),4])
    group='weak' if weak else ('ordinary' if job.ord else 'special')
    key=f'{group}_{job.e.name}_{job.seed}_{name}'
    traces[key+'_cap']=run
    traces[key+'_time']=more
    row=dict(group=group,env=job.e.name,seed=job.seed,method=name,history=h,history_ms=0 if not h else job.hist_ms,
             start=run[0,4],success=last[4],spent=last[0],trunks=last[2],branch=last[0]-h-last[1],
             batches=last[12],optim_steps=last[12]*(epochs or (1 if m<2 else 4)),ms=last[3],
             timed=t[4],time_batches=t[12],time_spent=t[0],batch8=more[8,4],cost8=more[8,0],first=more[1,4],
             clip=last[10]/max(1,last[11]),probe_steps=frozen[0],hits=frozen[5],
             mse=frozen[6]/max(1,frozen[5]),sign=frozen[8]/max(1,frozen[7]),all_mse=frozen[9]/frozen[1])
    for pct in [80,95]:
        target=(1 if job.ord else .8)*pct/100
        ix=np.where(run[:,4]>=target)[0]
        row['cost'+str(pct)]=run[ix[0],0] if len(ix) else ''
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',required=True)
    ap.add_argument('--standard',action='store_true')
    ap.add_argument('--extension',action='store_true')
    a=ap.parse_args()
    assert a.tag.replace('_','').isalnum()
    out=ROOT/'results'/a.tag
    out.mkdir(exist_ok=False,parents=True)
    indices=list(range(14)) if a.standard else [0,1,2,3,4,8,13]
    seeds=list(range(9101,9121) if a.standard else range(9001,9004))
    spec=[(m,4,1.,name,None) for m,name in enumerate(METHODS)]
    if a.extension:
        spec=[(4,1,1.,'VinePPO_K1',None),(3,4,.125,'SparseQ',None),(5,4,.125,'SparseDelta',None),(2,4,1.,'GAE_1epoch',1),(6,4,.125,'GAE_Q',None),(1,4,.125,'VineQ_low',None)]
    meta=dict(indices=indices,seeds=seeds,methods=spec,cap=CAP,ms=TIME,header=HEADER)
    rows=[]
    tic=time.perf_counter()
    for i in indices:
        traces={}
        for seed in seeds:
            job=Job(i,seed)
            for weak in ([False,True] if i in (0,3,13) else [False]):
                for j in np.random.default_rng([i,seed]).permutation(len(spec)):
                    m,k,rate,name,epochs=spec[j]
                    rows.append(metrics(job,m,weak,k,rate,name,traces,epochs))
        np.savez_compressed(out/(job.e.name+'.npz'),**traces)
        print(i,len(rows),round(time.perf_counter()-tic,2),flush=True)
    save(out/'seeds.csv',rows)
    meta['seconds']=time.perf_counter()-tic
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
