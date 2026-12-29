from .core import Job,save,ROOT
import numpy as np, time, json,sys
from concurrent.futures import ThreadPoolExecutor
fixed=[0,.25,.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,10,12,15,20,25,30]
means=[1,2,3,4,5,6,8]
tilts=[-1,-.5,0,.25,.5,.75,1]
configs=[(m,0) for m in fixed]+[(m,d) for m in means for d in tilts if d]
rates=[1.2,.3]
def one(task):
    i,seed,params=task
    held=i>=14
    job=Job(4 if held else i,seed,custom=(35,2**(i-13),False) if held else None)
    rows=[]
    for lr in rates:
        for m,d in params:
            r,_=job.run('DA' if m else 'GAE',0,share=m/100,lr=lr,schedule=4 if d else 0,tilt=d)
            last=r[-1]
            hit=np.flatnonzero(r[:,6]>=(.95 if i<4 else .76))
            auc=np.diff(np.r_[r[:,0],120000])@r[:,6]/(120000-job.hist)
            rows.append(dict(group='new' if held else job.group,idx=i,env=job.name,seed=seed,lr=lr,mu=m,tilt=d,
                 start=m*(1+d),end=m*(1-d),spent=last[0],branch=last[2],success=last[6],auc=auc,
                 net=last[9]-last[10],picks=last[7],updates=last[4],hit=int(len(hit)>0),cost=r[hit[0],0] if len(hit) else 120000))
    return rows
def score(rows):
    def value(p,k):
        return np.mean([x[k] for x in rows if (x['mu'],x['tilt'])==p])
    return {kind:list(max(pool,key=lambda p:value(p,'success'))) for kind,pool in
            [('fixed',[(m,0) for m in fixed if m]),('dynamic',[p for p in configs if p[1]])]}
def main(path):
    dest=ROOT/path;dest.mkdir(exist_ok=False)
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name,ix,seeds in [('selection',range(4,14),range(11101,11106)),('validation',range(14),range(11201,11221)),('newmaps',range(14,18),range(11201,11221))]:
            params=configs if name!='newmaps' else sorted(set([(0,0),(2,0),(4,0),(8,0),(2,1)]+[tuple(v) for v in winners.values()]))
            rows=[]
            for n,a in enumerate(pool.map(one,[(i,s,params) for s in seeds for i in reversed(ix)])):
                rows.extend(a)
                if (n+1)%40==0: print(name,n+1,len(rows),round(time.perf_counter()-t,1),flush=True)
            save(dest/(name+'.csv'),rows)
            if name=='selection':
                winners=score(rows)
                (dest/'locked.json').write_text(json.dumps(winners))
                print('locked',winners,flush=True)
    (dest/'seconds.txt').write_text(str(time.perf_counter()-t))
if __name__=='__main__':main(sys.argv[1])
