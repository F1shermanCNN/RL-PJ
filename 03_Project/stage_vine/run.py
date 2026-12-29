"""Run from project root. CPU, Windows x64. No writes to earlier versions."""
from .core import Job,ROOT,save
import numpy as np, argparse,time,json
methods={
'GAE':('GAE',{}),'DA':('DA',{}),'Disagree':('Disagree',{}),
'E10':('DA',dict(end=.1)),'E20':('DA',dict(end=.2)),'E30':('DA',dict(end=.3)),
'Fade40':('DA',dict(schedule=1,end=.4)),
'Low4':('DA',dict(share=.04)),'Late20':('DA',dict(begin=.8)),
'Rand20':('Random',dict(end=.2)),'Diff20':('Disagree',dict(end=.2)),
'Auto':('DA',dict(schedule=2))}
def run(standard,tag):
    assert tag.replace('_','').isalnum()
    dest=ROOT/'results'/tag
    dest.mkdir(parents=True,exist_ok=False)
    tic=time.perf_counter();rows=[];parts=[]
    seeds=range(10301,10321) if standard else range(10101,10106)
    rates=[1.2,.3] if standard else [1.2]
    for i in range(14):
        traces={}
        for seed in seeds:
            j=Job(i,seed)
            for lr in rates:
                for label,(method,opt) in methods.items():
                    r,_=j.run(method,0,lr=lr,**opt)
                    x=r[-1];target=.95 if i<4 else .76
                    hit=np.flatnonzero(r[:,6]>=target)
                    cost=r[hit[0],0] if len(hit) else 120000
                    traces[f'{seed}_{lr}_{label}']=r
                    info=dict(group=j.group,env=j.name,seed=seed,lr=lr,method=label)
                    # Step function, last completed update remains active until the next update.
                    auc=np.dot(np.diff(np.r_[r[:,0],120000]),r[:,6])/(120000-j.hist)
                    def at(p):
                        return np.searchsorted(r[:,0],j.hist+(120000-j.hist)*p,side='right')-1
                    rows.append(dict(**info,spent=x[0],history=j.hist,branch=x[2],trunks=x[3],updates=x[4],
                        success=x[6],auc=auc,hit=int(bool(len(hit))),cost=cost,early=r[at(.2),6],
                        mid=r[at(.5),6],picks=x[7],valid=x[8],fix=x[9],harm=x[10],net=x[9]-x[10],
                        stopped=x[11],stop_at=x[12]/(120000-j.hist) if x[11] else 1.,ms=x[5]))
                    for lo,hi in zip([0,.05,.1,.2,.3,.5,.8],[.05,.1,.2,.3,.5,.8,1]):
                        a,b=r[at(lo)],r[at(hi)];d=b-a
                        parts.append(dict(**info,lo=lo,hi=hi,branch=d[2],picks=d[7],valid=d[8],fix=d[9],harm=d[10],net=d[9]-d[10],success=b[6]))
        np.savez_compressed(dest/(j.name+'.npz'),**traces)
        print(i,j.name,len(rows),round(time.perf_counter()-tic,2),flush=True)
    save(dest/'seeds.csv',rows);save(dest/'stages.csv',parts)
    (dest/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tic,seeds=list(seeds),
            learning_rates=rates,methods=methods,cap=120000,batch=8,K=5),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--standard',action='store_true');p.add_argument('--tag',required=True)
    a=p.parse_args();run(a.standard,a.tag)
