"""python -m decision_aware.train --tag quick"""
from .core import *
import argparse
def config():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--standard',action='store_true')
    a=parser.parse_args()
    assert a.tag.replace('_','').isalnum()
    dest=ROOT/'results'/a.tag
    dest.mkdir(parents=True,exist_ok=True)
    indices=list(range(24)) if a.standard else [0,1,2,3,4,8,13,*range(14,20)]
    jobs=[(i,False) for i in indices]+[(i,True) for i in (0,3,13)]
    return dest,jobs,range(9701,9721) if a.standard else range(9501,9506)
def train(dest,jobs,seeds):
    folder=dest/'training'
    folder.mkdir()
    tic=time.perf_counter();rows=[]
    for i,weak in jobs:
        traces={}
        for seed in seeds:
            j=Job(i,seed,weak)
            for lr in [.3,1.2]:
                for method in ('GAE','P125','Random','Disagree','DA','Dense','Pre','DA_fresh'):
                    r,snaps=j.run(method.split('_')[0],0,fresh='fresh' in method,lr=lr)
                    key=f'{seed}_{lr}_{method}'
                    traces[key]=r
                    if lr==1.2 and method=='GAE':traces[f'snap{seed}']=snaps
                    x=r[-1]
                    row=dict(idx=i,group=j.group,env=j.name,seed=seed,method=method,lr=lr,spent=x[0],branch=x[2],trunks=x[3],
                        updates=x[4],ms=x[5],success=x[6],start=j.base)
                    for pct in [.90,.95,.99,.9978]:
                        target=pct*(1 if j.ordinary else .8 if i<14 else j.opt.max())
                        hit=np.flatnonzero(r[:,6]>=target)
                        row['hit'+str(round(10000*pct))]=r[hit[0],0] if len(hit) else ''
                    for cap in (30000,60000,120000):
                        row['step'+str(cap)]=r[r[:,0]<=cap][-1,6]
                    for updates in (32,64,128):
                        row['u'+str(updates)]=r[updates,6] if len(r)>updates else ''
                    for ms in (1,2,5):
                        row['ms'+str(ms)]=r[r[:,5]<=ms][-1,6] if x[5]>=ms else ''
                    rows.append(row)
        np.savez_compressed(folder/f'{j.group}_{i}.npz',**traces)
        print(j.group,i,len(rows),round(time.perf_counter()-tic,1),flush=True)
    save(folder/'seeds.csv',rows)
    (folder/'seconds.txt').write_text(str(time.perf_counter()-tic))
if __name__=='__main__':train(*config())

