"""Extended training and first-hit checks. Runs only the tag's chosen seed split."""
from .train import config
from .core import *
def run(dest,jobs,seeds):
    sub=dest/'extended';sub.mkdir()
    tic=time.perf_counter();rows=[]
    for i,weak in jobs:
        for seed in seeds:
            j=Job(i,seed,weak)
            for method in ('GAE','Random','DA','Disagree','DA_fresh','P125','Pre'):
                r,_=j.run(method.split('_')[0],0,cap=240000,fresh='fresh' in method)
                x=r[-1]
                row=dict(group=j.group,env=j.name,seed=seed,method=method,spent=x[0],branch=x[2],trunks=x[3],
                    updates=x[4],ms=x[5],success=x[6],start=j.base)
                for pct in [.90,.95,.99,.9978]:
                    target=pct*(1 if j.ordinary else .8 if i<14 else j.opt.max())
                    hit=np.flatnonzero(r[:,6]>=target)
                    row['hit'+str(round(10000*pct))]=r[hit[0],0] if len(hit) else ''
                for k in (32,64,128):row['u'+str(k)]=r[k,6] if len(r)>k else ''
                for ms in (1,2,5):row['ms'+str(ms)]=r[r[:,5]<=ms][-1,6] if x[5]>=ms else ''
                rows.append(row)
        print(i,len(rows),round(time.perf_counter()-tic,1),flush=True)
    save(sub/'seeds.csv',rows)
    (sub/'seconds.txt').write_text(str(time.perf_counter()-tic))
if __name__=='__main__':run(*config())

