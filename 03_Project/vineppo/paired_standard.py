"""Paired inference for the saved Standard experiment. Does not train."""
from pathlib import Path
import csv, numpy as np
ROOT=Path(__file__).resolve().parent/'results'
def read(path):
    with (ROOT/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(path,rows):
    with (OUT/path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
seeds=list(range(9101,9121))
ids=np.random.default_rng(20261229).integers(20,size=(20000,20))
def ci(x):
    return np.quantile(x[ids].mean(1),[.025,.975])
def compare(db,group,envs,field,ref,larger):
    def arr(m):
        return np.array([[float(db[group,e,s,m][field]) for s in seeds] for e in envs])
    a,b=arr('GAE_Q'),arr(ref)
    d=a-b
    ds=d.mean(0)
    low,high=ci(ds)
    scale=1 if larger else -1
    return dict(group=group,env=envs[0] if len(envs)==1 else 'ALL',metric=field,reference=ref,
             hybrid=a.mean(),base=b.mean(),delta=ds.mean(),lower=low,upper=high,
             pct_change=100*(a.mean()/b.mean()-1) if b.mean() else '',seed_wins=int(sum(scale*ds>0)),
             map_wins=int(sum(scale*d.mean(1)>0)),pair_wins=int((scale*d>0).sum()),pairs=d.size)
if __name__=='__main__':
    rows=read('standard_analysis/combined.csv')
    db={(r['group'],r['env'],int(r['seed']),r['method']):r for r in rows}
    assert len(db)==len(rows)==3740
    assert all(0<float(r['spent'])<=120000 and 0<=float(r['success'])<=1 for r in rows)
    methods=sorted(set(r['method'] for r in rows))
    OUT=ROOT/'standard_paired'
    OUT.mkdir(exist_ok=False)
    summary=[]; goals=[]
    for g in ['ordinary','special','weak']:
        envs=list(dict.fromkeys(r['env'] for r in rows if r['group']==g))
        for env in [envs]+[[e] for e in envs]:
            for ref in ['PPO_GAE','VineQ','VinePPO','PPO_Q','SparseQ','VineQ_low']:
                for k in ['fixed_mse','fixed_sign','mse','sign','success','trunks','branch','timed','at32','batch8']:
                    summary.append(compare(db,g,env,k,ref,k not in ('fixed_mse','mse','branch')))
            for m in methods:
                for k in ['cost80','cost95']:
                    sub=[db[g,e,s,m][k] for e in env for s in seeds]
                    h=[float(v) for v in sub if v]
                    goals.append(dict(group=g,env=env[0] if len(env)==1 else 'ALL',method=m,metric=k,
                                 hit=len(h),total=len(sub),mean=np.mean(h) if len(h)==len(sub) else '',
                                 restricted_mean=np.mean([float(v or 120000) for v in sub])))
    write('paired.csv',summary);write('hits.csv',goals)
    c=read('standard_cost/cost.csv')
    assert len(c)==800
    cd={('ordinary',r['env'],int(r['seed']),r['method']):r for r in c}
    results=[]
    envs=list(dict.fromkeys(r['env'] for r in c))
    for env in [envs]+[[e] for e in envs]:
        for ref in ['PPO_GAE','VineQ','VinePPO','PPO_Q','SparseQ','VineQ_low']:
            for field in ['steps95','steps9978','match']:
                if all(cd['ordinary',e,s,m][field] for e in env for s in seeds for m in [ref,'GAE_Q']):
                    results.append(compare(cd,'ordinary',env,field,ref,False))
    write('paired_cost.csv',results)
    for x in summary+results:
        if x['env']=='ALL' and x['reference']=='PPO_GAE' and x['metric'] in ('fixed_mse','fixed_sign','mse','sign','success','steps95','steps9978','match'):
            print(x['group'],x['metric'],*[round(x[k],6) for k in ('hybrid','base','delta','lower','upper','pct_change','seed_wins','map_wins','pair_wins')])

