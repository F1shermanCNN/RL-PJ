"""Post hoc lr=1.2, all main maps. Reuse ordinary checkpoints, extend to corridors."""
from .run import *
d=ROOT/'sensitivity'
rows=[r for r in read(d/'rates.csv') if float(r['lr'])==1.2]
cost=[]
assert not (d/'extended.csv').exists()
for idx in range(14):
 for seed in range(9101,9121):
    j=Job(idx,seed)
    for name,m,p in METHODS:
        if idx>=4:
            a=j.run(m,0,rate=p,lr=1.2)
            rows.append(dict(env=j.e.name,seed=seed,method=name,lr=1.2,success=a[-1,4],updates=a[-1,12],spent=a[-1,0]))
        else:
            a=j.run(m,3,rate=p,lr=1.2,target=.9978)
            r=dict(env=j.e.name,seed=seed,method=name)
            for k in (.95,.9978):
                ix=np.flatnonzero(a[:,4]>=k)
                r['cost'+str(round(k*10000))]=a[ix[0],0] if len(ix) else ''
            cost.append(r)
 print(idx,flush=True)
save(d/'extended.csv',rows)
save(d/'cost.csv',cost)
old=read(ROOT.parent/'vineppo/results/standard_analysis/combined.csv')
for name,m,p in METHODS:
    for k in ['cost9500','cost9978']:
        v=[float(i[k]) for i in cost if i['method']==name and i[k]!='']
        print(name,k,len(v),np.mean(v))
    x=np.array([float(r['success']) for r in rows if r['method']==name]).reshape(14,20)
    print(name,x[:4].mean(),x[4:].mean(),x[4:].min())
    if name=='GAE_Q':
        ref={(i['env'],i['seed']):float(i['success']) for i in old if i['method']==name and i['group']!='weak'}
        y=np.array([ref[i['env'],str(i['seed'])] for i in rows if i['method']==name]).reshape(14,20)
        for delta in [x[:4]-y[:4],x[4:]-y[4:]]:
            print('delta vs PPO',delta.mean(),np.quantile(delta.mean(0)[np.random.default_rng(99).integers(20,size=(20000,20))].mean(1),[.025,.975]))

