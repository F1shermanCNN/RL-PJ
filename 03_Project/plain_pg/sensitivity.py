"""Exploratory step-size check. One vanilla update per batch in every case."""
from .run import *
d=ROOT/'sensitivity'
d.mkdir()
rows=[]
for idx in range(4):
 for seed in range(9101,9121):
    j=Job(idx,seed)
    for name,m,p in METHODS:
        for lr in (.6,1.2):
            a=j.run(m,0,rate=p,lr=lr)
            rows.append(dict(env=j.e.name,seed=seed,method=name,lr=lr,success=a[-1,4],updates=a[-1,12],spent=a[-1,0]))
save(d/'rates.csv',rows)
for name,m,p in METHODS:
 for lr in (.6,1.2):
    v=np.array([r['success'] for r in rows if r['method']==name and r['lr']==lr]).reshape(4,20)
    print(name,lr,v.mean(),v.mean(1),v.min())

