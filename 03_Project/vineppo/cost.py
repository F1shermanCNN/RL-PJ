"""Separate paired cost experiment on ordinary maps. No use of test values for learning."""
from .run import *
import sys
root=ROOT/'results'
base,ext=sys.argv[1:]
dest=root/(base+'_cost')
dest.mkdir(exist_ok=False)
def read(tag):return list(csv.DictReader(open(root/tag/'seeds.csv',encoding='utf-8-sig')))
rows=read(base)+read(ext)
spec={name:(m,k,p,epochs) for tag in (base,ext)
      for m,k,p,name,epochs in json.loads((root/tag/'meta.json').read_text())['methods']}
start=time.perf_counter()
result=[]
for i in range(4):
 for seed in sorted({int(a['seed']) for a in rows}):
    job=Job(i,seed)
    current={a['method']:a for a in rows if a['group']=='ordinary' and a['env']==job.e.name and int(a['seed'])==seed}
    target=float(current['PPO_GAE']['success'])
    for name in ['RF_BL','VineQ','PPO_GAE','PPO_Q','VinePPO','VinePPO_K1','SparseQ','GAE_Q','SparseDelta','VineQ_low']:
        m,k,p,epochs=spec[name]
        run=job.run(m,3,k=k,rate=p,epochs=epochs,target=max(.9978,target))
        def first(goal):
            ix=np.flatnonzero(run[:,4]>=goal)
            return int(run[ix[0],0]) if len(ix) else ''
        result.append(dict(env=job.e.name,seed=seed,method=name,target=target,
                           steps95=first(.95),steps9978=first(.9978),match=first(target),
                           last_steps=int(run[-1,0]),last_success=run[-1,4],batches=len(run)-1))
 print(i,round(time.perf_counter()-start,2),flush=True)
save(dest/'cost.csv',result)
(dest/'seconds.txt').write_text(str(time.perf_counter()-start))
