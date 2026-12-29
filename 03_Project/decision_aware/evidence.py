"""Paired contrasts. Each seed contributes one map-averaged difference."""
import csv,numpy as np,sys
from pathlib import Path
root=Path(__file__).parent/'results'/sys.argv[1]
def read(p):
    with (root/(p+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def take(a,**kw):return [r for r in a if all(r[k]==str(v) for k,v in kw.items())]
def mean(a,k):return np.mean([float(x[k]) for x in a if x[k]!=''])
def index(a,m,k):return {(r['env'],r['seed']):float(r[k]) for r in take(a,method=m)}
def make():
    dep=read('deploy/results');same=read('counterfactual');matched=read('deploy/matched')
    tr=read('training/seeds');ex=read('extended/seeds')
    diag=read('evaluation/diagnostic')
    assert list(map(len,[dep,same,matched,tr,ex,diag]))==[4860,280,840,8640,3780,19440]
    for a,cap in [(tr,120000),(ex,240000),(diag,120000)]:
        assert max(float(r['spent']) for r in a)<=cap
    for r in dep+matched+same:r['outcome']=float(r['base'])+float(r['gain_fork'])
    for r in same:r['before_outcome']=float(r['base'])+float(r['before_gain_fork'])
    rows=[]
    for group,n in [('ordinary',4),('special',10),('prefix',5),('lanes',5)]:
        def sub(a):
            if group in ['ordinary','special']:return take(a,group=group)
            return [r for r in a if r['group']=='special' and r['env'].endswith('matched')==(group=='lanes')]
        def contrast(tag,a,m,ref,k,k0=None):
            l=index(sub(a),m,k);r=index(sub(a),ref,k0 or k)
            assert l.keys()==r.keys() and len(l)==20*n
            z=np.array([np.mean([l[i]-r[i] for i in l if i[1]==s]) for s in sorted({i[1] for i in l})])
            lo,hi=np.quantile(np.random.default_rng(39).choice(z,(10000,20)).mean(1),[.025,.975])
            rows.append(dict(test=tag,group=group,method=m,ref=ref if not k0 else 'before',metric=k,
                value=np.mean(list(l.values())),baseline=np.mean(list(r.values())),delta=z.mean(),low=lo,high=hi,wins=sum(z>1e-12)))
        for k in ['acc','outcome','regret']:
            assert index(sub(same),'DA',k)==index(sub(dep),'DA',k)
            contrast('same',same,'DA','DA',k,'before_'+k)
            for m,ref in [('DA','GAE'),('DA','Random'),('DA','Disagree'),('Disagree','GAE'),('Random','GAE'),('DA_fresh','GAE')]:
                contrast('deploy',dep,m,ref,k)
            contrast('matched',matched,'DA','Random',k)
        for a,tag in [(take(tr,lr=1.2),'train'),(ex,'long')]:
            for ref in ['GAE','Random','Dense' if tag=='train' else 'P125']:
                contrast(tag,a,'DA',ref,'success')
    with (root/'analysis/contrasts.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':make()
