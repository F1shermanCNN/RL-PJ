"""Replay legacy and PPO invariants, then run a frozen 120k diagnostic."""
from .run import *
import sys
def check():
    old=list(csv.DictReader(open('results_bcgw/mk/extended/train.csv',encoding='utf-8-sig')))
    for i in (0,3,13):
        j=Job(i,7801)
        for m,method in [(0,'RF_BL'),(1,'Structural')]:
            x=next(r for r in old if r['env']==j.e.name and r['seed']=='7801' and r['method']==method and r['M']=='1' and r['K']==str(5 if m else 1) and float(r['P'])==m)
            a=j.run(m,0)
            assert abs(a[-1,4]-float(x['success']))<1e-9 and a[-1,0]==int(x['spent'])
            if m:assert np.allclose(j.run(3,0,epochs=1)[:,4],a[:,4])
        assert np.allclose(j.run(2,0)[:,4],j.run(6,0,rate=0)[:,4])
        a=j.run(4,0)
        assert np.allclose(a[:,4],j.run(4,0,weak=True)[:,4])
        assert a[-1,0]>=5*a[-1,1]
        assert j.run(2,0,epochs=1)[-1,10]==0
    assert Job(0,9001).run(3,0)[-1,10]>0
    print('Legacy results, first epoch, P=0, clipping, critic independence and DP passed')
if __name__=='__main__':
    check()
    root=ROOT/'results'
    base,ext=sys.argv[1:]
    out=root/(base+'_frozen')
    out.mkdir(exist_ok=False)
    start=time.perf_counter()
    a=[]
    for tag in (base,ext):
        meta=json.loads((root/tag/'meta.json').read_text())
        with (root/tag/'seeds.csv').open(encoding='utf-8-sig') as f:
            old={(r['env'],r['group'],int(r['seed']),r['method']):r for r in csv.DictReader(f)}
        for i in meta['indices']:
            for seed in meta['seeds']:
                j=Job(i,seed)
                for weak in ([False,True] if i in (0,3,13) else [False]):
                    g='weak' if weak else ('ordinary' if i<4 else 'special')
                    for m,k,p,name,epochs in meta['methods']:
                        x=old[j.e.name,g,seed,name]
                        if seed==meta['seeds'][0]:
                            tr=j.run(m,0,weak,epochs,k,p)
                            assert abs(tr[-1,4]-float(x['success']))<1e-10
                        u=j.run(m,4,weak,epochs,k,p)[-1]
                        assert 0<u[0]<=CAP and abs(u[4]-float(x['start']))<1e-10
                        a.append(dict(env=j.e.name,group=g,seed=seed,method=name,steps=u[0],trunks=u[2],
                                  visits=u[5],mse=u[6]/u[5] if u[5] else '',sign=u[8]/u[7] if u[7] else ''))
    save(out/'frozen.csv',a)
    for g in ['ordinary','special','weak']:
        for m in sorted(set(r['method'] for r in a)):
            sub=[r for r in a if r['group']==g and r['method']==m]
            print(g,m,*[round(np.mean([r[k] for r in sub if r[k]!='']),5) for k in ('mse','sign','visits')],sum(r['mse']=='' for r in sub))
    (out/'seconds.txt').write_text(str(time.perf_counter()-start))
