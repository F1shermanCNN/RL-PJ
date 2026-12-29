from run import *
# Independent state-by-state evaluation with backward recursion and sampled rollouts.
def check():
    rng=np.random.default_rng(981)
    for directory in ['standard','standard_skew']:
        import sys
        root=Path('results')/(directory+(sys.argv[1] if len(sys.argv)>1 else ''))
        with open(root/'seeds.csv',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        archive=np.load(root/'policies.npz')
        for l,k in CASES:
            subset=[r for r in rows if int(r['prefix'])==l and r['layout']==k]
            assert len(subset)==420
            ws=archive[str((l,k))]
            goal,prior,den,change=grid(l);H=l+W+20;odds=np.array(ODDS[k])
            for mode in ('','entry','deep','detour'):
                for j in (range(3) if mode else [0]):
                    nxt=change(mode,j)
                    hit=evaluate(nxt,goal,ws,H)
                    key=mode+str(j) if mode else 'clean'
                    assert np.allclose(hit@odds,[float(r[key]) for r in subset])
                    idx=rng.integers(len(ws));w=ws[idx]
                    p=np.exp(w)*(nxt>=0);p/=p.sum(1,keepdims=True)
                    v=np.zeros(len(goal));dest=np.where(nxt<0,np.arange(len(goal))[:,None],nxt)
                    for _ in range(H):
                        v[goal>=0]=odds[goal[goal>=0]]
                        v=(1-SLIP)*(p*v[dest]).sum(1)+SLIP*v[dest].mean(1)
                    assert abs(v[0]-float(subset[idx][key]))<1e-10
                    if l==4 and k=='center' and j==0:
                        x=np.zeros(30000,int)
                        for _ in range(H):
                            ii=np.where(goal[x]<0)[0]
                            a=(rng.random((len(ii),1))>=p[x[ii]].cumsum(1)[:,:3]).sum(1)
                            a=np.where(rng.random(len(ii))<SLIP,rng.integers(4,size=len(ii)),a)
                            x[ii]=dest[x[ii],a]
                        rate=((goal[x]>=0)&(rng.random(len(x))<odds[goal[x]])).mean()
                        assert abs(rate-v[0])<.015
                        print(directory,mode or 'original','exact / sampled',round(v[0],4),round(rate,4))
            for r in subset:
                assert int(r['discovered'])==3
                if r['method'].startswith('Matched'):
                    z=next(t for t in subset if t['method']==r['method'].replace('Matched','Vine') and t['seed']==r['seed'])
                    assert z['trunks']==r['trunks'] and z['updates']==r['updates']
    print('Verified 5040 policies in 10 layouts each, 120 backward checks, 8 Monte Carlo checks')
if __name__=='__main__':check()

