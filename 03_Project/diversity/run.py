"""Run in diversity/ after compilation. No project files are modified outside the new result directory."""
from pathlib import Path
import argparse, ctypes as ct, csv, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
D=[(1,0),(0,-1),(0,1),(-1,0)]
W=9
SLIP=.05
CASES=[(l,o) for l in (4,32) for o in ('flat','center','upper')]
ODDS=dict(flat=[.9,.9,.9],center=[.95,.85,.75],upper=[.75,.95,.85])
METHODS={'RF':0,'GAE':1,'Vine':2,'Redraw':3,'Reuse':4,'Matched':0}
def save(name,rows):
    with open(name,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def grid(l):
    cells=[(x,0) for x in range(l+W+1)]
    for sign in (-1,1):
        cells.extend((l,sign*j) for j in range(1,5))
        cells.extend((l+j,4*sign) for j in range(1,W+1))
    roads=[0,-4,4]
    normal=len(cells)
    # reserve off-road cells for test-only bypasses
    for y in roads:cells.extend((l+x,y+1) for x in (3,4,5))
    pos={c:i for i,c in enumerate(cells)}
    goal=np.array([roads.index(y) if x==l+W else -1 for x,y in cells],np.int32)
    logits=np.zeros((len(cells),4))
    for i,(x,y) in enumerate(cells):
        for j,(dx,dy) in enumerate(D):
            # simple local bias away from origin, no reward/obstacle lookup
            if dx>0 or (x==l and y*dy>0) or (x==l and y==0 and dy):logits[i,j]=2.4
    def change(mode='',j=0):
        active=set(cells[:normal])
        if mode:
            active.remove((l+dict(entry=1,deep=4,detour=4)[mode],roads[j]) if mode!='entry' or j==0 else (l,(-1 if j==1 else 1)))
            if mode=='detour':active.update((l+a,roads[j]+1) for a in (3,4,5))
        nxt=np.full((len(cells),4),-1,np.int32)
        for i,(x,y) in enumerate(cells):
            if (x,y) not in active:nxt[i,0]=i;continue
            for k,(dx,dy) in enumerate(D):
                if (x+dx,y+dy) in active:nxt[i,k]=pos[x+dx,y+dy]
        assert (nxt>=0).any(1).all()
        return nxt
    return goal,logits,normal-3,change
def evaluate(nxt,goal,logits,H):
    # Forward probability flow, absorption in one of the three exits or timeout.
    n,S,_=logits.shape
    p=np.where(nxt>=0,logits,-np.inf)
    p=np.exp(p-p.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
    p=(1-SLIP)*p+SLIP/4
    assert np.allclose(p.sum(2),1)
    dest=np.where(nxt<0,np.arange(S)[:,None],nxt)
    dest[goal>=0]=np.where(goal>=0)[0][:,None]
    ind=(np.arange(n)[:,None,None]*S+dest).ravel()
    mass=np.zeros((n,S));mass[:,0]=1
    for _ in range(H):
        mass=np.bincount(ind,weights=(mass[:,:,None]*p).ravel(),minlength=n*S).reshape(n,S)
    assert np.allclose(mass.sum(1),1)
    return mass[:,[np.flatnonzero(goal==i)[0] for i in range(3)]]
def task(args):
    l,key,quick,cap,skew=args
    odds=np.array(ODDS[key]);H=l+W+20
    goal,prior,den,change=grid(l)
    if skew:prior[l,0]+=4.
    nxt=change();S=len(goal)
    train=ct.CDLL(str(Path(__file__).with_name('routes.dll'))).train
    train.argtypes=[ct.c_int]*7+[ct.c_double]*2+[ct.c_void_p]*5
    train.restype=None
    weights=[];rows=[]
    for seed in ([8100,8101,8102] if quick else range(8201,8221)):
        for method,kind in METHODS.items():
            for beta in ([0] if kind==1 else [0,.3,.6,1.]):
                label=method+('+'+str(beta) if beta else '')
                out=np.empty(14);w=prior.copy()
                stop=next(row["trunks"] for row in reversed(rows) if row["method"]==label.replace("Matched","Vine")) if method=="Matched" else cap
                train(S,H,l,seed,cap,kind,stop,beta,SLIP,nxt.ctypes.data,goal.ctypes.data,odds.ctypes.data,w.ctypes.data,out.ctypes.data)
                cost,n,extra,up,allcov,mcov,c12,m12=out[:8]
                assert (cost>cap-5*H if method!="Matched" else n==stop) and cost<=cap and n>0 and up==np.ceil(n/8) and mcov<=allcov<=den
                assert (extra>0)==(kind>=2) and np.isfinite(w).all()
                weights.append(w)
                rows.append(dict(layout=key,prefix=l,seed=seed,method=label,spent=int(cost),trunks=int(n),updates=int(up),
                    branch_share=extra/cost,coverage=allcov/den,main_coverage=mcov/den,coverage12=c12/den,main12=m12/den,
                    discovered=int((out[8:11]>0).sum()),routes3k=int(((out[8:11]>0)&(out[8:11]<=3000)).sum()),
                    all3_at=int(max(out[8:11])) if min(out[8:11])>0 else cap,all3_main_at=int(max(out[11:])) if min(out[11:])>0 else cap))
    weights=np.array(weights)
    hit=evaluate(nxt,goal,weights,H)
    success=hit*odds
    prob=success/success.sum(1,keepdims=True)
    ent=-(prob*np.log(prob.clip(1e-100))).sum(1)
    top=prob.argmax(1)
    scenarios={}
    for mode in ('entry','deep','detour'):
        vals=[]
        for j in range(3):
            a=evaluate(change(mode,j),goal,weights,H)
            if mode!='detour':assert np.all(a[:,j]==0)
            vals.append(a@odds)
        scenarios[mode]=np.array(vals).T
    for i,r in enumerate(rows):
        r.update(clean=success[i].sum(),entropy=ent[i]/np.log(3),effective=np.exp(ent[i]),concentration=max(prob[i]),
            retained=int((prob[i]>=.1).sum()),favorite=int(top[i]),center=prob[i,0],upper=prob[i,1],lower=prob[i,2],
            reward_shift=hit[i]@np.roll(odds,1),timeout=1-hit[i].sum())
        for mode,z in scenarios.items():
            r[mode]=z[i].mean();r[mode+'_top']=z[i,top[i]]
            for j in range(3):r[mode+str(j)]=z[i,j]
        r['drop']=r['clean']-r['entry']
        assert all(0<=r[k]<=1 for k in ('clean','entry','detour','deep','reward_shift'))
    return rows,weights
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');ap.add_argument('--tag',default='')
    ap.add_argument('--skew',action='store_true')
    a=ap.parse_args();tic=time.perf_counter()
    cap=24000 if a.quick else 120000
    out=Path('results')/(('quick' if a.quick else 'standard')+('_skew' if a.skew else '')+a.tag)
    out.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(6) as pool:
        runs=list(pool.map(task,[(*c,a.quick,cap,a.skew) for c in CASES]))
    data=sum((r for r,w in runs),[])
    save(out/'seeds.csv',data)
    np.savez_compressed(out/'policies.npz',**{str(c):w for c,(_,w) in zip(CASES,runs)})
    print(len(data),'trained, seconds',round(time.perf_counter()-tic,2))
    for name in dict.fromkeys(r['method'] for r in data):
        print(name,*[round(np.mean([r[k] for r in data if r['method']==name]),4) for k in ('clean','effective','entry','entry_top','detour','reward_shift','deep')])


