"""From root compile bcgw/mk.cpp as mk_native.dll with MSVC x64 then python -m bcgw.mk_run [--quick]."""
import ctypes as ct,sys,time
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from bcgw.compare import b,setup,CASES,paths,Path
ROOT=Path('results_bcgw/mk')
GRID=[(m,B//m) for B in (2,4,8,16) for m in (1,2,4,8,16) if m<=B]
SWEEP=[(1,4),(2,2),(4,1),(1,5),(8,1),(1,8),(1,2),(2,1)]
CONFIG=[(0,1,1,0),(1,1,1,0)]+[(r,m,k,1) for r in (2,3) for m,k in GRID+[(1,5)]]+[(2,m,k,p) for m,k in SWEEP for p in (.125,.25,.5)]
names=['RF_BL','GAE','Structural','Random']
fn=ct.CDLL(str(Path('mk_native.dll').resolve())).run
fn.argtypes=[ct.c_int]*11+[ct.c_double]*2+[ct.c_void_p]*12
fn.restype=None
def one(task):
    idx,quick,extended=task
    case=CASES[idx]
    e,adv,g,_,high,*_=setup(case)
    ordinary=isinstance(case,str)
    if ordinary:
        e.pay=np.where(e.term,1.,-1.)
        e.iskey=np.zeros(e.S,bool)
    flags=e.fork.astype(int)+2*e.iskey
    pi=e.prior
    val=e.dp(e.pt if ordinary else pi)[0]
    def success(p):
        trans=((1-e.slip)*p+e.slip*.5*(np.roll(p,1,1)+np.roll(p,-1,1)) if ordinary else (1-e.slip)*p+e.slip/4)
        y=np.zeros(e.S)
        for _ in range(e.H):
            y[e.term]=e.pay[e.term]
            y=(trans*y[e.nxt]).sum(1)
        return y[e.start]
    assert abs(success(pi)-val[0,e.start])<1e-10
    cap=120000
    rows=[]
    for seed in ([7800] if quick else range(7801,7821)):
        with patch.object(b,'paths',paths if ordinary else b.paths):
            base,prob,fee,count=b.history(e,pi,cap//5,seed)
        def call(mode,r,m,k,P):
            p=pi.copy()
            out=np.zeros(15)
            args=[np.ascontiguousarray(x,np.int32 if j in (0,1,9) else np.float64) for j,x in enumerate(
              [e.nxt,flags,e.pay,p,base.copy(),prob,count.astype(float),adv,val,high,g,out])]
            fn(e.S,pi.shape[1],e.H,e.start,ordinary,seed,cap-int(fee),mode,r,m,k,P,e.slip,*[x.ctypes.data for x in args])
            cost,n,steps,nb,updates,h,mse,sign,lg,ge,vm,allm,fork,eligible,coverage=out
            assert 0<n and 0<h and cost+fee<=cap and np.isfinite(out).all() and 0<=coverage<=1
            if mode==2: assert h>=512 and nb==h
            if r<=1: assert nb==0 and cost==steps
            if mode==1: assert np.allclose(p.sum(1),1) and updates==np.ceil(n/8)
            if mode==1:call.last=args[3]
            return dict(env=e.name,group='ordinary' if ordinary else 'special',seed=seed,method=names[r],M=m,K=k,P=P,
                        history=int(fee),spent=int(cost+fee),trunks=int(n),branch_steps=int(cost-steps),branches=int(nb),
                        updates=int(updates),visits=int(h),high_mse=mse,high_sign=sign,local_grad=lg,gradient_error=ge,
                        value_mse=vm,mse=allm,fork_mse=fork,eligible=eligible,coverage=coverage)
        for mode in [2,0,1]:
            tmp=[]
            for r,m,k,P in ([(2,m,k,1) for m,k in GRID] if mode==2 else (CONFIG if extended else CONFIG[:-6])):
                row=call(mode,r,m,k,P)
                if mode==1:
                    row={k:v for k,v in row.items() if k not in ('visits','high_mse','high_sign','local_grad','gradient_error','value_mse','mse','fork_mse','eligible','coverage')}
                    row['success']=success(call.last)
                if mode==0:row.pop('value_mse')
                if mode==2:row={k:v for k,v in row.items() if k in ('env','group','seed','M','K','visits','high_mse','high_sign','local_grad','value_mse')}
                tmp.append(row)
            if mode==2:assert len({x['visits'] for x in tmp})==1
            if mode==0 and quick:
                for conf in [(2,1,1,1),(2,1,5,0)]:
                    alt=call(0,*conf)
                    for key in ['high_mse','gradient_error','trunks','spent']:
                        assert np.isclose(alt[key],tmp[0][key])
            rows.append((mode,tmp))
    return e.name,rows

if __name__=='__main__':
    quick='--quick' in sys.argv
    root=ROOT/('quick' if quick else ('extended' if '--extended' in sys.argv else 'standard'))
    root.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    groups=[[],[],[]]
    with ProcessPoolExecutor(8) as pool:
        for name,rows in pool.map(one,[(i,quick,'--extended' in sys.argv) for i in range(len(CASES))]):
            print(name,round(time.perf_counter()-start,1),flush=True)
            for mode,tmp in rows:groups[mode].extend(tmp)
    for f,rows in zip(['frozen','train','local'],groups):
        b.save(root/(f+'.csv'),rows)
        print(f,len(rows))

