"""Offline paired diagnostics. No deployment selector reads DP targets."""
from .train import config
from .core import *
def rate(x,y):
    return x/y if y else ''
def rank_metrics(score,y):
    # Tied scores share one ROC/PR threshold and fractional selection at the cutoff.
    order=np.argsort(-score)
    a=score[order];y=y[order].astype(float)
    end=np.r_[np.flatnonzero(a[:-1]!=a[1:]),len(y)-1]
    n=end+1;pos=y.cumsum()[end];neg=n-pos
    P,N=pos[-1],neg[-1]
    result={'base_error':P/len(y),'auc':'','ap':''}
    if P and N:
        result.update(auc=np.sum(np.diff(np.r_[0,neg])*(pos+np.r_[0,pos[:-1]])*.5)/(P*N),
                      ap=np.sum(np.diff(np.r_[0,pos])*pos/n)/P)
    for k in (10,20,30):
        cut=k*len(y)/100
        top=np.interp(cut,np.r_[0,n],np.r_[0,pos])/cut
        result['top'+str(k)]=top
        result['lift'+str(k)]=rate(top,P/len(y))
    return result
def reliability(j,d):
    d=d[d[:,6]>0]
    tr=j.adv[d[:,2].astype(int),d[:,0].astype(int),d[:,1].astype(int)]
    mask=np.abs(tr)>1e-4
    if not mask.any():return []
    wrong=tr[mask]*d[mask,4]<0
    return [dict(metric=name,**rank_metrics(np.round(d[mask,k],12),wrong))
        for k,name in enumerate(['Margin','Disagree','Critic','Entropy','Impact','DA'],8)]
def recommendation(j,s,a,t,z):
    size=j.e.H*j.S*j.A
    u=(t*j.S+s)*j.A+a
    counts=np.bincount(u,minlength=size).reshape(-1,j.A)
    sums=np.bincount(u,z,minlength=size).reshape(-1,j.A)
    q=np.where(counts>0,sums/np.maximum(counts,1),-np.inf)
    greedy=np.isclose(q,q.max(1,keepdims=True),rtol=0,atol=1e-10)
    policy=greedy/greedy.sum(1,keepdims=True)
    seen=counts.sum(1)>0
    policy[~seen]=j.p[np.flatnonzero(~seen)%j.S]
    which=j.kt*j.S+j.ks
    actions=policy[which]
    acc=j.kw@np.sum(actions*(j.kq>=j.opt[:,None]-1e-10),axis=1)
    regret=j.kw@(j.opt-np.sum(actions*j.kq,axis=1))
    return acc,regret,j.kw@seen[which],j.kw@np.all(counts[which]>0,axis=1)
def gradient(j,s,a,z,n):
    q=np.bincount(s*j.A+a,z,minlength=j.S*j.A).reshape(j.S,j.A)
    return (q-j.p*q.sum(1,keepdims=True))/n
def improvement(j,grad,scale):
    x=j.p*np.exp(scale*grad)
    return j.success(x/x.sum(1,keepdims=True))-j.base
def diagnostic(j,method,share=.2,K=5,fresh=False,stage=0):
    trace,d=j.run(method,1,share=share,K=K,fresh=fresh,seed=j.seed+stage*100000)
    s,a,t=d[:,:3].astype(np.int32).T
    g,z=d[:,4],d[:,5]
    tr=j.adv[t,s,a]
    valid=np.abs(tr)>1.e-4
    candidate=(d[:,6]>0)&valid
    key=j.key[t,s]&valid
    pick=(d[:,7]>0)&valid
    assert not np.any((~pick)&valid&(g!=z))
    old=g*tr;new=z*tr
    fix=(old<0)&(new>0)&pick
    harm=(old>0)&(new<0)&pick
    net=(fix.sum()-harm.sum())
    keynet=(fix&key).sum()-(harm&key).sum()
    x=trace[-1]
    acc,reg,cov,full=recommendation(j,s,a,t,z)
    grad=gradient(j,s,a,z,x[3])
    # Compare on the identical sample of trunks before and after replacement.
    before=gradient(j,s,a,g,x[3])
    baseacc,basereg,_,_=recommendation(j,s,a,t,g)
    delta=improvement(j,grad,1.2)
    row=dict(group=j.group,env=j.name,seed=j.seed,stage=stage,method=method,share=share,K=K,fresh=int(fresh),
        spent=x[0],branch=x[2],trunks=x[3],selected=int(x[6]),eligible=int(candidate.sum()),
        wrong=int((pick&(old<0)).sum()),fix=int(fix.sum()),harm=int(harm.sum()),net=int(net),
        corrected_positive=int((fix&(tr>0)).sum()),corrected_negative=int((fix&(tr<0)).sum()),
        fix_rate=rate(fix.sum(),(pick&(old<0)).sum()),harm_rate=rate(harm.sum(),(pick&(old>0)).sum()),
        zero=int((pick&(new==0)).sum()),net1000=rate(1000*net,x[2]),keynet=int(keynet),
        mse=np.mean((z[key]-tr[key])**2) if key.any() else '',sign=np.mean(new[key]>0) if key.any() else '',
        error_loss=np.mean(np.abs(tr[key])*(new[key]<0)) if key.any() else '',
        bias=np.mean(z[key]-tr[key]) if key.any() else '',grad_err=np.sum((grad-j.g)**2),
        grad_align=np.sum(grad*j.g)/max(1e-14,np.sum(j.g**2)),
        acc=acc,regret=reg,seen=cov,all_actions=full,acc_change=acc-baseacc,regret_change=reg-basereg,
        gain=delta,correction_gain=delta-improvement(j,before,1.2),
        gain_norm=improvement(j,grad,.10/max(1e-12,np.linalg.norm(grad))))
    return row,d,grad-j.g
def run(dest,jobs,seeds):
    sub=dest/'evaluation'
    sub.mkdir()
    tic=time.perf_counter();stats=[];detect=[];bias=[]
    for i,weak in jobs:
        group='weak' if weak else 'ordinary' if i<4 else 'special' if i<14 else 'control'
        errors={}
        snaps=np.load(dest/'training'/f'{group}_{i}.npz')
        for seed in seeds:
            j=Job(i,seed,weak)
            for stage in (0,1,2,3):
                if stage:j.set_policy(snaps[f'snap{seed}'][stage-1])
                methods=['GAE','Random','DA'] if stage else METHODS
                grid=[(m,.2,5,False) for m in methods]
                if stage==0:
                    grid.extend((m,x,5,False) for m in ['Random','DA'] for x in (.05,.1,.4))
                    grid.extend(('DA',.2,k,False) for k in (2,3,9,17))
                    grid.extend((m,.2,5,True) for m in ['DA','Random','Pre'])
                for method,share,k,fresh in grid:
                    row,d,err=diagnostic(j,method,share,k,fresh,stage)
                    stats.append(row)
                    if not stage and share==.2 and k==5:
                        errors.setdefault((method,fresh),[]).append(err)
                    if method=='GAE':
                        detect.extend(dict(group=j.group,env=j.name,seed=seed,stage=stage,**r) for r in reliability(j,d))
        for (m,fresh),vals in errors.items():
            v=np.stack(vals)
            bias.append(dict(group=group,env=j.name,method=m,fresh=int(fresh),
                mean_error2=np.sum(v.mean(0)**2),noise=np.sum(v.var(0,ddof=1))/len(vals),
                bias2_corrected=np.sum(v.mean(0)**2)-np.sum(v.var(0,ddof=1))/len(vals)))
        print(group,i,len(stats),round(time.perf_counter()-tic,1),flush=True)
        save(sub/f'{group}_{i}.csv',[r for r in stats if r['group']==group and r['env']==j.name])
    save(sub/'diagnostic.csv',stats);save(sub/'ranking.csv',detect);save(sub/'bias.csv',bias)
    (sub/'seconds.txt').write_text(str(time.perf_counter()-tic))
if __name__=='__main__':run(*config())

