from .run import *
d=ROOT/'standard'
rows=read(d/'seeds.csv')
cost=read(d/'cost.csv')
a=read(ROOT.parent/'vineppo/results/standard_analysis/combined.csv')
assert len(rows)==1700 and len(cost)==400
names=[m[0] for m in METHODS]
ppo=dict(GAE='PPO_GAE',Dense='PPO_Q',Sparse='SparseQ',GAE_Q='GAE_Q')
def val(group,m,k,source=rows,env=None):
    sub=sorted([r for r in source if r.get('group','ordinary')==group and r['method']==m and (not env or r['env']==env)],key=lambda r:(r['env'],r['seed']))
    assert len(sub)==(1 if env else dict(ordinary=4,special=10,weak=3)[group])*20
    return np.array([float(r[k]) if r[k] else np.nan for r in sub]).reshape(-1,20)
ids=np.random.default_rng(81234).integers(0,20,(20000,20))
def paired(x,y):
    z=x-y
    ds=z.mean(0)
    l,h=np.quantile(ds[ids].mean(1),[.025,.975])
    return dict(delta=z.mean(),low=l,high=h,greater=int((z>0).sum()),lower=int((z<0).sum()),n=z.size)
summary=[];pairs=[]
for g in ('ordinary','special','weak'):
    for m in names:
        r=dict(group=g,method=m,with_ppo="")
        for k in ['success','branch','trunks','updates','at32','steps32','timed','ms','fixed_mse','fixed_sign','mse','sign']:
            x=val(g,m,k)
            r[k]=x.mean()
            if m!='GAE_Q':pairs.append(dict(group=g,test='GAE_Q',ref=m,key=k,**paired(val(g,'GAE_Q',k),x)))
        r['hits']=np.isfinite(val(g,m,'cost95')).sum()
        if m in ppo:
            y=val(g,ppo[m],'success',a)
            r['with_ppo']=y.mean()
            pairs.append(dict(group=g,test=m,ref=ppo[m]+'_4epochs',key='success',**paired(val(g,m,'success'),y)))
        summary.append(r)
        print(g,m,*[round(float(r[k]),5) for k in ('success','at32','timed','trunks','updates','branch','hits')])
out=[]
for m in names:
    r=dict(method=m)
    for k in ['cost9500','cost9978']:
        x=val('ordinary',m,k,cost)
        r[k+'_hits']=np.isfinite(x).sum()
        r[k]=x.mean() if np.isfinite(x).all() else ''
        r[k+'_median']=np.sort(np.nan_to_num(x,nan=np.inf).ravel())[39:41].mean()
        if np.isfinite(x).all() and m!='GAE_Q':
            pairs.append(dict(group='ordinary',test='GAE_Q',ref=m,key=k,**paired(val('ordinary','GAE_Q',k,cost),x)))
    out.append(r)
    print(m,r)
permap=[]
for g in ['ordinary','special','weak']:
    for e in dict.fromkeys(r['env'] for r in rows if r['group']==g):
        r=dict(group=g,env=e)
        for m in names:r[m]=val(g,m,'success',env=e).mean()
        r.update(paired(val(g,'GAE_Q','success',env=e),val(g,'GAE','success',env=e)))
        permap.append(r)
save(d/'summary.csv',summary)
save(d/'paired.csv',pairs)
save(d/'goals.csv',out)
save(d/'maps.csv',permap)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
fig,axes=plt.subplots(2,2,figsize=(11.6,6.6))
for i,g in enumerate(('ordinary','special')):
    for j,k in enumerate(('fixed_mse','success')):
        ax=axes[i,j]
        for n,m in enumerate(names):
            v=val(g,m,k).mean(0)
            u=v.mean()
            lo,hi=np.quantile(v[ids].mean(1),[.025,.975])
            color={'GAE_Q':'#067c72','GAE':'#234567','Dense':'#b85b34'}.get(m,'#78899a')
            ax.barh(n,u,height=.58,color=color)
            ax.plot([lo,hi],[n,n],color='#102435',lw=1.5)
            ax.text(hi+(.002 if not j else .01),n,f'{u:.2%}' if j else f'{u:.4f}',va='center',fontsize=10)
        ax.set_yticks(range(5),['RF + BL','GAE','Dense Vine-Q','Sparse Vine-Q','GAE + Q'] if not j else ['']*5)
        ax.invert_yaxis()
        ax.set_xlim(0,[.205,.265][i] if not j else [1.22,.94][i])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.set_title(('普通图' if not i else '特殊图')+('   /   关键动作均方误差 ↓' if not j else '   /   最终成功率 ↑'),loc='left',fontsize=12)
fig.subplots_adjust(top=.83,left=.14,bottom=.1,right=.99,wspace=.08,hspace=.28)
fig.text(.035,.92,'单次策略梯度更新下的信用分配与任务成功率',fontsize=17,weight='bold',color='#183954')
fig.text(.035,.035,'每组 20 个种子，细线为种子重采样 95% 区间。左侧冻结策略、右侧独立训练，各限 12 万步。特殊图最高出口成功率为 80%。',fontsize=9.5)
for ext in ['pdf','png']:fig.savefig(d/('comparison.'+ext),dpi=130)


