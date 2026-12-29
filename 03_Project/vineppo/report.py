"""python -m vineppo.report quick quick_ext"""
from .run import *
import sys
base,ext=sys.argv[1:]
root=ROOT/'results'
dest=root/(base+'_analysis')
dest.mkdir(exist_ok=False)
def read(tag,f='seeds.csv'):
    with (root/tag/f).open(encoding='utf-8-sig') as file:return list(csv.DictReader(file))
frozen={(r["group"],r["env"],r["seed"],r["method"]):r for r in read(base+"_frozen","frozen.csv")}
rows=[]
for tag in (base,ext):
    meta=json.loads((root/tag/'meta.json').read_text())
    spec={name:epochs or (1 if m<2 else 4) for m,k,p,name,epochs in meta['methods']}
    data=read(tag)
    for env in sorted(set(r['env'] for r in data)):
        with np.load(root/tag/(env+'.npz')) as f:
            for r in data:
                if r['env']!=env:continue
                key='_'.join(r[k] for k in ['group','env','seed','method'])
                tr=f[key+'_time']
                i=32//spec[r['method']]
                r['at32']=tr[i,4]
                r['steps32']=tr[i,0]
                pair=frozen[tuple(r[k] for k in ("group","env","seed","method"))]
                for k in ("mse","sign","visits"):r["fixed_"+k]=pair[k]
                rows.append(r)
def avg(a,k):return np.mean([float(r[k]) for r in a if r[k]!=''])
keys='fixed_mse fixed_sign fixed_visits start success mse sign all_mse trunks batches branch timed batch8 cost8 at32 steps32 clip ms history_ms probe_steps'.split()
summary=[]
for group in ['ordinary','special','weak']:
    for name in sorted(set(i['method'] for i in rows)):
        a=[i for i in rows if i['method']==name and i['group']==group]
        summary.append(dict(group=group,method=name,n=len(a),**{k:avg(a,k) for k in keys},
                            hit80=sum(bool(i['cost80']) for i in a),hit95=sum(bool(i['cost95']) for i in a)))
save(dest/'summary.csv',summary)
save(dest/'combined.csv',rows)
ref={(r['env'],r['seed']):r for r in rows if r['group']!='weak' and r['method']=='PPO_GAE'}
pairs=[]
for r in rows:
    if r['group']=='weak':
        t=ref[r['env'],r['seed']]
        if r['method']=='PPO_GAE':
            pairs.append(dict(env=r['env'],seed=r['seed'],base=t['success'],weak=r['success'],mse=t['mse'],weak_mse=r['mse']))
save(dest/'critic.csv',pairs)
cost=read(base+'_cost','cost.csv')
out=[]
for m in sorted(set(r['method'] for r in cost)):
    a=[r for r in cost if r['method']==m]
    q=dict(method=m,total=len(a))
    for k in ['steps95','steps9978','match']:
        hits=[int(r[k]) for r in a if r[k]]
        q[k+'_hits']=len(hits)
        q[k]=np.mean(hits) if len(hits)==len(a) else ''
    print(q)
    out.append(q)
save(dest/'cost_summary.csv',out)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
methods=['VineQ','PPO_Q','VinePPO','VinePPO_K1','SparseQ','GAE_Q','PPO_GAE']
labels=['Vine-Q','PPO + Vine-Q','VinePPO (4)','VinePPO (1)','Sparse Q','GAE + Q','PPO + GAE']
colors=['#718295','#3C628D','#BB582D','#DF946F','#138278','#027369','#203655']
fig,axes=plt.subplots(1,3,figsize=(13,5.1),sharey=True)
for ax,(group,key,title) in zip(axes,[('ordinary','success','普通地图  /  成功率 ↑'),('special','success','特殊地图  /  成功率 ↑'),('ordinary','fixed_mse','普通地图  /  关键动作误差 ↓')]):
    vals=[next(r[key] for r in summary if r['group']==group and r['method']==m) for m in methods]
    ax.barh(labels,vals,color=colors,height=.53)
    ax.set_xlim(0,max(vals)*1.27)
    for j,value in enumerate(vals):ax.text(value+max(vals)*.025,j,f'{value:.2%}' if key=='success' else f'{value:.4f}',va='center',fontsize=10)
    ax.set_title(title,fontsize=13,pad=13)
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(length=0)
axes[0].invert_yaxis()
fig.subplots_adjust(left=.15,right=.99,top=.78,bottom=.14,wspace=.09)
fig.text(.025,.91,'减少分支能恢复成功率，局部误差要单独检验',fontsize=18,weight='bold',color='#203655')
fig.text(.025,.04,base+'   |   训练上限 12 万步，配对种子数为 '+str(len(meta["seeds"]))+'。误差用冻结策略另测，预算同为 12 万步。VinePPO 括号内为每状态的额外续采次数。',fontsize=10)
fig.savefig(dest/(base+'.png'),dpi=140)
