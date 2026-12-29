"""Run python -m bcgw.mk_plot after extended run."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from vine_v2.run import save
root=Path('results_bcgw/mk/extended')
def read(name):
    with open(root/(name+'.csv')) as f:return list(csv.DictReader(f))
f,t,l=map(read,['frozen','train','local'])
assert len(f)==len(t)==15680 and len(l)==3920
def mat(rows,key):return np.array([float(r[key]) for r in rows]).reshape(14,20,-1)
def ident(r):return tuple(r[k] for k in ('method','M','K','P'))
assert all(ident(r)==ident(f[i%56])==ident(t[i]) and r['seed']==t[i]['seed']==str(7801+i//56%20) and r['env']==t[i]['env'] for i,r in enumerate(f))
envs=[r['env'] for r in f[::1120]]
assert len(set(envs))==14 and all(l[i]['env']==envs[i//280] for i in range(len(l)))
for rows in (f,t):
 assert np.all(mat(rows,'spent')<=120000)
 assert np.all(mat(rows,'branches')<=mat(rows,'branch_steps'))
assert np.all(mat(l,'visits').std(2)==0)
for i in (1,4,8,13):assert np.array_equal(mat(l,'high_mse')[:,:,i],mat(l,'high_mse')[:,:,1])
groups={**{e:slice(i,i+1) for i,e in enumerate(envs)},'ordinary':slice(4),'special':slice(4,14)}
metrics={k:mat(f,k) for k in ('high_mse','high_sign','gradient_error','trunks','coverage','branch_steps','spent','mse','fork_mse')}
metrics.update({k:mat(t,k) for k in ('success','updates')})
local={k:mat(l,k) for k in ('high_mse','local_grad','value_mse','high_sign')}
for x in [*metrics.values(),*local.values()]:assert np.isfinite(x).all()
def frontier(x,y):
 return [not np.any((x<=a)&(y<=b)&((x<a)|(y<b))) for a,b in zip(x,y)]
def avg(d,sl):return {k:x[sl].mean((0,1)) for k,x in d.items()}
rows=[];probes=[];tests=[]
draw=np.random.default_rng(536).integers(20,size=(10000,20))
def spec(i):return {k:f[i][k] for k in ('method','M','K','P')}
for group,sl in groups.items():
 a=avg(metrics,sl)
 mask=frontier(a['high_mse'],a['gradient_error'])
 for i in range(56):
    rows.append(dict(env=group,**spec(i),pareto=int(mask[i]),**{k:('' if k=='fork_mse' and sl.stop<=4 else v[i]) for k,v in a.items()}))
 for i in range(14):
    probes.append(dict(env=group,M=l[i]['M'],K=l[i]['K'],**{k:v[i] for k,v in avg(local,sl).items()}))
 def compare(d,i,j,label):
    for k,x in d.items():
        if k=='fork_mse' and sl.stop<=4: continue
        diff=(x[sl,:,i]-x[sl,:,j]).mean(0)
        lo,hi=np.percentile(diff[draw].mean(1),[2.5,97.5])
        tests.append(dict(env=group,comparison=label,metric=k,diff=diff.mean(),low=lo,high=hi))
 for i in range(2,56):
    for j in [0,1,16]:
        if i!=j:compare(metrics,i,j,str(ident(f[i]))+' minus '+str(ident(f[j])))
 for i,j in [(5,8),(9,13),(2,4),(0,1)]:compare(local,i,j,'probe 1xB minus Bx1 B='+l[i]['K'])
 for i,j in [(7,10),(16,31),(2,50),(4,6),(11,15)]:compare(metrics,i,j,str(ident(f[i]))+' minus '+str(ident(f[j])))
save(root/'summary.csv',rows);save(root/'probes.csv',probes);save(root/'paired.csv',tests)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
colors=['#006e70','#da541c','#324667','#9055a2']
fig,ax=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.075,right=.97,bottom=.13,top=.82,hspace=.45,wspace=.18)
fig.text(.045,.94,'同样的采样预算，应该多抽动作还是多次验证同一动作？',size=20,weight='bold')
fig.text(.045,.89,'上排固定每个决策 8 条模拟结果，下排固定每种配置 12 万交互步。各环境先对 20 个种子取均值，再对地图等权平均。',color='#475b70')
for i,(label,sl) in enumerate([('普通地图',slice(4)),('特殊地图',slice(4,14))]):
 for j,k in enumerate(['high_mse','local_grad']):
    a=ax[0,j]
    z=avg(local,sl)[k][5:9]
    a.plot(range(4),z,'o-',color=colors[i],label=label,lw=2.4)
    a.set_xticks(range(4),['1 × 8','2 × 4','4 × 2','8 × 1'])
    a.set_xlabel('M × K')
    a.set_title(['原动作优势 MSE ↓','单个状态的梯度平方误差 ↓'][j],weight='bold')
    a.legend(frameon=False,loc='upper left' if not j else 'upper right')
 a=ax[1,i];d=avg(metrics,sl)
 x=d['high_mse'];y=d['gradient_error']
 a.set_yscale('log')
 for ids,marker,color,title in [(range(17,32),'x','#9da7b3','随机'),(range(2,17),'o',colors[0],'结构选点'),(range(32,56),'^',colors[1],'降低 P'),([0],'s',colors[2],'RF_BL'),([1],'D',colors[3],'GAE')]:
    a.scatter(x[ids],y[ids],color=color,s=44,label=title,marker=marker,zorder=3)
 ix=sorted(np.where(frontier(x,y))[0],key=lambda j:x[j])
 a.plot(x[ix],y[ix],'--',lw=1.2,color='#778192')
 a.set_title(label+'   /   全局梯度平方误差 ↓',weight='bold')
 a.set_xlabel('关键决策的原动作优势 MSE ↓')
 a.margins(x=.09,y=.14)
for a in ax.flat:
 a.grid(axis='y',alpha=.22);a.spines[['top','right']].set_visible(False)
fig.legend(*ax[1,0].get_legend_handles_labels(),ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,.041))
fig.text(.5,.02,'下排越靠左下越好，虚线连接未被其他配置同时超越的均值点。关键决策统一采用动作成功概率差至少 0.10 的标准。',ha='center',size=10,color='#475b70')
def output(name):
 fig.savefig(root/(name+'.png'),dpi=165);fig.savefig(root/(name+'.pdf'));plt.close(fig)
output('balance')
fig,ax=plt.subplots(2,2,figsize=(13,8))
fig.subplots_adjust(left=.07,right=.975,bottom=.12,top=.81,hspace=.39,wspace=.19)
fig.text(.045,.935,'降低分支频率能恢复训练表现，但局部收益随之减小',size=19,weight='bold')
fig.text(.045,.88,'固定 M = 1，每次分支的 K 包含原始结果。P = 0 时回到 RF_BL。上排为冻结策略诊断，下排为独立训练后的成功概率。',color='#475b70')
for i,(label,sl) in enumerate([('普通地图',slice(4)),('特殊地图',slice(4,14))]):
 d=avg(metrics,sl)
 for j in range(2):
    a=ax[j,i]
    v=d['success']*100 if j else d['high_mse']
    for n,(k,start,end) in enumerate([(2,50,2),(5,41,16),(8,47,7)]):
        a.plot(range(5),v[[0,start,start+1,start+2,end]],'o-',lw=2,color=colors[n],label='K = '+str(k))
    a.axhline(v[1],ls='--',color=colors[3],label='GAE')
    a.set_title(label+'   /   '+('训练成功率（%）↑' if j else '关键决策的原动作优势 MSE ↓'),weight='bold')
    a.set_xticks(range(5),['0','12.5%','25%','50%','100%'])
    a.grid(axis='y',alpha=.2);a.spines[['top','right']].set_visible(False)
    if j:a.set_xlabel('候选节点分支概率 P')
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
output('frequency')
