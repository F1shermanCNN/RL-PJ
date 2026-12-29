"""Paired summaries and plots from completed runs. No training DLL needed."""
import sys,csv,json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent/'results'/sys.argv[1]
meta=json.loads((root/'meta.json').read_text())
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def group(r):
    return [r['group']]+(['equal' if r['env'].endswith('_matched') else 'prefix'] if r['group']=='special' else [])
def avg(a,k):return np.mean([float(r[k]) for r in a])
data=read('seeds');stages=read('stages')
seeds=meta['seeds'];methods=list(meta['methods'])
assert len(data)==14*len(seeds)*len(methods)*len(meta['learning_rates'])
assert len(stages)==7*len(data)
metrics='success auc early mid branch net fix harm picks updates trunks hit cost stopped stop_at'.split()
def aggregate(a,keys,fields):
    buckets={}
    for r in a:
        for g in group(r):
            key=(g,)+tuple(r[k] for k in keys)
            buckets.setdefault(key,[]).append(r)
    return [dict(zip(['group']+keys,k),n=len(v),**{f:avg(v,f) for f in fields}) for k,v in buckets.items()]
summary=aggregate(data,['lr','method'],metrics)
save('summary',summary)
maps=aggregate(data,['lr','method','env'],metrics)
save('maps',[r for r in maps if r['group'] in ('ordinary','special')])
st=aggregate(stages,['lr','method','lo','hi'],'branch picks valid fix harm net success'.split())
save('timecourse',st)
idx={(r['group'],r['lr'],r['method'],int(r['seed'])):r for r in aggregate(data,['lr','method','seed'],metrics)}
def values(g,m,k,lr='1.2'):return np.array([idx[g,lr,m,s][k] for s in seeds])
def mean(g,m,k):return values(g,m,k).mean()
pairs=[]
for lr in map(str,meta['learning_rates']):
    for g in ('special','ordinary','prefix','equal'):
        for m in methods:
            for ref in ['GAE','DA','Low2','Low4','Rise4','RandFade','DiffFade','E10']:
                if m==ref or ref not in methods:continue
                for k in ('success','auc','hit','cost','net','branch'):
                    z=values(g,m,k,lr)-values(g,ref,k,lr)
                    pairs.append(dict(group=g,lr=lr,method=m,ref=ref,metric=k,delta=z.mean(),positive=(z>1e-12).sum(),negative=(z< -1e-12).sum(),sd=z.std(ddof=1),minimum=z.min(),maximum=z.max()))
save('paired',pairs)
if 'Rise4' not in methods:sys.exit()
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aab9c5','xtick.major.size':0,'ytick.major.size':0,'font.size':11})
b,t,c,g='#2959A2','#008376','#C44D22','#637994'
fig,((a,d),(e,f))=plt.subplots(2,2,figsize=(13,7.8))
for ax in (a,d,e,f):
    ax.grid(axis='y',color='#e6edf4');ax.set_axisbelow(True)
for m,color,label in [('DA',c,'全程 20%'),('Low4',b,'全程 4%'),('Low4Fade',t,'4% → 0%')]:
    rr=[r for r in st if r['method']==m and r['group']=='special' and r['lr']=='1.2']
    a.plot([0]+[float(r['hi'])*100 for r in rr],np.cumsum([0]+[r['net'] for r in rr]),'o-',label=label,color=color,lw=2,ms=4)
a.axhline(0,color=g,lw=.8);a.legend(frameon=False,ncol=1,loc='lower left',fontsize=10)
a.set_xlabel('扣除历史采样后的训练进度（%）')
a.set_title('累计净纠错次数  /  错转对减去对转错',loc='left',pad=12)
ms=['E10','Rise4','Low2','Low4Fade'];names=['前 10%','0 → 4%','恒定 2%','4% → 0']
v=[100*(mean('special',m,'success')-mean('special','GAE','success')) for m in ms]
d.bar(names,v,color=[g,g,b,t],width=.56);d.axhline(0,lw=.8,color=g)
for i,x in enumerate(v):d.text(i,x+(.015 if x>=0 else -.015),f'{x:+.3f}',va='bottom' if x>=0 else 'top',ha='center')
d.set_ylim(min(-.1,min(v)-.08),max(v)+.09)
d.set_title('相近分支开销  /  最终成功率相对 GAE（百分点）',loc='left',pad=12)
for i,(m,label) in enumerate([('DA','全程 20%'),('Low2','恒定 2%'),('Low4Fade','4% → 0')]):
    v=(values('special',m,'success')-values('special','GAE','success'))*100
    e.scatter(np.arange(len(seeds))+1,v,color=[c,b,t][i],label=label,s=38)
e.set_xticks(np.arange(len(seeds))+1);e.axhline(0,color=g,lw=.8);e.legend(frameon=False,ncol=3,fontsize=9,loc='lower right')
e.set_title('每个种子的最终成功率差  /  相对 GAE（百分点）',loc='left',pad=12)
e.set_xlabel('配对种子序号')
v=[100*(mean(h,'Low4Fade','success')-mean(h,'GAE','success')) for h in ['ordinary','prefix','equal']]
f.bar(['普通图','单岔路变长组','等长岔路数组'],v,color=[g,b,t],width=.55)
for i,x in enumerate(v):f.text(i,x+(.018 if x>=0 else -.018),f'{x:+.3f}',va='bottom' if x>=0 else 'top',ha='center')
f.axhline(0,color=g,lw=.8);f.set_ylim(min(-.13,min(v)-.12),max(v)+.13)
f.set_title('4% 衰减至零  /  不同地图相对 GAE（百分点）',loc='left',pad=12)
fig.subplots_adjust(left=.068,right=.98,bottom=.15,top=.83,hspace=.59,wspace=.19)
fig.text(.038,.92,'什么时候值得用 Vine-Q 复核 GAE？',fontsize=22,weight='bold',color='#17375d')
fig.text(.038,.039,f'{len(seeds)} 个配对种子   /   12 万步上限   /   学习率 1.2。前三图为特殊地图均值。百分比为分支预算参数，前 10% 指只在训练前十分之一使用 20% 参数。',color='#45627a')
for ext in ['png','pdf']:fig.savefig(root/('overview.'+ext),dpi=120)

