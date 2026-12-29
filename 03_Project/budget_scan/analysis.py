from pathlib import Path
import numpy as np,csv,json
from collections import defaultdict
root=Path(__file__).parent/'results'
lock=json.loads((root/'locked.json').read_text())
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,a):
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
keys='success auc branch net updates cost hit'.split()
points={};clumps=defaultdict(list)
for file in ['selection','validation','newmaps']:
    rows=read(file);print(file,len(rows))
    assert len(rows)=={'selection':6400,'validation':35840,'newmaps':1120}[file]
    for r in rows:
        p=(float(r['mu']),float(r['tilt']))
        k=(r['group'] if file!='selection' else 'selection',float(r['lr']),p,int(r['seed']),int(r['idx']))
        assert k not in points and float(r['spent'])<=120000
        points[k]=[float(r[x]) for x in keys]
        clumps[k[:3]].append(k)
        if r['group']=='special' and file=='validation':clumps['prefix' if k[-1]<9 else 'equal',k[1],p].append(k)
arrays={}
for k,ls in clumps.items():
    n=5 if k[0]=='selection' else 20
    arrays[k]=np.array([points[z] for z in sorted(ls)]).reshape(n,-1,len(keys)).mean(1)
    if k[1]==.3:arrays[k[0],0,k[2]]=(arrays[k]+arrays[k[0],1.2,k[2]])/2
boot=np.random.default_rng(803).multinomial(20,np.ones(20)/20,size=20000)/20
def contrast(z):
    lo,hi=np.quantile(boot@z,[.025,.975])
    return np.array([z.mean(),lo,hi])*100
sumrows=[];out=[]
for (g,l,p),a in arrays.items():
    r=dict(group=g,lr=l,mu=p[0],tilt=p[1],**dict(zip(keys,a.mean(0))))
    sumrows.append(r)
    if g=='selection':continue
    for ref in [(0,0),(4,0),(2,0),(4.5,0),(4,.5),(2,1)]:
        for j in (0,1):
            z=a[:,j]-arrays[g,l,ref][:,j]
            avg,low,high=contrast(z)
            out.append(dict(group=g,lr=l,mu=p[0],tilt=p[1],ref_mu=ref[0],ref_tilt=ref[1],metric=keys[j],delta_pp=avg,low=low,high=high,wins=sum(z>1e-12)))
save('means',sumrows);save('paired',out)
fixed=sorted(p[0] for g,l,p in arrays if g=='special' and l==0 and not p[1])
for g in ['selection','special','ordinary','new']:
    for l in [0,1.2,.3]:
        a=[r for r in sumrows if r['group']==g and r['lr']==l]
        print(g,l,[(x['mu'],x['tilt'],round(float(x[k])*100,4)) for k in ['success','auc'] for x in [max([r for r in a if not r['tilt']],key=lambda r:r[k]),max(a,key=lambda r:r[k])]])

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b4c1cc','xtick.major.size':0,'ytick.major.size':0,'font.size':11})
green,blue,navy,accent='#008071','#295BB1','#132f49','#b24821'
def finish(name):
    for ext in ['pdf','png']:fig.savefig(root/(name+'.'+ext),dpi=130)
    plt.close(fig)
def line(ax,xs,l,c,label):
    z=np.array([arrays['special',l,(m,0)][:,0] for m in xs])-arrays['special',l,(0,0)][:,0]
    avg,lo,hi=np.array([contrast(v) for v in z]).T
    ax.fill_between(xs,lo,hi,color=c,alpha=.12)
    ax.plot(xs,avg,'o-',lw=2,color=c,label=label,ms=4)
    ax.scatter(4,avg[xs.index(4)],s=100,facecolor='white',edgecolor=c,lw=2.4,zorder=9)
    return avg
fig,(a,d)=plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={'width_ratios':[1.55,1]})
for ax in (a,d):
    ax.grid(axis='y',color='#e4ebef');ax.axvline(4,color=accent,ls=':',lw=1.6)
    ax.set_xlabel('固定分支预算参数（%）',labelpad=8)
a.axhline(0,color='#647990',ls='--',lw=1.2)
a.set_ylabel('相对 GAE 的最终成功率变化（百分点）')
a.set_xticks([0,2,4,6,8,10,12,15,20,25,30])
for l,c in [(1.2,blue),(.3,green)]:line(a,fixed,l,c,f'学习率 {l}')
a.legend(frameon=True,facecolor='white',framealpha=1,edgecolor='none',loc='lower left')
xs=[x for x in fixed if 2<=x<=8]
y=line(d,xs,0,green,'')
d.set_xticks(range(2,9));d.set_ylim(top=max(y)+.10)
for x in [2,4,5,6,8]:
    v=y[xs.index(x)];d.annotate(f'{v:+.3f}',(x,v),xytext=(0,16 if x==4 else -20),textcoords='offset points',ha='center',fontsize=10,color=navy)
a.set_title('全范围  /  两档学习率分列',loc='left',color=navy,weight='bold')
d.set_title('局部放大  /  两档学习率等权平均',loc='left',color=navy,weight='bold')
fig.subplots_adjust(left=.085,right=.97,bottom=.23,top=.75,wspace=.22)
fig.text(.036,.902,'分支预算与训练收益',fontsize=21,weight='bold',color=navy)
fig.text(.036,.822,'10 张特殊地图  /  20 个验证种子  /  每组 12 万步。空心点标出固定 4%，阴影为相对 GAE 的逐点配对 95% 区间。',color=navy)
fig.text(.036,.055,'横轴按预算参数的数值比例绘制，折线连接实测均值。局部图放大纵轴，区间反映种子波动。',color='#48627b')
finish('curve')

means=[1,2,3,4,5,6,8];tilts=[-1,-.5,0,.25,.5,.75,1]
heat=np.array([[100*(arrays['special',0,(m,d)][:,0]-arrays['special',0,(0,0)][:,0]).mean() for d in tilts] for m in means])
fig,ax=plt.subplots(figsize=(10,6.2))
fig.subplots_adjust(left=.115,right=.98,bottom=.19,top=.777)
ax.imshow(heat,cmap='GnBu',aspect='auto',vmin=heat.min()-.02,vmax=heat.max()+.025)
for i,m in enumerate(means):
    for j,d in enumerate(tilts):
        v=heat[i,j];ax.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if v>heat.min()+.58*np.ptp(heat) else navy,weight='bold' if v==heat[:,j].max() else 'normal')
ax.set_xticks(range(7),['0 → 2','0.5 → 1.5','1 → 1','1.25 → 0.75','1.5 → 0.5','1.75 → 0.25','2 → 0'])
ax.set_yticks(range(7),[str(i)+'%' for i in means]);ax.set_ylabel('平均预算参数 μ',labelpad=12)
ax.set_xlabel('起始 → 终止（平均预算 μ 的倍数）',labelpad=10)
ax.add_patch(plt.Rectangle((-.49,2.52),6.98,.96,fill=False,ec='#ed9c36',lw=2))
fig.text(.05,.91,'平均分支预算与分配方式',fontsize=20,color=navy,weight='bold')
fig.text(.05,.838,'相对 GAE 的最终成功率增量（百分点）。每列加粗该分配方式的最高均值，橙框标出平均预算 4%。',color=navy)
fig.text(.05,.035,'特殊图验证集，学习率 1.2 和 0.3 等权。由左至右为递增、恒定和不同程度的线性衰减。',color='#48627b')
finish('heatmap')
peaks=[]
for l in [0,1.2,.3]:
    for k in [0,1]:
        for ds in [[0],tilts,tilts[3:]]:
            grid=fixed if ds==[0] else means
            y=np.array([np.mean([arrays['special',l,(m,d)][:,k] for d in ds],axis=0) for m in grid])
            j=y.mean(1).argmax()
            z=np.array(grid)[(boot@y.T).argmax(1)]
            row=dict(lr=l,metric=keys[k],scope={1:'fixed',7:'all',4:'decay'}[len(ds)],peak=grid[j],bootstrap_p025=np.quantile(z,.025),bootstrap_p975=np.quantile(z,.975),freq4=np.mean(z==4))
            peaks.append(row)
            print(row)
save('peaks',peaks)
print(heat.round(3))

