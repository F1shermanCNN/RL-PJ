"""Paired Standard analysis using only archived CSVs, no engine or training."""
from pathlib import Path
import csv,json
import numpy as np
root=Path(__file__).parent/'results'/'standard'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
meta=json.loads((root/'meta.json').read_text())
seeds=meta['seeds'];methods=list(meta['methods']);lr=meta['learning_rates']
rows=read('seeds')
maps=list(dict.fromkeys(r['env'] for r in rows))
keys='success auc early mid branch net hit cost fix harm picks updates'.split()
data=np.full((2,23,14,20,len(keys)),np.nan)
assert len(rows)==12880 and len(set(maps))==14 and seeds==list(range(10301,10321))
for r in rows:
    idx=lr.index(float(r['lr'])),methods.index(r['method']),maps.index(r['env']),seeds.index(int(r['seed']))
    assert np.isnan(data[idx][0]) and float(r['spent'])<=120000
    assert float(r['net'])==float(r['fix'])-float(r['harm'])
    assert float(r['branch'])<=meta['methods'][r['method']][1].get('share',.2)*120000
    assert (maps.index(r['env'])<4)==(r['group']=='ordinary')
    data[idx]=[float(r[k]) for k in keys]
assert np.isfinite(data).all()
groups={'special':list(range(4,14)),'ordinary':list(range(4)),'prefix':list(range(4,9)),'equal':list(range(9,14)),'no16':list(range(4,13)),'no8_16':list(range(4,12))}
groups.update({m:[i] for i,m in enumerate(maps)})
da='Low4Fade'
boot=np.random.default_rng(4702).multinomial(20,np.ones(20)/20,size=20000)/20
def block(l,m,g):
    return data[lr.index(l),methods.index(m),groups[g]]
def calc(l,m,g,k):return block(l,m,g)[:,:,keys.index(k)].mean()
def ci(z):
    # Resample complete seed vectors; multiple maps from a seed stay together.
    return np.quantile(np.einsum('ij,jk->ik',boot,z),[.025,.975],axis=0)
out=[]
for l in lr:
    for g in groups:
        for m in ['GAE','Low1','Low2','Low4','Low8','Rise4','DA','E10','RandFade','DiffFade','Auto4']:
            x=block(l,da,g);y=block(l,m,g);diff=x-y
            z=diff.mean(0);lo,hi=ci(z)
            for j,k in enumerate(keys):
                out.append(dict(lr=l,group=g,ref=m,metric=k,decay=x[:,:,j].mean(),baseline=y[:,:,j].mean(),
                    delta=z[:,j].mean(),low=lo[j],high=hi[j],wins=(z[:,j]>1e-12).sum(),losses=(z[:,j]<-1e-12).sum(),
                    map_wins=(diff[:,:,j].mean(1)>1e-12).sum(),maps=len(groups[g])))
write('contrasts',out)
print(len(out),'contrasts, elapsed training',meta['seconds'])

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.color':'#466077','ytick.color':'#20374B'})
index={(r['lr'],r['group'],r['ref'],r['metric']):r for r in out}
blue,green,navy,orange='#3566AD','#008171','#163149','#C54C29'
def panel(ax,l,k):
    refs=['GAE','DA','Low2','Low4','Rise4','RandFade','DiffFade']
    labels=['纯 GAE','固定 20%','固定 2%','固定 4%','0 → 4% 递增','随机选点衰减','仅分歧衰减']
    ax.set_yticks(range(len(refs)),labels)
    ax.set_ylim(6.6,-.7);ax.axvline(0,c='#8897A4',lw=1,ls='--')
    ax.grid(axis='y',color='#eef2f6')
    vals=[]
    for i,m in enumerate(refs):
        r=index[l,'special',m,k]
        low,mid,hi=[r[t]*100 for t in ['low','delta','high']]
        vals.extend([low,hi])
        color=green if low>0 else orange if hi<0 else blue
        ax.plot([low,hi],[i,i],lw=2.4,color=color);ax.scatter(mid,i,color=color,zorder=4,s=38)
        ax.text(1.02,i,f'{mid:+.3f}',transform=ax.get_yaxis_transform(),va='center',color=color,weight='bold')
    ax.set_xlim(min(0,min(vals))-.045,max(0,max(vals))+.045)
    ax.set_title(('最终成功率' if k=='success' else '全程平均成功率')+f'    /    学习率 {l}',fontsize=13,loc='left',color=navy,weight='bold',pad=10)
fig,axs=plt.subplots(2,2,figsize=(13,8))
for j,l in enumerate(lr):
    for i,k in enumerate(['success','auc']):panel(axs[i,j],l,k)
fig.subplots_adjust(left=.115,right=.90,bottom=.135,top=.813,wspace=.55,hspace=.41)
fig.text(.033,.927,'4% 逐步降到零，收益能否超过固定分支？',fontsize=21,weight='bold',color=navy)
fig.text(.034,.872,'特殊地图  /  衰减方案减去各行对照（百分点）。点为均值，横线为种子配对 95% 区间，虚线右侧有利于衰减。',color=navy)
fig.text(.034,.043,'每个种子先平均 10 张地图，再对 20 个种子重采样。绿色为区间全正，橙色为区间全负，蓝色为区间包含零。',color='#466077')
def savefig(name):
    for ext in ['pdf','png']:fig.savefig(root/(name+'.'+ext),dpi=118)
    plt.close(fig)
savefig('paired_effects')
fig,axs=plt.subplots(1,2,figsize=(13,6.6))
labels=['Maze','Holdout','Open','Eight','公共路径 +0','公共路径 +10','公共路径 +20','公共路径 +40','公共路径 +80','等长 1 岔路','等长 2 岔路','等长 4 岔路','等长 8 岔路','等长 16 岔路']
for ax,l in zip(axs,lr):
    d=np.array([[index[l,g,m,'success']['delta']*100 for m in ['GAE','Low2','Low4','Rise4']] for g in maps])
    ax.imshow(d,aspect='auto',cmap='RdBu',vmin=-1,vmax=1)
    for i,v in enumerate(d):
        for j,x in enumerate(v):ax.text(j,i,f'{x:+.3f}',ha='center',va='center',color='white' if abs(x)>.58 else navy)
    ax.set_xticks(range(4),['纯 GAE','固定 2%','固定 4%','递增']);ax.xaxis.tick_top()
    ax.set_yticks(range(14),labels)
    for y in [3.5,8.5]:ax.axhline(y,c=navy,lw=1.1)
    ax.set_title(f'学习率 {l}',loc='left',weight='bold',pad=15,color=navy)
fig.subplots_adjust(left=.12,right=.98,top=.752,bottom=.1,wspace=.36)
fig.text(.031,.92,'逐图检查最终成功率',fontsize=21,weight='bold',color=navy)
fig.text(.033,.856,'4% 衰减至零减去列标题中的对照（百分点）。蓝色为正，红色为负。每格为 20 个种子的配对均值。',color=navy)
fig.text(.033,.035,'上方 4 张为普通图，中间 5 张仅改变额外公共路径，底部 5 张固定最短路 116 步。颜色在 ±1 个百分点处饱和。',color='#466077')
savefig('map_effects')
# Compare the same decision rules at discrete interaction checkpoints.
course=read('timecourse')
fig,axs=plt.subplots(2,2,figsize=(12,7.6))
for col,l in enumerate(lr):
    for row,k in enumerate(['success','net']):
        ax=axs[row,col]
        def series(m):
            q=[r for r in course if r['group']=='special' and float(r['lr'])==l and r['method']==m]
            return np.array([float(r[k]) for r in q])
        x=np.array([5,10,20,30,50,80,100])
        for m,color,label in [('DA',orange,'固定 20%'),('Low2',blue,'固定 2%'),('Low4','#8970AE','固定 4%'),(da,green,'4% → 0')]:
            z=series(m)
            v=(z-series('GAE'))*100 if not row else np.cumsum(z)
            ax.plot(x,v,'o-',color=color,label=label,ms=4,lw=2)
        ax.axhline(0,color='#697680',lw=.8);ax.grid(axis='y',color='#e3ecf3')
        ax.set_xticks(x);ax.set_title(('累计净纠错次数' if row else '成功率相对 GAE（百分点）')+f'    /    学习率 {l}',loc='left',fontsize=12)
        if row:ax.set_xlabel('训练进度（%）')
fig.subplots_adjust(top=.8,left=.08,right=.98,bottom=.12,hspace=.4)
fig.text(.035,.917,'训练进度与信用纠错',fontsize=21,color=navy,weight='bold')
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc='upper right',bbox_to_anchor=(.98,.968),frameon=False)
fig.text(.035,.861,'特殊图均值。上图取对应预算内最后一次完整更新，下图累计已复核动作中错转对减去对转错的次数。')
savefig('progress')
# Additional reference: does low-rate sampling itself beat GAE?
direct=[]
for l in lr:
    for g in ['ordinary','special','equal','prefix']:
        for m in ['Low1','Low2','Low4','Low8','DA',da]:
            z=(block(l,m,g)-block(l,'GAE',g)).mean(0)
            lo,hi=ci(z)
            for j,k in enumerate(keys):
                direct.append(dict(group=g,lr=l,method=m,metric=k,delta=z[:,j].mean(),low=lo[j],high=hi[j],wins=(z[:,j]>0).sum()))
write('vs_gae',direct)
# Archive audit. Recover final scores, area and first hits from all training trajectories.
n=0
for env in maps:
    with np.load(root/(env+'.npz')) as archive:
        for r in rows:
            if r['env']!=env:continue
            h=archive[r['seed']+'_'+r['lr']+'_'+r['method']]
            assert np.isfinite(h).all() and (np.diff(h[:,0])>0).all()
            assert (h[:,0]==h[:,1]+h[:,2]+float(r['history'])).all()
            assert h[-1,6]==float(r['success']) and (h[-1,9]-h[-1,10])==float(r['net'])
            assert np.all((h[:,6]>=0)&(h[:,6]<=1.00000001))
            v=np.diff(np.r_[h[:,0],120000])@h[:,6]/(120000-h[0,0])
            assert abs(v-float(r['auc']))<1.e-10
            hits=h[h[:,6]>=(.95 if r['group']=='ordinary' else .76),0]
            assert (hits[0] if hits.size else 120000)==float(r['cost'])
            assert bool(hits.size)==bool(float(r['hit']))
            n+=1
assert n==12880
print(n,'traces verified')
