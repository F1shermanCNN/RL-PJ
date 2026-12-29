"""python -m bcgw.compare_plot"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from bcgw.compare import METHODS,OUT,b

def read(file):
    with open(file,encoding='utf8') as f:
        return list(csv.DictReader(f))

rows=read(OUT/'seeds.csv')
envs=list(dict.fromkeys(r['env'] for r in rows))
assert len(rows)==1120
def values(k):
    return np.array([[[float(r[k]) for r in rows if r['method']==m and r['env']==e] for m in METHODS] for e in envs])
rng=np.random.default_rng(421)
draw=rng.integers(20,size=(10000,20))
stats=[]
for k in ('key_mse','high_mse','high_sign','fork_mse','fork_grad','gradient_error','key_grad_error','mse'):
    x=values(k)
    for name,part in list(zip(envs,x))+[('ordinary',x[:4].mean(0)),('special',x[4:].mean(0))]:
        if np.isnan(part).any(): continue
        for j in [0,1,3]:
            diff=part[2]-part[j]
            lo,hi=np.percentile(diff[draw].mean(1),[2.5,97.5])
            stats.append(dict(env=name,metric=k,against=METHODS[j],diff=diff.mean(),low=lo,high=hi,
                              wins=int(((diff>0) if k=='high_sign' else (diff<0)).sum())))
b.save(OUT/'paired.csv',stats)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
fig,axes=plt.subplots(1,5,figsize=(16,9))
fig.subplots_adjust(left=.135,right=.982,top=.815,bottom=.155,wspace=.16)
fig.text(.035,.941,'GridWorld 信用分配   /   分支采样在哪些决策上更准确？',fontsize=21,weight='bold')
fig.text(.035,.89,'固定策略    |    每种方法 12 万交互步    |    20 个配对种子均值    |    四种方法共享历史价值基线',color='#46596d',fontsize=12)
y=np.arange(14)+np.repeat([0,.85,1.7],[4,5,5])
labels=['Maze','Holdout','Open','Eight']+['+'+str(i)+' 步' for i in (0,10,20,40,80)]+[str(i)+' 个岔路' for i in (1,2,4,8,16)]
for idx,(ax,k,title) in enumerate(zip(axes,['key_mse','high_mse','high_sign','fork_mse','gradient_error'],
        ['相对前 25%\n优势 MSE ↓','动作差 ≥ 0.10\n优势 MSE ↓','动作差 ≥ 0.10\n符号正确率 ↑','指定终局岔路\n优势 MSE ↓','全轨迹\n梯度平方误差 ↓'])):
    ax.set_title(title,fontsize=12,pad=10,weight='bold')
    ax.set_ylim(y[-1]+.65,-.65)
    ax.set_yticks(y,labels if idx==0 else ['']*14)
    ax.tick_params(length=0,pad=5,labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#dfe5ec',lw=.7)
    for i,j,c in [(0,3,'#eff5fb'),(4,8,'#fff5ea'),(9,13,'#f5f3fa')]:
        ax.axhspan(y[i]-.56,y[j]+.56,color=c,zorder=-2)
    if idx==4: ax.set_xscale('log')
    elif idx==2: ax.set_xlim(55,78);ax.set_xticks([55,60,65,70,75],['55%','60%','65%','70%','75%'])
    else: ax.set_xlim(0,.255);ax.set_xticks([0,.1,.2])
    if idx==3:ax.text(.125,1.5,'普通地图无指定岔路',ha='center',color='#586a80',fontsize=10)
    for j,(m,c,mark) in enumerate(zip(METHODS,['#243f63','#8660ad','#dc500f','#8196a6'],['o','s','D','^'])):
        ax.scatter(values(k).mean(-1)[:,j]*(100 if idx==2 else 1),y+(j-1.5)*.17,c=c,s=36,marker=mark,label=m,zorder=3)
for t,pos in [('普通地图',1.5),('增加公共路径',6.85),('等长多岔路',12.7)]:
    axes[0].text(-.49,pos,t,transform=axes[0].get_yaxis_transform(),rotation=90,va='center',ha='center',weight='bold')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.968),ncol=4,frameon=False,columnspacing=1,handletextpad=.4)
fig.text(.035,.066,'动作差为同一时刻、同一位置最佳与最差动作的成功概率差。相对前 25% 按策略访问频率加权。指定岔路沿用原图定义。',fontsize=11)
fig.text(.035,.029,'Structural 在临近截止且出口至少有三个的位置续采，Random 按历史频率随机续采。末列使用对数轴，只比较同一行内的误差。',fontsize=11,color='#46596d')
fig.savefig(OUT/'comparison.png',dpi=160)
fig.savefig(OUT/'comparison.pdf')
