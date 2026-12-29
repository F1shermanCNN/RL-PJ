"""在项目根目录运行，不进行训练。输出初始策略诊断和 Standard 结果对照图。
独立单路径下，时间索引使各步 score 位于正交参数块，均匀策略 ||score||²=3/4。
单点 Vine 在 t 均匀采样后逆概率放大 H 倍。比较方差迹 × 期望真实步数。
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vine.grid import Grid
from vine.sampling import truth

root=Path('results/standard')
rows=list(csv.DictReader((root/'summary.csv').open()))
assert len(rows)==48
methods=['reinforce','F1','F4','F8','adaptive','budget','stat','both']
labels=['REINFORCE','固定 K=1','固定 K=4','固定 K=8','普通自适应','预算回退','统计回退','双回退']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,axes=plt.subplots(1,2,figsize=(11,5.6),sharey=True)
for ax,n,title in zip(axes,['maze','holdout'],['主地图','留出地图']):
    e=Grid(n)
    p=e.policy()
    v,q=e.values(p)
    H=e.h
    g2=(e.gradient(p)**2).sum()
    occ=np.zeros(e.n**2)
    occ[0]=1
    L=np.zeros_like(v)
    for t in range(1,H+1):
        L[t]=1+np.einsum('ia,iaj,j->i',p[t],e.trans,L[t-1])
        L[t,-1]=0
    re=length=zero=0
    terms=[]
    for t in range(H,0,-1):
        re+=.75*occ@v[t]
        length+=occ.sum()
        zero+=occ@(((1-q[t])**4).mean(-1)**4)
        for x in np.flatnonzero(occ):
            g,u,w=truth(p[t,x],q[t,x])
            terms.append((occ[x]/H,L[t,x],g@g,u,w))
        occ=np.einsum('ia,iaj->j',occ[:,None]*p[t],e.trans)
        occ[-1]=0
    ref=(re-g2)*length
    print(n,'P(pilot zero | alive)',zero/length,'reference',ref,length,re-g2)
    for B,K in [(2,1),(5,1),(48,1),(128,1),(48,4),(128,4)]:
        M=B//(K+1)
        cost=length+sum(prob*l*(M*K-1) for prob,l,a,u,w in terms)
        var=H*H*sum(prob*(a+(u+w/K)/M) for prob,l,a,u,w in terms)-g2
        print(B,K,M,round(cost,3),round(var,5),round(cost*var/ref,2))
    for i,m in enumerate(methods):
        r=[a for a in rows if a['name']==n and a['method']==m]
        y=np.array([float(a['aligned_success'])*100 for a in r])
        z=np.mean([float(a['updates']) for a in r])
        color='#087970' if i==0 else '#27589a' if i==1 else '#bd5929' if i==7 else '#63778b'
        ax.barh(i,y.mean(),height=.48,color=color,alpha=.34)
        ax.scatter(y,[i-.08,i,i+.08],s=24,c=color,edgecolors='white',linewidth=.5)
        ax.text(104,i,f'{y.mean():.1f}%',va='center',color=color,fontweight='bold')
        ax.text(135,i,f'{z:.0f}',va='center',ha='right')
    ax.set(xlim=(0,137),xticks=[0,25,50,75,100],yticks=range(8),yticklabels=labels)
    ax.set_title(title,loc='left',pad=20,fontweight='bold')
    ax.text(104,-.9,'均值',fontsize=9)
    ax.text(135,-.9,'更新次数',ha='right',fontsize=9)
    ax.tick_params(length=0,pad=7)
    ax.spines['bottom'].set_color('#e5eaef')
    ax.set_xlabel('成功率（%）')
axes[0].invert_yaxis()
fig.subplots_adjust(left=.14,right=.98,top=.79,bottom=.19,wspace=.1)
fig.text(.035,.923,'25 万个环境步后，整条轨迹更新在两张地图上均领先',size=17,weight='bold',color='#17324b')
fig.text(.035,.04,'Standard    /    每个点代表一个种子，横条为三个种子的平均成功率。成功率按环境步数插值，更新次数取最后一批的均值。',size=10,color='#40566c')
fig.savefig(root/'comparison.png',dpi=150)
fig.savefig(root/'comparison.pdf')

