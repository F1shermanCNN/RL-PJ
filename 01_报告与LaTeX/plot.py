"""Usage: python plot.py <Vine-Sampling-RL project root>"""
import sys,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1])
sys.path.insert(0,str(root))
from bcgw.world import Grid
def read(k):
    with (root/'decision_aware/results/standard/analysis'/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def val(tab,key,**kw):
    v=[r for r in tab if all(r[k]==str(x) for k,x in kw.items())]
    assert len(v)==1
    return float(v[0][key])
mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ABBACA','axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0})
b,t,c,g='#285397','#008075','#BF5827','#65778C'
def done(name):
    plt.savefig(Path(__file__).parent/'figures'/(name+'.pdf'),bbox_inches='tight',pad_inches=.07)
    plt.close()
def pair(h=2.2):
    fig,axs=plt.subplots(1,2,figsize=(7.5,h),layout='constrained')
    for a in axs:a.grid(axis='y',color='#E2E9EF');a.set_axisbelow(True)
    return axs
fig,ax=plt.subplots(figsize=(7.5,1.96))
e=Grid(0,2)
for i,n in enumerate(e.nxt):
    for j in n:
        if i<j:ax.plot(*np.array([e.xy[i],e.xy[j]]).T,color='#9DAFC0',lw=2.6,zorder=0)
for i,(x,y) in enumerate(e.xy):
    co=t if e.pay[i]==.8 else c if e.term[i] else b if e.iskey[i] or i==e.start else g
    ax.scatter(x,y,color=co,s=48 if co!=g else 7)
    if e.term[i]:ax.text(x+.55,y,f'{e.pay[i]:.0%}',va='center',color=co)
    if e.iskey[i]:ax.text(x-.35,y+1.15,'岔路',ha='right',color=b)
ax.text(0,1.25,'起点',ha='center',color=b);ax.text(10,-1.8,'共享路径',ha='center',color=g)
ax.set_xlim(-1,24.8);ax.set_ylim(-7,7);ax.axis('off');done('grid')
def curves(a,labels,values,title,color,fmt,ylim):
    a.set_title(title,fontsize=11,pad=9);a.set_xticks(range(len(labels)),labels);a.set_ylim(*ylim);a.margins(x=.13)
    a.plot(values,'o-',color=color,lw=2)
    for i,v in enumerate(values):a.annotate(fmt.format(v),(i,v),xytext=(0,8),textcoords='offset points',ha='center',color=color,fontsize=9)
# MK_BALANCE.md, section 2
a,d=pair(2.05);labs=['1×8','2×4','4×2','8×1']
curves(a,labs,[.0315,.0494,.0869,.1593],'原动作优势均方误差',t,'{:.4f}',(0,.21))
curves(d,labs,[.02954,.02139,.01757,.01571],'状态平均梯度平方误差',b,'{:.4f}',(.01,.036))
done('allocation')
main=read('main');ab=read('ablation');maps=read('maps');con=read('contrasts')
a,d=pair(2.16)
for ax,metric,title,lim in [(a,'acc','关键动作推荐正确率 (%)',(65,91)),(d,'outcome','一次接管后的整局成功率 (%)',(71,76.8))]:
    vals=[100*val(con,'baseline',test='deploy',group='special',method='DA',ref=m,metric=metric) for m in ['GAE','Random','Disagree']]+[100*val(con,'value',test='deploy',group='special',method='DA',ref='GAE',metric=metric)]
    ax.grid(False);ax.grid(axis='x',color='#E2E9EF');ax.set_title(title,fontsize=11,pad=10)
    ax.set_yticks(range(4),['GAE','随机','仅分歧','DA']);ax.set_xlim(*lim);ax.set_ylim(3.5,-.5)
    for i,(v,color) in enumerate(zip(vals,[g,g,b,t])):
        ax.plot([lim[0],v],[i,i],color=color,lw=2)
        ax.scatter(v,i,color=color,s=32)
        ax.annotate(f'{v:.2f}',(v,i),xytext=(6,0),textcoords='offset points',va='center',color=color,fontsize=9)
done('outcomes')
a,d=pair(2.25)
for ax,xx,title in [(a,[0,10,20,40,80],'额外公共路径长度（步）'),(d,[1,2,4,8,16],'终局岔路数（最短路 116 步）')]:
    es=[f'L{x}_N1' if ax==a else f'L20_N{x}_matched' for x in xx]
    def series(m):return np.array([val(maps,'gain_fork',group='special',env=e,method=m) for e in es])
    ax.axhline(0,lw=.8,color=g);ax.set_ylim(-2.9,6.5);ax.set_xticks(range(5),xx);ax.set_xlabel(title)
    for m,co,l in [('DA',t,'DA'),('Random',b,'随机')]:
        ax.plot(100*(series(m)-series('GAE')),'o-',color=co,lw=1.8,label=l,ms=5)
a.set_ylabel('成功率变化（百分点）');d.legend(loc='upper right',frameon=False,fontsize=9,ncol=2)
done('maps')
a,d=pair(2.12)
for gr,co,l in [('special',t,'特殊图'),('ordinary',b,'普通图')]:
    q=[val(ab,'net',group=gr,method='DA',stage=i,share=.2,K=5,fresh=0) for i in range(4)]
    a.plot(q,'o-',label=l,color=co,lw=2)
a.set_xticks(range(4),['初始','30%','65%','100%']);a.axhline(0,color=g,lw=.8);a.legend(frameon=False,fontsize=9);a.set_title('不同 GAE 检查点的平均净纠错次数',fontsize=10)
q=[val(maps,'net1000',group='control',env=f'D{i}_gap40_slip0',method='DA') for i in [2,8,16,32,64]]
curves(d,[2,8,16,32,64],q,'决策后延迟（步）与每千步净纠错',t,'{:.1f}',(-6,36))
d.axhline(0,color=g,lw=.8)
done('stage')
