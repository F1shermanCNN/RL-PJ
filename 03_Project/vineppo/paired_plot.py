"""Forest plot from paired_standard.py, no retraining."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d=Path(__file__).resolve().parent/'results'/'standard_paired'
with (d/'paired.csv').open(encoding='utf-8-sig') as f:
    r={(i['group'],i['env'],i['metric']):i for i in csv.DictReader(f) if i['reference']=='PPO_GAE'}
items=[(g,e) for g,e,k in r if k=='fixed_mse' and g!='weak']
def order(item):
    g,e=item
    if e=='ALL':return (g,-1,0)
    if g=='ordinary':return (g,0,['maze','holdout','open','eight'].index(e))
    return (g,1,int(e.split('_')[1][1:])) if 'matched' in e else (g,0,int(e.split('_')[0][1:]))
items.sort(key=order)
def tag(g,e):
    if e=='ALL':return '普通图平均' if g=='ordinary' else '特殊图平均'
    if g=='ordinary':return e.title()
    if 'matched' in e:return '等长  ·  '+e.split('_')[1][1:]+' 通道'
    return '前缀  +'+e.split('_')[0][1:]+' 步'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
fig,ax=plt.subplots(1,3,figsize=(13,8.2),sharey=True)
for col,(s,title) in enumerate(zip(ax,['关键动作均方误差降低量','优势符号正确率变化（百分点）','训练成功率变化（百分点）'])):
    s.axvline(0,color='#8b98a5',ls='--',lw=1)
    for y,(g,e) in enumerate(items):
        if e=='ALL':s.axhspan(y-.5,y+.5,color='#e9f0f7',zorder=-1)
        for z,k in enumerate([['fixed_mse','mse'],['fixed_sign','sign'],['success']][col]):
            q=r[g,e,k]
            v,lo,hi=[float(q[u]) for u in ('delta','lower','upper')]
            if col==0:v,lo,hi=-v,-hi,-lo
            else:v,lo,hi=100*v,100*lo,100*hi
            color=['#006e69','#c65b26'][z]
            yy=y+((z-.5)*.33 if col!=2 else 0)
            s.plot([lo,hi],[yy,yy],color=color,lw=1.6)
            s.scatter([v],[yy],s=27 if e=='ALL' else 15,color=color,marker='os'[z],zorder=3)
    s.spines[:].set_visible(False)
    s.tick_params(length=0,pad=7)
    s.set_title(title,fontsize=12,pad=12,color='#173959')
    s.grid(axis='x',color='#d7dfe5',alpha=.6)
    s.set_axisbelow(True)
    s.locator_params(axis='x',nbins=5)
ax[0].set_yticks(range(len(items)),[tag(*item) for item in items])
ax[0].set_ylim(len(items)-.45,-.55)
fig.subplots_adjust(left=.126,right=.976,top=.807,bottom=.12,wspace=.17)
fig.text(.035,.93,'GAE + Q 相对 PPO + GAE 的变化',fontsize=20,weight='bold',color='#173959')
fig.text(.035,.883,'三个面板均为向右更好。横线表示按 20 个配对种子重采样的 95% 区间。',fontsize=11)
fig.legend(handles=[Line2D([],[],color=c,marker=m,label=l) for c,m,l in [('#006e69','o','同为 12 万步上限'),('#c65b26','s','同 64 条主轨迹')]],loc='upper right',bbox_to_anchor=(.97,.934),frameon=False,ncol=2)
fig.text(.035,.025,'前两列使用冻结策略；最后一列独立训练。普通与特殊地图分别等权平均，未对多重比较校正。',fontsize=10,color='#526479')
fig.savefig(d/'paired.png',dpi=130)
fig.savefig(d/'paired.pdf')
