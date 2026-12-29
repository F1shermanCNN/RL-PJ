"""Refresh report figures 6 to 9 from the two archived experiments."""
from pathlib import Path
import csv,shutil,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
here=Path(__file__).parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'03_Project'
dest=here/'figures'
stage=root/'stage_vine/results/standard'
budget=root/'budget_scan/results'
for p in [stage/'progress.pdf',budget/'curve.pdf',budget/'heatmap.pdf']:shutil.copy2(p,dest/p.name)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
a=read(stage/'vs_gae.csv');b=read(budget/'paired.csv')
mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0})
fig,ax=plt.subplots(figsize=(7.6,2.85))
labs=['早期独立训练 · 特殊图','预算验证 · 特殊图','新增多岔路图','预算验证 · 普通图']
ax.axvline(0,color='#687789',ls='--',lw=1)
for i,(group,first) in enumerate([('special',True),('special',False),('new',False),('ordinary',False)]):
    for j,(lr,col) in enumerate([('1.2','#1C5AA1'),('0.3','#008067')]):
        if first:
            r,=[r for r in a if r['group']==group and r['lr']==lr and r['method']=='Low4' and r['metric']=='success']
            x,l,h=[100*float(r[k]) for k in ['delta','low','high']]
        else:
            r,=[r for r in b if r['group']==group and r['lr']==lr and r['metric']=='success' and float(r['mu'])==4 and float(r['tilt'])==0 and float(r['ref_mu'])==0]
            x,l,h=[float(r[k]) for k in ['delta_pp','low','high']]
        y=i+(j-.5)*.32
        ax.plot([l,h],[y,y],lw=2.4,c=col)
        ax.plot([x],[y],'o',color=col,label='学习率 '+lr if not i else None)
        ax.text(h+.025,y,f'{x:+.3f}',color=col,va='center')
ax.set_xlim(-.11,1.17);ax.set_ylim(3.5,-.6);ax.set_yticks(range(4),labs)
ax.legend(loc='upper right',frameon=False);ax.set_xlabel('固定 4% 相对 GAE 的最终成功率差（百分点）')
fig.savefig(dest/'stability.pdf',bbox_inches='tight',pad_inches=.06)
