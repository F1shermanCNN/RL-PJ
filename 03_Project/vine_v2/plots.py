"""双语图与跨种子汇总。原始 seed 结果始终保留。"""
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import save,load

def plot(root):
    cfg=json.loads((root/'config.json').read_text())
    rows=load(root/'summary.csv')
    by=defaultdict(list)
    for r in rows:
        by[r['map'],float(r['warm']),r['method']].append(r)
    out=[]
    for (name,w,m),rs in by.items():
        item=dict(map=name,warm=w,method=m,n=len(rs))
        for field in ['start','steps_success','updates_success','seconds_success','variance','avg_steps','n_updates','suffix_share','sites_per_root','extra_per_site','precision_steps']:
            values=[float(r[field]) for r in rs if r[field]!='']
            item[field]=np.mean(values) if values else np.nan
            item[field+'_sd']=np.std(values,ddof=1) if len(values)>1 else ''
        for t in (50,80,90):
            values=[int(r[f'hit{t}']) for r in rs if r[f'hit{t}']!='']
            item[f'cross{t}']=len(values)
            item[f'median_steps{t}']=np.median(values) if values else ''
        out.append(item)
    save(root/'aggregate.csv',out)
    def get(m,key='steps_success',name='maze',w=0):
        return next(r[key] for r in out if (r['map'],r['warm'],r['method'])==(name,w,m))
    def sd(m,key):
        return get(m,key+'_sd') or 0
    for lang in ['en','zh']:
        def L(a,b):return b if lang=='zh' else a
        plt.rcParams.update({'font.family':L('DejaVu Sans','Microsoft YaHei'),'axes.spines.right':False,
             'axes.spines.top':False,'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
        def savefig(fig,stem):
            fig.text(.05,.018,f"{cfg['level'].upper()}    /    n = {cfg['seeds']}    /    GridWorld     •     Vine Sampling",color='#475873')
            fig.tight_layout(rect=(.01,.045,.99,.99),h_pad=2,w_pad=2)
            for ext in ['pdf','png']:
                fig.savefig(root/f'{stem}_{lang}.{ext}',dpi=145)
            plt.close(fig)
        blue,teal,orange,navy='#406cc2','#008676','#c16126','#17324b'
        ms=['RF','Single','Enum','CRN','H1','H2x1','joint','V1']
        names=L(['REINFORCE','Single step','Enumerate','Enum + CRN','Hybrid 1','Hybrid 2×1','Joint','Step value'],
            ['REINFORCE','仅一步','全动作枚举','枚举 + CRN','复用 1×1','复用 2×1','联合自适应','逐步估值'])
        f,ax=plt.subplots(2,2,figsize=(12.5,8.3))
        f.suptitle(L('Maze: what changes when the budget changes?','主地图  /  改变比较预算，算法排名会变吗？'),size=16,weight='bold',color=navy)
        for a,(key,title) in zip(ax.flat,[('steps_success',L('Environment steps','环境步数')+f"  ·  {cfg['steps']:,}"),
            ('updates_success',L('Updates','更新次数')+f"  ·  {cfg['updates']}"),
            ('seconds_success',L('Training time','训练时间')+f"  ·  {cfg['seconds']*1000:.0f} ms"),
            ('suffix_share',L('Fraction of interactions spent on branches','额外分支的环境步数占比'))]):
            vals=[get(m,key)*100 for m in ms]
            a.barh(names,vals,xerr=[100*sd(m,key) for m in ms] if cfg['seeds']>1 else None,
               color=[teal,navy,navy,navy,blue,blue,orange,orange],height=.62)
            for j,val in enumerate(vals):a.text(104,j,f'{val:.1f}%',va='center',ha='right',size=9,
                bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=1))
            a.set(xlim=(0,106),xticks=[0,25,50,75,100])
            a.invert_yaxis()
            a.set_title(title,loc='left',color=navy,weight='bold')
        savefig(f,'budgets')
        f,ax=plt.subplots(2,2,figsize=(12.5,8.6))
        f.suptitle(L('Branch cost and policy improvement','从哪里分支，值得花多少预算？'),size=16,color=navy,weight='bold')
        def pct(a,title):
            a.set_ylim(0,105)
            a.set_ylabel(L('Success (%)','成功率（%）'))
            a.set_title(title,loc='left',weight='bold',color=navy)
            a.grid(axis='y',alpha=.15)
        a=ax[0,0]
        for m,color in zip(['RF','H1','joint','V1'],[teal,blue,orange,navy]):
            a.plot(cfg['maps'],[100*get(m,name=n) for n in cfg['maps']],'.-',color=color,label=m)
        pct(a,L('Cold start by map','各地图从零开始'))
        a.legend(ncol=4,fontsize=8,loc='upper center')
        a=ax[0,1]
        for m,color in zip(['RF','H1','joint','V1'],[teal,blue,orange,navy]):
            levels=[0]+cfg['thresholds']
            a.plot([get(m,'start',w=t)*100 for t in levels],[get(m,w=t)*100 for t in levels],'.-',label=m,color=color)
        a.set_xlabel(L('Initial success (%)','快照初始成功率（%）'))
        pct(a,L('Matched initial policies on Maze','主地图共享预热快照'))
        a.legend(ncol=4,fontsize=8,loc='lower center')
        a=ax[1,0]
        choices=['RF','H1','early','H2x1','late','entropy','history','count','joint']
        a.bar(choices,[get(m)*100 for m in choices],color=[teal,blue]+[orange]*7)
        a.tick_params(axis='x',rotation=32)
        pct(a,L('Maze: where and how often to branch','主地图分支位置与次数消融'))
        a=ax[1,1]
        nums=[1,2,4,8,20]
        for k,color in zip(['steps_success','updates_success'],[blue,orange]):
            a.plot([str(i) for i in nums],[get('Enum' if i==2 else f'E{i}x1',k)*100 for i in nums],'o-',label=k,color=color)
        pct(a,L('Maze: enumerating all actions','主地图全动作枚举'))
        a.set_xlabel(L('Candidate times per trajectory','每条主轨迹候选分支时刻数'))
        a.legend()
        savefig(f,'ablation')
        f,axs=plt.subplots(2,2,figsize=(12.5,8.7))
        f.suptitle(L('Maze: training and gradient diagnostics','主地图  /  训练曲线与冻结策略诊断'),size=16,weight='bold',color=navy)
        for a,field,label in zip(axs.flat,['steps','updates','seconds'],[L('Environment steps','环境步数'),L('Optimizer updates','策略更新次数'),L('Training seconds','训练秒数')]):
            for m,color in zip(['RF','Single','H1','late','V1','joint'],[teal,'#815caa',blue,orange,navy,'#a04a68']):
                curves=[]
                grid=np.linspace(0,cfg[field],161)
                for s in range(cfg['seeds']):
                    curve=load(root/'runs'/f'maze_{s}_0_{m}_curve.csv')
                    j=np.searchsorted([float(v[field]) for v in curve],grid,side='right')-1
                    curves.append([100*float(curve[i]['success']) for i in j])
                a.step(grid,np.mean(curves,0),where='post',color=color,label=m)
            pct(a,label)
            a.legend(fontsize=8,ncol=3,loc='upper left')
        a=axs.flat[-1]
        choices=['RF','H1','late','Enum','CRN','V1']
        vals=np.array([get(m,'precision_steps') for m in choices])
        a.bar(choices,vals/vals[0],color=[teal,blue,orange,navy,navy,navy])
        a.axhline(1,color=teal,ls='--',lw=1)
        a.set_ylabel(L('Estimated steps / RF','估算步数相对 RF 倍数'))
        a.set_title(L('Equal gradient precision at initialization','初始策略达到同一梯度精度的成本估计'),loc='left',weight='bold',color=navy)
        savefig(f,'curves')
