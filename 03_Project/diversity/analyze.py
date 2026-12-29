from run import *
import matplotlib.pyplot as plt
from collections import defaultdict
import sys
tag=sys.argv[1] if len(sys.argv)>1 else ''
root=Path('results')
out=root/('analysis'+tag) if tag else root
out.mkdir(exist_ok=True)
main=['RF','GAE','Vine','RF+0.6','Vine+0.6','Matched','Reuse','Redraw','Redraw+0.6']
labels=['RF_BL','GAE','Vine','RF_BL + D','Vine + D','RF_BL 等更新','Reuse','Redraw','Redraw + D']
draw=np.random.default_rng(45).integers(20,size=(10000,20))
def load(name):
    with open(root/name/'seeds.csv',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==2520
    groups=defaultdict(list)
    for r in rows:
        idx=['flat','center','upper'].index(r['layout'])
        for mode in ('entry','deep','detour'):
            r[mode+'_shared']=float(r[mode+str(0 if idx!=2 else 1)]) if idx else np.nan
        r['swap_only']=float(r['reward_shift']) if idx else np.nan
        r['pre_swap']=float(r['clean']) if idx else np.nan
        groups[r['method']].append(r)
    metrics=list(rows[0])[4:]
    data={}
    for m,v in groups.items():
        assert [(int(r['prefix']),r['layout'],int(r['seed'])) for r in v]==[(l,k,i) for l,k in CASES for i in range(8201,8221)]
        data[m]={k:np.array([float(r[k]) for r in v]).reshape(6,20) for k in metrics if k!='favorite'}
    out=[]
    for m,d in data.items():
        for j,case in enumerate(CASES+['all']):
            out.append(dict(method=m,case=str(case),**{k:np.nanmean(x) if j==6 else x[j].mean() for k,x in d.items()}))
    save(root/name/'summary.csv',out)
    pairs=[]
    for m,b in [('Vine','RF'),('Vine','Matched'),('Vine+0.6','RF+0.6'),('RF+0.6','RF'),('Vine+0.6','Vine'),('Vine+0.6','GAE'),('Vine+0.6','Matched+0.6'),('Redraw','Reuse'),('Redraw','RF'),('Redraw+0.6','RF+0.6'),('RF+0.3','RF'),('RF+1.0','RF')]:
        for k in data[m]:
            x=data[m][k]-data[b][k];d=np.nanmean(x,axis=0)
            lo,hi=np.quantile(d[draw].mean(1),[.025,.975])
            pairs.append(dict(method=m,baseline=b,metric=k,delta=d.mean(),low=lo,high=hi))
    save(root/name/'paired.csv',pairs)
    return data
a=load('standard'+tag);z=load('standard_skew'+tag)
early=[]
for init,dd in [('regular',a),('skew',z)]:
 for m,d in dd.items():
    for prefix,sl in [(4,slice(3)),(32,slice(3,6))]:
        x=d['all3_at'][sl]
        early.append(dict(init=init,method=m,prefix=prefix,mean_steps=x.mean(),by128=(x<=128).mean(),by256=(x<=256).mean(),by512=(x<=512).mean()))
save(out/'discovery.csv',early)
for d in (a,z):
 for m in main:
    print(m,' '.join(f'{np.nanmean(d[m][k]):.4f}' for k in ['routes3k','all3_at','effective','clean','entry','entry_top','deep_top','deep_shared','entry_shared','swap_only','detour']))
colors=['#264666','#74579b','#008477','#c14d17','#ad3054']
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
fig,axes=plt.subplots(1,2,figsize=(14,6.8),gridspec_kw={'width_ratios':[.87,1.7]})
fig.subplots_adjust(top=.77,bottom=.23,left=.11,right=.98,wspace=.17)
fig.text(.04,.91,'路线更多，封路后的成功率就更高吗？',fontsize=21,weight='bold')
fig.text(.04,.838,'每种方法最多 12 万交互步，6 种环境各 20 个种子。D 表示对少用的成功路线提高奖励权重（系数 0.6）。',color='#455675',fontsize=12)
ax=axes[0];yy=np.arange(5)
v=[a[m]['effective'].mean() for m in main[:5]]
ax.barh(yy,v,color=colors,height=.56)
for i,val in enumerate(v):ax.text(val+.04,i,f'{val:.2f}',va='center',size=12)
ax.set(yticks=yy,yticklabels=labels[:5],xlim=(0,3.23),xticks=[0,1,2,3]);ax.invert_yaxis()
ax.set_title('成功轨迹的有效路线数（上限 3）',pad=17,weight='bold')
ax=axes[1];keys=['clean','entry','entry_top','detour','swap_only','deep_shared']
v=np.array([[np.nanmean(a[m][k])*100 for k in keys] for m in main[:5]])
ax.imshow(v,cmap='Blues',vmin=0,vmax=110,aspect='auto')
ax.set_xticks(range(len(keys)),['原地图','随机\n封入口','封常用\n入口','局部\n绕行','奖励\n轮换','深处封闭\n高奖路线'])
ax.set_yticks(range(5),labels[:5]);ax.set_title('冻结策略的任务成功率（%）',pad=17,weight='bold')
for i,j in np.ndindex(v.shape):
    ax.text(j,i,f'{v[i,j]:.2f}',ha='center',va='center',color='white' if v[i,j]>62 else '#172d50',weight='bold' if i==v[:,j].argmax() else 'normal')
for ax in axes:ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=8)
fig.text(.04,.076,'前四列含全部环境。后两列只统计出口奖励不同的 4 种配置。封常用入口针对每个策略，深处封闭高奖路线对所有方法使用同一个障碍。',fontsize=10)
fig.text(.04,.032,'有效路线数由成功出口分布的熵换算而来。所有策略只能看到相邻障碍，测试阶段不再训练或搜索。',size=10,color='#455675')
def finish(f):
 fig.savefig(out/(f+'.png'),dpi=170);fig.savefig(out/(f+'.pdf'));plt.close(fig)
finish('performance')
fig,axes=plt.subplots(1,2,figsize=(14,6))
fig.subplots_adjust(left=.157,right=.97,bottom=.18,top=.75,wspace=.17)
fig.text(.04,.9,'把发现新路线和保留备用路线分开看',fontsize=20,weight='bold')
fig.text(.04,.818,'等更新对照只让 RF_BL 训练与 Vine 相同的主轨迹数。Reuse 和 Redraw 都复用分支动作更新策略，只有 Redraw 重新抽首动作。',size=11)
for j,(k,title) in enumerate([('all3_at','发现全部三条成功路线所需的平均步数 ↓'),('effective','训练后保留的有效路线数 ↑')]):
 ax=axes[j];yy=np.arange(6)
 ms=['RF','Vine','Matched','Reuse','Redraw','RF+0.6']
 for offset,d,col,txt in [(-.16,a,'#23527b','常规初始策略'),(.16,z,'#cb5826','偏好中路的初始策略')]:
    v=[d[m][k].mean() for m in ms];ax.barh(yy+offset,v,height=.29,color=col,label=txt)
    for i,x in enumerate(v):ax.text(x+max(v)*.01,i+offset,format(x,'.0f' if j==0 else '.2f'),va='center',fontsize=10)
 ax.set_yticks(yy,[labels[main.index(m)] for m in ms] if j==0 else ['']*6);ax.invert_yaxis()
 ax.set_xlim(0,ax.get_xlim()[1]*1.14);ax.tick_params(length=0);ax.spines[:].set_visible(False);ax.set_title(title,weight='bold',pad=12)
axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.08),frameon=False,ncol=2)
fig.text(.55,.05,'发现时间包含额外分支，按整组模拟结束时的累计步数统计。',fontsize=10)
finish('mechanism')


