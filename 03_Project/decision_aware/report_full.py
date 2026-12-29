"""Build tables from archived runs. No compilation required."""
import csv,sys,json
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent/'results'/sys.argv[1]
out=root/'analysis'
out.mkdir(exist_ok=False)
def read(path):
    with (root/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def split(rows,keys):
    keys=keys.split()
    parts={}
    for r in rows:parts.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for key,a in parts.items():yield dict(zip(keys,key)),a
def avg(rows,field):
    vals=[float(x[field]) for x in rows if x[field]!='']
    return np.mean(vals) if vals else ''
def agg(rows,keys,fields):
    res=[]
    for key,a in split(rows,keys):
        key.update(n=len(a))
        for k in fields.split():
            key[k]=avg(a,k)
            if k.startswith(('hit','u32','u64','u128','ms1','ms2','ms5')):
                key[k+'_n']=sum(r[k]!='' for r in a)
                if key[k+'_n']!=len(a):key[k]=''
        res.append(key)
    return res
def sub(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
diag=read('evaluation/diagnostic.csv')
ranking=read('evaluation/ranking.csv')
train=read('training/seeds.csv')
extended=read('extended/seeds.csv')
deploy=read('deploy/results.csv')
primary=sub(diag,share=.2,stage=0,K=5,fresh=0)
for r in sub(diag,share=.2,stage=0,K=5,fresh=1):primary.append(dict(r,method=r['method']+'_fresh'))
def key(r):return (r['group'],r['env'],r['seed'],r['method'])
look={key(r):r for r in deploy}
for r in primary:
    test=look.get(key(r))
    if test:assert all(abs(float(test[k])-float(r[k]))<1e-10 for k in ['acc','regret'])
    for k in ['gain_first','gain_fork']:r[k]=test[k] if test else ''
    assert int(r['fix'])-int(r['harm'])==int(r['net'])
    assert float(r['spent'])<=120000
    if r['method'] not in ('Dense','P125'):assert float(r['branch'])<=24000
fields='branch trunks selected wrong fix harm net keynet net1000 zero fix_rate harm_rate mse sign error_loss bias grad_err grad_align acc regret all_actions acc_change regret_change gain gain_norm correction_gain'
save('main.csv',agg(primary,'group method',fields+' gain_first gain_fork'))
save('maps.csv',agg(primary,'group env method',fields+' gain_first gain_fork'))
save('ablation.csv',agg(diag,'group stage method share K fresh',fields))
save('detect.csv',agg(ranking,'group stage metric','base_error auc ap top10 top20 top30 lift10 lift20 lift30'))
save('training.csv',agg(train,'group method lr','success step30000 step60000 branch trunks updates ms hit9500'))
save('long.csv',agg(extended,'group method','success u32 u64 u128 branch hit9000 hit9500 hit9900 hit9978 ms1 ms2 ms5'))
pairs=[]
for kind,source,metrics in [('initial',primary,'net net1000 sign mse error_loss acc regret gain gain_norm gain_fork gain_first'),('training',sub(train,lr=1.2),'success')]:
    for group in ['ordinary','special','control','weak']:
        a=sub(source,group=group)
        for other in ['GAE','Random','Disagree','P125']:
            for k in metrics.split():
                def index(m):return {(x['env'],x['seed']):float(x[k]) for x in sub(a,method=m) if x[k]!=''}
                da=index('DA');ref=index(other)
                if not da or da.keys()!=ref.keys():continue
                delta={i:da[i]-ref[i] for i in da}
                seedmeans=np.array([np.mean([v for (e,s),v in delta.items() if s==sid]) for sid in sorted({s for e,s in delta})])
                ci=np.quantile(np.random.default_rng(39).choice(seedmeans,(10000,len(seedmeans))).mean(1),[.025,.975])
                pairs.append(dict(kind=kind,group=group,ref=other,metric=k,delta=seedmeans.mean(),
                    seed_positive=sum(seedmeans>1e-12),seed_negative=sum(seedmeans< -1e-12),low=ci[0],high=ci[1]))
save('paired.csv',pairs)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
fig,axs=plt.subplots(2,4,figsize=(14,6))
methods=['GAE','Random','Disagree','DA']
labels=['GAE','随机','分歧','分歧 × 重要性']
for row,g in enumerate(['ordinary','special']):
    for col,k in enumerate(['net','acc','gain_fork','success']):
        ax=axs[row,col]
        dat=sub(train,lr=1.2) if k=='success' else primary
        a=[avg(sub(dat,group=g,method=m),k) for m in methods]
        ax.barh(range(4),a,color=['#5d728b','#96a3b2','#2777a5','#007969'],height=.58)
        ax.set_yticks(range(4),labels if not col else ['']*4)
        ax.invert_yaxis();ax.spines[:].set_visible(False)
        ax.set_xticks([]);ax.tick_params(length=0)
        ax.set_xlim(0,max(a)*1.5)
        for n,v in enumerate(a):ax.text(v+.02*max(a),n,f'{v:.1f}' if not col else f'{v:.2%}',va='center',fontsize=10)
        if not row:ax.set_title(['平均净纠错次数','关键动作推荐正确率','单次接管成功率增量','独立训练成功率'][col],loc='left',pad=11)
        if not col:ax.set_ylabel(['普通图','特殊图'][row],fontsize=13,labelpad=15)
fig.subplots_adjust(top=.77,left=.124,bottom=.15,right=.99,wspace=.04,hspace=.23)
fig.text(.035,.91,'纠正更多错误后，智能体是否做出了更好的决策？',fontsize=19,weight='bold',color='#183954')
fig.text(.035,.052,'Standard  /  20 个配对种子，12 万步上限。前三列冻结初始策略。接管仅一次，普通图在首个候选点，特殊图在终局岔路，其余动作沿用原策略。',fontsize=10)
for fmt in ['png','pdf']:fig.savefig(out/('decisions.'+fmt),dpi=125)
print(len(diag),len(train),len(extended),len(deploy))


