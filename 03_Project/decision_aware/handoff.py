"""Generate the project handoff PDF, including archived results transcribed from project notes."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from .evidence import *
mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'axes.unicode_minus':False})
out=root/'analysis'
pdf=PdfPages(out/'Handoff.pdf')
blue='#1645CD';navy='#102343';ink='#172B48';mute='#506781';teal='#007766';orange='#BA4D23';gray='#90A3BD';light='#EBF1FB'
def T(x,y,s,z=15,c=ink,b=False,align='left',font=None):
    f=fig.text(x/1000,1-y/562.5,s,fontsize=z,color=c,weight='bold' if b else 'normal',ha=align,va='center',fontfamily=font,linespacing=1.55)
    texts.append(f)
def line(x,y,x1,y1,c=blue,w=1):
    fig.add_artist(plt.Line2D([x/1000,x1/1000],[1-y/562.5,1-y1/562.5],color=c,lw=w))
def page(i,topic,title,sub):
    global fig,texts,num
    num=i;fig=plt.figure(figsize=(13.333,7.5));texts=[]
    T(44,31,'Temporal Credit Assignment with Terminal Rewards',14,navy,True,font='Times New Roman')
    T(956,31,topic,12,blue,True,'right')
    line(44,51,956,51,blue,1.6)
    T(44,88,title,25,navy,True);T(44,125,sub,14,mute)
def end(foot):
    line(44,518,956,518,gray,.7);T(44,539,foot,10,mute);T(956,539,f'{num:02d}   /   11',11,blue,True,'right')
    fig.canvas.draw()
    boxes=[t.get_window_extent() for t in texts]
    for i,a in enumerate(boxes):
        if a.x1>fig.bbox.x1 or a.x0<0:print('overflow',num,texts[i].get_text())
        for j,b in enumerate(boxes[:i]):
            if a.overlaps(b):print('overlap',num,texts[i].get_text(),texts[j].get_text())
    pdf.savefig(fig)
    if num in (1,6,7,8,9):fig.savefig(out/f'page{num}.png',dpi=125)
    plt.close(fig)
def rect(x,y,w,h,c):
    fig.add_artist(Rectangle((x/1000,1-(y+h)/562.5),w/1000,h/562.5,fc=c,ec='none',zorder=-1))
def note(s,detail):
    rect(44,435,912,68,light);rect(44,435,4,68,blue)
    T(60,455,s,15,navy,True);T(60,483,detail,13,mute)
def bars(x,y,w,title,labs,v,fmt,colors=None,step=43,ma=None,lw=100):
    T(x,y,title,15,navy,True)
    for i,(lab,t) in enumerate(zip(labs,v)):
        yy=y+39+i*step;col=(colors or [mute,gray,blue,teal])[i]
        T(x,yy,lab,13,ink);xx=x+lw
        rect(xx,yy-7,(w-lw-80)*t/(ma or max(v)),14,col)
        T(x+w,yy,fmt(t),14,col if col!=gray else mute,True,'right')
def table(x,y,widths,rows,step=38,hot=(),size=14):
    for i,row in enumerate(rows):
        yy=y+i*step
        if i==0 or i in hot:rect(x,yy-step*.48,sum(widths),step*.96,light if i else navy)
        xx=x
        for j,(s,w) in enumerate(zip(row,widths)):
            T(xx+12 if not j else xx+w/2,yy,s,size,'white' if not i else teal if i in hot else ink,i==0 or i in hot,'center' if j else 'left')
            xx+=w
def ax(x,y,w,h):
    a=fig.add_axes([x/1000,1-(y+h)/562.5,w/1000,h/562.5])
    a.spines[:].set_visible(False);a.grid(axis='y',color=light);a.set_axisbelow(True);a.tick_params(length=0,labelsize=12,colors=mute,pad=8)
    return a
def curve(x,title,labs,series,colors,fmt,limits):
    T(x,169,title,15,navy,True);a=ax(x+40,207,371,167)
    a.set_ylim(*limits);a.set_xlim(-.28,len(labs)-.72)
    a.set_xticks(range(len(labs)),labs)
    if limits[0]<0:a.axhline(0,color=gray,lw=1)
    for j,(v,c) in enumerate(zip(series,colors)):
        a.plot(v,'o-',color=c,lw=2.6,ms=7)
        for i,t in enumerate(v):a.annotate(fmt(t),(i,t),xytext=(0, (10 if not j else -17) if num!=10 or not i else (-19 if not j else 10)),textcoords='offset points',ha='center',color=c,fontsize=12,weight='bold')
pct=lambda v:f'{v:.2%}'
p=lambda v:f'{v*100:+.2f}'
def one(a,**kw):
    s=take(a,**kw);assert len(s)==1,kw
    return s[0]
def f(r,k):return float(r[k])
def col(a,k):return [f(t,k) for t in a]
def results():
    global main,maps,ab,det,train,contr,paired,dep,long
    main,maps,ab,det,train,contr,paired,long=[read('analysis/'+s) for s in 'main maps ablation detect training contrasts paired long'.split()]
    dep=read('deploy/results')
def C(k='outcome',ref='GAE',tag='deploy',g='special',m='DA'):
    return one(contr,group=g,method=m,ref=ref,metric=k,test=tag)
def rows(a= None,g='special',**kw):
    return [one(main if a is None else a,group=g,method=m,**kw) for m in ['GAE','Random','Disagree','DA']]
def ci(r):
    return f"{p(f(r,'delta'))}   [{p(f(r,'low'))}, {p(f(r,'high'))}]"
labs=['GAE','随机分支','仅按分歧','决策感知']
results()
page(1,'强化学习课程项目    /    研究交接','只有终局奖励时，怎样判断岔路上那一步选得对不对？','GridWorld 研究汇总    ·    从 Vine Sampling（分支采样）到按决策重要性纠错')
for i,(lab,key,desc) in enumerate([('同一批经历','acc','只替换部分动作的信用判断'),('同样 12 万步','acc','允许基准把分支开销用来探索'),('只接管一次','outcome','改选终局岔路，观察整局成败')]):
    r=C(key,'before','same') if not i else C(key)
    x=44+i*313;T(x,196,lab,17,navy,True);line(x,221,x+270,221,gray)
    T(x,268,p(f(r,'delta')),36,teal,True)
    T(x,315,('关键动作正确率' if i<2 else '整局成功率')+'变化（百分点）',13,navy,True)
    T(x,358,desc,13,mute)
note('特殊地图上，纠错能改善一次关键选择。把分支用于整段训练，优势没有延续。','前两项比较动作推荐，第三项只执行一次推荐。三者都固定初始策略，完整训练另测。')
end('Standard   /   10 个特殊地图配置，20 个配对种子。对照为广义优势估计，所有差值均为决策感知方法减对照。')
page(2,'01    /    问题与基准','同一个好动作，也可能因为后面运气差而失败','优势衡量一个动作比当前策略的平均选择好多少。正值鼓励这个动作，负值降低它的概率。')
T(44,174,'特殊 GridWorld 的一次决策示意',16,navy,True)
for x,y,u,v in [(64,293,266,293),(266,293,266,229),(266,293,266,357),(266,229,433,229),(266,357,433,357)]:line(x,y,u,v,gray,5)
for x,y,c in [(64,293,navy),(266,293,blue),(433,229,teal),(433,357,orange)]:rect(x-6,y-6,12,12,c)
T(68,268,'起点',13);T(152,319,'公共路径',13);T(246,268,'岔路',13,blue,True,'right')
T(440,207,'出口成功概率 80%',14,teal,True,'right');T(440,382,'出口成功概率 40%',14,orange,True,'right')
for i,(a,b) in enumerate([('REINFORCE + 历史基线','用一次终局回报减去历史平均表现。'),('Generalized Advantage Estimation（GAE）','广义优势估计用多步价值变化分配信用。'),('Vine Sampling  /  分支采样','回到同一时刻、同一格，重做原动作并独立走完。')]):
    T(508,181+i*87,a,14,navy,True);T(508,215+i*87,b,13,mute)
note('用动态规划算出真实动作价值 Q 和状态价值 V，以 Q − V 检查每一步判断。','Q 是执行指定动作后沿原策略继续的成功概率，V 是在这里沿原策略行动的成功概率。出口概率不等于动作价值。')
end('普通地图 4 张。特殊图 5 组改变公共路径长度，另 5 组固定最短路 116 步，改变终局岔路数量。实际算法不使用真值。')
page(3,'02    /    早期证据','分支能把终局岔路的估计误差降低约 70%','先固定策略，在相同 12 万步内比较优势估计的均方误差。数值越低，对动作好坏和幅度的判断越接近真值。')
old=['REINFORCE*','GAE','随机分支','结构分支']
bars(44,173,418,'特殊图  /  指定终局岔路',old,[.2092,.1510,.1842,.0453],lambda t:f'{t:.4f}',lw=125,step=51)
bars(529,173,420,'特殊图  /  所有动作价值差至少 0.10 的位置',old,[.2153,.1401,.1925,.1446],lambda t:f'{t:.4f}',lw=125,step=51)
note('结构分支优先覆盖临近终点、至少有三个方向可走的位置。扩大评价范围后，优势消失。','普通图同一门槛下，误差从 GAE 的 0.0906 降到 0.0760，主要来自开放地图。下一步要区分覆盖率和重复次数。')
end('来源   COMPARE.md    /    * 使用历史基线。早期随机对照按预期频率触发，本轮随机对照改用相同分支预算上限。')
page(4,'03    /    预算分配','想判断已经做出的动作，优先把模拟次数留给它','M 表示在同一状态按策略抽几次动作，允许重复。K 表示每个抽到的动作独立模拟几次。第一组包含原来的经历。')
curve(44,'原动作优势均方误差  ↓',['1×8','2×4','4×2','8×1'],[[.0315,.0494,.0869,.1593]],[teal],lambda x:f'{x:.4f}',(0,.20))
curve(528,'状态平均策略梯度的平方误差  ↓',['1×8','2×4','4×2','8×1'],[[.02954,.02139,.01757,.01571]],[blue],lambda x:f'{x:.4f}',(.01,.036))
note('固定每个节点 8 次模拟，增加 K 有利于评价原动作。增加 M 更有利于判断整个状态该怎样更新。','后续专注纠正已执行动作，沿用 M = 1、K = 5，即原经历加 4 次续采。这个取值兼顾成本，未证明全局最优。')
end('来源   MK_BALANCE.md    /    普通图，横轴为 M × K。此处固定节点访问和模拟条数，不固定总交互步数。')
page(5,'04    /    方法演进','从少做分支，到优先复核可能影响决策的动作','P 是每次遇到候选位置时触发分支的概率。降低 P 可以省下交互，但未触发位置仍靠单次终局反馈。')
table(44,185,[218,163,149,382],[['前期实验 · 普通图','局部均方误差 ↓','训练成功率','怎样分配信用'],['GAE','0.09051','99.22%','所有位置使用多步价值估计'],['高频 Vine-Q','0.07725','55.91%','候选点全部续采，其余用历史基线'],['低频 Vine-Q','0.15116','92.79%','P = 12.5%，其余用历史基线'],['GAE + Q','0.08652','90.54%','P = 12.5%，其余位置用 GAE']],40,(4,))
T(44,399,'Vine-Q 用多次终局回报的均值估计原动作价值 Q，再减去状态基线。混合方法保留了 GAE 的价值表更新。',13,mute)
note('GAE + Q 比 GAE 的局部误差低 4.4%，但固定概率在岔路密集的地图上仍会花掉大量预算。','本轮改为按批次给候选点排序，并为额外分支设置总步数上限。用随机选点对照拆开“多采几次”和“选对位置”的贡献。')
end('来源   plain_pg/README.md    /    20 个种子，学习率 0.3，每批一次策略梯度更新。此页沿用前期定义，与后页的主学习率和评价范围分开。')
s=rows();o=rows(g='ordinary')
page(6,'05    /    本轮方法','怎样找到值得复核的动作？先看分歧，再看选错的代价','Decision-Aware GAE + Q（DA，决策感知方法）把两项分数相乘。分越高，越优先用续采均值减当前 V 替换当步 GAE。')
for x,a,b,d in [(44,'①  估计分歧','用四种时间尺度计算 GAE','取四个估计值的标准差'),(358,'②  决策重要性','按位置统计各动作历史成功率','平滑后取最好与最差的差值'),(673,'③  按乘积排序','每批 8 条主轨迹，优先复核高分点','分支上限为总预算的 20%')]:
    T(x,167,a,15,blue,True);T(x,200,b,13);T(x,225,d,13,mute)
line(44,254,956,254,gray)
T(44,283,'特殊图  /  优先挑出的动作，原来有多少错判？',15,navy,True)
dr=[one(det,stage=0,group='special',metric=k) for k in ['Disagree','DA']]
bars(44,302,426,'',['全部候选','分歧前 20%','乘积前 20%'],[f(dr[0],'base_error')]+col(dr,'top20'),pct,[gray,blue,teal],step=33,lw=115)
T(541,283,'特殊图  /  每次实验的平均净纠错次数',15,navy,True)
bars(541,302,408,'',labs[1:],col(s[1:],'net'),lambda x:f'{x:.1f}',[gray,blue,teal],step=33)
note('按分歧选出的前 20% 中，94.30% 原本判错。加入重要性后，选中错误的比例略降，净纠错反而更多。',
    f"DA 平均纠正 {f(s[-1],'fix'):.1f} 次、改错 {f(s[-1],'harm'):.1f} 次。关键动作的优势符号正确率从 GAE 的 {pct(f(s[0],'sign'))} 升至 {pct(f(s[-1],'sign'))}。")
end('分歧使用 λ = 0.5、0.8、0.95、1.0。左图在 GAE 候选池排序，右图在各方法实际分支中计数，净纠错 = 错转对次数 − 对转错次数。')
def outs(g):
    return [np.mean([float(t['base'])+float(t['gain_fork']) for t in take(dep,group=g,method=m)]) for m in ['GAE','Random','Disagree','DA']]
page(7,'06    /    核心结果','特殊图上，纠正信用判断能让一次关键选择更有效','冻结初始策略。每种方法用不超过 12 万步收集经历，在同一时刻、同一位置推荐平均估计优势最高的已观察动作。')
bars(44,177,422,'关键动作推荐正确率  ↑',labs,col(s,'acc'),pct,step=49,ma=1)
bars(527,177,424,'终局岔路只接管一次后的整局成功率  ↑',labs,outs('special'),pct,step=49,ma=.8)
note(f"相对 GAE，DA 让推荐正确率变化 {p(f(C('acc'),'delta'))} 个百分点，整局成功率变化 {p(f(C(),'delta'))} 个百分点。",
 f"只在首次到达指定终局岔路时执行一次推荐，其余步骤沿用原策略。未接管时平均成功率为 {pct(mean(take(dep,group='special'),'base'))}，出口成功率最高为 80%。")
end('左图按冻结策略的访问概率加权，限可分支且真实动作价值极差至少 0.10 的位置。右图从起点计算成功概率。均用动态规划精确评估。')
page(8,'07    /    归因','同样的预算下，收益有多少来自选点？','特殊图，点表示成功率差，横线表示配对 95% 区间。差值为正表示左侧方法更好，单位为百分点。')
items=[('DA 与替换前的同批经历',C('outcome','before','same')),('DA 与全预算 GAE',C()),('随机分支与全预算 GAE',C(m='Random')),('DA 与随机分支',C(ref='Random')),('DA 与仅按分歧',C(ref='Disagree'))]
a=ax(343,171,324,213);a.set_ylim(4.5,-.5);a.set_yticks([]);a.axvline(0,color=gray,ls='--')
for i,(lab,r) in enumerate(items):
    y=192+i*42.6;c=teal if i in (1,3) else blue
    T(44,y,lab,14,ink,i in (1,3));T(954,y,ci(r),13,c,True,'right')
    d,l,h=np.array([f(r,k) for k in ['delta','low','high']])*100
    a.plot([l,h],[i,i],c=c,lw=2.7);a.plot(d,i,'o',c=c,ms=8)
a.set_xlim(-.35,4.5)
note('DA 相对 GAE 和随机分支均为 20 个种子全部提升。相比仅按分歧，重要性加权只多带来 0.14 个百分点。','第一行固定同一批主轨迹，第二行允许 GAE 充分采样。按种子配对重采样 10,000 次，地图等权，区间未校正多重比较。')
end('共享续采随机数后，DA 比随机分支仍高 1.59 个百分点。区间只描述这批地图上的种子波动，不能外推到任意新地图。')
page(9,'08    /    适用条件','把公共路径拉长，和把决策分散到更多岔路，效果一样吗？','两组特殊地图分别改变一个因素。纵轴为终局接管成功率相对 GAE 的变化（百分点），绿色为 DA，蓝色为随机分支。')
envs=[f'L{i}_N1' for i in [0,10,20,40,80]]+[f'L20_N{i}_matched' for i in [1,2,4,8,16]]
def deltas(m):
    return [100*(f(one(maps,env=e,method=m,group='special'),'gain_fork')-f(one(maps,env=e,method='GAE',group='special'),'gain_fork')) for e in envs]
vs=[deltas(m) for m in ['DA','Random']]
bounds=(min(-1,np.min(vs)-1.6),np.max(vs)+1.6)
for j,(title,labels) in enumerate([('单一终局岔路  /  额外公共路径（步）',[0,10,20,40,80]),('最短路固定 116 步  /  独立终局岔路数',[1,2,4,8,16])]):
    curve(44+484*j,title,labels,[v[j*5:j*5+5] for v in vs],[teal,blue],lambda x:f'{x:+.1f}',bounds)
note(f"单岔路系列平均 {p(f(C(g='prefix'),'delta'))} 个百分点，等长系列平均 {p(f(C(g='lanes'),'delta'))} 个百分点。16 个岔路时收益接近零。",
f"普通图在首个候选点接管，DA 相对 GAE 仅 {p(f(C(g='ordinary'),'delta'))} 个百分点。额外路径 80 步时，共享随机数后 DA 与随机分支接管效果相同。")
end('每点为 20 个种子均值，横轴按实验档位排列。两组的单岔路地图长度不同。逐图比较用于探索，不作逐点显著性断言。')
page(10,'09    /    边界与成本','局部收益没有延续到完整训练，可能有两个原因','左图冻结 GAE 在不同训练进度的策略，重新采样诊断。右表独立训练各方法，两项实验回答不同问题。')
def net(g):
    return [f(one(ab,group=g,method='DA',stage=i,K=5,share=.2,fresh=0),'net') for i in range(4)]
curve(44,'平均净纠错次数  /  绿为特殊图，蓝为普通图',['初始','30%','65%','100%'],[net('special'),net('ordinary')],[teal,blue],lambda v:f'{v:+.0f}',(-235,250))
T(534,169,'训练成功率  /  特殊图，学习率 1.2',15,navy,True)
t=rows(train,lr=1.2);l=rows(long)
table(534,214,[142,134,143],[['方法','12 万步','24 万步']]+[[lab,pct(f(r,'success')),pct(f(v,'success'))] for lab,r,v in zip(labs,t,l)],39,(4,))
T(534,410,f"12 万步时，GAE 平均更新 {f(t[0],'updates'):.0f} 批，DA 更新 {f(t[-1],'updates'):.0f} 批。",13,mute)
note('后期沿用初期规则，改错的动作多于纠正的动作。分支还会减少可用于更新的主轨迹。','这两点都可能限制训练收益。左图来自 GAE 的检查点，无法证明 DA 自身的训练过程也有相同转折。')
end('普通图 12 万步训练成功率 GAE 99.84%，DA 99.80%。检查点进度按扣除历史开销后的预算计算。延长训练与主实验共用种子。')
page(11,'10    /    交接清单','下一步先验证何时停止纠错','建议保留 GAE、随机分支、仅按分歧、DA 四组对照。再增加一组只在训练初期分支的策略，使用新种子检验。')
T(44,170,'已验证的取舍  /  特殊图，冻结初始策略',15,navy,True)
aa=[one(ab,group='special',stage=0,method='DA',K=5,share=h,fresh=0) for h in [.05,.1,.2,.4]]
table(44,214,[107,168,148],[['分支上限','每千步净纠错*','推荐正确率']]+[[f"{f(r,'share'):.0%}",f"{f(r,'net1000'):.2f}",pct(f(r,'acc'))] for r in aa],38,(3,),13)
for i,(lab,txt) in enumerate([('重看主结论','analysis/contrasts.csv   ·   配对差值与区间'),('复查逐图与消融','analysis/maps.csv   ·   ablation.csv   ·   detect.csv'),('复查训练与接管','training/seeds.csv   ·   deploy/results.csv'),('复现全部实验','decision_aware/ STANDARD.md   ·   命令与指标说明')]):
    T(503,169+63*i,lab,14,navy,True);T(503,195+63*i,txt.replace('/ ','/'),12,mute)
note('建议在训练前 10% 或 25% 使用 DA，之后把剩余预算全部还给主轨迹。','先比较首次达到 76% 成功率的步数和达标比例，再看 12 万步成功率与早期推荐正确率。停用策略尚未运行。')
end('* 每 1,000 步实际分支交互的净纠错次数。数据根目录为 decision_aware/results/standard/。报告主线可讲第 1、2、5、6、7、8、10 页。')
pdf.close()


