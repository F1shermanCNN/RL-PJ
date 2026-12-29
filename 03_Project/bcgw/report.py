from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .run import MODES,MAPS,SEEDS
from .world import Grid
from vine_v2.run import load,save

def summarize(rows,keys):
    groups={}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for fields,g in groups.items():
        row=dict(zip(keys,fields),n=len(g))
        for k in g[0]:
            if k in keys or k=="seed":
                continue
            v=np.array([float(r[k]) for r in g])
            v=v[np.isfinite(v)]
            row[k]=v.mean() if len(v) else np.nan
            row[k+"_sd"]=v.std(ddof=1) if len(v)>1 else np.nan
        yield row

def render(root):
    raw=[x for f in root.glob("L[0-9]*.csv") if not f.stem.endswith("_train") for x in load(f)]
    tr=[x for f in root.glob("L*_train.csv") for x in load(f)]
    assert all(float(r["spent"])<=int(r["budget"]) for r in raw)
    assert all(float(r["steps"])<=120000 for r in tr) and len(tr)==280
    rows=list(summarize(raw,("env","budget","restore","method")))
    save(root/"summary.csv",rows)
    assert all(sum(r["method"]==m for r in raw)==980 for m in MODES if m!="All")
    checks=[]
    for env in sorted({r["env"] for r in raw}):
        s={(r["seed"],r["method"]):r for r in raw if r["env"]==env and r["budget"]=="120000" and r["restore"]=="0"}
        for m in MODES:
            if m=="Structural":continue
            rec=dict(env=env,reference=m)
            for k in ("key_grad_error","key_mse","gradient_error"):
                rec[k+"_wins"]=sum(float(s[str(i),"Structural"][k])<float(s[str(i),m][k]) for i in SEEDS)
            checks.append(rec)
    save(root/"wins.csv",checks)
    save(root/"learning.csv",list(summarize(tr,("env","method"))))
    main={(r["env"],r["method"]):r for r in rows if r["budget"]=="120000" and r["restore"]=="0"}
    assert len(main)==14*7 and all(r["n"]==10 for r in main.values())
    print(len(raw),len(tr))
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,"axes.spines.right":False})
    colors=["#243f63","#018474","#8463a8","#ce5115","#8999a9","#c38a28","#43542f"]
    fig,axes=plt.subplots(2,2,figsize=(12,7.5))
    for ax,group,key,title in zip(axes.flat,(MAPS[:5],MAPS[:5],MAPS[5:],MAPS[5:]),
            ("key_mse","key_grad_error","key_mse","key_sign"),
            ("单步优势误差 ↓","关键节点平均梯度的平方误差 ↓","单步优势误差 ↓","优势符号正确率 ↑")):
        for m,c in zip(MODES[:5],colors):
            vals=[main[Grid(*args).name,m][key] for args in group]
            ax.plot(range(5),vals,"o-",color=c,label=m)
        matched=group[0][2]
        ax.set_xticks(range(5),labels=[args[int(matched)] for args in group])
        ax.set(title=title,xlabel="独立终局岔路数（最短路固定 116 步）" if matched else "额外公共路径（步）")
        if key!="key_sign":
            ax.set_yscale("log")
        ax.grid(axis="y",alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=5)
    fig.suptitle("关键决策点的信用分配   /   12 万步，10 个种子，误差使用对数轴",size=15,weight="bold")
    fig.tight_layout(rect=(0,.06,1,.99))
    fig.savefig(root/"hypotheses.png",dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6.8))
    e=Grid(20,4)
    for i,(x,y) in enumerate(e.xy):
        for j in e.nxt[i]:
            if j>i:
                ax.plot([x,e.xy[j][0]],[y,e.xy[j][1]],lw=3,color="#bad2df",zorder=0)
    for mask,col,label in [(np.arange(e.S)==e.start,"#163654","起点"),(~e.fork&~e.term&(np.arange(e.S)!=e.start),"#9bb9c8","通道"),
                           (e.fork&~e.iskey,"#9368b4","岔路"),(e.iskey,"#d95820","评估用关键节点"),(e.pay==.8,"#04816c","80% 成功"),(e.pay==.4,"#ad7b17","40% 成功")]:
        x,y=np.array(e.xy)[mask].T
        ax.scatter(x,y,c=col,s=18 if label=="通道" else 85,label=label)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title("多岔路长廊 GridWorld   /   每个点是可移动格，空白处为墙",weight="bold",fontsize=15)
    ax.legend(loc="lower left",ncol=3,frameon=False)
    fig.tight_layout()
    fig.savefig(root/"layout.png",dpi=150)
    plt.close(fig)

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--tag",default="")
    render(Path("results_bcgw")/("standard"+arg.parse_args().tag))
