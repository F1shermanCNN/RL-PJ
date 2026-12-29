"""Regenerate full20 figure and tables from seed files."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .full import ROOT,SEEDS,METHODS
from .run import MAPS
from .report import summarize
from .world import Grid
from vine_v2.run import save,load

def main():
    raw=[x for f in ROOT.glob("L[0-9]*.csv") if not f.stem.endswith("_train") for x in load(f)]
    tr=[x for f in ROOT.glob("L*_train.csv") for x in load(f)]
    assert len(tr)==480 and all(int(x["steps"])<=120000 for x in tr)
    assert all(int(x["spent"])<=int(x["budget"]) for x in raw)
    assert {x["method"] for x in raw}==set(METHODS)
    assert all(sum(r["method"]==m for r in raw)==1960 for m in METHODS if m!="All")
    rows=list(summarize(raw,("env","budget","restore","method")))
    save(ROOT/"summary.csv",rows)
    save(ROOT/"learning.csv",list(summarize(tr,("env","method"))))
    data={(r["env"],r["method"]):r for r in rows if r["budget"]=="120000" and r["restore"]=="0"}
    assert len(data)==14*6 and all(r["n"]==len(SEEDS) for r in data.values())
    stats=[]
    for env in sorted({k[0] for k in data}):
        pairs={(int(x["seed"]),x["method"]):x for x in raw if x["env"]==env and x["budget"]=="120000" and x["restore"]=="0"}
        for m in METHODS:
            if m=="Structural":continue
            rec=dict(env=env,reference=m)
            for key in ("key_mse","key_grad_error","key_sign","gradient_error"):
                d=np.array([float(pairs[s,"Structural"][key])-float(pairs[s,m][key]) for s in SEEDS])
                rec[key+"_diff"]=d.mean()
                rec[key+"_wins"]=sum(d>0 if key=="key_sign" else d<0)
            stats.append(rec)
    save(ROOT/"paired.csv",stats)
    print(len(raw),len(tr),len(stats))
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    colors=["#243f63","#8463a8","#ce5115","#8999a9"]
    fig,axes=plt.subplots(2,2,figsize=(12,7.5))
    plotted=[]
    for ax,group,key,title in zip(axes.flat,(MAPS[:5],MAPS[:5],MAPS[5:],MAPS[5:]),
        ("key_mse","key_grad_error","key_mse","key_sign"),
        ("单步优势误差 ↓","关键节点平均梯度的平方误差 ↓","单步优势误差 ↓","优势符号正确率 ↑")):
        matched=group[0][2]
        for m,c in zip(METHODS[:4],colors):
            rs=[data[Grid(*args).name,m] for args in group]
            vals=[r[key] for r in rs]
            assert np.isfinite(vals).all()
            ax.plot(range(5),vals,"o-",color=c,label=m)
            for args,r in zip(group,rs):
                plotted.append(dict(env=r["env"],method=m,metric=key,x=args[int(matched)],mean=r[key],sd=r[key+"_sd"],seeds=r["n"]))
        ax.set_xticks(range(5),labels=[args[int(matched)] for args in group])
        ax.set(title=title,xlabel="独立终局岔路数（最短路固定 116 步）" if matched else "额外公共路径（步）")
        if key!="key_sign":
            ax.set_yscale("log")
        else:
            ax.set_ylim(.65,.85)
        ax.grid(axis="y",alpha=.2)
    save(ROOT/"figure_data.csv",plotted)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=4)
    fig.suptitle("关键决策点的信用分配   /   12 万步，20 个种子，误差使用对数轴",size=15,weight="bold")
    fig.tight_layout(rect=(0,.06,1,.99))
    fig.savefig(ROOT/"hypotheses.png",dpi=200)
    fig.savefig(ROOT/"hypotheses.pdf")
    plt.close(fig)

if __name__=="__main__":
    main()
