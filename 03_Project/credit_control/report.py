"""Validate summaries and plot temporal credit diagnostics."""
import argparse
from statistics import mean
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vine_v2.run import load,save
from .run import SEEDS,ENVS,CAP

def report(root):
    data=load(root/"seeds.csv")
    rows=load(root/"mean.csv")
    names=["RF","RF_BL","GAE95","VineQ4","GAE50","TD0","MC_QV","VineDelta4"]
    records={(r["method"],r["env"],int(r["seed"]),r["view"]):r for r in data}
    assert len(records)==len(data)==960
    for env in ENVS:
        for s in SEEDS:
            assert len({records[m,env,s,"paired"]["trunks"] for m in names})==1
            for m in names:
                r=records[m,env,s,"budget"]
                assert 0<int(r["total"])<=CAP
                assert abs(sum(float(r[k]) for k in ("sign","wrong","zero"))-1)<1e-8
    output=[]
    for view in ("paired","budget"):
        for m in names:
            rs=[r for r in rows if r["method"]==m and r["view"]==view]
            def value(k):
                return mean(float(r[k]) for r in rs)
            output.append(dict(view=view,method=m,**{k:value(k) for k in
                "trunks mse mae sign wrong zero rescue false_reward locate gradient_error cosine mse_0 mse_1 mse_2".split()}))
    save(root/"overall.csv",output)
    colors=["#8a99a6","#354760","#6366ae","#ce5b23","#148578","#4386a9","#334d32","#c48c37"]
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,"axes.spines.right":False})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.3,5.1))
    for j,m in enumerate(names):
        x=output[j+len(names)]
        a.plot(range(3),[x[f"mse_{i}"] for i in range(3)],"o-",lw=2,color=colors[j],label=m)
        b.barh(j,x["gradient_error"],color=colors[j])
        b.text(x["gradient_error"]*1.05,j,f'{x["gradient_error"]:.5f}',va="center",fontsize=9)
    b.set_yticks(range(8),labels=names)
    b.invert_yaxis()
    b.set(xlim=(0,.0128),title="整批平均梯度距真实梯度的平方误差")
    a.set_xticks(range(3),labels=["前段","中段","末段"])
    a.set(yscale="log",title="不同决策位置的优势均方误差（对数轴）")
    a.legend(ncol=2,fontsize=8)
    a.grid(axis="y",alpha=.2)
    fig.suptitle("终局奖励下的时间信用分配   /   两项误差均越低越好",weight="bold",fontsize=15)
    fig.text(.04,.025,"每种方法最多 120,000 步，含基线采样。按最大时域分三段，六种设置各十个种子。RF 的原始回报未经中心化。")
    fig.tight_layout(rect=(0,.07,1,.97))
    fig.savefig(root/"comparison.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tag",default="")
    report(Path("results_credit")/("terminal"+parser.parse_args().tag))
