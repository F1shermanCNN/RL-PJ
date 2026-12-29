"""Render results without retraining."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vine_v2.run import load

def plot(root):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.right":False,
                         "axes.spines.top":False,"axes.unicode_minus":False})
    cols=["#214365","#058178","#c35824","#8951a0","#5184c0","#7b7452"]
    local=load(root/"local_avg.csv")
    scan=load(root/"scan_avg.csv")
    credit=load(root/"credit_avg.csv")
    envs=["gates8","gates16","maze","holdout","noisy","long"]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.9))
    for gap,color in zip([.1,.2,.4,.6],cols):
        rows=[r for r in local if float(r["gap"])==gap]
        a.plot([int(r["k"]) for r in rows],[100*float(r["correct"]) for r in rows],
               "o-",color=color,label=f"动作价值差 {gap}")
    a.set_xscale("log",base=2)
    a.set_xticks([1,2,4,8,16,32],labels=[1,2,4,8,16,32])
    a.set(title="固定两个动作，增加每个动作的续采次数",xlabel="每个动作 K 次",ylabel="严格正确排序率 (%)",ylim=(0,105))
    for name,color in zip(envs,cols):
        rows=sorted([r for r in scan if r["env"]==name and int(r["budget"])==16],key=lambda x:int(x["m"]))
        err=np.array([float(r["value_mse"]) for r in rows])
        b.plot(range(len(rows)),err/err[-1],"o-",color=color,label=name)
    b.set_xticks(range(5),labels=["1×16","2×8","4×4","8×2","16×1"])
    b.set(title="固定 16 条续采，改变首动作的抽取次数",xlabel="M × K",ylabel="状态价值 MSE / 同环境 16×1 的 MSE")
    for ax in (a,b):
        ax.grid(axis="y",alpha=.18)
        ax.legend(fontsize=9,ncol=2)
    fig.suptitle("重复采样与动作覆盖   /   两个实验的预算条件不同",size=16,weight="bold")
    fig.tight_layout()
    fig.savefig(root/"allocation.png",dpi=160)
    plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(13,5))
    for i,(m,mm,k,q,label) in enumerate([("RF_BL",0,0,0,"终局回报 − 基线"),("Q_BL",0,0,4,"Q4 − 基线"),
            ("QminusV",4,1,4,"Q4 − V(4×1)"),("DeltaV",8,1,0,"相邻 V 差 (8×1)")]):
        rows={r["env"]:r for r in credit if (r["method"],int(r["m"]),int(r["k"]),int(r["qk"]))==(m,mm,k,q)}
        for ax,metric,factor in [(a,"mse",1),(b,"rescue",100)]:
            ax.bar(np.arange(6)+(i-1.5)*.2,[float(rows[n][metric])*factor for n in envs],.19,color=cols[i],label=label)
    for ax,title in [(a,"逐步 Advantage 均方误差  ↓"),(b,"失败轨迹中，真正有利的动作获得正反馈的比例 (%)  ↑")]:
        ax.set_xticks(range(6),labels=envs)
        ax.set_title(title)
        ax.grid(axis="y",alpha=.15)
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",ncol=4)
    fig.suptitle("冻结策略的信用分配诊断   /   各方法消耗的交互预算不同",weight="bold",size=15)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(root/"credit.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tag",default="")
    plot(Path("results_v4")/("standard"+parser.parse_args().tag))
