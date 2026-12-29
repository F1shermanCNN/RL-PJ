"""Rebuild three-method comparison from archived BCGW seed files."""
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vine_v2.run import load,save
from .run import MAPS
from .world import Grid
from .report import summarize

root=Path("results_bcgw/standard")
out=root.parent/"three_methods"
out.mkdir(exist_ok=True)
methods={"RF_BL":"REINFORCE + Baseline","GAE":"GAE (λ=0.95)","Structural":"Vine-Q（结构选点）"}
raw=[r for f in root.glob("L[0-9]*.csv") if not f.stem.endswith("_train") for r in load(f) if r["method"] in methods]
tr=[r for f in root.glob("L*_train.csv") for r in load(f) if r["method"] in methods]
assert len(raw)==2940 and len(tr)==120
rows=list(summarize(raw,("env","budget","restore","method")))
assert all(r["n"]==10 for r in rows)
save(out/"seeds.csv",raw)
save(out/"summary.csv",rows)
save(out/"learning.csv",list(summarize(tr,("env","method"))))
save(out/"training_seeds.csv",tr)
save(out/"ablation.csv",[r for r in load(root/"summary.csv") if r["method"] in ("Structural","Random","All","Oracle")])
comparisons=[]
for cap in ("30000","120000","480000"):
    base={(r["env"],r["method"]):r for r in rows if r["restore"]=="0" and r["budget"]==cap}
    for m in methods:
        group=[r for (n,k),r in base.items() if k==m]
        assert len(group)==14
        row=dict(budget=cap,method=m)
        for k in ("key_mse","key_grad_error","gradient_error","mse","key_sign","direction"):
            row[k]=mean(r[k] for r in group)
            if "error" in k or "mse" in k:
                row[k+"_vine_lower"]=sum(base[r["env"],"Structural"][k]<r[k] for r in group) if m!="Structural" else ""
        comparisons.append(row)
save(out/"overview.csv",comparisons)
main={(r["env"],r["method"]):r for r in rows if r["restore"]=="0" and r["budget"]=="120000"}
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(2,2,figsize=(12,7.3))
for ax,group,key,title in zip(axes.flat,[MAPS[:5],MAPS[:5],MAPS[5:],MAPS[5:]],
        ["key_grad_error","gradient_error","key_mse","mse"],
        ["关键节点梯度平方误差","全局梯度平方误差","关键节点优势均方误差","全轨迹优势均方误差"]):
    for (m,label),color in zip(methods.items(),["#253f60","#00877a","#cc541c"]):
        vals=[main[Grid(*args).name,m][key] for args in group]
        ax.plot(range(5),vals,"o-",color=color,label=label,linewidth=2)
    matched=group[0][2]
    ax.set_xticks(range(5),labels=[args[int(matched)] for args in group])
    ax.set(title=title,xlabel="末端通道数（最短路径 116 步）" if matched else "额外公共路径长度（步）")
    if not matched: ax.set_yscale("log")
    ax.grid(axis="y",alpha=.18)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3)
fig.suptitle("关键节点与全轨迹的比较   /   12 万步、10 个种子，误差越低越好",weight="bold",fontsize=15)
fig.tight_layout(rect=(0,.055,1,.98))
fig.savefig(out/"comparison.png",dpi=155)
plt.close(fig)
