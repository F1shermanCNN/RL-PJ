"""Regenerate cost charts after break_even.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vine_v2.run import load
from standard_cost import ROOT

def plot():
    folder = ROOT / "cost"
    data = {(r["map"],r["method"],int(r["target"])):r
            for r in load(folder/"break_even.csv") if float(r["warm"]) == 0}
    plt.rcParams.update({"font.family":"Microsoft YaHei", "font.size":10,
                         "axes.spines.right":False,"axes.spines.top":False,
                         "axes.unicode_minus":False})
    fig, axes = plt.subplots(1,2,figsize=(12,4.9))
    colors = ["#223754","#008173","#b95923","#7667b0"]
    price = np.linspace(0,1000,201)
    for ax,t in zip(axes,(70,80)):
        for m,color in zip(["RF","H1","late","joint"],colors):
            r = data["maze",m,t]
            if not r["steps"]:
                continue
            y = ((float(r["steps"])-float(r["rf_steps"]))+
                 price*(float(r["updates"])-float(r["rf_updates"])))/1000
            ax.plot(price,y,label=m if m!="RF" else "REINFORCE",color=color,lw=2)
            if r["lambda_star"] and 0<float(r["lambda_star"])<1000:
                x=float(r["lambda_star"])
                ax.scatter(x,np.interp(x,price,y),color=color,edgecolor="white",zorder=5)
                ax.axvline(x,ls=":",color=color,alpha=.5)
        ax.set(title=f"首次达到 {t}% 成功率",xlabel="每次更新的等价步数 λ",ylabel="比 REINFORCE 多花的成本（千步）",xlim=(0,1000))
        ax.grid(axis="y",alpha=.18)
        ax.legend(frameon=False)
    fig.suptitle("Maze   /   更新越贵，哪种采样方法越划算？",size=16,weight="bold")
    fig.text(.05,.025,"冷启动   ·   3 个种子均值   ·   圆点表示与 REINFORCE 等成本   ·   λ 为假设价格，实际计时另列")
    fig.tight_layout(rect=(0,.07,1,.97))
    fig.savefig(folder/"maze.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    maps=["maze","holdout","fork","open","eight"]
    methods=["H1","H2x1","history","count","joint"]
    for ax,price in zip(axes,[0,1000]):
        z=np.full((len(maps),len(methods)),np.nan)
        for i,n in enumerate(maps):
            for j,m in enumerate(methods):
                r=data[n,m,80]
                if r["steps"]:
                    cost=lambda prefix:float(r[prefix+"steps"])+price*float(r[prefix+"updates"])
                    z[i,j]=100*(1-cost("")/cost("rf_"))
        ax.imshow(z,vmin=-50,vmax=50,cmap="BrBG",aspect="auto")
        ax.set(xticks=range(len(methods)),xticklabels=methods,yticks=range(len(maps)),yticklabels=maps,title=f"λ = {price}")
        for (i,j),v in np.ndenumerate(z):
            ax.text(j,i,f"{v:+.1f}%" if np.isfinite(v) else "—",ha="center",va="center",
                    color="white" if abs(v)>30 else "#18293f")
    fig.suptitle("首次达到 80% 成功率   /   相对 REINFORCE 节省的成本",size=15,weight="bold")
    fig.text(.05,.025,"冷启动   ·   比较 3 个种子的平均成本   ·   正值代表节省，负值代表多花   ·   缺少达标记录时留空")
    fig.tight_layout(rect=(0,.07,1,.97))
    fig.savefig(folder/"maps.png",dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    plot()
