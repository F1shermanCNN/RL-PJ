"""Paired diagnostic for standard_cross. No training."""
import argparse
from pathlib import Path
from statistics import mean,median,stdev
import numpy as np
from vine_v2.run import save,load
from standard_cross import tasks,ENVS

METRICS = ("timed","same_n","s12000","s25000","s50000","s75000","u250","auc")
METHODS = ("cost","cost_random","RF")


def measure(root):
    raw=load(root/"summary.csv")
    prior=root.parent/"quick"/"summary.csv"
    quick={r["trace"]:r for r in load(prior)} if prior.exists() else {}
    matched=0
    assert len(raw)==252
    assert set(tasks())=={(r["env"],r["method"],int(r["batch"]),int(r["seed"])) for r in raw}
    stats={}
    for r in raw:
        rows=load(root/"traces"/r["trace"])
        steps=np.array([int(x["steps"]) for x in rows])
        y=np.array([float(x["success"]) for x in rows])
        counts=[int(r[f"repeat{i}"]) for i in range(3)]
        n=median(counts)
        j=int(steps.searchsorted(75000,side="right"))-1
        assert n==int(r["time_updates"]) and np.all(np.diff(steps)>0)
        assert steps[-1]>75000 and len(rows)>max(250,*counts)
        assert all(int(x["updates"])==i for i,x in enumerate(rows))
        assert y[j]==float(r["step_success"]) and y[n]==float(r["time_success"])
        assert y[250]==float(r["update_success"]) and np.all((y>=0)&(y<=1.00000001))
        if r["trace"] in quick:
            old=quick[r["trace"]]
            assert y[70]==float(old["update_success"])
            assert y[steps.searchsorted(12000,side="right")-1]==float(old["step_success"])
            matched+=1
        if r["method"] not in METHODS or int(r["batch"])!=4:
            continue
        rec=dict(timed=y[n],u250=y[250],updates=n,share=float(r["time_share"]),
                 share75=float(r["step_share"]),spread=np.ptp(y[counts]),
                 auc=np.dot(np.diff(np.r_[steps[:j+1],75000]),y[:j+1])/75000)
        for budget in (12000,25000,50000,75000):
            rec[f"s{budget}"]=y[steps.searchsorted(budget,side="right")-1]
        for t in (70,80,90):
            hits=np.flatnonzero(y[:j+1]>=t/100)
            rec[f"hit{t}"]=int(steps[hits[0]]) if len(hits) else None
        stats[r["env"],int(r["seed"]),r["method"]]=rec,y,counts
    print("Quick checkpoints matched",matched)
    return stats


def paired(root):
    stats=measure(root)
    pairs=[]
    for env in ENVS:
        for seed in range(3):
            a,ya,ca=stats[env,seed,"cost"]
            for ref in ("cost_random","RF"):
                b,yb,cb=stats[env,seed,ref]
                n=min(a["updates"],b["updates"])
                p=dict(env=env,seed=seed,ref=ref,common_n=n,
                       all_repeats_win=int(all(ya[i]>yb[j] for i,j in zip(ca,cb))),
                       all_repeats_loss=int(all(ya[i]<yb[j] for i,j in zip(ca,cb))))
                for k,v in dict(a,same_n=ya[n]).items():
                    w=yb[n] if k=="same_n" else b[k]
                    p["cost_"+k]=v
                    p["ref_"+k]=w
                    if not k.startswith("hit"):
                        p[k]=float(v-w)*(1 if k=="updates" else 100)
                pairs.append(p)
    dest=root/"paired"
    dest.mkdir(exist_ok=True)
    save(dest/"seeds.csv",pairs)
    per_env=[]
    summary=[]
    for ref in ("cost_random","RF"):
        ps=[p for p in pairs if p["ref"]==ref]
        for env in ENVS:
            g=[p for p in ps if p["env"]==env]
            r=dict(env=env,ref=ref)
            for k in METRICS+("share","share75","spread","updates"):
                vals=[p[k] for p in g]
                r[k]=mean(vals)
                r[k+"_sd"]=stdev(vals)
                r[k+"_wins"]=sum(v>0 for v in vals)
                for prefix in ("cost_","ref_"):
                    r[prefix+k]=mean(p[prefix+k] for p in g)
            per_env.append(r)
        for k in METRICS:
            vals=[p[k] for p in ps]
            avgs=[r[k] for r in per_env if r["ref"]==ref]
            summary.append(dict(ref=ref,metric=k,mean_pp=mean(vals),median_pp=median(vals),
                 positive_envs=sum(v>0 for v in avgs),wins=sum(v>0 for v in vals),
                 ties=sum(v==0 for v in vals),losses=sum(v<0 for v in vals),
                 unanimous_wins=sum(r[k+"_wins"]==3 for r in per_env if r["ref"]==ref),
                 outside_maze=mean(p[k] for p in ps if p["env"]!="maze"),
                 seed0=mean(p[k] for p in ps if p["seed"]==0),
                 seed1=mean(p[k] for p in ps if p["seed"]==1),
                 seed2=mean(p[k] for p in ps if p["seed"]==2)))
    save(dest/"environments.csv",per_env)
    save(dest/"overview.csv",summary)
    print("Validated 252 runs and",len(pairs),"pairs")
    return pairs,per_env


def chart(root,pairs,per_env):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.right":False,"axes.spines.top":False})
    names=["maze","holdout","fork","open","eight","mid","near","slip0","slip20","slip30","H10","H40","H80"]
    for ref,title in [("cost_random","同时间位置随机选点"),("RF","REINFORCE")]:
        data={r["env"]:r for r in per_env if r["ref"]==ref}
        fig,(a,b)=plt.subplots(1,2,figsize=(13,7.6),gridspec_kw={"width_ratios":[1,1.25]})
        a.axvline(0,color="#64748b",ls="--",lw=1)
        for i,name in enumerate(names):
            g=[p["timed"] for p in pairs if p["env"]==name and p["ref"]==ref]
            a.plot([min(g),max(g)],[i,i],color="#cbd5e1",lw=2)
            a.scatter(g,[i]*3,s=35,color="#87a5bf",zorder=3)
            a.scatter(mean(g),i,s=36,color="#122d48",marker="D",zorder=4)
        a.set_yticks(range(len(names)),labels=names)
        a.set(ylim=(len(names)-.5,-.5),xlabel="成功率差值（百分点）",title="250 ms   /   圆点为各个种子，菱形为均值")
        a.grid(axis="x",alpha=.18)
        cols=["timed","same_n","u250","s12000","s75000","auc"]
        z=np.array([[data[n][k] for k in cols] for n in names])
        lim=max(1,np.quantile(abs(z),.86))
        b.imshow(z,cmap="BrBG",norm=TwoSlopeNorm(0,-lim,lim),aspect="auto")
        b.set_yticks(range(len(names)),labels=names)
        b.set_xticks(range(6),labels=["250 ms","等更新*","250 更新","12k 步","75k 步","全程均值"])
        b.set_title("各预算下的平均差值（百分点）")
        for (i,j),v in np.ndenumerate(z):
            b.text(j,i,f"{v:+.2f}",ha="center",va="center",fontsize=9,
                   color="white" if abs(v)>lim*.64 else "#182838")
        fig.suptitle(f"Cost Adaptive 减去{title}   /   正值表示 Cost Adaptive 领先",weight="bold",size=16)
        fig.text(.05,.025,"* 等更新取该配对在 250 ms 内完成更新数的较小值。全程均值按 0～75,000 步积分。每行 3 个种子，主轨迹批量为 4。")
        fig.tight_layout(rect=(0,.065,1,.96),w_pad=3)
        fig.savefig(root/"paired"/(ref+".png"),dpi=155)
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tag",default="")
    path=Path("results_v3")/("standard_cross"+parser.parse_args().tag)
    chart(path,*paired(path))
