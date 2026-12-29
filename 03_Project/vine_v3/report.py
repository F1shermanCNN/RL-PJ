import json
from collections import defaultdict
from statistics import mean, stdev
from vine_v2.run import save,load
from break_even import region, PRICES, TARGETS


def analyze(root):
    cfg=json.loads((root/"config.json").read_text())
    groups=defaultdict(list)
    hits=defaultdict(dict)
    for r in load(root/"summary.csv"):
        key=(r["env"],r["method"],int(r["batch"]))
        groups[key].append(r)
        rows=load(root/"traces"/r["trace"])
        for i in range(3):
            r[f"success{i}"]=float(rows[int(r[f"repeat{i}"])]["success"])
        r["spread"]=max(r[f"success{i}"] for i in range(3))-min(r[f"success{i}"] for i in range(3))
        for target in TARGETS:
            hit=next(((int(x["steps"]),int(x["updates"])) for x in rows
                      if float(x["success"])>=target/100 and
                      (int(x["steps"])<=cfg["steps"] or int(x["updates"])<=cfg["updates"])),None)
            hits[key,target][r["seed"]]=hit
    avg=[]
    for (env,m,b),rs in groups.items():
        assert len(rs)==3
        row=dict(env=env,method=m,batch=b)
        for field in ("start","time_success","time_steps","time_updates","time_share","step_success",
                      "update_success","step_share","middle","off","spread"):
            values=[float(r[field]) for r in rs]
            row[field]=mean(values)
            if field.endswith("success"):
                row[field+"_sd"]=stdev(values)
        avg.append(row)
    save(root/"aggregate.csv",avg)
    costs=[]
    for (key,target),obs in hits.items():
        env,m,b=key
        for ref in sorted({4,b}):
            base=hits[(env,"RF",ref),target]
            assert len(base)==3
            count=lambda d:sum(v is not None for v in d.values())
            row=dict(env=env,method=m,batch=b,target=target,rf_batch=ref,
                     reached=count(obs),rf_reached=count(base),rule="incomplete",cross=None)
            if count(obs)==count(base)==3:
                diff=[sum(v[i]-base[k][i] for k,v in obs.items()) for i in range(2)]
                row["rule"],row["cross"]=region(*diff) if any(v[0] for v in base.values()) else ("at_start",None)
            for price in PRICES:
                cost=lambda v:v[0]+price*v[1]
                valid=row["rule"] not in ("incomplete","at_start")
                row[f"save_pct_{price}"]=100*(1-sum(map(cost,obs.values()))/sum(map(cost,base.values()))) if valid else None
                row[f"wins_{price}"]=sum(cost(v)<cost(base[k]) for k,v in obs.items()) if valid else None
            costs.append(row)
    save(root/"cost.csv",costs)
    plot(root,avg,cfg)


def plot(root,avg,cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.right":False,"axes.spines.top":False})
    fig,(a,b)=plt.subplots(1,2,figsize=(13,5.4),gridspec_kw={"width_ratios":[1,1.35]})
    for m,color in zip(["RF","H1","combo","E20x1","E20x4"],["#223754","#008173","#ca6021","#6b54aa","#be427a"]):
        rows=sorted([r for r in avg if r["env"]=="maze" and r["method"]==m],key=lambda r:r["batch"])
        a.plot([r["batch"] for r in rows],[100*r["time_success"] for r in rows],"o-",color=color,label=m)
    a.set_xscale("log",base=2)
    a.set_xticks([4,8,16,32,64,128],labels=["4","8","16","32","64","128"])
    a.set(title="Maze · 主轨迹批量对照",xlabel="每次更新的主轨迹数",ylabel="成功率 (%)",ylim=(0,103))
    a.grid(axis="y",alpha=.2)
    a.legend(ncol=2,fontsize=9)
    names=list(cfg["envs"])
    for j,(m,color) in enumerate(zip(["RF","H1","cost","combo"],["#223754","#008173","#6b54aa","#ca6021"])):
        scores={r["env"]:100*r["time_success"] for r in avg if r["method"]==m and r["batch"]==4}
        b.scatter([scores[k] for k in names],[i+.16*(j-1.5) for i in range(len(names))],s=23,color=color,label=m)
    b.set_yticks(range(len(names)),labels=names)
    b.invert_yaxis()
    b.set(title="单因素实验 · 主轨迹批量 4",xlabel="成功率 (%)",xlim=(-2,102))
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=4)
    b.grid(axis="x",alpha=.2)
    fig.suptitle(f"固定训练时间 {cfg['seconds']*1000:.0f} ms   /   每个种子取三次计时的中位更新数，再对三个种子求均值",weight="bold")
    fig.tight_layout()
    fig.savefig(root/"timing.png",dpi=155)
    plt.close(fig)
