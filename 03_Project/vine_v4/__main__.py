import argparse
import json
from pathlib import Path
from time import perf_counter
from collections import defaultdict
import numpy as np
from vine_v2.run import save,load
from .tasks import make
from .experiment import scan,credit,train,METHODS
from .local import local,prefix,original

ENVS=["gates8","gates16","maze","holdout","noisy","long"]
SEEDS=[4101,4102,4103,4104,4105]
KEYS={"local":["gap","k"],"old":["budget","m_action","k"],
      "scan":["env","budget","m","k"],"credit":["env","method","m","k","qk"],
      "training":["env","method","m","k"]}


def aggregate(rows,fields):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    for key,rs in groups.items():
        out=dict(zip(fields,key))
        out["seeds"]=len(rs)
        for k in rs[0]:
            if k in fields or k=="seed":
                continue
            vals=np.array([r[k] for r in rs],float)
            vals=vals[np.isfinite(vals)]
            out[k]=np.mean(vals) if len(vals) else np.nan
            out[k+"_sd"]=np.std(vals,ddof=1) if len(vals)>1 else np.nan
        if "eligible" in out:
            out["pooled_locate"]=out["loc_credit"]/out["eligible"] if out["eligible"] else np.nan
        yield out


def run(root,cfg):
    root.mkdir(parents=True,exist_ok=False)
    (root/"curves").mkdir()
    (root/"config.json").write_text(json.dumps(cfg,indent=2))
    save(root/"prefix.csv",list(prefix()))
    results={k:[] for k in KEYS}
    start=perf_counter()
    for seed in cfg["seeds"]:
        results["local"].extend(local(seed,cfg["local_n"],True))
        results["old"].extend(original(seed,cfg["local_n"]))
        for name in cfg["envs"]:
            e=make(name)
            meta=dict(env=name,seed=seed)
            for row in scan(e,seed,cfg["scan_n"],64):
                results["scan"].append(dict(**meta,**row))
            cap=int(cfg["credit_n"]*e.H*e.H*1.5)
            for row in credit(e,seed,cfg["credit_n"],cap):
                results["credit"].append(dict(**meta,**row))
            for method,m,k in METHODS:
                rows=train(e,seed,method,m,k,cfg["steps"],cfg["updates"])
                save(root/"curves"/f"{name}_{seed}_{method}_{m}_{k}.csv",rows)
                end=[r for r in rows if r["steps"]<=cfg["steps"]][-1]
                u=rows[cfg["updates"]]
                results["training"].append(dict(**meta,method=method,m=m,k=0 if method=="Q_BL" else k,
                    qk=4 if method in ("Q_BL","QminusV") else 0,
                    start=rows[0]["success"],by_steps=end["success"],spent=end["steps"],
                    completed=end["updates"],step_ms=end["seconds"]*1000,
                    by_updates=u["success"],steps_at_updates=u["steps"],update_ms=u["seconds"]*1000))
            print(seed,name,round(perf_counter()-start,2),flush=True)
        for stem,items in results.items():
            save(root/(stem+".csv"),items)
            save(root/(stem+"_avg.csv"),list(aggregate(items,KEYS[stem])))
    print("seconds",round(perf_counter()-start,2))


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--pilot",action="store_true")
    arg.add_argument("--tag",default="")
    args=arg.parse_args()
    cfg=dict(envs=ENVS,seeds=SEEDS,local_n=20000,scan_n=1024,credit_n=512,steps=40000,updates=100)
    if args.pilot:
        cfg.update(seeds=[4100],local_n=1000,scan_n=256,credit_n=128,updates=25,steps=10000)
    run(Path("results_v4")/(("pilot" if args.pilot else "standard")+args.tag),cfg)
