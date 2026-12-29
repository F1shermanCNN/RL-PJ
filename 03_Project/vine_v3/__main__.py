"""Run from project root with python -m vine_v3."""
import argparse
import json
import random
import time
from pathlib import Path
from statistics import median
from vine_v2.run import save, load
from .core import Learner, environment

ENVS = {"maze":("maze",20,.1,0),"open":("open",20,.1,0),"eight":("eight",20,.1,0),
        "fork":("fork",20,.1,0),"holdout":("holdout",20,.1,0),
        "near":("maze",20,.1,12),"mid":("maze",20,.1,2)}
ENVS.update({f"H{h}":("maze",h,.1,0) for h in (10,40,80)})
ENVS.update({f"slip{s}":("maze",20,s/100,0) for s in (0,20,30)})
MAIN = ["RF","late","H1","joint","stage","cost","cost_random","combo","shuffle","E20x1","E20x4"]
BATCH = {"RF":[8,16,32,64,128],"H1":[16,64],"combo":[16,64],"E20x1":[16,64],"E20x4":[16,64]}


def plan():
    for seed in range(3):
        for key in ENVS:
            for m in MAIN if key=="maze" else ["RF","H1","cost","combo"]:
                yield key,m,4,seed
        for m,bs in BATCH.items():
            for b in bs:
                yield "maze",m,b,seed


def timed(e, m, b, seed, limit):
    # No DP evaluation between updates. Replay the deterministic update count later.
    model = Learner(e,m,b,seed)
    while model.seconds <= limit:
        model.update()
    return model.updates-1


def run(root,cfg,tasks):
    traces = root/"traces"
    traces.mkdir()
    clock = {}
    tasks = list(tasks)
    rng = random.Random(73)
    start = time.perf_counter()
    for repeat in range(3):
        rng.shuffle(tasks)
        for task in tasks:
            key,m,b,seed = task
            e = environment(*ENVS[key])
            Learner(e,m,b,seed).update()
            clock.setdefault(task,[]).append(timed(e,m,b,seed,cfg["seconds"]))
        print("timing", repeat+1,round(time.perf_counter()-start,1),flush=True)
    summary = []
    for n,task in enumerate(sorted(tasks),1):
        key,m,b,seed = task
        model = Learner(environment(*ENVS[key]),m,b,seed)
        rows = [model.state()]
        counts = clock[task]
        while model.steps <= cfg["steps"] or model.updates < max(cfg["updates"],*counts):
            model.update()
            rows.append(model.state())
        name = f"{key}_{m}_{b}_{seed}.csv"
        save(traces/name,rows)
        t = rows[median(counts)]
        step = max((x for x in rows if x["steps"]<=cfg["steps"]),key=lambda x:x["steps"])
        r = dict(env=key,method=m,batch=b,seed=seed,trace=name,start=rows[0]["success"],
                 time_success=t["success"], time_steps=t["steps"], time_updates=t["updates"],
                 time_share=t["extra"]/max(1,t["steps"]),step_success=step["success"],
                 update_success=rows[cfg["updates"]]["success"],step_share=step["extra"]/max(1,step["steps"]),
                 **{f"repeat{i}":q for i,q in enumerate(counts)})
        for label,th in [("middle",.5),("off",.8)]:
            r[label] = int(any(x["rate"]>=th for x in rows[:t["updates"]]))
        summary.append(r)
        if n%50==0:
            print("replay",n,round(time.perf_counter()-start,1),flush=True)
    save(root/"summary.csv",summary)
    from .report import analyze
    analyze(root)
    print("done",len(tasks),round(time.perf_counter()-start,1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level",choices=["quick","standard"],default="quick")
    parser.add_argument("--tag",default="")
    parser.add_argument("--plan",action="store_true")
    args = parser.parse_args()
    cfg = dict(steps=12000,updates=70,seconds=.06) if args.level=="quick" else dict(steps=75000,updates=250,seconds=.25)
    cfg.update(envs=ENVS,repeats=3,seeds=3)
    tasks = list(plan())
    print(args.level,len(tasks),cfg,flush=True)
    if not args.plan:
        root = Path("results_v3")/(args.level+args.tag)
        root.mkdir(parents=True,exist_ok=False)
        (root/"config.json").write_text(json.dumps(cfg,indent=2))
        run(root,cfg,tasks)
