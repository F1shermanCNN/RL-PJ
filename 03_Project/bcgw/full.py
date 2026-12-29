"""Run from project root: python -B -m bcgw.full"""
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from pathlib import Path
from . import run
from .world import Grid
from vine_v2.run import save

SEEDS=list(range(7301,7321))
METHODS=("RF_BL","GAE","Structural","Random","All","Oracle")
CASES=[(*x,"medium") for x in run.MAPS]+[(l,d,m,h) for l,d,m in [(80,1,False),(20,16,True)] for h in ("hard","easy")]
ROOT=Path("results_bcgw/full20")

def compute(case):
    run.MODES=METHODS
    l,d,match,diff=case
    e=Grid(l,d,match,dict(medium=(.8,.4),hard=(.6,.5),easy=(.9,.1))[diff])
    if diff!="medium":
        e.name+="_"+diff
    dp=e.dp(e.prior)
    rows=[]
    tr=[]
    for seed in SEEDS:
        for cap in run.BUDGETS:
            rows.extend(run.frozen(e,seed,cap,dp))
        if diff=="medium" and (l in (0,80) or match and d in (1,16)):
            for method in METHODS:
                tr.append(run.training(e,seed,method))
    save(ROOT/(e.name+".csv"),rows)
    if tr:
        save(ROOT/(e.name+"_train.csv"),tr)
    return e.name,len(rows),len(tr)

if __name__=="__main__":
    from concurrent.futures import as_completed
    ROOT.mkdir(parents=True,exist_ok=False)
    (ROOT/"config.json").write_text(json.dumps(dict(seeds=SEEDS,methods=METHODS,cases=CASES,budgets=run.BUDGETS),indent=2))
    tic=perf_counter()
    with ProcessPoolExecutor(3) as pool:
        for future in as_completed([pool.submit(compute,c) for c in CASES]):
            print(future.result(),round(perf_counter()-tic,1),flush=True)
