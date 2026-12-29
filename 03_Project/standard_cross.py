"""Add missing V3 controls without changing the earlier plan or learner."""
import argparse
import json
from pathlib import Path
from vine_v3.__main__ import ENVS, plan, run


def tasks():
    original = list(plan())
    expanded = original + [(env,"cost_random",4,seed) for env,m,b,seed in original
                           if m=="cost" and b==4 and env!="maze"]
    assert len(set(expanded))==len(expanded)==252
    for env in ENVS:
        for seed in range(3):
            for m in ("RF","cost","cost_random"):
                assert (env,m,4,seed) in expanded
    return expanded


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--tag",default="")
    args=parser.parse_args()
    jobs=tasks()
    cfg=dict(steps=75000,updates=250,seconds=.25,envs=ENVS,repeats=3,seeds=3,
             control="cost_random across all environments",tasks=len(jobs))
    print(len(jobs),"tasks;",len(jobs)*cfg["repeats"],"timed runs",flush=True)
    if not args.plan:
        root=Path("results_v3")/("standard_cross"+args.tag)
        root.mkdir(parents=True,exist_ok=False)
        (root/"config.json").write_text(json.dumps(cfg,indent=2))
        run(root,cfg,jobs)
