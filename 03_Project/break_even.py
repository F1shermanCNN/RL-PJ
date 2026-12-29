"""Exact first-passage costs on dense V2 Standard logs. No retraining."""
import json
from collections import defaultdict
from statistics import mean
from vine_v2.run import load, save, plan
from standard_cost import ROOT

TARGETS = (30, 50, 70, 80, 90)
PRICES = (0, 10, 50, 100, 200, 500, 1000)


def region(ds, du):
    """Strictly cheaper when ds + price * du < 0 for nonnegative price."""
    if du == 0:
        return ("all" if ds < 0 else "tie" if ds == 0 else "never"), None
    if du < 0:
        return ("all", None) if ds < 0 else ("above", ds / -du)
    return ("below", -ds / du) if ds < 0 else ("never", None)


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    summary = load(ROOT / "summary.csv")
    assert len(summary) == len(list(plan(cfg)))
    groups = defaultdict(dict)
    hits = []
    for r in summary:
        name, seed, warm, method = r["map"], int(r["seed"]), float(r["warm"]), r["method"]
        key = f"{name}_{seed}_{round(warm*100)}_{method}"
        rows = load(ROOT / "dense" / (key + ".csv"))
        trace = [(int(x["steps"]), int(x["updates"]), float(x["seconds"]), float(x["success"])) for x in rows]
        assert all(x[1] == i and (not i or x[0] > trace[i-1][0]) for i,x in enumerate(trace))
        for i, field in enumerate(("steps", "updates", "seconds")):
            final = max(x for x in trace if x[i] <= cfg[field])
            assert final[3] == float(r[field + "_success"])
        for target in TARGETS:
            hit = next((x for x in trace if x[3] >= target/100 and
                        (x[0] <= cfg["steps"] or x[1] <= cfg["updates"])), None)
            h = dict(map=name, warm=warm, target=target, method=method, seed=seed,
                     initial=trace[0][3], reached=int(bool(hit)),
                     by_steps=int(bool(hit and hit[0] <= cfg["steps"])),
                     by_updates=int(bool(hit and hit[1] <= cfg["updates"])),
                     steps=hit[0] if hit else None, updates=hit[1] if hit else None,
                     ms=hit[2]*1000 if hit else None)
            hits.append(h)
            groups[name, warm, target, method][seed] = h
    table, scan = [], []
    for (name,w,t,m), runs in groups.items():
        rf = groups[name,w,t,"RF"]
        assert set(runs) == set(rf) == set(range(cfg["seeds"]))
        row = dict(map=name, warm=w, target=t, method=m,
                   **{k:sum(x[k] for x in runs.values()) for k in ("reached","by_steps","by_updates")},
                   rf_reached=sum(x["reached"] for x in rf.values()))
        valid = row["reached"] == row["rf_reached"] == cfg["seeds"]
        status, point = "incomplete", None
        if valid:
            for k in ("steps","updates","ms"):
                row[k] = mean(x[k] for x in runs.values())
                row["rf_"+k] = mean(x[k] for x in rf.values())
            ds, du = [sum(x[k]-rf[s][k] for s,x in runs.items()) for k in ("steps","updates")]
            status, point = region(ds, du) if row["rf_steps"] else ("at_start",None)
            for price in PRICES:
                cost = lambda x: x["steps"] + price*x["updates"]
                base = mean(map(cost,rf.values()))
                if base:
                    avg = mean(map(cost,runs.values()))
                    scan.append(dict(map=name,warm=w,target=t,method=m,price=price,cost=avg,
                                     rf_cost=base,saved_pct=100*(base-avg)/base,
                                     wins=sum(cost(x)<cost(rf[s]) for s,x in runs.items())))
        for k in ("steps","updates","ms"):
            row.setdefault(k,None)
            row.setdefault("rf_"+k,None)
        table.append(dict(row, cheaper=status, lambda_star=point))
    dest = ROOT / "cost"
    dest.mkdir(exist_ok=True)
    for file, data in (("hits",hits),("break_even",table),("scan",scan)):
        save(dest / (file+".csv"), data)
    print(len(summary),"validated runs,",len(hits),"hit records,",len(scan),"price comparisons")


if __name__ == "__main__":
    main()
