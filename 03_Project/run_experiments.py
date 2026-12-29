"""实验任务按配置独立保存。中断后在下次启动时跳过已完成的组合。"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from vine.experiments import jobs, local, train

EXPS = ["variance", "optimal", "adaptive", "ablation", "training", "generalization"]


def write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="quick", choices=["quick", "standard", "full"])
    ap.add_argument("--experiment", choices=EXPS + ["all"], default="all")
    ap.add_argument("--lang", default="en", choices=["zh", "en"])
    ap.add_argument("--tag", default="")
    for flag in ["plot-only", "no-plot", "plan"]:
        ap.add_argument("--" + flag, action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path("configs", args.config + ".json").read_text())
    root = Path("results", args.config + args.tag)
    if not args.plan:
        root.mkdir(exist_ok=True, parents=True)
        meta = root / "config.json"
        if meta.exists() and json.loads(meta.read_text()) != cfg:
            raise SystemExit("配置已变化，请用 --tag 新建结果目录")
        meta.write_text(json.dumps(cfg, indent=2))
    for exp in EXPS if args.experiment == "all" else [args.experiment]:
        group = list(jobs(cfg, exp))
        if args.plan:
            print(exp, len(group), "jobs")
            continue
        folder = root / "raw" / exp
        table = root / (exp + ".csv")
        if not args.plot_only:
            folder.mkdir(exist_ok=True, parents=True)
            start = time.perf_counter()
            records = []
            done = 0
            for index, kw in enumerate(group):
                name = hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:16]
                path = folder / (name + ".csv")
                if not path.exists():
                    if exp == "training":
                        key = "{name}_{method}_{seed}".format(**kw)
                        rows = train(cfg, **kw, path=folder / (key + ".npz"))
                    else:
                        rows = [local(cfg, seed=cfg["seed"] + int(name[:8], 16), **kw)]
                    write(path, rows)
                    done += 1
                records.extend(read(path))
                if index % max(1, len(group) // 8) == 0 and done:
                    print(
                        f"{exp} {index + 1}/{len(group)}  ETA ~{(time.perf_counter() - start) * (len(group) - index - 1) / done:.1f}s",
                        flush=True,
                    )
            write(table, records)
            print(f"{exp} {done} new tasks, {time.perf_counter() - start:.3f}s")
        if exp == "training" and table.exists():
            from vine.report import summarize

            write(root / "summary.csv", summarize(read(table), cfg["steps"]))
        if not args.no_plot and table.exists():
            from vine.figures import plot

            plot(root, exp, read(table), args.lang)


if __name__ == "__main__":
    main()
