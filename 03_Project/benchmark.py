"""短基准。只运行自定义小样本，不创建 standard/full 结果。"""

import json
from pathlib import Path

from run_experiments import read
from vine.experiments import jobs, local


def bench():
    cfg = dict(reps=64, direction=0.6, default_k=1)
    rates = {}
    for h, x in [(10, 12), (20, 0), (40, 0)]:
        for b in (64, 256, 1024):
            for m in ("F1", "both"):
                ts = [local(cfg, 73 + i, m, b, 4, h=h, pos=x)["seconds"] for i in range(2)]
                rates[h, b, m] = min(ts)
    for name in ("standard", "full"):
        cfg = json.loads(Path("configs", name + ".json").read_text())
        print(name)
        for exp in ("variance", "optimal", "adaptive", "ablation", "generalization", "training"):
            seconds = 0
            for j in jobs(cfg, exp):
                if exp == "training":
                    r = [
                        r
                        for r in read(Path("results/quick/training.csv"))
                        if r["method"] == j["method"]
                    ][-1]
                    seconds += float(r["seconds"]) * cfg["steps"] / int(r["steps"]) + 0.06
                else:
                    h = j.get("h", 10 if j.get("pos", 12) != 0 else 20)
                    b = j["B"]
                    bench_b = min((64, 256, 1024), key=lambda x: abs(x - b))
                    m = "F1" if j["method"].startswith("F") or j["method"] == "oracle" else "both"
                    seconds += rates[h, bench_b, m] * cfg["reps"] / 64 + 0.001
            print(exp, round(seconds, 2))


if __name__ == "__main__":
    bench()
