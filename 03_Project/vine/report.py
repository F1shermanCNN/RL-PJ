"""训练按真实环境步数对齐；目标首次达成时间只统计预算内检查点。"""

from collections import defaultdict

import numpy as np


def summarize(rows, target):
    groups = defaultdict(list)
    for r in rows:
        groups[r["name"], r["method"], r["seed"]].append(r)
    out = []
    for (name, method, seed), rr in sorted(groups.items()):
        x = np.array([int(r["steps"]) for r in rr])
        y = np.array([float(r["success"]) for r in rr])
        eligible = [i for i in range(len(x)) if x[i] <= target and y[i] >= 0.8]
        i = eligible[0] if eligible else None
        last = rr[-1]
        out.append(
            dict(
                name=name,
                method=method,
                seed=seed,
                target=target,
                aligned_success=np.interp(target, x, y),
                actual_steps=x[-1],
                last_success=y[-1],
                updates=last["updates"],
                train_seconds=last["seconds"],
                steps_to_80=x[i] if i else "",
                seconds_to_80=rr[i]["seconds"] if i else "",
                mean_k=last["mean_k"],
                fallback=last["fallback"],
                pilot_fraction=int(last["pilot_steps"]) / x[-1],
            )
        )
    return out
