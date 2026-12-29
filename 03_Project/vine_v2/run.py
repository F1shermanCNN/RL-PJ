"""每个任务独立保存；配置、主策略与采样器的随机数种子分离。"""

import csv
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from .core import History, World, dense, estimate, streams


def save(file, rows):
    tmp = file.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(file)


def load(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def plan(cfg):
    extras = [
        "H2",
        "H4",
        "H4x1",
        "Hall",
        "early",
        "late",
        "entropy",
        "V2",
        "E1x1",
        "E4x1",
        "E8x1",
        "E20x1",
        "E2x2",
        "E2x4",
    ]
    if cfg["level"] != "quick":
        extras += ["E%dx%d" % (n, k) for n, k in product((1, 4, 8, 20), (2, 4))]
    for name in cfg["maps"]:
        for seed in range(cfg["seeds"]):
            for m in cfg["cold"] + (extras if name == "maze" else []):
                yield (name, seed, 0, m)
            if name == "maze" or (cfg["level"] != "quick" and name == "holdout"):
                for threshold, m in product(cfg["thresholds"], cfg["warm"]):
                    yield (name, seed, threshold, m)


def initial(e):
    return np.zeros((e.H, e.S, e.A))


class Train:
    def __init__(self, env, policy_logits, cfg, seed):
        self.env, self.cfg = env, cfg
        self.s = streams(seed)
        self.hist = History(env)
        self.w = policy_logits.copy()
        self.avg = np.zeros_like(self.w)
        self.sq = np.zeros_like(self.w)
        self.steps = self.updates = self.cost = self.forks = self.extra = self.roots = 0
        self.seconds = 0.0
        self.forkmap = np.zeros(self.w.shape[:2], int)
        self.kmap = np.zeros_like(self.forkmap)

    def update(self, m):
        tic = time.perf_counter()
        cfg, e = self.cfg, self.env
        x, g, steps, k, cost = estimate(e, e.policy(self.w), m, cfg["batch"], self.s, self.hist)
        grad = dense(e, x, g)
        self.updates += 1
        self.avg = 0.9 * self.avg + 0.1 * grad
        self.sq = 0.999 * self.sq + 0.001 * grad**2
        self.w += (
            cfg["lr"]
            * (self.avg / (1 - 0.9**self.updates))
            / (np.sqrt(self.sq / (1 - 0.999**self.updates)) + 1e-8)
        )
        self.seconds += time.perf_counter() - tic
        self.steps += int(steps.sum())
        self.cost += int(cost.sum())
        self.roots += len(x)
        self.forks += np.count_nonzero(k)
        self.extra += int(k.sum())
        np.add.at(self.forkmap, (np.arange(e.H), x), k > 0)
        np.add.at(self.kmap, (np.arange(e.H), x), k)

    def success(self):
        return float(self.env.dp(self.env.policy(self.w))[0][0, 0])

    def state(self):
        return dict(
            steps=self.steps,
            updates=self.updates,
            seconds=self.seconds,
            success=self.success(),
            suffix_steps=self.cost,
            roots=self.roots,
            sites=self.forks,
            continuations=self.extra,
        )


def prepare(e, cfg, seed, folder):
    file = folder / f"pre_{e.name}_{seed}.npz"
    if not file.exists():
        model = Train(e, initial(e), cfg, [cfg["seed"], seed, 77])
        remain = list(cfg["thresholds"])
        items = {}
        while remain and model.updates < cfg["pretrain_limit"]:
            model.update("RF")
            y = model.success()
            while remain and y >= remain[0]:
                key = str(remain.pop(0))
                items[key] = model.w.copy()
                items[key + "steps"] = model.steps
        if remain:
            raise RuntimeError(
                f"{e.name} seed {seed} did not reach {remain}; increase pretrain_limit in a new config"
            )
        with file.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **items)
        file.with_suffix(".tmp").replace(file)
    return file


def probe(e, w, cfg, seed, method):
    """冻结起点，衡量单条主轨迹估计的完整梯度 MSE；不调用真实 Q 做分配。"""
    p = e.policy(w)
    truth = e.dp(p)[2]
    norm2 = float(np.square(truth).sum())
    hist = History(e)
    s = streams(seed)
    N = cfg["reps"]
    # 历史方案从空历史出发；各次独立，不借用训练样本
    first = np.zeros_like(w)
    total2 = cost = 0.0
    for offset in range(0, N, 128):
        b = min(128, N - offset)
        x, g, steps, _, _ = estimate(e, p, method, b, s, hist, learn=False)
        first += dense(e, x, g) * b
        total2 += float((g * g).sum())  # 不同时间的参数块正交
        cost += steps.sum()
    mean = first / N
    var = max(0, (total2 - N * (mean**2).sum()) / (N - 1))
    mse = total2 / N - 2 * (mean * truth).sum() + norm2
    eps2 = cfg["target_relative_rmse"] ** 2 * norm2
    required = np.ceil(var / eps2) if eps2 > 0 and total2 > 0 else None
    return dict(
        reps=N,
        true_norm=np.sqrt(norm2),
        variance=var,
        mse=mse,
        avg_steps=cost / N,
        precision_steps="" if required is None else required * cost / N,
        zero_signal=int(total2 == 0),
    )


def train(e, w, cfg, seed, method, folder, key):
    model = Train(e, w, cfg, seed)
    rows = [model.state()]
    # 相同的训练记录可按三种预算分别截取；不插值、不使用超额批次
    done = {}
    while len(done) < 3:
        prev = (model.steps, model.updates, model.seconds)
        old = model.w.copy()
        prior = dict(
            suffix_steps=model.cost, roots=model.roots, sites=model.forks, continuations=model.extra
        )
        if "steps" not in done:
            last_sites, last_k = model.forkmap.copy(), model.kmap.copy()
        model.update(method)
        after = (model.steps, model.updates, model.seconds)
        crossing = False
        for i, field in enumerate(("steps", "updates", "seconds")):
            if field not in done and after[i] > cfg[field]:
                if rows[-1]["updates"] != prev[1]:
                    rows.append(
                        dict(
                            steps=prev[0],
                            updates=prev[1],
                            seconds=prev[2],
                            success=float(e.dp(e.policy(old))[0][0, 0]),
                            suffix_steps=prior["suffix_steps"],
                            roots=prior["roots"],
                            sites=prior["sites"],
                            continuations=prior["continuations"],
                        )
                    )
                done[field] = rows[-1]
                if field == "steps":
                    np.savez_compressed(folder / (key + ".npz"), w=old, sites=last_sites, k=last_k)
                crossing = True
        if crossing or model.updates % max(1, cfg["updates"] // 20) == 0 or model.updates < 5:
            rows.append(model.state())
    save(folder / (key + "_curve.csv"), rows)
    out = {}
    for field, r in done.items():
        out[field + "_success"] = r["success"]
        out[field + "_spent"] = r[field]
    main = done["steps"]
    out.update(
        n_updates=main["updates"],
        suffix_share=main["suffix_steps"] / max(main["steps"], 1),
        sites_per_root=main["sites"] / max(main["roots"], 1),
        extra_per_site=main["continuations"] / max(main["sites"], 1),
    )
    for level in (0.5, 0.8, 0.9):
        out[f"hit{round(100 * level)}"] = next(
            (r["steps"] for r in rows if r["steps"] <= cfg["steps"] and r["success"] >= level), ""
        )
    return out


def run(cfg, root):
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "runs"
    folder.mkdir(exist_ok=True)
    meta = root / "config.json"
    cfg = dict(cfg)
    cfg["version"] = hashlib.sha256(
        b"".join(Path(__file__).with_name(x).read_bytes() for x in ["core.py", "run.py"])
    ).hexdigest()
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise RuntimeError("配置或代码变化，请追加 --tag 新标识")
    meta.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    tasks = list(plan(cfg))
    all_rows = []
    tic = time.perf_counter()
    for num, (name, seed, warm, m) in enumerate(tasks, 1):
        key = f"{name}_{seed}_{round(warm * 100)}_{m}"
        path = folder / (key + ".csv")
        if not path.exists():
            start = time.perf_counter()
            e = World(name, cfg["horizon"], cfg["slip"])
            w = initial(e)
            pre = 0
            if warm:
                with np.load(prepare(e, cfg, seed, folder)) as z:
                    w = z[str(warm)]
                    pre = int(z[str(warm) + "steps"])
            base = [cfg["seed"], seed, round(warm * 100)]
            row = dict(
                map=name,
                seed=seed,
                warm=warm,
                method=m,
                start=e.dp(e.policy(w))[0][0, 0],
                pre_steps=pre,
            )
            row.update(probe(e, w, cfg, base + [91], m))
            row.update(train(e, w, cfg, base + [18], m, folder, key))
            row["elapsed"] = time.perf_counter() - start
            save(path, [row])
        all_rows.extend(load(path))
        if num % 10 == 0 or num == len(tasks):
            print(f"{num}/{len(tasks)}  elapsed {time.perf_counter() - tic:.1f}s", flush=True)
    save(root / "summary.csv", all_rows)
