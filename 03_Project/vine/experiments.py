from time import perf_counter

import numpy as np

from .grid import E, Grid, draw, softmax
from .sampling import KS, MODES, truth, vine


def jobs(cfg, exp):
    small = cfg["mode"] == "quick"
    full = cfg["mode"] == "full"
    budgets = cfg["budgets"]
    ks = KS.tolist() if full else [1, 4, 8]
    fixed = ["F" + str(k) for k in ks]
    methods = fixed + MODES + ["oracle"]
    for seed in range(cfg["seeds"] if exp == "training" else 1):
        if exp == "variance":
            for slip in [0, 0.1, 0.3] if full else [0.1]:
                for m in ks:
                    for k in ks:
                        for pos in [0, 12, 19] if full else [12]:
                            yield dict(method=f"F{k}", B=m * k, c=0, pos=pos, slip=slip)
        if exp in ("optimal", "adaptive"):
            for c in cfg["costs"] if exp == "optimal" or full else [4]:
                for B in budgets:
                    for method in fixed + ["oracle"] if exp == "optimal" else methods:
                        if method.startswith("F") and int(method[1:]) + c > B:
                            continue
                        for pos in [0, 12, 19] if full and exp == "adaptive" else [12]:
                            yield dict(method=method, B=B, c=c, pos=pos)
        if exp == "ablation":
            for B in budgets:
                for m, k in (
                    [(2, 2), (4, 4)] if small else [(2, 2), (4, 2), (4, 4), (8, 4), (8, 8)]
                ):
                    for method in MODES:
                        for a in [0.1, 0.25, 0.4] if method in ("budget", "both") else [0.25]:
                            yield dict(method=method, B=B, c=4, pilot=[m, k], alpha=a)
        if exp == "generalization":
            cases = [
                ("maze", 20, 0.1),
                ("open", 20, 0.1),
                ("holdout", 20, 0.1),
                ("zone", 20, 0.1),
                ("large", 40, 0.1),
            ]
            if not small:
                cases += [("maze", 20, p) for p in (0, 0.3, 0.5)] + [
                    ("maze", h, 0.1) for h in (10, 40)
                ]
            for name, h, slip in cases:
                for method in ["F1", "F4", "F8", "adaptive", "both", "oracle"]:
                    yield dict(name=name, h=h, slip=slip, method=method, B=128, c=4, pos=0)
        if exp == "training":
            for name in cfg["maps"]:
                for method in ["reinforce", "F1", "F4", "F8"] + MODES:
                    yield dict(
                        name=name, h=40 if name == "large" else 20, method=method, seed=seed
                    )


def local(cfg, seed, method, B, c, name="maze", h=20, slip=0.1, pos=12, pilot=(4, 4), alpha=0.25):
    start = perf_counter()
    env = Grid(name, h, slip)
    pi = env.policy(cfg["direction"])
    t = h if pos == 0 else 10
    _, q = env.values(pi)
    true, u, w = truth(pi[t, pos], q[t, pos])
    rng = np.random.default_rng(seed)
    n = cfg["reps"]
    estimates = []
    info = []
    for i in range(0, n, 128):
        count = min(128, n - i)
        g, d = vine(
            env,
            pi,
            rng,
            np.full(count, t),
            np.full(count, pos),
            method,
            B,
            c,
            pilot,
            alpha,
            cfg["default_k"],
            oracle=(u, w) if method == "oracle" else None,
        )
        estimates.append(g)
        info.append(d)
    g = np.vstack(estimates)
    data = {k: np.concatenate([d[k] for d in info]) for k in info[0] if k != "pilot"}
    norm = np.linalg.norm(g, axis=1) * np.linalg.norm(true)
    valid = norm > 1e-14
    error = np.square(g - true).sum(1)
    k, m = data["k"], data["m"]
    reasons = data["reason"]
    return dict(
        seed=seed,
        name=name,
        h=h,
        slip=slip,
        pos=pos,
        t=t,
        method=method,
        B=B,
        c=c,
        N=n,
        pilot_m=pilot[0],
        pilot_k=pilot[1],
        alpha=alpha,
        U=u,
        W=w,
        mean_k=k.mean(),
        mean_m=m.mean(),
        theory=((u + w / k) / m).mean(),
        bias=np.linalg.norm(g.mean(0) - true),
        variance=g.var(0).sum(),
        mse=error.mean(),
        se=error.std(ddof=1) / np.sqrt(n),
        cosine=(g[valid] @ true / norm[valid]).mean() if valid.any() else "",
        cosine_coverage=valid.mean(),
        cost=data["cost"].mean(),
        pilot_ratio=info[0]["pilot"] / B,
        env_steps=data["steps"].mean(),
        pilot_steps=data["pilot_steps"].mean(),
        fallback=(reasons != "none").mean(),
        stat=(reasons == "stat").mean(),
        budget=(reasons == "budget").mean(),
        infeasible=(reasons == "infeasible").mean(),
        seconds=perf_counter() - start,
    )


def batch(env, pi, rng, method, cfg):
    # 随机选取时间；已终止样本的贡献为零。前缀只运行到分支点。
    n = cfg["batch"]
    reinforce = method == "reinforce"
    depth = np.full(n, env.h) if reinforce else rng.integers(env.h, size=n)
    x = np.zeros(n, int)
    hist = []
    visits = 0
    for j in range(env.h):
        ids = np.flatnonzero((depth > j) & (x != env.goal))
        if not len(ids):
            break
        p = pi[env.h - j, x[ids]]
        a = draw(p, rng)
        if reinforce:
            hist.append((env.h - j, ids, x[ids], E[a] - p))
        visits += len(ids)
        x[ids] = env.move(x[ids], a, rng)
    g = np.zeros_like(pi)
    if reinforce:
        for t, ids, s, score in hist:
            np.add.at(g[t], s, score * (x[ids] == env.goal)[:, None])
        return g / n, visits, None
    ids = x != env.goal
    if not ids.any():
        return g, visits, None
    t, s = env.h - depth[ids], x[ids]
    v, d = vine(
        env, pi, rng, t, s, method, cfg["train_B"], cfg["train_c"], default=cfg["default_k"]
    )
    np.add.at(g, (t, s), v * env.h / n)
    return g, visits + int(d["steps"].sum()), (s, d)


def train(cfg, name, h, method, seed, path):
    env = Grid(name, h)
    rng, ev = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed + cfg["seed"]).spawn(2)
    ]
    logits = np.zeros_like(env.policy())
    avg, sq = logits.copy(), logits.copy()
    counts = np.zeros(env.n**2)
    ksum = counts.copy()
    updates = steps = pilot = fall = arms = 0
    elapsed = 0.0
    rows = []

    def record():
        pi = softmax(logits)
        exact = env.values(pi)[0][env.start]
        n = cfg["eval"]
        r, _ = env.roll(pi, ev, np.full(n, h), np.zeros(n, int))
        rows.append(
            dict(
                name=name,
                method=method,
                seed=seed,
                updates=updates,
                steps=steps,
                success=exact,
                mc=r.mean(),
                seconds=elapsed,
                mean_k=ksum.sum() / max(arms, 1),
                fallback=fall / max(arms, 1),
                pilot_steps=pilot,
            )
        )

    record()
    target = cfg["steps"]
    checkpoint = target / 20
    while steps < target:
        tic = perf_counter()
        g, cost, detail = batch(
            env,
            softmax(logits),
            rng,
            method,
            dict(cfg, train_B=cfg["train_caps"][updates % len(cfg["train_caps"])]),
        )
        steps += cost
        updates += 1
        if detail is not None:
            s, d = detail
            np.add.at(counts, s, 1)
            np.add.at(ksum, s, d["k"])
            arms += len(s)
            fall += np.count_nonzero(d["reason"] != "none")
            pilot += int(d["pilot_steps"].sum())
        # 所有方法使用同一 Adam 梯度上升更新
        avg = 0.9 * avg + 0.1 * g
        sq = 0.999 * sq + 0.001 * g * g
        logits += (
            cfg["lr"] * (avg / (1 - 0.9**updates)) / (np.sqrt(sq / (1 - 0.999**updates)) + 1e-8)
        )
        elapsed += perf_counter() - tic
        if steps >= checkpoint or steps >= target:
            record()
            checkpoint = (int(steps * 20 / target) + 1) * target / 20
    np.savez_compressed(path, pi=softmax(logits), counts=counts, ksum=ksum)
    return rows
