"""按行并行。实际转移数和模拟预算单位分别记账。"""

from typing import Protocol

import numpy as np

from .grid import E, draw


class History(Protocol):
    def blend(self, t, x, u, w): ...  # 可选历史平滑接口，仅使用过去批次及本批试采
    def observe(self, t, x, u, w): ...


KS = np.array([1, 2, 4, 8, 16, 32])
MODES = ["adaptive", "budget", "stat", "both"]


def truth(p, q, b=0.0):
    score = E - p
    g = (p * (q - b)) @ score
    u = p @ np.square(score * (q - b)[:, None] - g).sum(1)
    w = (p * q * (1 - q)) @ np.square(score).sum(1)
    return g, u, w


def moments(scores, rewards, b=0.0):
    # 先按组估 W，再从组间样本方差中扣除 W / K0
    w = (np.square(scores).sum(-1) * rewards.var(2, ddof=1)).mean(1)
    y = scores * (rewards.mean(2) - b)[..., None]
    u = y.var(1, ddof=1).sum(1) - w / rewards.shape[2]
    return u.clip(0), w


def choose(u, w, remaining, c):
    m = remaining // (c + KS)
    risk = (np.asarray(u)[..., None] + np.asarray(w)[..., None] / KS) / m.clip(1)
    return KS[np.where(m > 0, risk, np.inf).argmin(-1)]


def groups(env, pi, rng, t, x, m, k, trace=None):
    p = pi[t, x]
    a = draw(np.broadcast_to(p[:, None], (len(t), m, 4)), rng)
    shape = (len(t), m, k)
    args = [np.broadcast_to(z, shape) for z in (t[:, None, None], x[:, None, None], a[..., None])]
    if trace is None:
        r, steps = env.roll(pi, rng, *args)
    else:  # 演示模式逐条保留轨迹
        r, steps = np.zeros(shape), np.zeros(shape, int)
        for i, j, h in np.ndindex(shape):
            edges, r[i, j, h] = env.trajectory(pi, rng, (t[i], x[i]), a[i, j])
            steps[i, j, h] = len(edges)
            trace.append(
                dict(
                    group=j,
                    action=int(a[i, j]),
                    path=[int(x[i])] + [e[2][1] for e in edges],
                    win=int(r[i, j, h]),
                )
            )
    return E[a] - p[:, None], r, steps.sum((1, 2))


def vine(
    env,
    pi,
    rng,
    t,
    x,
    method,
    B,
    c,
    pilot=(4, 4),
    alpha=0.25,
    default=1,
    oracle=None,
    history=None,
    trace=None,
    b=0.0,
):
    t, x = np.atleast_1d(t, x)
    n = len(t)
    if B < c + 1 or c < 0 or min(pilot) < 2 or min(t) < 1 or (x == env.goal).any():
        raise ValueError("invalid state, pilot or budget")
    pilot_steps = np.zeros(n, int)
    reason = np.full(n, "none", dtype="<U12")
    u, w = np.full(n, np.nan), np.full(n, np.nan)
    pc = 0
    k = np.full(n, default if default + c <= B else 1)
    if method.startswith("F"):
        k[:] = int(method[1:])
    elif method == "oracle":
        u[:], w[:] = oracle
        k[:] = choose(u, w, B, c)
    elif method in MODES:
        m0, k0 = pilot
        price = m0 * (c + k0)
        if price + c + 1 > B:
            reason[:] = "infeasible"
        elif method in ("budget", "both") and price > alpha * B:
            reason[:] = "budget"
        else:
            pc = price
            scores, r, pilot_steps = groups(
                env, pi, rng, t, x, m0, k0, None if trace is None else trace["pilot"]
            )
            u, w = moments(scores, r, b)
            if history is not None:
                raw = (u.copy(), w.copy())
                u, w = history.blend(t, x, u, w)
                history.observe(t, x, *raw)
            k[:] = choose(u, w, B - pc, c)
            if method in ("stat", "both"):
                # 有限样本下，只有一组以下出现非零结果也视为弱信息
                weak = (
                    (np.ptp(r, axis=(1, 2)) == 0)
                    | ((r.sum(2) > 0).sum(1) < 2)
                    | ~np.isfinite(u + w)
                )
                k[weak] = default if c + default <= B - pc else 1
                reason[weak] = "stat"
    else:
        raise ValueError(method)
    m = (B - pc) // (c + k)
    if (m < 1).any() or (k < 1).any():
        raise ValueError("infeasible K")
    g = np.empty((n, 4))
    steps = np.empty(n, int)
    for j in np.unique(k):
        i = np.flatnonzero(k == j)
        scores, r, steps[i] = groups(
            env, pi, rng, t[i], x[i], m[i[0]], j, None if trace is None else trace["main"]
        )
        g[i] = (scores * (r.mean(2) - b)[..., None]).mean(1)
    return g, dict(
        k=k,
        m=m,
        steps=steps + pilot_steps,
        pilot_steps=pilot_steps,
        pilot=pc,
        cost=pc + m * (c + k),
        reason=reason,
        u=u,
        w=w,
    )
