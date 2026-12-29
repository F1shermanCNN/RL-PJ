"""有限时域的在线估计器。每条主轨迹有独立随机流位置，续采不会改变主轨迹随机数。"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from vine.grid import MAPS, softmax

# 起点在左上，第一步向右会进入死胡同，向下才有通路。
FORK = [".....", ".####", ".....", "####.", "....."]
# 注意：地图首行左侧可向下，右侧需折返；下方走廊引向终点。
DIR = np.array([[-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1]])


class Task(Protocol):
    """未来可把 24 点可达数字组合编号，填充动作维度并为不合法动作设零概率。"""

    H: int
    A: int
    S: int
    goal: int

    def move(self, x, a, u): ...
    def policy(self, w): ...
    def dp(self, p): ...


class World:
    def __init__(self, name="maze", H=20, slip=0.1):
        self.name, self.H, self.slip = name, H, slip
        self.rows = FORK if name == "fork" else MAPS["open" if name == "eight" else name]
        n = self.n = len(self.rows)
        self.S = n * n
        self.goal = self.S - 1
        self.free = np.array(list("".join(self.rows))) != "#"
        directions = DIR if name == "eight" else DIR[::2]
        self.A = len(directions)
        self.next = np.empty((self.S, self.A), int)
        for x in range(self.S):
            r, c = divmod(x, n)
            for a, (dr, dc) in enumerate(directions):
                i, j = r + dr, c + dc
                valid = (
                    0 <= i < n
                    and 0 <= j < n
                    and self.free[i * n + j]
                    and self.free[x]
                    and x != self.goal
                )
                # 对角移动禁止从障碍物的角穿过
                if valid and dr * dc:
                    valid = self.free[i * n + c] and self.free[r * n + j]
                self.next[x, a] = i * n + j if valid else x
        P = np.eye(self.S)[self.next]
        self.P = P * (1 - slip) + slip * 0.5 * (np.roll(P, 1, axis=1) + np.roll(P, -1, axis=1))

    def policy(self, w):
        return softmax(w)

    def move(self, x, a, u):
        return self.next[
            x, (a + (u < self.slip / 2).astype(int) - (u >= 1 - self.slip / 2).astype(int)) % self.A
        ]

    def dp(self, p):
        # t 为已走步数，吸收终点的边界值为 1
        v = np.zeros((self.H + 1, self.S))
        v[-1, self.goal] = 1
        q = np.empty_like(p)
        for t in reversed(range(self.H)):
            q[t] = self.P @ v[t + 1]
            v[t] = (q[t] * p[t]).sum(-1)
        d = np.zeros_like(v)
        d[0, 0] = 1
        for t in range(self.H):
            d[t + 1] = np.einsum("ia,iaj->j", p[t] * d[t, :, None], self.P)
            d[t + 1, self.goal] = 0
        g = d[:-1, :, None] * p * (q - v[:-1, :, None])
        return v, q, g


@dataclass(frozen=True)
class Rule:
    kind: str
    n: int = 1
    k: int = 1
    where: str = "random"
    crn: bool = False


RULES = {
    "RF": Rule("rf"),
    "Single": Rule("single"),
    "Enum": Rule("enum", 2),
    "CRN": Rule("enum", 2, crn=True),
    "H1": Rule("hybrid"),
    "H2": Rule("hybrid", 1, 2),
    "H4": Rule("hybrid", 1, 4),
    "H2x1": Rule("hybrid", 2),
    "H4x1": Rule("hybrid", 4),
    "Hall": Rule("hybrid", 100),
    "V1": Rule("value", 100),
    "V2": Rule("value", 100, 2),
}
for location in ("early", "late", "entropy", "history", "count", "joint"):
    RULES[location] = Rule("hybrid", 2, 1, location)
for n in (1, 2, 4, 8, 20):
    for k in (1, 2, 4):
        RULES[f"E{n}x{k}"] = Rule("enum", n, k)


def draw(p, u):
    return (u[:, None] >= p.cumsum(-1)[:, :-1]).sum(-1)


def trunk(env, p, b, rng):
    # 即使提前终止也保留独立的时刻索引，后续梯度使用存活掩码。
    H = env.H
    x = np.zeros((b, H + 1), int)
    a = np.zeros((b, H), int)
    u = rng.random((H, 2, b))
    for t in range(H):
        a[:, t] = draw(p[t, x[:, t]], u[t, 0])
        x[:, t + 1] = env.move(x[:, t], a[:, t], u[t, 1])
    return x, a


def suffix(env, p, t, x, rng, first=None, pair=None):
    """同一节点同一次重复的不同动作，共享相对步数对应的两列随机数。"""
    if not len(t):
        return np.zeros(0), np.zeros(0, int)
    t, x = t.copy(), x.copy()
    steps = np.zeros(len(x), int)
    slots = len(x) if pair is None else int(pair.max()) + 1
    for j in range(env.H - int(t.min())):
        i = np.flatnonzero((t < env.H) & (x != env.goal))
        if not len(i):
            break
        u = rng.random((slots, 2))
        y = u[i if pair is None else pair[i]]
        a = first[i] if j == 0 and first is not None else draw(p[t[i], x[i]], y[:, 0])
        x[i] = env.move(x[i], a, y[:, 1])
        steps[i] += 1
        t[i] += 1
    return (x == env.goal).astype(float), steps


class History:
    def __init__(self, e):
        self.visits = np.zeros((e.H, e.S, e.A))
        self.wins = np.zeros_like(self.visits)

    def update(self, t, x, a, r):
        np.add.at(self.visits, (t, x, a), 1)
        np.add.at(self.wins, (t, x, a), r)


def allocate(env, rule, p, x, a, rng, hist):
    """每个位置只看当前状态、动作和过去批次。严禁按整条路径未来的信息选 top-k。"""
    b, H = x.shape
    n = min(rule.n, H)
    t = np.arange(H)
    mask = np.zeros((b, H), bool)
    order = rng.random((b, H))
    mask[np.arange(b)[:, None], order.argsort(1)[:, :n]] = True
    k = np.full_like(a, rule.k)
    where = rule.where
    if where == "early":
        mask[:] = t < n
    if where == "late":
        mask[:] = t >= H - n
    if where in ("entropy", "history", "count", "joint"):
        prob = p[t, x]
        entropy = -(prob * np.log(prob.clip(1e-16))).sum(-1) / np.log(env.A)
        visits = hist.visits[t, x, a]
        # Beta 平滑、按历史可靠度收缩到中性分值，训练时不读取精确 Q
        mu = (1 + hist.wins[t, x, a]) / (2 + visits)
        uncertainty = 4 * mu * (1 - mu)
        score = 1 - 2 * np.take_along_axis(prob, a[..., None], 2)[..., 0] + (prob**2).sum(-1)
        gain = np.clip(uncertainty * score / (1 - 1 / env.A), 0, 1)
        factor = (visits * gain + 4 * 0.5) / (visits + 4)
        priority = entropy if where == "entropy" else factor
        if where in ("joint", "count"):
            k = np.where(factor > 0.85, 4, np.where(factor > 0.65, 2, 1))
        if where != "count":
            # 独立触发，平均分支点数可变，按真实交互数比较
            mask = order < np.minimum(1, n / H * (0.2 + 1.6 * priority) / k)
    return (x != env.goal) & mask, k


def estimate(env: Task, p, method, b, streams, hist, learn=True):
    """返回每条主轨迹对各时刻的稀疏梯度及真实步数。"""
    rule = RULES[method]
    main, loc, aux = streams
    path, a = trunk(env, p, b, main)
    x = path[:, :-1]
    live = x != env.goal
    r = (path[:, -1] == env.goal).astype(float)
    t = np.arange(env.H)
    z = p[t, x]
    score = np.eye(env.A)[a] - z
    gradient = score * (r[:, None] * live)[..., None]
    branch = np.zeros_like(x)
    cost = np.zeros(b, int)
    if rule.kind != "rf":
        mask, k = allocate(env, rule, p, x, a, loc, hist)
        i, j = np.nonzero(mask)
        state = x[i, j]
        if rule.kind == "single":
            gradient *= mask[..., None] * env.H
        elif rule.kind == "enum":
            # 主轨迹选中 N 个时间，枚举全部动作，每个动作独立重复 K 次
            size = env.A * rule.k
            branch[i, j] = size
            idx = np.repeat(np.arange(len(i)), size)
            act = np.tile(np.arange(env.A), len(i) * rule.k)
            pair = np.arange(len(idx)) // env.A if rule.crn and len(idx) else None
            ret, steps = suffix(env, p, j[idx], state[idx], aux, act, pair)
            np.add.at(cost, i[idx], steps)
            qs = ret.reshape(len(i), rule.k, env.A).mean(1)
            probs = z[i, j]
            gradient.fill(0)
            gradient[i, j] = (
                probs * (qs - (probs * qs).sum(-1, keepdims=True)) * env.H / min(rule.n, env.H)
            )
        else:
            counts = k[i, j]
            branch[i, j] = counts
            idx = np.repeat(np.arange(len(i)), counts)
            first = a[i, j][idx] if rule.kind == "hybrid" else None
            ret, steps = suffix(env, p, j[idx], state[idx], aux, first)
            np.add.at(cost, i[idx], steps)
            sums = np.bincount(idx, ret, minlength=len(i))
            if rule.kind == "hybrid":
                gradient[i, j] = score[i, j] * ((sums + r[i]) / (counts + 1))[:, None]
            else:
                # 终止后的值均设为最终奖励，最后一条边的差分为 R - V
                v = np.broadcast_to(r[:, None], path.shape).copy()
                v[i, j] = sums / counts
                gradient = score * np.diff(v, axis=1)[..., None]
    if learn and rule.where in ("history", "count", "joint"):
        ii, jj = np.nonzero(live)
        hist.update(jj, x[ii, jj], a[ii, jj], r[ii])
    return x, gradient, live.sum(1) + cost, branch, cost


def streams(seed):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]


def dense(env, x, g):
    v = np.zeros((env.H, env.S, env.A))
    np.add.at(v, (np.arange(env.H), x), g)
    return v / len(x)
