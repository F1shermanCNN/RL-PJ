"""状态快照 (剩余步数, 行优先位置)。随机流由调用者管理，不随快照倒带。"""

import numpy as np

MAPS = {
    "open": ["....."] * 5,
    "maze": [".....", ".#.#.", ".....", "#..#.", "....."],
    "zone": [".....", ".#.#.", ".....", "#..#.", "....."],
    "holdout": ["..#..", "#...#", "..#..", ".#.#.", "....."],
    "large": [
        "........",
        "..#...#.",
        "..#.....",
        "....#...",
        ".#..#...",
        ".#....#.",
        "....#...",
        "........",
    ],
    "tiny": ["...", ".#.", "..."],
}
D = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])
E = np.eye(4)


def softmax(w):
    z = np.exp(w - w.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def draw(p, rng):
    return (rng.random(p.shape[:-1] + (1,)) > p.cumsum(-1)[..., :3]).sum(-1)


def snapshot(policy):
    old = policy.copy()
    old.flags.writeable = False
    return old


def log_prob(pi, state, a):
    return np.log(pi[state][a])


class Grid:
    def __init__(self, name="maze", h=20, slip=0.1):
        if not 0 <= slip <= 1 or h < 1:
            raise ValueError("invalid slip or horizon")
        self.name, self.h, self.slip = name, h, slip
        self.rows = MAPS[name]
        self.n = n = len(self.rows)
        self.goal = n * n - 1
        self.start = (h, 0)
        self.free = np.array(list("".join(self.rows))) != "#"
        self.next = np.zeros((n * n, 4), int)
        self.noise = np.full(n * n, float(slip))
        for i in range(n * n):
            r, c = divmod(i, n)
            if name == "zone" and 1 <= r <= 3 and 1 <= c <= 3:
                self.noise[i] = min(1.0, slip + 0.35)
            for a, (dr, dc) in enumerate(D):
                j = (r + dr) * n + c + dc
                ok = 0 <= r + dr < n and 0 <= c + dc < n and self.free[j]
                self.next[i, a] = j if ok and i != self.goal and self.free[i] else i
        self.trans = np.zeros((n * n, 4, n * n))
        for a in range(4):
            for offset, weight in [
                (0, 1 - self.noise),
                (-1, self.noise / 2),
                (1, self.noise / 2),
            ]:
                self.trans[np.arange(n * n), a, self.next[:, (a + offset) % 4]] += weight

    def policy(self, directed=0.0):
        return softmax(
            np.zeros((self.h + 1, self.n**2, 4)) + np.array([0, directed, directed, 0])
        )

    def restore(self, state):
        t, x = state
        if not (0 <= t <= self.h and 0 <= x <= self.goal and self.free[x]):
            raise ValueError(state)
        return int(t), int(x)

    def move(self, x, a, rng):
        u = rng.random(np.shape(x))
        p = self.noise[x]
        return self.next[x, (a + (u < p / 2).astype(int) - (u >= 1 - p / 2).astype(int)) % 4]

    def trajectory(self, pi, rng, state=None, first=None):
        """每条边保存 (旧状态, 动作, 下一状态, 旧对数概率)，可用于 PPO。"""
        t, x = self.restore(state if state is not None else self.start)
        edges = []
        while t and x != self.goal:
            s = (t, x)
            a = int(first if first is not None and not edges else draw(pi[s], rng))
            t, x = t - 1, int(self.move(x, a, rng))
            edges.append((s, a, (t, x), float(log_prob(pi, s, a))))
        return edges, float(x == self.goal)

    def roll(self, pi, rng, t, x, first=None):
        """并行模拟；每个元素有独立的环境噪声和后续动作。"""
        shape = np.shape(t)
        t, x = np.array(t).reshape(-1).copy(), np.array(x).reshape(-1).copy()
        steps = np.zeros(len(x), int)
        while True:
            i = np.flatnonzero((t > 0) & (x != self.goal))
            if not i.size:
                break
            a = draw(pi[t[i], x[i]], rng) if first is None else np.asarray(first).ravel()[i]
            first = None
            x[i] = self.move(x[i], a, rng)
            steps[i] += 1
            t[i] -= 1
        return (x == self.goal).astype(float).reshape(shape), steps.reshape(shape)

    def values(self, pi):
        """V[0,goal]=1 表示边界收益；到终点即停止，不重复加奖励。"""
        v = np.zeros(pi.shape[:2])
        q = np.zeros_like(pi)
        v[:, self.goal] = 1
        for t in range(1, self.h + 1):
            q[t] = self.trans @ v[t - 1]
            v[t] = (pi[t] * q[t]).sum(1)
        return v, q

    def gradient(self, pi):
        v, q = self.values(pi)
        occupancy = np.zeros_like(v)
        occupancy[self.start] = 1
        for t in range(self.h, 0, -1):
            occupancy[t - 1] = np.einsum("ia,iaj->j", occupancy[t, :, None] * pi[t], self.trans)
            occupancy[t - 1, self.goal] = 0
        return occupancy[..., None] * pi * (q - v[..., None])


def estimate_v(env, pi, state, k, rng):
    t, x = env.restore(state)
    return env.roll(pi, rng, np.full(k, t), np.full(k, x))[0].mean()


def estimate_q(env, pi, state, a, k, rng):
    t, x = env.restore(state)
    return env.roll(pi, rng, np.full(k, t), np.full(k, x), np.full(k, a))[0].mean()


def step_advantages(env, old, edges, reward, k, rng):
    """独立续采估值，原轨迹终点直接用 R。仅限终局奖励、gamma=1。"""
    return np.diff([estimate_v(env, old, e[0], k, rng) for e in edges] + [reward])
