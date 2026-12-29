"""静态图使用无窗口后端，绘图与实验计时分开。"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .grid import Grid


def plot(root, exp, rows, lang):
    cn = lang == "zh"

    def L(a, b):
        return b if cn else a

    plt.rcParams.update(
        {
            "font.family": L("DejaVu Sans", "Microsoft YaHei"),
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "pdf.fonttype": 42,
        }
    )
    folder = root / "figures" / lang
    folder.mkdir(parents=True, exist_ok=True)
    for r in rows:
        for k, v in r.items():
            if k not in ("name", "method") and v != "":
                r[k] = float(v)

    def save(fig, name):
        fig.text(0.01, 0.01, root.name.upper() + "   /   GRIDWORLD", fontsize=8, color="#546979")
        fig.tight_layout(rect=(0, 0.05, 1, 0.98))
        for ext in ["png", "pdf"]:
            fig.savefig(folder / (name + "." + ext), dpi=140)
        plt.close(fig)

    def vals(rs, key):
        return sorted(set(r[key] for r in rs))

    def match(rs, **kw):
        return [r for r in rs if all(r[k] == v for k, v in kw.items())]

    def series(ax, rs, x, y, key="method"):
        for label in vals(rs, key):
            group = match(rs, **{key: label})
            xs = vals(group, x)
            ax.plot(
                xs,
                [np.mean([r[y] for r in group if r[x] == v]) for v in xs],
                ".-",
                label=str(label),
            )
        ax.legend(fontsize=8, ncol=2)

    mse = L("Gradient MSE", "梯度均方误差")
    budget = L("Cost budget", "模拟成本预算")
    if exp == "training":
        for name in vals(rows, "name"):
            group = match(rows, name=name)
            f, axs = plt.subplots(2, 2, figsize=(12, 8))
            for ax, (x, y, title) in zip(
                axs.flat,
                [
                    ("steps", "success", L("Environment steps", "环境步数")),
                    ("seconds", "success", L("Training seconds", "训练秒数")),
                    ("updates", "success", L("Policy updates", "更新次数")),
                    ("steps", "mean_k", L("Environment steps", "环境步数")),
                ],
            ):
                for method in vals(group, "method"):
                    if y == "mean_k" and method == "reinforce":
                        continue
                    rs = match(group, method=method)
                    curves = [match(rs, seed=s) for s in vals(rs, "seed")]
                    grid = np.linspace(0, min(c[-1][x] for c in curves), 101)
                    arr = np.array(
                        [np.interp(grid, [r[x] for r in c], [r[y] for r in c]) for c in curves]
                    )
                    mu, sd = arr.mean(0), arr.std(0)
                    ax.plot(grid, mu, label=method)
                    ax.fill_between(grid, mu - sd, mu + sd, alpha=0.1)
                ax.set(
                    xlabel=title,
                    ylabel=L("Success probability", "成功率")
                    if y == "success"
                    else L("Cumulative K", "累计平均 K"),
                )
            axs[0, 0].legend(fontsize=8, ncol=2)
            f.suptitle(name + "  /  " + L("Mean and seed SD", "种子均值与标准差"))
            save(f, "learning_" + name)
            data = np.load(root / "raw" / exp / (name + "_both_0.npz"))
            pi = data["pi"]
            env = Grid(name, len(pi) - 1)
            cnt = data["counts"]
            avg = np.divide(data["ksum"], cnt, out=np.full_like(cnt, np.nan), where=cnt > 0)
            f, axs = plt.subplots(1, 3, figsize=(12, 4.3))
            for j, (ax, z, title) in enumerate(
                zip(
                    axs,
                    [env.values(env.policy())[0][-1], env.values(pi)[0][-1], avg],
                    [
                        L("Initial value", "初始价值"),
                        L("Final value & policy", "最终价值与策略"),
                        L("Mean K by cell", "分位置平均 K"),
                    ],
                )
            ):
                n = env.n
                z = z.copy()
                z[~env.free] = np.nan
                ax.grid(False)
                cm = plt.get_cmap("YlGnBu").copy()
                cm.set_bad("#d7dfe4")
                ax.imshow(
                    z.reshape(n, n), cmap=cm, vmin=0, vmax=1 if j < 2 else max(1, np.nanmax(z))
                )
                ax.set(xticks=[], yticks=[], title=title)
                for i in range(n * n):
                    a, b = divmod(i, n)
                    text = (
                        "G"
                        if i == env.goal
                        else "#"
                        if not env.free[i]
                        else "-"
                        if np.isnan(z[i])
                        else f"{z[i]:.2f}"
                    )
                    if j == 1 and i != env.goal and env.free[i] and np.ptp(pi[-1, i]) > 1e-6:
                        text += "\n" + "↑→↓←"[pi[-1, i].argmax()]
                    ax.text(
                        b,
                        a,
                        text,
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if z[i] > 0.52 * ax.images[0].norm.vmax else "#123043",
                    )
            f.suptitle(name + "  /  both  /  seed 0")
            save(f, "map_" + name)
        return
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    if exp == "variance":
        x = [r["theory"] for r in rows]
        a.scatter(x, [r["variance"] for r in rows], s=18)
        a.plot([0, max(x)], [0, max(x)], "k--")
        a.set(xlabel=L("Theory", "理论方差"), ylabel=L("Measured", "实测方差"))
        sub = match(rows, pos=12, slip=0.1)
        ms, ks = vals(sub, "mean_m"), vals(sub, "mean_k")
        im = b.imshow(
            [[match(sub, mean_m=m, mean_k=k)[0]["variance"] for k in ks] for m in ms],
            cmap="Blues",
        )
        b.set(
            xticks=range(len(ks)),
            xticklabels=ks,
            yticks=range(len(ms)),
            yticklabels=ms,
            xlabel="K",
            ylabel="M",
        )
        b.grid(False)
        f.colorbar(im, ax=b)
    elif exp == "optimal":
        sub = match(rows, B=128)
        series(a, [r for r in sub if r["method"] != "oracle"], "mean_k", "mse", "c")
        a.set(xlabel="K", ylabel=mse, title="B = 128  /  c0")
        series(b, match(rows, method="oracle"), "B", "mean_k", "c")
        b.set(xlabel=budget, ylabel="Oracle K")
    elif exp == "adaptive":
        sub = match(rows, pos=12, c=4)
        for ax, y, title in [(a, "mse", mse), (b, "mean_k", L("Mean K", "平均 K"))]:
            series(ax, sub, "B", y)
            ax.set(xlabel=budget, ylabel=title, title="c0 = 4")
    elif exp == "ablation":
        sub = match(rows, alpha=0.25)
        for r in sub:
            r["size"] = r["pilot_m"] * r["pilot_k"]
        series(a, match(sub, B=128), "size", "mse")
        a.set(xlabel=L("Pilot rollouts", "预采样条数"), ylabel=mse, title="B = 128")
        series(b, match(rows, method="both", pilot_m=4, pilot_k=4), "B", "fallback", "alpha")
        b.set(xlabel=budget, ylabel=L("Fallback rate", "回退率"), title="4 × 4")
    else:
        for ax, rs, title in [
            (
                a,
                [
                    r
                    for r in rows
                    if r["slip"] == 0.1 and r["h"] == (40 if r["name"] == "large" else 20)
                ],
                "name",
            ),
            (b, match(rows, name="maze", h=20), "slip"),
        ]:
            series(ax, rs, title, "mse")
            ax.set(xlabel=title, ylabel=mse)
    save(f, exp)
