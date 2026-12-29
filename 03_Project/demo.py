"""生成双语离线交互页与 GIF。演示直接调用正式采样函数的轨迹记录分支。"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vine.grid import Grid
from vine.sampling import vine


def cases():
    env = Grid()
    pi = env.policy(0.65)
    v, _ = env.values(pi)
    out = {}
    for cell in np.flatnonzero(env.free[:-1]):
        for cap in [64, 128, 256]:
            rec = {}
            for method in ["F4", "both", "adaptive"]:
                trace = dict(pilot=[], main=[])
                g, d = vine(
                    env,
                    pi,
                    np.random.default_rng(111 + int(cell)),
                    [10],
                    [cell],
                    method,
                    cap,
                    4,
                    trace=trace,
                )
                rec[method] = dict(
                    **trace,
                    k=int(d["k"][0]),
                    m=int(d["m"][0]),
                    reason=str(d["reason"][0]),
                    price=d["pilot"],
                    steps=int(d["steps"][0]),
                    cost=int(d["cost"][0]),
                    value=float(v[10, cell]),
                )
            out[f"{cell}-{cap}"] = rec
    return out


def gif(data, folder, lang):
    def title(c, e):
        return c if lang == "zh" else e

    def font(z):
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", z)

    frames = []
    for part in ["pilot", "main"]:
        runs = data["12-128"]
        for tick in range(13):
            im = Image.new("RGB", (880, 504), "#f4f7fa")
            draw = ImageDraw.Draw(im)
            draw.text(
                (34, 18),
                title("分支采样  /  试采与正式采样", "Vine sampling  /  Pilot and main rollouts"),
                font=font(24),
                fill="#16344a",
            )
            for x, method in [(60, "F4"), (492, "both")]:
                info = runs[method]
                routes = info[part]
                draw.text(
                    (x, 67),
                    title("固定分支", "Fixed")
                    if method == "F4"
                    else title("自适应 + 回退", "Adaptive + fallback"),
                    font=font(18),
                    fill="#12685e",
                )

                def center(j):
                    return x + 31 + 62 * (j % 5), 138 + 62 * (j // 5)

                for j, ch in enumerate("".join(Grid().rows)):
                    a, b = center(j)
                    draw.rounded_rectangle(
                        (a - 29, b - 29, a + 29, b + 29),
                        6,
                        fill="#405564" if ch == "#" else "#b9ebe0" if j == 24 else "white",
                    )
                for i, r in enumerate(routes[:6]):
                    path = [center(j) for j in r["path"][: tick + 1]]
                    color = ["#167c78", "#dd6734", "#5751be", "#a6781b", "#317dc7", "#b83b62"][i]
                    draw.line(path, fill=color, width=4)
                    a, b = path[-1]
                    draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=color)
                draw.text(center(12), "S", font=font(17), fill="#0e2131", anchor="mm")
                draw.text(center(24), "G", font=font(17), fill="#0e2131", anchor="mm")
                label = (
                    title("不需要预采样", "No pilot needed")
                    if not routes
                    else title("预采样  4 × 4", "Pilot  4 × 4")
                    if part == "pilot"
                    else f"M = {info['m']}     K = {info['k']}"
                )
                draw.text((x, 426), label, font=font(16), fill="#16344a")
            draw.text(
                (36, 467),
                title(
                    "示例状态 S，目标 G。每组画面最多显示 6 条轨迹。",
                    "S = branch point, G = goal. Up to six paths per panel.",
                ),
                fill="#486074",
                font=font(14),
            )
            frames.append(im)
    frames[0].save(
        folder / f"vine_{lang}.gif", save_all=True, append_images=frames[1:], duration=350, loop=0
    )


if __name__ == "__main__":
    out = Path("demo")
    out.mkdir(exist_ok=True)
    data = cases()
    template = Path("viewer.html.in").read_text(encoding="utf8")
    (out / "index.html").write_text(
        template.replace("@@DATA@@", json.dumps(data, separators=(",", ":"))), encoding="utf8"
    )
    for lang in ["zh", "en"]:
        gif(data, out, lang)
