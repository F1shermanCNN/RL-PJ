import argparse
import json
import time
from pathlib import Path

from .run import plan, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument("--tag", default="")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name(args.config + ".json").read_text(encoding="utf8"))
    root = Path("results_v2") / (args.config + args.tag)
    total = len(list(plan(cfg)))
    print(args.config, total, "tasks")
    if args.plan:
        return
    tic = time.perf_counter()
    if not args.plot_only:
        run(cfg, root)
    if not args.no_plot:
        from .plots import plot

        plot(root)
    print("total", round(time.perf_counter() - tic, 2), "seconds")


if __name__ == "__main__":
    main()
