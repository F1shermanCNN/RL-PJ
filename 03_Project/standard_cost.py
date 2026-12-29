"""Run unchanged V2 Standard with dense, untimed policy evaluation."""
import json
from pathlib import Path
from vine_v2 import run as engine

ROOT = Path("results_v2/standard")


def instrument(original, base):
    class Recorded(base):
        def update(self, method):
            super().update(method)
            self.trace.append(self.state())

    def train(e, w, cfg, seed, method, folder, key):
        path = folder.parent / "dense" / (key + ".csv")
        path.parent.mkdir(exist_ok=True)
        Recorded.trace = []
        engine.Train = Recorded
        try:
            result = original(e, w, cfg, seed, method, folder, key)
            engine.save(path, [base(e, w, cfg, seed).state()] + Recorded.trace)
            return result
        finally:
            engine.Train = base
    return train


if __name__ == "__main__":
    cfg = json.loads(Path("vine_v2/standard.json").read_text())
    engine.train = instrument(engine.train, engine.Train)
    engine.run(cfg, ROOT)
    from vine_v2.plots import plot
    plot(ROOT)
