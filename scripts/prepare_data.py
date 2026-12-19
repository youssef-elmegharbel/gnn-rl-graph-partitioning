"""Generate the synthetic graph splits (deterministic given the seeds in the config)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnrl.data.graphs import make_split, save_split  # noqa: E402
from gnnrl.utils.common import load_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    d, out = cfg["data"], Path(cfg["data"]["processed"])
    lo, hi = d["n_range"]
    save_split(make_split(d["train_per_family"], (lo, hi), d["seeds"]["train"]), out / "train.pkl")
    save_split(make_split(d["val_per_family"], (lo, hi), d["seeds"]["val"]), out / "val.pkl")
    save_split(make_split(d["test_per_family"], (lo, hi), d["seeds"]["test_id"]), out / "test_id.pkl")
    for n in d["robust_sizes"]:
        save_split(make_split(d["test_per_family"], (n, n), d["seeds"][f"test_{n}"]), out / f"test_{n}.pkl")
    print("saved splits to", out)


if __name__ == "__main__":
    main()
