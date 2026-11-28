"""Pick the best fine-tuned checkpoint on Josh's VALIDATION games, then report
every candidate (plus baselines) once on the untouched TEST games.

Selection uses val loss (cross-entropy of Josh's actual moves), which matters
more than top-1 here: the app samples from the whole distribution.
"""
import argparse
import glob
import json
import pathlib

import torch

from train import Positions, evaluate, load_net

import numpy as np


def random_baseline(d: Positions) -> dict:
    n = np.diff(d.offsets)
    return {"top1": float(np.mean(1 / n)), "top3": float(np.mean(np.minimum(3, n) / n)),
            "top5": float(np.mean(np.minimum(5, n) / n)), "loss": float(np.mean(np.log(n))), "n": int(len(n))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cache/josh")
    ap.add_argument("--candidates", default="out/ft_*.best.pt")
    ap.add_argument("--baselines", nargs="*", default=["out/pre_s.best.pt", "out/pre_m.best.pt", "out/scratch_s.best.pt"])
    ap.add_argument("--out", default="reports/selection.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    val = Positions(pathlib.Path(a.data) / "val.npz")
    test = Positions(pathlib.Path(a.data) / "test.npz")

    rows = {}
    for path in sorted(glob.glob(a.candidates)) + [b for b in a.baselines if pathlib.Path(b).exists()]:
        name = pathlib.Path(path).name.replace(".best.pt", "")
        net = load_net(path, cpu)
        rows[name] = {
            "path": path,
            "kind": "finetuned" if name.startswith("ft_") else ("pretrained-only" if name.startswith("pre_") else "josh-only"),
            "params": sum(p.numel() for p in net.parameters()),
            "val": evaluate(net, val, cpu),
            "test": evaluate(net, test, cpu),
        }
        print(f"{name:18s} val loss {rows[name]['val']['loss']:.4f} top1 {rows[name]['val']['top1']:.4f} | "
              f"test top1 {rows[name]['test']['top1']:.4f} top5 {rows[name]['test']['top5']:.4f} loss {rows[name]['test']['loss']:.4f}",
              flush=True)
    rows["random_legal"] = {"kind": "baseline", "val": random_baseline(val), "test": random_baseline(test)}

    fts = {k: v for k, v in rows.items() if v["kind"] == "finetuned"}
    best = min(fts, key=lambda k: fts[k]["val"]["loss"])
    pre = "pre_" + best.split("_")[1]
    report = {
        "selected": best,
        "selected_by": "lowest Josh validation loss",
        "test": rows[best]["test"],
        "improvement_over_pretrained_base": {
            k: rows[best]["test"][k] - rows[pre]["test"][k] for k in ("top1", "top5", "loss")
        } if pre in rows else None,
        "candidates": rows,
    }
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1))
    pathlib.Path(a.out).with_name("best_ckpt.txt").write_text(rows[best]["path"])
    print(f"selected {best}: test top1 {rows[best]['test']['top1']:.4f}")


if __name__ == "__main__":
    main()
