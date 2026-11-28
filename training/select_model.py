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

import torch.nn.functional as F

from train import Positions, evaluate, load_net, masked

import numpy as np


@torch.no_grad()
def per_position_nll(net, d: Positions) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(d), 1024):
        x, y, m = d.batch(np.arange(i, min(i + 1024, len(d))))
        out.append(F.cross_entropy(masked(net(x), m), y, reduction="none").numpy())
    return np.concatenate(out)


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
    nll_cache: dict[str, np.ndarray] = {}
    for path in sorted(glob.glob(a.candidates)) + [b for b in a.baselines if pathlib.Path(b).exists()]:
        name = pathlib.Path(path).name.replace(".best.pt", "")
        net = load_net(path, cpu)
        nll_cache[name] = per_position_nll(net, val)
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
    # One-standard-error rule on VALIDATION data only: among fine-tuned models
    # whose val loss is within one paired standard error of the best, take
    # the smallest (faster and lighter on phones for statistically equal fit).
    lowest = min(fts, key=lambda k: fts[k]["val"]["loss"])
    eligible = []
    for k in fts:
        diff = nll_cache[k] - nll_cache[lowest]
        se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if k != lowest else 0.0
        fts[k]["val_vs_lowest"] = {"mean_diff": float(diff.mean()), "se": se}
        if diff.mean() <= se:
            eligible.append(k)
    best = min(eligible, key=lambda k: (fts[k]["params"], fts[k]["val"]["loss"]))
    print(f"lowest val loss: {lowest}; within 1 SE: {eligible}; chosen (fewest params): {best}")
    pre = "pre_" + best.split("_")[1]
    report = {
        "selected": best,
        "selected_by": "one-standard-error rule on Josh validation loss (smallest model within 1 paired SE of the lowest)",
        "lowest_val_loss_model": lowest,
        "within_one_se": eligible,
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
