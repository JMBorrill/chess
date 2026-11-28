"""Score checkpoints on a held-out split (default: Josh's chronological TEST
games, never used for training or model selection).

    python evaluate.py --data data/cache/josh --split test out/base.best.pt out/ft_*.best.pt
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from train import Positions, evaluate, load_net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="data/cache/josh")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(4)
    data = Positions(pathlib.Path(a.data) / f"{a.split}.npz")
    n_legal = np.diff(data.offsets)
    res = {
        "_random_legal": {
            "top1": float(np.mean(1 / n_legal)),
            "top3": float(np.mean(np.minimum(3, n_legal) / n_legal)),
            "top5": float(np.mean(np.minimum(5, n_legal) / n_legal)),
            "loss": float(np.mean(np.log(n_legal))),
            "n": int(len(n_legal)),
        }
    }
    for c in a.ckpts:
        net = load_net(c, torch.device("cpu"))
        res[pathlib.Path(c).name.replace(".best.pt", "")] = evaluate(net, data, torch.device("cpu"))
    for k, v in res.items():
        print(f"{k:28s} top1 {v['top1']:.4f}  top3 {v['top3']:.4f}  top5 {v['top5']:.4f}  loss {v['loss']:.4f}  (n={v['n']})")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
