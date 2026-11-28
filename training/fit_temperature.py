"""Temperature-scale the selected model on Josh's VALIDATION games so that
Classic Josh samples moves with Josh's real level of (un)predictability.
Reports NLL before/after on the untouched TEST games.

    python fit_temperature.py $(cat reports/best_ckpt.txt) --out reports/temperature.json
"""
import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

from train import Positions, load_net, masked


@torch.no_grad()
def logits_of(net, d: Positions):
    out, ys, masks = [], [], []
    for i in range(0, len(d), 1024):
        x, y, m = d.batch(np.arange(i, min(i + 1024, len(d))))
        out.append(masked(net(x), m))
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def nll(lg, y, t):
    return F.cross_entropy(lg / t, y).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="data/cache/josh")
    ap.add_argument("--out", default="reports/temperature.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    net = load_net(a.ckpt, torch.device("cpu")).eval()
    vl, vy = logits_of(net, Positions(pathlib.Path(a.data) / "val.npz"))
    tl, ty = logits_of(net, Positions(pathlib.Path(a.data) / "test.npz"))
    grid = np.round(np.arange(0.5, 2.01, 0.02), 2)
    best = min(grid, key=lambda t: nll(vl, vy, t))
    res = {"temperature": float(best), "val_nll_T1": nll(vl, vy, 1.0), "val_nll_best": nll(vl, vy, best),
           "test_nll_T1": nll(tl, ty, 1.0), "test_nll_best": nll(tl, ty, best)}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
