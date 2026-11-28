"""Train / fine-tune the policy network on preprocessed arrays (preprocess.py).

    # pretrain on rating-matched Lichess games
    python train.py --data data/cache/lichess --name base --epochs 2

    # fine-tune on Josh's own moves
    python train.py --data data/cache/josh --init out/base.best.pt --name josh_ft \
        --epochs 10 --lr 3e-4

Resumable: a full training state (model, optimiser, scheduler, step, RNG,
history) is written to out/<name>.last.pt every --ckpt-every steps and at the
end of each epoch; re-running the same command continues from it. The
checkpoint with the lowest validation loss is kept as out/<name>.best.pt.
"""
import argparse
import json
import math
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from encoding import PLANES, POLICY_SIZE
from model import JoshNet


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Positions:
    def __init__(self, path: pathlib.Path, limit: int = 0):
        d = np.load(path)
        self.x = d["x"]
        self.y = d["y"].astype(np.int64)
        self.legal = d["legal"].astype(np.int64)
        self.offsets = d["offsets"]
        if limit and limit < len(self.y):
            self.x, self.y = self.x[:limit], self.y[:limit]
            self.offsets = self.offsets[: limit + 1]

    def __len__(self) -> int:
        return len(self.y)

    def batch(self, idx: np.ndarray):
        x = np.unpackbits(self.x[idx], axis=1).astype(np.float32).reshape(-1, PLANES, 8, 8)
        starts, ends = self.offsets[idx], self.offsets[idx + 1]
        lens = ends - starts
        rows = np.repeat(np.arange(len(idx)), lens)
        cols = np.concatenate([self.legal[s:e] for s, e in zip(starts, ends)])
        mask = np.zeros((len(idx), POLICY_SIZE), dtype=bool)
        mask[rows, cols] = True
        return torch.from_numpy(x), torch.from_numpy(self.y[idx]), torch.from_numpy(mask)


def masked(logits, mask):
    return logits.masked_fill(~mask, -1e9)


@torch.no_grad()
def evaluate(net, data: Positions, device, bs: int = 1024) -> dict:
    net.eval()
    n = 0
    loss = 0.0
    hits = {1: 0, 3: 0, 5: 0}
    for i in range(0, len(data), bs):
        x, y, mask = data.batch(np.arange(i, min(i + bs, len(data))))
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        lg = masked(net(x), mask)
        loss += F.cross_entropy(lg, y, reduction="sum").item()
        top = lg.topk(5, dim=1).indices
        for k in hits:
            hits[k] += (top[:, :k] == y[:, None]).any(1).sum().item()
        n += len(y)
    net.train()
    n = max(n, 1)
    return {"loss": loss / n, "top1": hits[1] / n, "top3": hits[3] / n, "top5": hits[5] / n, "n": n}


def load_net(path: str, device) -> JoshNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = JoshNet(**ck["arch"]).to(device)
    net.load_state_dict(ck["state"])
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with train.npz / val.npz from preprocess.py")
    ap.add_argument("--replay", help="optional second dataset mixed into fine-tuning (anti-forgetting)")
    ap.add_argument("--replay-frac", type=float, default=0.0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training positions")
    ap.add_argument("--val-limit", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=0, help="steps between val evals (0 = per epoch)")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=3, help="evals without val improvement before stopping")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="out")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    device = pick_device(a.device)
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out / f"{a.name}.last.pt", out / f"{a.name}.best.pt"
    data_dir = pathlib.Path(a.data)
    train = Positions(data_dir / "train.npz", a.limit)
    val = Positions(data_dir / "val.npz", a.val_limit)
    replay = Positions(pathlib.Path(a.replay) / "train.npz") if a.replay and a.replay_frac > 0 else None
    print(f"device={device} threads={a.threads} train={len(train)} val={len(val)}"
          + (f" replay={len(replay)}@{a.replay_frac}" if replay else ""), flush=True)

    if a.init:
        ck = torch.load(a.init, map_location=device, weights_only=False)
        arch = ck["arch"]
        net = JoshNet(**arch).to(device)
        net.load_state_dict(ck["state"])
    else:
        arch = {"blocks": a.blocks, "channels": a.channels}
        net = JoshNet(**arch).to(device)
    params = sum(p.numel() for p in net.parameters())

    own_per_step = a.batch_size if not replay else int(round(a.batch_size * (1 - a.replay_frac)))
    steps_per_epoch = math.ceil(len(train) / own_per_step)
    total_steps = max(1, int(a.epochs * steps_per_epoch))
    eval_every = a.eval_every or steps_per_epoch
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps, pct_start=0.05)

    state = {"step": 0, "best": None, "since_best": 0, "history": []}
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["train_state"]
        print(f"resumed {a.name} at step {state['step']}/{total_steps}", flush=True)
    if state["step"] == 0 and a.init:
        m0 = evaluate(net, val, device)
        state["history"].append({"step": 0, **{f"val_{k}": v for k, v in m0.items()}})
        print(json.dumps(state["history"][-1]), flush=True)

    def save_last():
        tmp = last_path.with_suffix(".tmp")
        torch.save({"arch": arch, "state": net.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "train_state": state, "args": vars(a)}, tmp)
        os.replace(tmp, last_path)

    net.train()
    t0 = time.time()
    seen = 0
    stopped = False
    while state["step"] < total_steps and not stopped:
        epoch = state["step"] // steps_per_epoch
        perm = np.random.default_rng(a.seed + epoch).permutation(len(train))
        rrng = np.random.default_rng(a.seed * 7919 + state["step"])
        for b in range(state["step"] % steps_per_epoch, steps_per_epoch):
            if state["step"] >= total_steps:
                break
            idx = perm[b * own_per_step:(b + 1) * own_per_step]
            x, y, mask = train.batch(np.sort(idx))
            if replay:
                ridx = np.sort(rrng.integers(0, len(replay), a.batch_size - len(idx)))
                rx, ry, rm = replay.batch(ridx)
                x, y, mask = torch.cat([x, rx]), torch.cat([y, ry]), torch.cat([mask, rm])
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            loss = F.cross_entropy(masked(net(x), mask), y, label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            state["step"] += 1
            seen += len(y)
            if state["step"] % 100 == 0:
                rate = seen / (time.time() - t0)
                print(f"step {state['step']}/{total_steps} loss {loss.item():.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {rate:.0f} pos/s", flush=True)
            if state["step"] % eval_every == 0 or state["step"] == total_steps:
                m = evaluate(net, val, device)
                state["history"].append({"step": state["step"], "epoch": state["step"] / steps_per_epoch,
                                         **{f"val_{k}": v for k, v in m.items()}})
                print(json.dumps(state["history"][-1]), flush=True)
                if state["best"] is None or m["loss"] < state["best"]:
                    state["best"], state["since_best"] = m["loss"], 0
                    torch.save({"arch": arch, "state": net.state_dict(), "metrics": state["history"][-1],
                                "params": params, "args": vars(a)}, best_path)
                else:
                    state["since_best"] += 1
                    if state["since_best"] >= a.patience:
                        print("early stop: no val improvement", flush=True)
                        stopped = True
                save_last()
                if stopped:
                    break
            elif state["step"] % a.ckpt_every == 0:
                save_last()
    save_last()
    summary = {"name": a.name, "arch": arch, "params": params, "steps": state["step"],
               "best_val_loss": state["best"], "history": state["history"], "args": vars(a)}
    (out / f"{a.name}.metrics.json").write_text(json.dumps(summary, indent=1))
    print(f"done {a.name}: best val loss {state['best']:.4f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
