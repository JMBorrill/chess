"""Train the personal policy network.

Two stages (Maia-style), both optional but recommended:

 1. Pretrain on many human games played near the player's rating, so the
    net learns how humans of that strength play in general:

      python train.py --pgn data/lichess_2024-01.pgn --rating-band 1300 1600 \
          --max-positions 3000000 --epochs 2 --out out/base.pt

 2. Fine-tune on the player's own games (only the player's moves are
    targets), holding out the most recent 10% of games to measure how well
    the net predicts the player's actual moves:

      python train.py --pgn data/josh/*.pgn --player josh_b JoshB \
          --init out/base.pt --epochs 8 --lr 3e-4 --out out/josh.pt

Prints top-1 / top-3 move-match accuracy on held-out games; that number is
the "is it really me?" metric for Classic Josh.
"""
import argparse
import json
import math
import random

import chess
import numpy as np
import torch
import torch.nn.functional as F

from encoding import POLICY_SIZE, encode_fen, move_index
from model import JoshNet
from pgn_utils import clock_seconds, is_standard, iter_games, player_color


def collect(a) -> tuple[list[tuple], list[tuple]]:
    names = {n.lower() for n in (a.player or [])}
    games = []
    for g in iter_games(a.pgn):
        if not is_standard(g):
            continue
        if names:
            color = player_color(g, names)
            if color is None:
                continue
            colors = {color}
        else:
            try:
                we, be = int(g.headers["WhiteElo"]), int(g.headers["BlackElo"])
            except (KeyError, ValueError):
                continue
            lo, hi = a.rating_band
            colors = {c for c, e in ((chess.WHITE, we), (chess.BLACK, be)) if lo <= e <= hi}
            if not colors:
                continue
        date = g.headers.get("UTCDate", g.headers.get("Date", ""))
        games.append((date, g, colors))
        if a.max_games and len(games) >= a.max_games:
            break

    games.sort(key=lambda t: t[0])  # chronological: validate on the most recent games
    n_val = max(1, int(len(games) * a.val_frac)) if len(games) > 10 else 0
    splits = (games[:-n_val] if n_val else games, games[-n_val:] if n_val else [])

    out = []
    for split in splits:
        samples = []
        for _, g, colors in split:
            board = g.board()
            for ply, node in enumerate(g.mainline()):
                mv = node.move
                keep = board.turn in colors and ply >= a.skip_plies
                if keep and a.min_clock:
                    clk = clock_seconds(node)
                    keep = clk is None or clk >= a.min_clock  # time-scramble moves are noise
                if keep:
                    fen = board.fen()
                    white = board.turn == chess.WHITE
                    legal = [move_index(m.uci(), white) for m in board.legal_moves]
                    samples.append((fen, move_index(mv.uci(), white), legal))
                board.push(mv)
                if a.max_positions and len(samples) >= a.max_positions:
                    break
        out.append(samples)
    print(f"games: {len(games)}  train positions: {len(out[0])}  val positions: {len(out[1])}")
    return out[0], out[1]


def batches(samples, bs, shuffle):
    idx = list(range(len(samples)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [samples[j] for j in idx[i : i + bs]]
        x = torch.from_numpy(np.stack([encode_fen(s[0]) for s in chunk]))
        y = torch.tensor([s[1] for s in chunk])
        mask = torch.zeros(len(chunk), POLICY_SIZE, dtype=torch.bool)
        for r, s in enumerate(chunk):
            mask[r, s[2]] = True
        yield x, y, mask


def masked(logits, mask):
    return logits.masked_fill(~mask, -1e9)


@torch.no_grad()
def evaluate(net, samples, bs, device):
    net.eval()
    n = top1 = top3 = 0
    loss = 0.0
    for x, y, mask in batches(samples, bs, False):
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        lg = masked(net(x), mask)
        loss += F.cross_entropy(lg, y, reduction="sum").item()
        t3 = lg.topk(3, dim=1).indices
        top1 += (t3[:, 0] == y).sum().item()
        top3 += (t3 == y[:, None]).any(1).sum().item()
        n += len(y)
    net.train()
    return {"loss": loss / max(n, 1), "top1": top1 / max(n, 1), "top3": top3 / max(n, 1), "n": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", nargs="+", required=True)
    ap.add_argument("--player", nargs="*", help="usernames: train only on this player's moves")
    ap.add_argument("--rating-band", nargs=2, type=int, default=[0, 4000])
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--skip-plies", type=int, default=0)
    ap.add_argument("--min-clock", type=float, default=10.0, help="drop moves made with < N s left")
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="out/josh.pt")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val = collect(a)
    if not train:
        raise SystemExit("no training positions found (check --player / --rating-band)")

    arch = {"blocks": a.blocks, "channels": a.channels}
    net = JoshNet(**arch).to(device)
    if a.init:
        ck = torch.load(a.init, map_location=device)
        arch = ck["arch"]
        net = JoshNet(**arch).to(device)
        net.load_state_dict(ck["state"])
        print(f"initialised from {a.init}")

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * math.ceil(len(train) / a.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1), pct_start=0.1)

    best = None
    history = []
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        for x, y, mask in batches(train, a.batch_size, True):
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            loss = F.cross_entropy(masked(net(x), mask), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        m = evaluate(net, val, a.batch_size, device) if val else {}
        history.append({"epoch": ep + 1, "train_loss": tot / n, **{f"val_{k}": v for k, v in m.items()}})
        print(json.dumps(history[-1]))
        score = m.get("loss", -ep)
        if best is None or score < best:
            best = score
            torch.save({"arch": arch, "state": net.state_dict(), "metrics": history[-1]}, a.out)
    with open(a.out.rsplit(".", 1)[0] + ".metrics.json", "w") as f:
        json.dump(history, f, indent=1)
    print(f"saved best checkpoint to {a.out}")


if __name__ == "__main__":
    main()
